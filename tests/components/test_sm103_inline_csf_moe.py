# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 (GB300) verification for inline 1-bit MXFP4-CSF swap-AB MoE.

Validates bit-exact numerical equivalence against uncompressed
``Sm103Mxfp4ClampedRelu2Experts`` across 1-CTA and 2-CTA tactics (M=128, M=256,
M=512), near and far CSF exceptions, Programmatic Dependent Launch (PDL),
zero-allocation CUDA graph replay, FC2 split-K=2 atomic finalize, and real
NemoChonk Nano and Flash Layer 5 checkpoints when available on disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.sm103_mxfp4_csf import encode_mxfp4_csf_plane
from hyperflare_recipes.components.sm103_mxfp4_csf_moe_kernel import (
    Sm103InlineCsfMxfp4Experts,
)
from hyperflare_recipes.components.sm103_mxfp4_moe import (
    PreparedRowMajorMxfp8Quantize,
    Sm103Mxfp4ClampedRelu2Experts,
)

NANO_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Nano-95B-A7B-Preview")
FLASH_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Flash-422B-A24B-Preview")


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability(0)
    if cc != (10, 3):
        pytest.skip(f"SM103 (GB300) required, got CC {cc}")
    return torch.device("cuda:0")


def _quantize_mxfp8(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x_bf16.shape
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    sf = torch.empty((rows, width // 32), dtype=torch.uint8, device=x_bf16.device)
    PreparedRowMajorMxfp8Quantize(x_bf16, q, sf)()
    return q, sf


def _make_synthetic_experts(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    device: torch.device,
    mode: str = "near",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build synthetic packed MXFP4 weights and linear UE8M0 scales.

    ``mode`` selects scale distribution:
    - ``"zero"``: all scales in ``{b, b+1}`` (zero near/far exceptions).
    - ``"near"``: realistic palette + ~4% near exceptions in ``[-63, +63]``.
    - ``"overflow"``: heavy near-exception density (~60%) exceeding the 4 KiB
      per-tile SMEM exception staging cap to exercise global exception fallback.
    - ``"far"``: realistic palette + near exceptions + forced far exceptions
      with ``|scale - base| > 63``.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, inter, hidden // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen)

    def _make_scales(rows: int, cols: int) -> torch.Tensor:
        base = torch.randint(118, 126, (num_experts, rows, 1), dtype=torch.int32, device=device, generator=gen)
        bits = torch.randint(0, 2, (num_experts, rows, cols), dtype=torch.int32, device=device, generator=gen)
        sf = base + bits
        if mode in ("near", "far", "overflow"):
            prob = 0.65 if mode == "overflow" else 0.04
            exc_mask = torch.rand((num_experts, rows, cols), device=device, generator=gen) < prob
            deltas = torch.randint(-8, 9, (num_experts, rows, cols), dtype=torch.int32, device=device, generator=gen)
            sf = torch.where(exc_mask, (base + deltas).clamp(90, 140), sf)
        if mode == "far":
            # Force large-magnitude deltas (|scale - base| > 63) across tiles.
            far_mask = torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.015
            far_vals = torch.where(
                torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.5,
                torch.full_like(sf, 10),
                torch.full_like(sf, 200),
            )
            sf = torch.where(far_mask, far_vals, sf)
        return sf.to(torch.uint8).contiguous()

    return w1, _make_scales(inter, hidden // 32), w2, _make_scales(hidden, inter // 32)


def _make_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    seed: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand((num_tokens, num_experts), device=device, generator=gen)
    vals, ids = torch.topk(scores, k=top_k, dim=-1)
    weights = (vals / vals.sum(dim=-1, keepdim=True) * 2.5).to(torch.float32).contiguous()
    return ids.to(torch.int32).contiguous(), weights


def _assert_fused_bf16_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_rel_l2: float = 1.5e-2,
    min_cos_sim: float = 0.9998,
) -> None:
    """Assert fused BF16 atomic-add output matches deterministic FP32-reduced reference.

    ``red.global.add.noftz.bf16x2`` accumulates per-expert (and split-K) partial
    sums in BF16 in non-deterministic CTA arrival order, introducing ~1-2 BF16
    ULPs (~0.4-0.8% relative L2) relative to FP32 reduction in ``moe_unpermute``.
    """
    assert torch.isfinite(actual).all()
    a = actual.float()
    r = reference.float()
    rel_l2 = (a - r).norm().item() / max(r.norm().item(), 1e-12)
    cos = torch.nn.functional.cosine_similarity(
        a.reshape(-1), r.reshape(-1), dim=0
    ).item()
    assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2:.6f} > {max_rel_l2}"
    assert cos >= min_cos_sim, f"cos_sim={cos:.6f} < {min_cos_sim}"


@pytest.mark.parametrize(
    "tactic_id,tactic,hidden,inter,num_tokens",
    [
        (
            "1cta-m128-k84-m1",
            (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
            768,
            512,
            1,
        ),
        (
            "1cta-m128-k44-m4",
            (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 4), False),
            384,
            512,
            4,
        ),
        (
            "2cta-m256-k84-m4",
            (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), True),
            768,
            1024,
            4,
        ),
        (
            "2cta-m512-fc1-m128-fc2-m8",
            (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
            768,
            1024,
            8,
        ),
        (
            "2cta-m512-unaligned-fc2-768",
            (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 8), False),
            768,
            1024,
            3,
        ),
        (
            "2cta-tile32-m19",
            (32, ((256, 32), (2, 1), False), ((256, 32), (2, 1), False), (4, 8), True),
            512,
            1024,
            19,
        ),
    ],
)
def test_inline_csf_bit_exact_tactics(
    tactic_id: str,
    tactic: tuple,
    hidden: int,
    inter: int,
    num_tokens: int,
) -> None:
    """Deterministic inline CSF matches dense Sm103Mxfp4ClampedRelu2Experts bit-for-bit."""
    device = _require_sm103()
    num_experts = 32
    top_k = 6

    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode="near", seed=7
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)
    assert w1_csf.exc_u16.numel() > 0
    assert w1_csf.exc_far.numel() == 0

    dense = Sm103Mxfp4ClampedRelu2Experts(
        w1,
        s1,
        w2,
        s2,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        tile_size=tactic[0],
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=False,
    )
    inline = Sm103InlineCsfMxfp4Experts(
        w1,
        w1_csf,
        w2,
        w2_csf,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=True,
    )

    torch.manual_seed(11)
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(num_tokens, num_experts, top_k, device, seed=12)

    ref = dense.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    out = inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    torch.cuda.synchronize()

    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.isfinite(out).all()
    assert torch.equal(out, ref), (
        f"{tactic_id}: max_diff={(out.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("mode", ["zero", "near", "overflow", "far"])
@pytest.mark.parametrize(
    "tactic",
    [
        (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), True),
    ],
    ids=["1cta", "2cta"],
)
def test_inline_csf_exception_modes_bit_exact(mode: str, tactic: tuple) -> None:
    """Zero, near, SMEM-overflow fallback, and far (|delta| > 63) exceptions all reconstruct bit-exact."""
    device = _require_sm103()
    if mode == "overflow":
        # K=2048 -> 16 tiles_c * 512 = 8192 scales/row-tile; ~65% near exc -> >10 KiB > 4128 B SMEM cap.
        num_experts, hidden, inter, num_tokens, top_k = 8, 2048, 2048, 4, 4
    else:
        num_experts, hidden, inter, num_tokens, top_k = 16, 512, 512, 4, 4

    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode=mode, seed=23
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)

    if mode == "zero":
        assert w1_csf.exc_u16.numel() == 0 and w1_csf.exc_far.numel() == 0
        assert w2_csf.exc_u16.numel() == 0 and w2_csf.exc_far.numel() == 0
    elif mode in ("near", "overflow"):
        assert w1_csf.exc_u16.numel() > 0 and w1_csf.exc_far.numel() == 0
        if mode == "overflow":
            tiles_c = hidden // 128
            offs = w1_csf.tile_exc_offsets.cpu().numpy()
            max_tile_exc_bytes = max(
                int(offs[(i + 1) * tiles_c] - offs[i * tiles_c]) * 2
                for i in range((len(offs) - 1) // tiles_c)
            )
            assert max_tile_exc_bytes > 4128, (
                f"Expected overflow tile > 4128 B, got {max_tile_exc_bytes} B"
            )
    else:
        assert w1_csf.exc_u16.numel() > 0 and w1_csf.exc_far.numel() > 0
        assert w2_csf.exc_u16.numel() > 0 and w2_csf.exc_far.numel() > 0

    dense = Sm103Mxfp4ClampedRelu2Experts(
        w1,
        s1,
        w2,
        s2,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        tile_size=tactic[0],
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=False,
    )
    inline = Sm103InlineCsfMxfp4Experts(
        w1,
        w1_csf,
        w2,
        w2_csf,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=True,
    )

    torch.manual_seed(31)
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(num_tokens, num_experts, top_k, device, seed=32)

    ref = dense.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    out = inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    torch.cuda.synchronize()

    assert torch.isfinite(out).all()
    assert torch.equal(out, ref), (
        f"mode={mode}: max_diff={(out.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("use_fused_finalize", [False, True])
@pytest.mark.parametrize("enable_pdl", [True, False])
def test_inline_csf_cuda_graph_zero_alloc_and_pdl_replay(
    use_fused_finalize: bool,
    enable_pdl: bool,
) -> None:
    """CUDA graph capture and replay perform zero GPU allocations and honor changing inputs with PDL."""
    device = _require_sm103()
    num_experts, hidden, inter, num_tokens, top_k = 64, 768, 1024, 4, 8
    tactic = (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), True)

    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode="near", seed=51
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)

    dense = Sm103Mxfp4ClampedRelu2Experts(
        w1,
        s1,
        w2,
        s2,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        tile_size=16,
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=False,
    )
    inline = Sm103InlineCsfMxfp4Experts(
        w1,
        w1_csf,
        w2,
        w2_csf,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        default_tactic=tactic,
        use_fused_finalize=use_fused_finalize,
        enable_pdl=enable_pdl,
    )

    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(num_tokens, num_experts, top_k, device, seed=52)
    out_buf = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)

    # Warmup outside capture to compile CuTe-DSL kernels once.
    inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights, out=out_buf)
    torch.cuda.synchronize()

    # Verify zero steady-state GPU allocations in eager replay as well.
    before_eager = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights, out=out_buf)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_eager

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights, out=out_buf)

    # Replay across multiple distinct activation + routing patterns to stress PDL ordering.
    for step in range(5):
        gen = torch.Generator(device=device).manual_seed(60 + step)
        x_step = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.15
        q_step, sf_step = _quantize_mxfp8(x_step)
        ids_step, w_step = _make_routing(num_tokens, num_experts, top_k, device, seed=70 + step)
        x_fp8.copy_(q_step)
        x_sf.copy_(sf_step)
        topk_ids.copy_(ids_step)
        topk_weights.copy_(w_step)
        out_buf.fill_(float("nan"))

        before_replay = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_replay

        ref = dense.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
        torch.cuda.synchronize()
        if not use_fused_finalize:
            assert torch.equal(out_buf, ref), (
                f"step={step}: max_diff={(out_buf.float() - ref.float()).abs().max().item()}"
            )
        else:
            _assert_fused_bf16_parity(out_buf, ref)


@pytest.mark.parametrize(
    "hidden,inter,num_tokens,tactic",
    [
        (
            768,
            4096,
            1,
            (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
        ),
        (
            768,
            4096,
            4,
            (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
        ),
        (
            1536,
            7168,
            1,
            (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
        ),
        (
            768,
            1024,
            2,
            (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        ),
    ],
    ids=["nano-m1-1cta", "nano-m4-1cta", "flash-m1-2cta-fc1", "2cta-fc2-splitk"],
)
def test_inline_csf_fc2_split_k_2_parity(
    hidden: int,
    inter: int,
    num_tokens: int,
    tactic: tuple,
) -> None:
    """FC2 compile-time split_k=2 matches split_k=1 and dense reference under CUDA graph replay."""
    device = _require_sm103()
    num_experts, top_k = 32, 10

    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode="near", seed=91
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)

    dense_det = Sm103Mxfp4ClampedRelu2Experts(
        w1,
        s1,
        w2,
        s2,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        tile_size=16,
        default_tactic=tactic,
        use_fused_finalize=False,
        enable_pdl=False,
    )
    inline_sk1 = Sm103InlineCsfMxfp4Experts(
        w1,
        w1_csf,
        w2,
        w2_csf,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        default_tactic=tactic,
        use_fused_finalize=True,
        enable_pdl=True,
        fc2_split_k=1,
    )
    inline_sk2 = Sm103InlineCsfMxfp4Experts(
        w1,
        w1_csf,
        w2,
        w2_csf,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens=num_tokens,
        default_tactic=tactic,
        use_fused_finalize=True,
        enable_pdl=True,
        fc2_split_k=2,
    )

    torch.manual_seed(92)
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(num_tokens, num_experts, top_k, device, seed=93)

    ref = dense_det.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    out_sk1 = inline_sk1.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)

    out_sk2 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    inline_sk2.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights, out=out_sk2)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inline_sk2.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights, out=out_sk2)
    out_sk2.zero_()
    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before

    _assert_fused_bf16_parity(out_sk2, ref)
    _assert_fused_bf16_parity(out_sk2, out_sk1)


def _load_real_layer5_experts(
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load all 512 routed MXFP4 experts from layer 5 of a NemoChonk checkpoint."""
    from safetensors import safe_open

    index_path = ckpt_dir / "consolidated.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    prefix = "layers.5.experts"

    # Group tensor reads by safetensors shard to avoid reopening files.
    shard_keys: dict[str, list[tuple[int, str, str]]] = {}
    for eid in range(512):
        for suffix in (
            "w1.weight",
            "w1.weight_scale",
            "w2.weight",
            "w2.weight_scale",
        ):
            key = f"{prefix}.{eid}.{suffix}"
            shard = weight_map[key]
            shard_keys.setdefault(shard, []).append((eid, suffix, key))

    w1_list: list[torch.Tensor | None] = [None] * 512
    s1_list: list[torch.Tensor | None] = [None] * 512
    w2_list: list[torch.Tensor | None] = [None] * 512
    s2_list: list[torch.Tensor | None] = [None] * 512
    for shard, entries in shard_keys.items():
        with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as f:
            for eid, suffix, key in entries:
                t = f.get_tensor(key).view(torch.uint8)
                if suffix == "w1.weight":
                    w1_list[eid] = t
                elif suffix == "w1.weight_scale":
                    s1_list[eid] = t
                elif suffix == "w2.weight":
                    w2_list[eid] = t
                else:
                    s2_list[eid] = t

    w1 = torch.stack(w1_list, dim=0).to(device=device, non_blocking=True).contiguous()  # type: ignore[arg-type]
    s1 = torch.stack(s1_list, dim=0).to(device=device, non_blocking=True).contiguous()  # type: ignore[arg-type]
    w2 = torch.stack(w2_list, dim=0).to(device=device, non_blocking=True).contiguous()  # type: ignore[arg-type]
    s2 = torch.stack(s2_list, dim=0).to(device=device, non_blocking=True).contiguous()  # type: ignore[arg-type]
    return w1, s1, w2, s2


@pytest.mark.parametrize(
    "ckpt_dir,expected_hidden,expected_inter",
    [
        (NANO_CHECKPOINT, 768, 4096),
        (FLASH_CHECKPOINT, 1536, 7168),
    ],
    ids=["nano-layer5", "flash-layer5"],
)
def test_inline_csf_real_checkpoint_bit_exact(
    ckpt_dir: Path,
    expected_hidden: int,
    expected_inter: int,
) -> None:
    """Bit-exact parity on real 512-expert NemoChonk Layer 5 checkpoints."""
    device = _require_sm103()
    if not ckpt_dir.exists():
        pytest.skip(f"Checkpoint not available: {ckpt_dir}")

    w1, s1, w2, s2 = _load_real_layer5_experts(ckpt_dir, device)
    assert w1.shape == (512, expected_inter, expected_hidden // 2)
    assert w2.shape == (512, expected_hidden, expected_inter // 2)

    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)
    assert w1_csf.exc_far.numel() == 0
    assert w2_csf.exc_far.numel() == 0

    for num_tokens in (1, 4, 8):
        dense = Sm103Mxfp4ClampedRelu2Experts(
            w1,
            s1,
            w2,
            s2,
            num_experts=512,
            top_k=10,
            max_num_tokens=num_tokens,
            use_fused_finalize=False,
            enable_pdl=False,
        )
        inline = Sm103InlineCsfMxfp4Experts(
            w1,
            w1_csf,
            w2,
            w2_csf,
            num_experts=512,
            top_k=10,
            max_num_tokens=num_tokens,
            use_fused_finalize=False,
            enable_pdl=True,
        )
        torch.manual_seed(200 + num_tokens)
        x_bf16 = torch.randn((num_tokens, expected_hidden), dtype=torch.bfloat16, device=device) * 0.2
        x_fp8, x_sf = _quantize_mxfp8(x_bf16)
        topk_ids, topk_weights = _make_routing(num_tokens, 512, 10, device, seed=210 + num_tokens)

        ref = dense.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
        out = inline.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
        torch.cuda.synchronize()
        assert torch.equal(out, ref), (
            f"{ckpt_dir.name} M={num_tokens}: max_diff={(out.float() - ref.float()).abs().max().item()}"
        )
