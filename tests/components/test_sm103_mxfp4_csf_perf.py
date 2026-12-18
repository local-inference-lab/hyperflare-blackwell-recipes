# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 (GB300) numerical parity, SMEM staging, and CUDA graph tests for inline-CSF MoE.

Covers:
1. Two-slot SMEM staging selection in ``Sm103InlineCsfGroupedGemmKernel._configure_pipeline_storage``
   for Flash (K=7168) and Nano (K=4096) W2 dimensions across prefill tactics.
2. Zero-permute low-M W4A8-CSF MoE kernel parity (``M in (1, 4, 8)``), including
   zero/near/far CSF exceptions, padding rows (``topk_ids == -1``), and fused
   ``post_norm_weight`` RMSNorm.
3. Fused deterministic unpermute + RMSNorm (``moe_unpermute_rmsnorm``) and
   in-place post-norm (``rmsnorm_bf16_inplace``) across ``H <= 2048`` and
   ``H > 2048`` hidden widths, ``bfloat16`` and ``float32`` norm weights, and
   padding rows.
4. Real 512-expert NemoChonk Nano and Flash Layer 5 parity at ``M in (1, 4, 8, 8192)``
   against the decompressed ``Sm103Mxfp4ClampedRelu2Experts`` reference.
5. Zero-allocation CUDA graph capture and multi-replay verification with PDL.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils
import pytest
import torch

from hyperflare_recipes.components.sm103_mxfp4_csf import encode_mxfp4_csf_plane
from hyperflare_recipes.components.sm103_mxfp4_csf_moe_kernel import (
    InlineCsfMoeScratch,
    Sm103InlineCsfGroupedGemmKernel,
    Sm103InlineCsfMxfp4Experts,
)
from hyperflare_recipes.components.sm103_mxfp4_moe import (
    PreparedRowMajorMxfp8Quantize,
    Sm103Mxfp4ClampedRelu2Experts,
    default_sm103_mxfp4_tactic,
)

NANO_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Nano-95B-A7B-Preview")
FLASH_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Flash-422B-A24B-Preview")


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability(0)
    if cc < (10, 0):
        pytest.skip(f"SM100/SM103 required, got SM{cc[0]}{cc[1]}")
    return torch.device("cuda:0")


def _quantize_mxfp8(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x_bf16.shape
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    sf = torch.empty((rows, width // 32), dtype=torch.uint8, device=x_bf16.device)
    PreparedRowMajorMxfp8Quantize(x_bf16, q, sf)()
    return q, sf


def _ref_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(torch.bfloat16)


def _make_synthetic_experts(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    device: torch.device,
    mode: str = "near",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    w1 = torch.randint(
        0, 256, (num_experts, inter, hidden // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2 = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def _make_scales(rows: int, cols: int) -> torch.Tensor:
        base = torch.randint(
            118, 126, (num_experts, rows, 1), dtype=torch.int32, device=device, generator=gen
        )
        bits = torch.randint(
            0, 2, (num_experts, rows, cols), dtype=torch.int32, device=device, generator=gen
        )
        sf = base + bits
        if mode in ("near", "far"):
            exc_mask = torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.04
            deltas = torch.randint(
                -8, 9, (num_experts, rows, cols), dtype=torch.int32, device=device, generator=gen
            )
            sf = torch.where(exc_mask, (base + deltas).clamp(90, 140), sf)
        if mode == "far":
            base = torch.randint(
                78, 82, (num_experts, rows, 1), dtype=torch.int32, device=device, generator=gen
            )
            sf = base + bits
            exc_mask = torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.04
            deltas = torch.randint(
                -8, 9, (num_experts, rows, cols), dtype=torch.int32, device=device, generator=gen
            )
            sf = torch.where(exc_mask, (base + deltas).clamp(60, 100), sf)
            # Exercise both negative (delta < -63) and positive (delta > +63) far exceptions
            # while keeping squared values within FP32 range for RMSNorm.
            far_mask = torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.015
            far_vals = torch.where(
                torch.rand((num_experts, rows, cols), device=device, generator=gen) < 0.5,
                torch.full_like(sf, 10),
                torch.full_like(sf, 148),
            )
            sf = torch.where(far_mask, far_vals, sf)
        return sf.to(torch.uint8).contiguous()

    return w1, _make_scales(inter, hidden // 32), w2, _make_scales(hidden, inter // 32)


def _make_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    *,
    seed: int = 100,
    pad_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand((num_tokens, num_experts), device=device, generator=gen)
    vals, ids = torch.topk(scores, k=top_k, dim=-1)
    weights = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32).contiguous()
    ids = ids.to(torch.int32).contiguous()
    if pad_tail > 0:
        ids[-pad_tail:] = -1
        weights[-pad_tail:] = 0.0
    return ids, weights


def _assert_close_metrics(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_rel_l2: float = 1.5e-2,
    min_cos_sim: float = 0.9998,
) -> None:
    a = actual.double()
    r = reference.double()
    assert torch.isfinite(a).all(), "Non-finite values in actual output"
    rel_l2 = float((a - r).norm() / (r.norm() + 1e-12))
    cos_sim = float(torch.nn.functional.cosine_similarity(a.flatten(), r.flatten(), dim=0))
    assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2:.6f} > {max_rel_l2}"
    assert cos_sim >= min_cos_sim, f"cos_sim={cos_sim:.6f} < {min_cos_sim}"


def _load_real_layer5(
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    index_path = ckpt_dir / "consolidated.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    prefix = "layers.5.experts"

    shard_keys: dict[str, list[tuple[int, str, str]]] = {}
    for eid in range(512):
        for suffix in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
            key = f"{prefix}.{eid}.{suffix}"
            shard_keys.setdefault(weight_map[key], []).append((eid, suffix, key))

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

    w1 = torch.stack(w1_list, dim=0).to(device=device).contiguous()  # type: ignore[arg-type]
    s1 = torch.stack(s1_list, dim=0).to(device=device).contiguous()  # type: ignore[arg-type]
    w2 = torch.stack(w2_list, dim=0).to(device=device).contiguous()  # type: ignore[arg-type]
    s2 = torch.stack(s2_list, dim=0).to(device=device).contiguous()  # type: ignore[arg-type]

    norm_key = next((k for k in weight_map if "layers.5." in k and "routed_expert_norm" in k), None)
    if norm_key is not None:
        with safe_open(str(ckpt_dir / weight_map[norm_key]), framework="pt", device="cpu") as f:
            norm_w = f.get_tensor(norm_key).to(device=device, dtype=torch.bfloat16).contiguous()
    else:
        norm_w = torch.ones((w2.shape[1],), dtype=torch.bfloat16, device=device)

    return w1, s1, w2, s2, norm_w


@pytest.mark.parametrize(
    "reduction_size,mma_tiler_mn,k_steps",
    [
        (7168, (256, 128), 8),
        (7168, (256, 128), 4),
        (7168, (256, 64), 8),
        (7168, (512, 64), 8),
        (4096, (256, 128), 8),
        (4096, (256, 64), 8),
        (4096, (128, 64), 8),
    ],
)
def test_csf_smem_staging_enabled_on_flash_and_nano_w2(
    reduction_size: int,
    mma_tiler_mn: tuple[int, int],
    k_steps: int,
) -> None:
    """Pipeline stage sizing guarantees 2-slot SMEM CSF staging on Flash and Nano W2."""
    _require_sm103()
    kernel = Sm103InlineCsfGroupedGemmKernel(
        mma_tiler_mnk=(mma_tiler_mn[0], mma_tiler_mn[1], 128),
        activation_type=None,
        activation_dtype=cutlass.Float8E4M3FN,
        weight_dtype=cutlass.Float4E2M1FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        sf_vec_size=32,
        native_mma_k=32,
        gather_input=False,
        scatter_output=True,
        per_token_scale_is_routed=True,
        k_steps=k_steps,
        num_stages=None,
        overlap_activation_accumulators=False,
        pdl_signal_at="producer_exit",
        use_clc_scheduler=False,
        num_tile_info_stages=1,
        generate_sfc=False,
        output_dtype=cutlass.BFloat16,
        use_fused_finalize=False,
        top_k=10,
        max_active_clusters=152,
    )

    @cute.jit
    def _probe_storage():
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            kernel.weight_dtype,
            kernel.activation_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            kernel.sf_dtype,
            kernel.sf_vec_size,
            kernel.cta_group,
            (kernel.mma_m, kernel.allocated_n),
        )
        kernel._configure_pipeline_storage(tiled_mma, reduction_size=reduction_size)

    cute.compile(_probe_storage)

    assert kernel.csf_smem_staged is True
    assert kernel.csf_num_slots == 2
    assert kernel.csf_exc_cap_bytes >= 512
    assert kernel.num_stages >= 2


def test_default_sm103_tactic_prefill_configuration() -> None:
    """Prefill M=8192 default tactics use k_steps=(8, 8) without CLC for Flash and Nano."""
    flash_tile, flash_tactic = default_sm103_mxfp4_tactic(1536, 7168, 8192)
    assert flash_tile in (64, 128)
    assert flash_tactic[3] == (8, 8)
    assert flash_tactic[4] is False

    nano_tile, nano_tactic = default_sm103_mxfp4_tactic(768, 4096, 8192)
    assert nano_tile == 64
    assert nano_tactic[3] == (8, 8)
    assert nano_tactic[4] is False


@pytest.mark.parametrize("num_tokens", [1, 4, 8])
@pytest.mark.parametrize("mode", ["zero", "near", "far"])
@pytest.mark.parametrize("norm_dtype", [None, torch.bfloat16, torch.float32])
def test_lowm_csf_moe_parity_and_padding_synthetic(
    num_tokens: int,
    mode: str,
    norm_dtype: torch.dtype | None,
) -> None:
    """Zero-permute low-M W4A8-CSF kernel matches decompressed reference across CSF modes."""
    device = _require_sm103()
    num_experts, top_k, hidden, inter = 32, 4, 768, 1024
    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode=mode, seed=71 + num_tokens
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)
    if mode == "far":
        assert w1_csf.exc_far.numel() > 0 or w2_csf.exc_far.numel() > 0

    torch.manual_seed(202 + num_tokens)
    norm_w = (
        None
        if norm_dtype is None
        else (torch.randn((hidden,), dtype=norm_dtype, device=device) * 0.2 + 1.0).contiguous()
    )
    pad_tail = 1 if num_tokens > 1 else 0
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(
        num_tokens, num_experts, top_k, device, seed=131 + num_tokens, pad_tail=pad_tail
    )

    ref_mod = Sm103Mxfp4ClampedRelu2Experts(
        w1, s1, w2, s2,
        num_experts=num_experts, top_k=top_k, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=False, enable_pdl=False,
    )
    lowm_mod = Sm103InlineCsfMxfp4Experts(
        w1, w1_csf, w2, w2_csf,
        num_experts=num_experts, top_k=top_k, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=True, enable_pdl=True,
        post_norm_weight=norm_w, post_norm_eps=1e-5, low_m_threshold=8,
    )

    ref = ref_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    if norm_w is not None:
        ref = _ref_rmsnorm_bf16(ref, norm_w, eps=1e-5)
    out = lowm_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    torch.cuda.synchronize()

    if pad_tail > 0:
        assert torch.all(out[-pad_tail:] == 0), "Padding rows (topk_ids == -1) must output exact zero"
        _assert_close_metrics(out[:-pad_tail], ref[:-pad_tail])
    else:
        _assert_close_metrics(out, ref)


@pytest.mark.parametrize("hidden", [768, 2560])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_fused_finalize", [False, True])
def test_post_norm_finalize_parity_and_padding(
    hidden: int,
    norm_dtype: torch.dtype,
    use_fused_finalize: bool,
) -> None:
    """Fused moe_unpermute_rmsnorm and rmsnorm_bf16_inplace match FP32 RMSNorm reference."""
    device = _require_sm103()
    num_tokens, num_experts, top_k, inter = 24, 16, 4, 512
    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode="near", seed=88
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)
    norm_w = (torch.randn((hidden,), dtype=norm_dtype, device=device) * 0.25 + 1.0).contiguous()

    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(
        num_tokens, num_experts, top_k, device, seed=188, pad_tail=3
    )

    ref_mod = Sm103Mxfp4ClampedRelu2Experts(
        w1, s1, w2, s2,
        num_experts=num_experts, top_k=top_k, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=False, enable_pdl=False,
    )
    csf_mod = Sm103InlineCsfMxfp4Experts(
        w1, w1_csf, w2, w2_csf,
        num_experts=num_experts, top_k=top_k, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=use_fused_finalize, enable_pdl=True,
        post_norm_weight=norm_w, post_norm_eps=1e-5, low_m_threshold=0,
    )

    ref = _ref_rmsnorm_bf16(ref_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights), norm_w, eps=1e-5)
    out = csf_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights)
    torch.cuda.synchronize()

    assert torch.all(out[-3:] == 0), "Padding rows (topk_ids == -1) must output exact zero"
    max_rel_l2 = 5e-3 if not use_fused_finalize else 1.5e-2
    min_cos = 0.99995 if not use_fused_finalize else 0.9998
    _assert_close_metrics(out[:-3], ref[:-3], max_rel_l2=max_rel_l2, min_cos_sim=min_cos)


@pytest.mark.parametrize(
    "ckpt_dir,expected_hidden,expected_inter",
    [
        (NANO_CHECKPOINT, 768, 4096),
        (FLASH_CHECKPOINT, 1536, 7168),
    ],
    ids=["nano-layer5", "flash-layer5"],
)
def test_real_checkpoint_parity_lowm_and_prefill_8192(
    ckpt_dir: Path,
    expected_hidden: int,
    expected_inter: int,
) -> None:
    """Real 512-expert Layer 5 parity across M in (1, 4, 8, 8192) with padding and post-norm."""
    device = _require_sm103()
    if not ckpt_dir.exists():
        pytest.skip(f"Checkpoint not available: {ckpt_dir}")

    w1, s1, w2, s2, norm_w = _load_real_layer5(ckpt_dir, device)
    assert w1.shape == (512, expected_inter, expected_hidden // 2)
    assert w2.shape == (512, expected_hidden, expected_inter // 2)
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)

    # Low-M verification: M in (1, 4, 8) with zero-permute low-M kernel + padding + fused norm.
    for num_tokens in (1, 4, 8):
        pad_tail = 1 if num_tokens > 1 else 0
        torch.manual_seed(300 + num_tokens)
        x_bf16 = torch.randn((num_tokens, expected_hidden), dtype=torch.bfloat16, device=device) * 0.25
        x_fp8, x_sf = _quantize_mxfp8(x_bf16)
        topk_ids, topk_weights = _make_routing(
            num_tokens, 512, 10, device, seed=310 + num_tokens, pad_tail=pad_tail
        )

        ref_mod = Sm103Mxfp4ClampedRelu2Experts(
            w1, s1, w2, s2,
            num_experts=512, top_k=10, max_num_tokens=num_tokens,
            clamp_scale=7.0, use_fused_finalize=False, enable_pdl=False,
        )
        lowm_mod = Sm103InlineCsfMxfp4Experts(
            w1, w1_csf, w2, w2_csf,
            num_experts=512, top_k=10, max_num_tokens=num_tokens,
            clamp_scale=7.0, use_fused_finalize=True, enable_pdl=True,
            low_m_threshold=8,
        )
        ref = ref_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights).clone()
        out_no_norm = lowm_mod.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights).clone()
        out_norm = lowm_mod.run_mxfp8(
            x_fp8, x_sf, topk_ids, topk_weights, post_norm_weight=norm_w, post_norm_eps=1e-5
        ).clone()
        ref_norm = _ref_rmsnorm_bf16(ref, norm_w, eps=1e-5)
        torch.cuda.synchronize()

        if pad_tail > 0:
            assert torch.all(out_no_norm[-pad_tail:] == 0)
            assert torch.all(out_norm[-pad_tail:] == 0)
            _assert_close_metrics(out_no_norm[:-pad_tail], ref[:-pad_tail])
            _assert_close_metrics(out_norm[:-pad_tail], ref_norm[:-pad_tail])
        else:
            _assert_close_metrics(out_no_norm, ref)
            _assert_close_metrics(out_norm, ref_norm)

        del ref_mod, lowm_mod
        gc.collect()
        torch.cuda.empty_cache()

    # Prefill M=8192 verification: bit-exact without post_norm_weight, tight parity with fused post-norm.
    num_tokens = 8192
    pad_tail = 4
    torch.manual_seed(400)
    x_bf16 = torch.randn((num_tokens, expected_hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_fp8, x_sf = _quantize_mxfp8(x_bf16)
    topk_ids, topk_weights = _make_routing(num_tokens, 512, 10, device, seed=410, pad_tail=pad_tail)

    ref_prefill = Sm103Mxfp4ClampedRelu2Experts(
        w1, s1, w2, s2,
        num_experts=512, top_k=10, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=False, enable_pdl=False,
    )
    ref_out = ref_prefill.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights).clone()
    ref_norm = _ref_rmsnorm_bf16(ref_out, norm_w, eps=1e-5)
    del ref_prefill
    gc.collect()
    torch.cuda.empty_cache()

    csf_prefill = Sm103InlineCsfMxfp4Experts(
        w1, w1_csf, w2, w2_csf,
        num_experts=512, top_k=10, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=False, enable_pdl=True,
    )
    out_no_norm = csf_prefill.run_mxfp8(x_fp8, x_sf, topk_ids, topk_weights).clone()
    out_norm = csf_prefill.run_mxfp8(
        x_fp8, x_sf, topk_ids, topk_weights, post_norm_weight=norm_w, post_norm_eps=1e-5
    ).clone()
    torch.cuda.synchronize()

    assert torch.equal(out_no_norm, ref_out), (
        f"{ckpt_dir.name} M=8192 unfused finalize must be bit-exact; "
        f"max_diff={(out_no_norm.float() - ref_out.float()).abs().max().item()}"
    )
    assert torch.all(out_norm[-pad_tail:] == 0)
    _assert_close_metrics(out_norm[:-pad_tail], ref_norm[:-pad_tail], max_rel_l2=5e-3, min_cos_sim=0.99995)

    del csf_prefill, w1, s1, w2, s2, w1_csf, w2_csf, norm_w
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "num_tokens,use_fused_finalize,low_m_threshold,with_post_norm,allocate_output",
    [
        (1, True, 8, False, True),
        (1, True, 8, True, False),
        (4, True, 8, True, True),
        (256, False, 0, True, False),
    ],
    ids=[
        "lowm-m1-nonorm",
        "lowm-m1-fused-norm-ext-out",
        "lowm-m4-fused-norm",
        "prefill-unfused-fused-norm-ext-out",
    ],
)
def test_cuda_graph_zero_alloc_lowm_and_fused_post_norm(
    num_tokens: int,
    use_fused_finalize: bool,
    low_m_threshold: int,
    with_post_norm: bool,
    allocate_output: bool,
) -> None:
    """CUDA graph capture and replay execute with zero GPU allocations and PDL-ordered updates."""
    device = _require_sm103()
    num_experts, top_k, hidden, inter = 32, 4, 768, 1024
    w1, s1, w2, s2 = _make_synthetic_experts(
        num_experts=num_experts, hidden=hidden, inter=inter, device=device, mode="near", seed=505
    )
    w1_csf = encode_mxfp4_csf_plane(s1)
    w2_csf = encode_mxfp4_csf_plane(s2)
    norm_w = (
        (torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
        if with_post_norm
        else None
    )

    scratch = InlineCsfMoeScratch(
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden,
        intermediate_size=inter,
        max_num_tokens=num_tokens,
        clamp_scale=7.0,
        device=device,
        use_fused_finalize=use_fused_finalize,
        allocate_output=allocate_output,
    )
    experts = Sm103InlineCsfMxfp4Experts(
        w1, w1_csf, w2, w2_csf,
        num_experts=num_experts, top_k=top_k, max_num_tokens=num_tokens,
        clamp_scale=7.0, use_fused_finalize=use_fused_finalize, enable_pdl=True,
        scratch=scratch, post_norm_weight=norm_w, post_norm_eps=1e-5,
        low_m_threshold=low_m_threshold,
    )

    x_a_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_b_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_a_fp8, x_a_sf = _quantize_mxfp8(x_a_bf16)
    x_b_fp8, x_b_sf = _quantize_mxfp8(x_b_bf16)
    ids_a, w_a = _make_routing(num_tokens, num_experts, top_k, device, seed=601)
    ids_b, w_b = _make_routing(num_tokens, num_experts, top_k, device, seed=602)

    x_fp8_buf = x_a_fp8.clone()
    x_sf_buf = x_a_sf.clone()
    ids_buf = ids_a.clone()
    w_buf = w_a.clone()
    ext_out = (
        torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        if not allocate_output
        else None
    )

    # Eager warmup before CUDA graph capture.
    eager_a = experts.run_mxfp8(x_fp8_buf, x_sf_buf, ids_buf, w_buf, out=ext_out).clone()
    x_fp8_buf.copy_(x_b_fp8)
    x_sf_buf.copy_(x_b_sf)
    ids_buf.copy_(ids_b)
    w_buf.copy_(w_b)
    eager_b = experts.run_mxfp8(x_fp8_buf, x_sf_buf, ids_buf, w_buf, out=ext_out).clone()
    torch.cuda.synchronize()

    # Capture graph.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = experts.run_mxfp8(x_fp8_buf, x_sf_buf, ids_buf, w_buf, out=ext_out)
    torch.cuda.synchronize()

    # Replay with zero GPU allocations and verify outputs match eager across distinct payloads.
    alloc_before = torch.cuda.memory_allocated(device)
    x_fp8_buf.copy_(x_a_fp8)
    x_sf_buf.copy_(x_a_sf)
    ids_buf.copy_(ids_a)
    w_buf.copy_(w_a)
    g.replay()
    torch.cuda.synchronize()
    replay_a = graph_out.clone()

    x_fp8_buf.copy_(x_b_fp8)
    x_sf_buf.copy_(x_b_sf)
    ids_buf.copy_(ids_b)
    w_buf.copy_(w_b)
    g.replay()
    torch.cuda.synchronize()
    replay_b = graph_out.clone()
    alloc_after = torch.cuda.memory_allocated(device)

    # Only the two `.clone()` snapshots may allocate; replay itself allocates zero bytes.
    expected_clone_bytes = replay_a.nbytes + replay_b.nbytes
    # Allow caching allocator rounding up to 2 MiB for the two diagnostic clones.
    assert alloc_after - alloc_before <= max(expected_clone_bytes + 4096, 2 * 1024 * 1024)

    # Verify replays are strictly non-identical and match eager outputs closely.
    assert not torch.equal(replay_a, replay_b)
    _assert_close_metrics(replay_a, eager_a, max_rel_l2=2e-3, min_cos_sim=0.99999)
    _assert_close_metrics(replay_b, eager_b, max_rel_l2=2e-3, min_cos_sim=0.99999)
