# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 Pixtral vision encoder, 2x2 patch merger, and adapter unit and parity tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.pixtral_vision_sm103 import (
    PixtralLayerWeights,
    PixtralVisionConfig,
    PixtralVisionMetadata,
    PixtralVisionScratch,
    PixtralVisionWeights,
    PreparedPixtralVisionEncoder,
    _PixtralStagingBuffers,
    _pixtral_patch_merge_gather_kernel,
    build_pixtral_rope2d_tables,
    reference_pixtral_vision_forward,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) != (10, 3)
    or os.environ.get("FLARE_RUN_CUDA_TESTS", "1") == "0",
    reason="requires NVIDIA GB300 (SM103) GPU",
)


def _synthetic_vision(
    device: torch.device,
    *,
    num_layers: int = 2,
    text_dim: int = 3072,
    staged: bool = False,
    seed: int = 123,
) -> tuple[PixtralVisionConfig, dict[str, torch.Tensor], PixtralVisionWeights]:
    g = torch.Generator(device=device).manual_seed(seed)
    cfg = PixtralVisionConfig(
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=num_layers,
        num_attention_heads=16,
        num_channels=3,
        patch_size=14,
        image_size=1540,
        max_image_size=1540,
        spatial_merge_size=2,
        rope_theta=10000.0,
        norm_eps=1e-5,
        text_hidden_size=text_dim,
        projector_gelu_tanh_approximate=True,
    )

    def randw(*shape: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, device=device, dtype=torch.float32) * scale).to(
            torch.bfloat16
        )

    def randn_norm(dim: int) -> torch.Tensor:
        return (1.0 + 0.05 * torch.randn((dim,), generator=g, device=device, dtype=torch.float32)).to(
            torch.bfloat16
        )

    raw: dict[str, torch.Tensor] = {
        "vision_encoder.patch_conv.weight": randw(cfg.hidden_size, 3, 14, 14, scale=0.04),
        "vision_encoder.ln_pre.weight": randn_norm(cfg.hidden_size),
        "pre_mm_projector_norm.weight": randn_norm(cfg.hidden_size),
        "patch_merger.merging_layer.weight": randw(cfg.hidden_size, cfg.hidden_size * 4, scale=0.015),
        "vision_language_adapter.w_in.weight": randw(text_dim, cfg.hidden_size, scale=0.02),
        "vision_language_adapter.w_out.weight": randw(text_dim, text_dim, scale=0.02),
    }

    def place(t: torch.Tensor) -> torch.Tensor:
        return t.cpu().pin_memory() if staged else t.contiguous()

    layers: list[PixtralLayerWeights] = []
    for i in range(num_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        an = randn_norm(cfg.hidden_size)
        wq = randw(cfg.hidden_size, cfg.hidden_size)
        wk = randw(cfg.hidden_size, cfg.hidden_size)
        wv = randw(cfg.hidden_size, cfg.hidden_size)
        wo = randw(cfg.hidden_size, cfg.hidden_size)
        fn = randn_norm(cfg.hidden_size)
        w1 = randw(cfg.intermediate_size, cfg.hidden_size)
        w3 = randw(cfg.intermediate_size, cfg.hidden_size)
        w2 = randw(cfg.hidden_size, cfg.intermediate_size)
        raw[f"{p}.attention_norm.weight"] = an
        raw[f"{p}.attention.wq.weight"] = wq
        raw[f"{p}.attention.wk.weight"] = wk
        raw[f"{p}.attention.wv.weight"] = wv
        raw[f"{p}.attention.wo.weight"] = wo
        raw[f"{p}.ffn_norm.weight"] = fn
        raw[f"{p}.feed_forward.w1.weight"] = w1
        raw[f"{p}.feed_forward.w3.weight"] = w3
        raw[f"{p}.feed_forward.w2.weight"] = w2
        layers.append(
            PixtralLayerWeights(
                attention_norm=place(an),
                wqkv=place(torch.cat((wq, wk, wv), dim=0)),
                wo=place(wo),
                ffn_norm=place(fn),
                w13=place(torch.cat((w1, w3), dim=0)),
                w2=place(w2),
            )
        )

    weights = PixtralVisionWeights(
        config=cfg,
        patch_conv=place(raw["vision_encoder.patch_conv.weight"].reshape(cfg.hidden_size, cfg.patch_features)),
        ln_pre=place(raw["vision_encoder.ln_pre.weight"]),
        layers=tuple(layers),
        pre_mm_projector_norm=place(raw["pre_mm_projector_norm.weight"]),
        patch_merger=place(raw["patch_merger.merging_layer.weight"]),
        adapter_w_in=place(raw["vision_language_adapter.w_in.weight"]),
        adapter_w_out=place(raw["vision_language_adapter.w_out.weight"]),
        staged=staged,
    )
    return cfg, raw, weights


def test_patch_merge_kernel_matches_unfold_bit_exact() -> None:
    """2x2 channel-major Triton patch merge matches F.unfold bit-for-bit across aspect ratios."""
    import triton

    device = torch.device("cuda", 0)
    h = 2048
    cap = 1024
    for hp, wp in ((4, 6), (14, 22), (32, 32)):
        n_p = hp * wp
        n_f = (hp // 2) * (wp // 2)
        x = torch.randn((cap, h), dtype=torch.bfloat16, device=device)
        pos = torch.full((cap, 2), -1, dtype=torch.int64, device=device)
        hh, ww = torch.meshgrid(torch.arange(hp, device=device), torch.arange(wp, device=device), indexing="ij")
        pos[:n_p, 0] = hh.reshape(-1)
        pos[:n_p, 1] = ww.reshape(-1)
        num_patches = torch.tensor([n_p], dtype=torch.int32, device=device)
        out = torch.full((cap // 4, 4 * h), 99.0, dtype=torch.bfloat16, device=device)

        grid = (cap // 4, triton.cdiv(h, 256), 1)
        _pixtral_patch_merge_gather_kernel[grid](
            x, pos, num_patches, out, MAX_PATCHES=cap, DIM=h, BLOCK_D=256, num_warps=4
        )
        torch.cuda.synchronize()

        ref = (
            F.unfold(x[:n_p].view(hp, wp, h).permute(2, 0, 1).unsqueeze(0), kernel_size=2, stride=2)
            .squeeze(0)
            .transpose(0, 1)
            .contiguous()
        )
        assert torch.equal(out[:n_f], ref)
        if n_f < cap // 4:
            assert out[n_f:].abs().max().item() == 0.0


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("grid_hw", [(6, 10), (14, 22)])
def test_pixtral_encoder_parity_and_cuda_graph_zero_alloc(staged: bool, grid_hw: tuple[int, int]) -> None:
    """PreparedPixtralVisionEncoder matches PyTorch reference with NaN-padded tails and zero-alloc CUDA graph replay."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    hp, wp = grid_hw
    n_p = hp * wp
    n_f = (hp // 2) * (wp // 2)
    cap = 512

    cfg, raw, weights = _synthetic_vision(device, num_layers=2, text_dim=3072, staged=staged)
    session = RecordedPreparationSession(
        autotune_effort="off",
        device=device,
        checkpoint=f"pixtral_unit_{staged}_{hp}x{wp}",
        workload_schema="pixtral-unit",
        numerical_policy="default",
    )
    session.__enter__()
    arena = ScratchArena(device)
    session.register_scratch(arena)

    scratch = PixtralVisionScratch.allocate(cap, cfg, device)
    meta = PixtralVisionMetadata.allocate(cap, device)
    enc = PreparedPixtralVisionEncoder(
        weights,
        scratch,
        meta,
        session=session,
        workspace=arena,
        name=f"vis_{cap}",
        staging=_PixtralStagingBuffers.allocate(cfg, device) if staged else None,
        rope_tables=build_pixtral_rope2d_tables(cfg, device),
    )
    session.tune()
    arena.release_preparation()

    torch.manual_seed(42)
    pixels_live = torch.randn((n_p, cfg.patch_features), dtype=torch.float32, device=device) * 0.5
    pixels_pad = torch.full((cap, cfg.patch_features), float("nan"), dtype=torch.float32, device=device)
    pixels_pad[:n_p] = pixels_live

    hh, ww = torch.meshgrid(torch.arange(hp, device=device), torch.arange(wp, device=device), indexing="ij")
    meta.position_ids.fill_(-1)
    meta.position_ids[:n_p, 0] = hh.reshape(-1)
    meta.position_ids[:n_p, 1] = ww.reshape(-1)
    meta.cu_seqlens[0] = 0
    meta.cu_seqlens[1] = n_p
    meta.num_patches[0] = n_p

    out = enc(pixels_pad)
    torch.cuda.synchronize()
    ref = reference_pixtral_vision_forward(pixels_live, hp, wp, raw, cfg)

    cos = F.cosine_similarity(out[:n_f].float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    assert cos > 0.9995, f"cos={cos}"
    assert out[n_f:].abs().max().item() == 0.0

    # CUDA graph capture and zero-allocation replay check
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        enc(pixels_pad)
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(device)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before
    cos_graph = F.cosine_similarity(
        scratch.output[:n_f].float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos_graph > 0.9995


@pytest.mark.parametrize(
    "ckpt_dir,staged",
    [
        ("/data/checkpoints/NemoChonk-Nano-95B-A7B-Preview", False),
        ("/data/checkpoints/NemoChonk-Flash-422B-A24B-Preview", True),
    ],
)
def test_real_nemochonk_vision_parity(ckpt_dir: str, staged: bool) -> None:
    """Real 30-layer NemoChonk Nano and Flash vision towers match native Mistral reference math."""
    snap = Path(ckpt_dir)
    if not (snap / "params.json").is_file():
        pytest.skip(f"checkpoint not present: {ckpt_dir}")

    from safetensors.torch import safe_open
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    params = json.loads((snap / "params.json").read_text())
    cfg = PixtralVisionConfig.from_params(params)
    index = json.loads((snap / "consolidated.safetensors.index.json").read_text())["weight_map"]
    prefixes = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")
    shards: dict[str, list[str]] = {}
    for k in index:
        if k.startswith(prefixes):
            shards.setdefault(index[k], []).append(k)
    raw: dict[str, torch.Tensor] = {}
    for shard, keys in shards.items():
        with safe_open(str(snap / shard), framework="pt", device=str(device)) as f:
            for k in keys:
                raw[k] = f.get_tensor(k)

    def place(t: torch.Tensor) -> torch.Tensor:
        return t.cpu().pin_memory() if staged else t.contiguous()

    layers = []
    for i in range(cfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        layers.append(
            PixtralLayerWeights(
                attention_norm=place(raw[f"{p}.attention_norm.weight"]),
                wqkv=place(
                    torch.cat(
                        (
                            raw[f"{p}.attention.wq.weight"],
                            raw[f"{p}.attention.wk.weight"],
                            raw[f"{p}.attention.wv.weight"],
                        ),
                        dim=0,
                    )
                ),
                wo=place(raw[f"{p}.attention.wo.weight"]),
                ffn_norm=place(raw[f"{p}.ffn_norm.weight"]),
                w13=place(
                    torch.cat(
                        (
                            raw[f"{p}.feed_forward.w1.weight"],
                            raw[f"{p}.feed_forward.w3.weight"],
                        ),
                        dim=0,
                    )
                ),
                w2=place(raw[f"{p}.feed_forward.w2.weight"]),
            )
        )
    weights = PixtralVisionWeights(
        config=cfg,
        patch_conv=place(raw["vision_encoder.patch_conv.weight"].reshape(cfg.hidden_size, cfg.patch_features)),
        ln_pre=place(raw["vision_encoder.ln_pre.weight"]),
        layers=tuple(layers),
        pre_mm_projector_norm=place(raw["pre_mm_projector_norm.weight"]),
        patch_merger=place(raw["patch_merger.merging_layer.weight"]),
        adapter_w_in=place(raw["vision_language_adapter.w_in.weight"]),
        adapter_w_out=place(raw["vision_language_adapter.w_out.weight"]),
        staged=staged,
    )

    session = RecordedPreparationSession(
        autotune_effort="off",
        device=device,
        checkpoint=f"pixtral_real_{snap.name}",
        workload_schema="pixtral-real",
        numerical_policy="default",
    )
    session.__enter__()
    arena = ScratchArena(device)
    session.register_scratch(arena)
    cap = 1024
    scratch = PixtralVisionScratch.allocate(cap, cfg, device)
    meta = PixtralVisionMetadata.allocate(cap, device)
    enc = PreparedPixtralVisionEncoder(weights, scratch, meta, session=session, workspace=arena, name="vis")
    session.tune()
    arena.release_preparation()

    hp, wp = 14, 22
    n_p, n_f = hp * wp, (hp // 2) * (wp // 2)
    torch.manual_seed(7)
    pixels_live = torch.randn((n_p, cfg.patch_features), dtype=torch.float32, device=device) * 0.5
    pixels_pad = torch.full((cap, cfg.patch_features), float("nan"), dtype=torch.float32, device=device)
    pixels_pad[:n_p] = pixels_live
    hh, ww = torch.meshgrid(torch.arange(hp, device=device), torch.arange(wp, device=device), indexing="ij")
    meta.position_ids[:n_p, 0] = hh.reshape(-1)
    meta.position_ids[:n_p, 1] = ww.reshape(-1)
    meta.cu_seqlens[1] = n_p
    meta.num_patches[0] = n_p

    out = enc(pixels_pad)
    torch.cuda.synchronize()
    ref = reference_pixtral_vision_forward(pixels_live, hp, wp, raw, cfg)
    cos = F.cosine_similarity(out[:n_f].float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    assert cos > 0.998, f"real 30-layer cos={cos}"
    assert out[n_f:].abs().max().item() == 0.0
