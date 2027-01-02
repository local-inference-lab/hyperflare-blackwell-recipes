# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU flush-batching and field-complete parity tests for TetherWeights.load."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import safe_open, save_file
import torch

from hyperflare_recipes.components import tether_weights as tw
from hyperflare_recipes.components.tether_geometry import TetherConfig


@dataclass(frozen=True)
class _PackedTag:
    mode: str
    data: torch.Tensor


def _mini_tether_config(
    *,
    num_layers: int = 5,
    use_gdn_state_readout: bool = True,
    use_dynamic_conv: bool = True,
    use_ple_ngram: bool = True,
    split_swiglu_proj: bool = False,
) -> TetherConfig:
    qsa_layers = tuple(3 + 4 * i for i in range(num_layers))
    gdn_layers = tuple(2 + 4 * i for i in range(num_layers)) if use_gdn_state_readout else ()
    return TetherConfig(
        text={},
        tether_version=4,
        hidden_size=16,
        hc_count=2,
        d_draft=16,
        intermediate_size=24,
        layers=num_layers,
        block_size=4,
        default_block_size=4,
        target_kv_layer_ids=qsa_layers,
        target_num_kv_heads=2,
        target_head_dim=8,
        cross_num_q_heads=4,
        self_num_heads=2,
        self_head_dim=8,
        rotary_dim=8,
        rope_theta=10_000_000.0,
        kv_window_size=64,
        kv_sink_tokens=0,
        rms_norm_eps=1e-6,
        vocab_size=32,
        use_gdn_state_readout=use_gdn_state_readout,
        target_gdn_layer_ids=gdn_layers,
        target_gdn_num_k_heads=2,
        target_gdn_num_v_heads=2,
        target_gdn_head_k_dim=8,
        target_gdn_head_v_dim=8,
        use_dynamic_conv=use_dynamic_conv,
        conv_kernel_size=2,
        conv_group_size=4,
        use_trilinear_selector=True,
        selector_rank=8,
        selector_top_k=4,
        use_ple_ngram=use_ple_ngram,
        ple_embed_dim=8,
        eos_token_id=248044,
        split_swiglu_proj=split_swiglu_proj,
    )


def _build_tether_checkpoint(
    snapshot_dir: Path,
    cfg: TetherConfig,
    *,
    load_ple: bool = True,
    weight_suffix_codebooks: bool = True,
    seed: int = 20261229,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h = cfg.hidden_size
    d = cfg.d_draft
    inter = cfg.intermediate_size
    b = cfg.block_size
    q_cross = cfg.cross_num_q_heads * cfg.target_head_dim

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    pred_key = (
        "candidate_selector.predecessor_codebook.weight"
        if weight_suffix_codebooks
        else "candidate_selector.predecessor_codebook"
    )
    succ_key = (
        "candidate_selector.successor_codebook.weight"
        if weight_suffix_codebooks
        else "candidate_selector.successor_codebook"
    )
    tensors: dict[str, torch.Tensor] = {
        "enorm.weight": bf16((h,)),
        "hc_norm.weight": bf16((cfg.hc_count, h)),
        "hc_proj.weight": bf16((2 * d, cfg.hc_count * h)),
        "tok_in_proj.weight": bf16((d, h)),
        "slot_hc_gate": bf16((b, d)),
        "slot_ctx_bias": bf16((b, d)),
        "slot_ctx_scale": bf16((b, d)),
        "slot_bonus_gate": bf16((b, d)),
        "slot_embeddings": bf16((b, d)),
        "final_norm.weight": bf16((d,)),
        "out_proj.weight": bf16((h, d)),
        "pre_head_norm.weight": bf16((h,)),
        "candidate_selector.hidden_projection.weight": bf16((cfg.selector_rank, d)),
        pred_key: bf16((cfg.vocab_size, cfg.selector_rank)),
        succ_key: bf16((cfg.vocab_size, cfg.selector_rank)),
    }
    if load_ple:
        tensors.update({
            "ple_in_norm.weight": bf16((cfg.ple_embed_dim,)),
            "ple_in_proj.weight": bf16((d, cfg.ple_embed_dim)),
            "slot_ple_gate": bf16((b, d)),
        })
    for i in range(cfg.layers):
        p = f"layers.{i}"
        tensors.update({
            f"{p}.ctx_attn.pre_norm.weight": bf16((d,)),
            f"{p}.ctx_attn.q_proj.weight": bf16((q_cross, d)),
            f"{p}.ctx_attn.q_norm.weight": bf16((cfg.target_head_dim,)),
            f"{p}.ctx_attn.o_proj.weight": bf16((d, q_cross)),
            f"{p}.ctx_attn.gate": bf16((d,)),
            f"{p}.blk_attn.pre_norm.weight": bf16((d,)),
            f"{p}.blk_attn.qkv_proj.weight": bf16((3 * d, d)),
            f"{p}.blk_attn.o_proj.weight": bf16((d, d)),
            f"{p}.blk_attn.adj_proj.weight": bf16((d, d)),
            f"{p}.blk_attn.adj_gate": bf16((d,)),
            f"{p}.mlp.pre_norm.weight": bf16((d,)),
            f"{p}.mlp.down_proj.weight": bf16((d, inter)),
        })
        if cfg.split_swiglu_proj:
            tensors[f"{p}.mlp.gate_proj.weight"] = bf16((inter, d))
            tensors[f"{p}.mlp.up_proj.weight"] = bf16((inter, d))
        else:
            tensors[f"{p}.mlp.gate_up_proj.weight"] = bf16((2 * inter, d))
        if cfg.use_gdn_state_readout:
            gdn_k = cfg.target_gdn_num_k_heads * cfg.target_gdn_head_k_dim
            gdn_v = cfg.target_gdn_num_v_heads * cfg.target_gdn_head_v_dim
            tensors.update({
                f"{p}.gdn_attn.pre_norm.weight": bf16((d,)),
                f"{p}.gdn_attn.q_proj.weight": bf16((gdn_k, d)),
                f"{p}.gdn_attn.z_proj.weight": bf16((cfg.target_gdn_num_v_heads, d)),
                f"{p}.gdn_attn.z_bias": bf16((cfg.target_gdn_num_v_heads,)),
                f"{p}.gdn_attn.head_norm.weight": bf16((cfg.target_gdn_head_v_dim,)),
                f"{p}.gdn_attn.o_proj.weight": bf16((d, gdn_v)),
                f"{p}.gdn_attn.gate": bf16((d,)),
            })
        if cfg.use_dynamic_conv:
            for cname in ("attention_conv", "mlp_conv"):
                tensors[f"{p}.{cname}.base_kernel"] = bf16((2, cfg.conv_kernel_size, d))
                tensors[f"{p}.{cname}.kernel_projection.weight"] = bf16((cfg.conv_channels, d))
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, snapshot_dir / "model.safetensors")
    return tensors


def _bake_tanh_ref(t: torch.Tensor) -> torch.Tensor:
    return torch.tanh(t.float()).to(torch.bfloat16)


def _assert_proj_equal(actual, expected_bf16: torch.Tensor, *, expected_mode: str | None) -> None:
    if expected_mode is None:
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual, expected_bf16)
    else:
        assert isinstance(actual, _PackedTag)
        assert actual.mode == expected_mode
        assert torch.equal(actual.data, expected_bf16)


def _assert_tether_weights_complete(
    loaded: tw.TetherWeights,
    src: dict[str, torch.Tensor],
    cfg: TetherConfig,
    *,
    load_ple: bool,
    weight_suffix_codebooks: bool,
    expected_mode: str | None,
) -> None:
    assert tuple(f.name for f in fields(tw.TetherWeights)) == (
        "enorm",
        "hc_norm",
        "hc_proj",
        "tok_in_proj",
        "slot_hc_gate",
        "slot_ctx_bias",
        "slot_ctx_scale",
        "slot_bonus_gate",
        "slot_embeddings",
        "ple_in_norm",
        "ple_in_proj",
        "slot_ple_gate",
        "final_norm",
        "out_proj",
        "pre_head_norm",
        "layers",
        "selector",
    )
    assert torch.equal(loaded.enorm, src["enorm.weight"])
    assert torch.equal(loaded.hc_norm, src["hc_norm.weight"])
    _assert_proj_equal(loaded.hc_proj, src["hc_proj.weight"], expected_mode=expected_mode)
    _assert_proj_equal(loaded.tok_in_proj, src["tok_in_proj.weight"], expected_mode=expected_mode)
    assert torch.equal(loaded.slot_hc_gate, src["slot_hc_gate"])
    assert torch.equal(loaded.slot_ctx_bias, src["slot_ctx_bias"])
    assert torch.equal(loaded.slot_ctx_scale, src["slot_ctx_scale"])
    assert torch.equal(loaded.slot_bonus_gate, src["slot_bonus_gate"])
    assert torch.equal(loaded.slot_embeddings, src["slot_embeddings"])
    if load_ple:
        assert torch.equal(loaded.ple_in_norm, src["ple_in_norm.weight"])
        _assert_proj_equal(loaded.ple_in_proj, src["ple_in_proj.weight"], expected_mode=expected_mode)
        assert torch.equal(loaded.slot_ple_gate, src["slot_ple_gate"])
    else:
        assert loaded.ple_in_norm is None
        assert loaded.ple_in_proj is None
        assert loaded.slot_ple_gate is None
    assert torch.equal(loaded.final_norm, src["final_norm.weight"])
    _assert_proj_equal(loaded.out_proj, src["out_proj.weight"], expected_mode=expected_mode)
    assert torch.equal(loaded.pre_head_norm, src["pre_head_norm.weight"])

    pred_key = (
        "candidate_selector.predecessor_codebook.weight"
        if weight_suffix_codebooks
        else "candidate_selector.predecessor_codebook"
    )
    succ_key = (
        "candidate_selector.successor_codebook.weight"
        if weight_suffix_codebooks
        else "candidate_selector.successor_codebook"
    )
    assert set(loaded.selector) == {"projection", "predecessor", "successor"}
    assert torch.equal(loaded.selector["projection"], src["candidate_selector.hidden_projection.weight"])
    assert torch.equal(loaded.selector["predecessor"], src[pred_key])
    assert torch.equal(loaded.selector["successor"], src[succ_key])

    assert len(loaded.layers) == cfg.layers
    for i, layer in enumerate(loaded.layers):
        p = f"layers.{i}"
        assert torch.equal(layer.ctx_pre_norm, src[f"{p}.ctx_attn.pre_norm.weight"])
        _assert_proj_equal(layer.ctx_q_proj, src[f"{p}.ctx_attn.q_proj.weight"], expected_mode=expected_mode)
        assert torch.equal(layer.ctx_q_norm, src[f"{p}.ctx_attn.q_norm.weight"])
        _assert_proj_equal(layer.ctx_o_proj, src[f"{p}.ctx_attn.o_proj.weight"], expected_mode=expected_mode)
        assert torch.equal(layer.ctx_tanh_gate, _bake_tanh_ref(src[f"{p}.ctx_attn.gate"]))

        if cfg.use_gdn_state_readout:
            assert torch.equal(layer.gdn_pre_norm, src[f"{p}.gdn_attn.pre_norm.weight"])
            _assert_proj_equal(layer.gdn_q_proj, src[f"{p}.gdn_attn.q_proj.weight"], expected_mode=expected_mode)
            assert torch.equal(layer.gdn_z_proj, src[f"{p}.gdn_attn.z_proj.weight"])
            assert torch.equal(layer.gdn_z_bias, src[f"{p}.gdn_attn.z_bias"])
            assert torch.equal(layer.gdn_head_norm, src[f"{p}.gdn_attn.head_norm.weight"])
            _assert_proj_equal(layer.gdn_o_proj, src[f"{p}.gdn_attn.o_proj.weight"], expected_mode=expected_mode)
            assert torch.equal(layer.gdn_tanh_gate, _bake_tanh_ref(src[f"{p}.gdn_attn.gate"]))
        else:
            assert layer.gdn_pre_norm is None
            assert layer.gdn_q_proj is None
            assert layer.gdn_z_proj is None
            assert layer.gdn_z_bias is None
            assert layer.gdn_head_norm is None
            assert layer.gdn_o_proj is None
            assert layer.gdn_tanh_gate is None

        assert torch.equal(layer.blk_pre_norm, src[f"{p}.blk_attn.pre_norm.weight"])
        _assert_proj_equal(layer.blk_qkv_proj, src[f"{p}.blk_attn.qkv_proj.weight"], expected_mode=expected_mode)
        _assert_proj_equal(layer.blk_o_proj, src[f"{p}.blk_attn.o_proj.weight"], expected_mode=expected_mode)
        _assert_proj_equal(layer.blk_adj_proj, src[f"{p}.blk_attn.adj_proj.weight"], expected_mode=expected_mode)
        assert torch.equal(layer.blk_tanh_adj_gate, _bake_tanh_ref(src[f"{p}.blk_attn.adj_gate"]))

        assert torch.equal(layer.mlp_pre_norm, src[f"{p}.mlp.pre_norm.weight"])
        if cfg.split_swiglu_proj:
            expected_gate_up = torch.cat(
                (src[f"{p}.mlp.gate_proj.weight"], src[f"{p}.mlp.up_proj.weight"]), dim=0
            )
        else:
            expected_gate_up = src[f"{p}.mlp.gate_up_proj.weight"]
        _assert_proj_equal(layer.mlp.gate_up, expected_gate_up, expected_mode=expected_mode)
        _assert_proj_equal(layer.mlp.down, src[f"{p}.mlp.down_proj.weight"], expected_mode=expected_mode)

        if cfg.use_dynamic_conv:
            assert set(layer.attention_conv) == {"base", "projection"}
            assert torch.equal(layer.attention_conv["base"], src[f"{p}.attention_conv.base_kernel"])
            assert torch.equal(
                layer.attention_conv["projection"],
                src[f"{p}.attention_conv.kernel_projection.weight"],
            )
            assert set(layer.mlp_conv) == {"base", "projection"}
            assert torch.equal(layer.mlp_conv["base"], src[f"{p}.mlp_conv.base_kernel"])
            assert torch.equal(
                layer.mlp_conv["projection"],
                src[f"{p}.mlp_conv.kernel_projection.weight"],
            )
        else:
            assert layer.attention_conv is None
            assert layer.mlp_conv is None


@pytest.mark.parametrize(
    (
        "num_layers",
        "use_gdn",
        "use_conv",
        "use_ple",
        "enable_ple",
        "split_swiglu",
        "online_mxfp8",
        "proj_quant",
        "weight_suffix_codebooks",
        "expected_batches",
    ),
    [
        # Full 5-layer Qwen4 Tether BF16: 1 persistent + 5 per-layer temp = 6 flushes (down from 99)
        (5, True, True, True, True, False, False, None, True, [(False, 123), *((True, 3),) * 5]),
        # Full 5-layer Qwen4 Tether BF16 + split SwiGLU: 6 flushes (down from 104)
        (5, True, True, True, True, True, False, None, True, [(False, 118), *((True, 5),) * 5]),
        # Full 5-layer Qwen4 Tether online_mxfp8: 1 persistent + 1 top temp + 5 per-layer temp = 7 flushes
        (5, True, True, True, True, False, True, None, True, [(False, 74), (True, 4), *((True, 12),) * 5]),
        # Full 5-layer Qwen4 Tether nvfp4 + split SwiGLU + raw codebook keys: 7 flushes
        (5, True, True, True, True, True, False, "nvfp4", False, [(False, 74), (True, 4), *((True, 13),) * 5]),
        # Minimal 2-layer Tether BF16 (no GDN, no conv, PLE disabled): 3 flushes (down from 31)
        (2, False, False, True, False, False, False, None, False, [(False, 37), *((True, 2),) * 2]),
    ],
    ids=[
        "full5_bf16_fused_mlp",
        "full5_bf16_split_mlp",
        "full5_mxfp8_fused_mlp",
        "full5_nvfp4_split_mlp_raw_codebooks",
        "min2_bf16_no_gdn_no_conv_no_ple",
    ],
)
def test_tether_weights_load_batched_flushes_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_layers: int,
    use_gdn: bool,
    use_conv: bool,
    use_ple: bool,
    enable_ple: bool,
    split_swiglu: bool,
    online_mxfp8: bool,
    proj_quant: str | None,
    weight_suffix_codebooks: bool,
    expected_batches: list[tuple[bool, int]],
) -> None:
    """Real safetensors + DirectWeightLoader round-trip verifies exact flush count and field parity."""
    cfg = _mini_tether_config(
        num_layers=num_layers,
        use_gdn_state_readout=use_gdn,
        use_dynamic_conv=use_conv,
        use_ple_ngram=use_ple,
        split_swiglu_proj=split_swiglu,
    )
    load_ple = bool(use_ple and enable_ple)
    src = _build_tether_checkpoint(
        tmp_path,
        cfg,
        load_ple=load_ple,
        weight_suffix_codebooks=weight_suffix_codebooks,
    )

    batches: list[tuple[bool, int]] = []

    class _CountingDirectWeightLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            del device, progress, progress_label
            self._manifest = manifest
            self._handle = None

        def __enter__(self):
            self._handle = safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu")
            return self

        def __exit__(self, exc_type, exc, tb):
            self._handle = None
            return False

        def load_tensor(self, name: str, *args, **kwargs):
            raise AssertionError(f"unbatched load_tensor({name!r}) must not be called")

        def load_tensors(self, names, *, extents=None, temporary=False):
            assert extents is None
            assert len(names) == len(set(names)), "duplicate tensor name inside one batch"
            for name in names:
                assert name in self._manifest.tensors, f"unknown tensor {name!r}"
            batches.append((bool(temporary), len(names)))
            return tuple(self._handle.get_tensor(name).clone() for name in names)

    monkeypatch.setattr(tw, "DirectWeightLoader", _CountingDirectWeightLoader)
    monkeypatch.setattr(tw, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(tw, "persistent_cat", lambda parts, dim=0: torch.cat(list(parts), dim=dim))
    if online_mxfp8:
        monkeypatch.setattr(
            tw, "quantize_bf16_linear_as_mxfp8", lambda w: _PackedTag("mxfp8", w.clone())
        )
    if proj_quant == "nvfp4":
        monkeypatch.setattr(
            tw, "nvfp4_draft_projection", lambda w: _PackedTag("nvfp4", w.clone())
        )

    loaded = tw.TetherWeights.load(
        tmp_path,
        cfg,
        torch.device("cpu"),
        SimpleNamespace(world_size=1),
        online_mxfp8=online_mxfp8,
        draft_projection_quantization=proj_quant,
        enable_ple_ngram=enable_ple,
    )

    assert batches == expected_batches
    assert sum(count for _, count in batches) == len(src)
    expected_mode = "nvfp4" if proj_quant == "nvfp4" else ("mxfp8" if online_mxfp8 else None)
    _assert_tether_weights_complete(
        loaded,
        src,
        cfg,
        load_ple=load_ple,
        weight_suffix_codebooks=weight_suffix_codebooks,
        expected_mode=expected_mode,
    )


def test_tether_weights_rejects_unknown_projection_quantization(tmp_path: Path) -> None:
    cfg = _mini_tether_config(num_layers=1, use_gdn_state_readout=False, use_dynamic_conv=False)
    with pytest.raises(ValueError, match="unsupported Tether draft_projection_quantization"):
        tw.TetherWeights.load(
            tmp_path,
            cfg,
            torch.device("cpu"),
            SimpleNamespace(world_size=1),
            draft_projection_quantization="fp8",
        )
