# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Mistral 5 Nano DFlash2-v12 draft config, tap mapping, pool layout, and planning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.dflash2_weights import validate_metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import (
    DSAConfig,
    GDPConfig,
    Mistral5Config,
    MoEConfig,
    WideResidualConfig,
    _build_fused_blocks,
)
from hyperflare_recipes.recipes.mistral5.draft_config import (
    EXPECTED,
    WEIGHT_BYTES,
    load,
    normalize_dflash2_config,
    resolve_dflash2_taps,
)
from hyperflare_recipes.recipes.mistral5.pool import continuation_layout
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, Mistral5Parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

_NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
_STAGED_DFLASH2_ENV = os.environ.get("MISTRAL5_DFLASH2_DIR")
_STAGED_DFLASH2 = Path(_STAGED_DFLASH2_ENV) if _STAGED_DFLASH2_ENV else None


def _synthetic_nano_config() -> Mistral5Config:
    dsa = DSAConfig(
        topk=2048,
        n_heads=32,
        head_dim=128,
        rope_head_dim=64,
        match_nope=True,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    moe = MoEConfig(
        num_experts=512,
        num_experts_per_tok=8,
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=1.0,
        expert_hidden_dim=4096,
        num_shared_experts=1,
        expert_latent_dim=768,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        experts_fake_quant=None,
        renorm_strategy="none",
        use_load_balancing_bias=True,
        router_bias_space="sigmoid",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    return Mistral5Config(
        dim=3072,
        n_layers=40,
        head_dim=128,
        n_heads=32,
        n_kv_heads=1,
        vocab_size=262144,
        norm_eps=1e-5,
        hidden_dim=12288,
        rope_theta=1_000_000.0,
        hybrid_layer_pattern=_NANO_PATTERN,
        gdp=GDPConfig(
            n_qk_heads=24,
            n_v_heads=24,
            qk_head_dim=128,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="mamba2",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=3,
        ),
        dsa=dsa,
        moe=moe,
        wide_residual=WideResidualConfig(
            num_residuals=3,
            wide_embedding=False,
            write_init_scale=1.0,
            retention_init=0.0,
            max_forget=0.99,
        ),
        tied_embeddings=False,
        nope=None,
        layer_naming_convention="mistral",
        ffn_type="moe",
        quantization=None,
        blocks=_build_fused_blocks(_NANO_PATTERN, dsa, moe),
        max_position_embeddings=1_048_576,
        unemb_logits_in_fp32=True,
        squared_relu_tanh_clamp_scale=1.0,
        mtp=None,
        vision=None,
    )


def _raw_v12_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "num_hidden_layers": 5,
        "hidden_size": 3072,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "block_size": 16,
        "mask_token_id": 999,
        "vocab_size": 262144,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "is_causal": True,
        "num_target_layers": 72,
        "layer_types": ["sliding_attention"] * 5,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 999,
            "target_layer_ids": [5, 21, 39, 57, 72],
            "tap_mode": "readout",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 32,
            "arch": "A",
        },
    }


def test_resolve_dflash2_taps_nano_canonical() -> None:
    block_taps, final_tap = resolve_dflash2_taps(_NANO_PATTERN, [5, 21, 39, 57, 72])
    assert block_taps == {3: 0, 12: 1, 22: 2, 32: 3}
    assert final_tap == 4


def test_resolve_dflash2_taps_rejects_invalid() -> None:
    # Sublayer 1 is '-' (dense FFN), not a mixer.
    with pytest.raises(ValueError, match="FFN sublayer"):
        resolve_dflash2_taps(_NANO_PATTERN, [1, 21, 39, 57, 72])
    # Sublayer 6 is 'E' (MoE FFN), not a mixer.
    with pytest.raises(ValueError, match="FFN sublayer"):
        resolve_dflash2_taps(_NANO_PATTERN, [5, 6, 39, 57, 72])
    # Out of range.
    with pytest.raises(ValueError, match=r"\[0, 72\]"):
        resolve_dflash2_taps(_NANO_PATTERN, [5, 21, 39, 57, 73])
    # Non-monotonic.
    with pytest.raises(ValueError, match="strictly ascending"):
        resolve_dflash2_taps(_NANO_PATTERN, [21, 5, 39, 57, 72])
    # Duplicate.
    with pytest.raises(ValueError, match="strictly ascending"):
        resolve_dflash2_taps(_NANO_PATTERN, [5, 5, 39, 57, 72])


def test_normalize_dflash2_config_handles_v12_quirks() -> None:
    raw = _raw_v12_config()
    norm = normalize_dflash2_config(raw)
    assert "rope_parameters" not in raw
    assert norm["rope_parameters"] == {"rope_type": "default", "rope_theta": 10000.0}
    assert norm["hidden_act"] == "silu"
    assert norm["dtype"] == "bfloat16"
    assert norm["attention_bias"] is False
    assert norm["attention_dropout"] == 0.0
    assert norm["tie_word_embeddings"] is False
    assert norm["is_causal"] is True

    bad = _raw_v12_config()
    bad["dflash_config"]["tap_mode"] = "output"
    with pytest.raises(ValueError, match="tap_mode='readout'"):
        normalize_dflash2_config(bad)


def test_draft_config_load_synthetic_and_staged(tmp_path: Path) -> None:
    synth = tmp_path / "dflash2"
    synth.mkdir()
    (synth / "config.json").write_text(json.dumps(_raw_v12_config()), encoding="utf-8")
    cfg = load(synth)
    assert cfg.is_causal is True
    assert cfg.block_size == 16
    assert cfg.noise_token == 999
    assert cfg.target_layers == (5, 21, 39, 57, 72)
    assert cfg.attention.window == 2048
    assert cfg.attention.theta == 10000.0

    if _STAGED_DFLASH2 is None or not (_STAGED_DFLASH2 / "config.json").is_file():
        pytest.skip("MISTRAL5_DFLASH2_DIR not set to a local DFlash2-v12 checkpoint")
    real_cfg = load(_STAGED_DFLASH2)
    assert real_cfg.is_causal is True
    assert real_cfg.target_layers == tuple(EXPECTED["dflash_config"]["target_layer_ids"])
    assert (_STAGED_DFLASH2 / "model.safetensors").stat().st_size == WEIGHT_BYTES
    manifest = inspect_indexed_checkpoint(_STAGED_DFLASH2)
    prefixes = validate_metadata(manifest, real_cfg)
    assert len(manifest.tensors) == 81
    assert "fc" in prefixes


def test_continuation_layout_dflash2_tp1_and_tp2() -> None:
    synth_cfg = _synthetic_nano_config()
    draft_cfg = SimpleNamespace(
        layers=5,
        attention=DraftAttentionGeometry(heads=16, kv_heads=2, key_dim=128, value_dim=128, rotary_dim=128, theta=10000.0, window=2048),
    )
    for world_size, expected_kv in ((1, 2), (2, 1)):
        shard = TensorParallelShard(0, world_size)
        plain = continuation_layout(synth_cfg, shard, speculative_tokens=0)
        dflash = continuation_layout(synth_cfg, shard, speculative_tokens=7, draft_config=draft_cfg)
        names = [spec.name for spec in dflash.regions]
        assert not any(name.startswith("mtp.") for name in names)
        for layer in range(5):
            assert f"draft{layer}.key" in names
            assert f"draft{layer}.value" in names
            spec = dflash.region(f"draft{layer}.key")
            assert spec.shape == (2048, expected_kv, 128)
            assert spec.dtype == torch.float8_e4m3fn
        assert dflash.row_bytes > plain.row_bytes
        if world_size == 2:
            assert RECIPE.speculative_methods["dflash2"].ranks[2].state_row_bytes >= dflash.row_bytes
            assert (
                RECIPE.speculative_methods["dflash2"].ranks[2].state_row_bytes
                - RECIPE.plain_ranks[2].state_row_bytes
                == 3_784_704 + 5 * 2 * 2048 * 1 * 128
            )
        with pytest.raises(ValueError, match="mutually exclusive"):
            continuation_layout(synth_cfg, shard, speculative_tokens=7, include_mtp=True, draft_config=draft_cfg)


def test_recipe_validation_and_costs_for_dflash2() -> None:
    assert "dflash2" in RECIPE.speculative_methods
    assert "dflash2" in RECIPE.parameters.speculation.supported_methods
    method = RECIPE.speculative_methods["dflash2"]
    assert method.draft_bytes == WEIGHT_BYTES
    assert method.mixed_prefill is False
    assert method.ranks[1].state_row_bytes > method.ranks[2].state_row_bytes
    assert method.ranks[2].page_bytes == RECIPE.plain_ranks[2].page_bytes

    nano = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    flash = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    gb10 = (
        SimpleNamespace(name="NVIDIA GB10", total_bytes=128 << 30, capability=(12, 1), integrated=True),
        SimpleNamespace(name="NVIDIA GB10", total_bytes=128 << 30, capability=(12, 1), integrated=True),
    )

    dflash_spec = RECIPE.parameters.speculation.__class__(
        draft_tokens=7, max_draft_tokens=7, token_capacity=128, method="dflash2", supported_methods=("mtp", "dflash2")
    )
    ok_params = Mistral5Parameters(speculation=dflash_spec)
    ok_params.validate(ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2))

    # Reject Flash checkpoint.
    with pytest.raises(UsageError, match="only on NemoChonk Nano"):
        ok_params.validate(ParameterContext(recipe=RECIPE, checkpoint=flash, gpus=gb10, world_size=2))

    # Reject --draft-model without dflash2.
    bad_draft = Mistral5Parameters(
        localspark=RECIPE.parameters.localspark.__class__(draft_model="/tmp/some-draft")
    )
    with pytest.raises(UsageError, match="--draft-model requires --speculative-method dflash2"):
        bad_draft.validate(ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2))

    # Reject --mixed-prefill and --packed-prefill with dflash2.
    with pytest.raises(UsageError, match="requires separate prefill and verification graphs"):
        Mistral5Parameters(
            speculation=dflash_spec,
            mixed_prefill=RECIPE.parameters.mixed_prefill.__class__(enabled=True),
        ).validate(ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2))
    with pytest.raises(UsageError, match="--packed-prefill"):
        Mistral5Parameters(
            speculation=dflash_spec,
            packed_prefill=RECIPE.parameters.packed_prefill.__class__(enabled=True),
        ).validate(ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2))


def test_draft_weights_load_accepts_online_mxfp8() -> None:
    import inspect

    from hyperflare_recipes.components.dflash2_weights import DraftWeights

    sig = inspect.signature(DraftWeights.load)
    assert "online_mxfp8" in sig.parameters
    assert sig.parameters["online_mxfp8"].default is False
