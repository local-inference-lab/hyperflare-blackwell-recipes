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


def test_draft_config_revision_is_pinned() -> None:
    from hyperflare_recipes.recipes.mistral5.draft_config import REVISION

    assert isinstance(REVISION, str) and len(REVISION) == 40
    assert all(ch in "0123456789abcdef" for ch in REVISION)


def test_context_absorption_delegates_through_generation_forward() -> None:
    from hyperflare_recipes.recipes.mistral5.dflash import (
        PreparedMistral5ContextAbsorption,
    )

    calls: list[str] = []
    meta = SimpleNamespace(
        gdp=SimpleNamespace(
            num_tokens=torch.tensor([5], dtype=torch.int32),
            final_state_indices=torch.tensor([1], dtype=torch.int64),
            query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        ),
        sparse_mqa=SimpleNamespace(
            positions=torch.arange(5, dtype=torch.int32),
            request_ids=torch.zeros(5, dtype=torch.int32),
        ),
    )

    class _FakeGen:
        def __init__(self) -> None:
            self.batch = SimpleNamespace(metadata=meta, tokens=8)

        def forward(self, *, capture_context=None):
            calls.append("forward")
            assert capture_context is not None
            cap = capture_context(torch.tensor([0], dtype=torch.int64))
            aux = torch.zeros((5, 16), dtype=torch.bfloat16)
            return None, None, None, None, aux, cap

    class _FakeCtx:
        def functional(self):
            return self

        def __call__(self, auxiliary, lengths, capture) -> None:
            calls.append(f"context:{int(lengths.item())}")
            assert auxiliary.shape == (5, 16)
            assert int(capture.starts.item()) == 0

    abs_op = PreparedMistral5ContextAbsorption(_FakeGen(), _FakeCtx())
    abs_op()
    assert calls == ["forward", "context:5"]


def test_conv_state_for_batch_honors_default_verification_width() -> None:
    from unittest.mock import patch

    from hyperflare_recipes.recipes.mistral5.dflash import SpeculativePreparation

    prep = SpeculativePreparation.__new__(SpeculativePreparation)
    prep.conv_states_by_batch = {}
    prep.requests_capacity = 4
    prep.max_width = 4  # default draft_tokens=3 -> width 4 (conv_width=6 < 10)
    prep.target_weights = SimpleNamespace(
        config=SimpleNamespace(num_gdp_blocks=32, gdp=SimpleNamespace(conv_dim=8448)),
        shard=SimpleNamespace(world_size=1),
    )
    prep.pool = SimpleNamespace(backing=torch.empty(0))
    prep._gdp_conv_views = ()
    prep.shared_conv_snapshot = torch.zeros((32, 4, 3, 8448), dtype=torch.bfloat16)

    seen: dict[str, object] = {}

    class _FakeConv:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

        def bind_conv_states(self, views, *, index_dtype=None) -> None:
            seen["index_dtype"] = index_dtype

    with patch("hyperflare_recipes.recipes.mistral5.dflash.ConvSpeculativeState", _FakeConv):
        prep.conv_state_for_batch(2, 4)
    assert seen["max_width"] == 4
    assert seen["index_dtype"] is torch.int64
    assert seen["snapshot"].shape == (32, 2, 3, 8448)


def test_dflash2_offload_and_identities_and_all_reduce_tokens() -> None:
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        PreparationConfig,
        _one_shot_all_reduce_tokens,
        _preparation_identities,
    )
    from hyperflare_recipes.recipes.mistral5.recipe import (
        _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES,
        _NANO_OFFLOADED_EXPERT_BYTES,
    )

    nano = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    gb10 = (
        SimpleNamespace(name="NVIDIA GB10", total_bytes=128 << 30, capability=(12, 1), integrated=True),
        SimpleNamespace(name="NVIDIA GB10", total_bytes=128 << 30, capability=(12, 1), integrated=True),
    )
    mtp_spec = RECIPE.parameters.speculation.__class__(
        draft_tokens=7, max_draft_tokens=7, token_capacity=128, method="mtp", supported_methods=("mtp", "dflash2")
    )
    dflash_spec = RECIPE.parameters.speculation.__class__(
        draft_tokens=7, max_draft_tokens=7, token_capacity=128, method="dflash2", supported_methods=("mtp", "dflash2")
    )
    mtp_params = Mistral5Parameters(
        speculation=mtp_spec,
        max_concurrency=64,
        prefill_chunk=256,
        vision=RECIPE.parameters.vision,
    )
    dflash_params = Mistral5Parameters(
        speculation=dflash_spec,
        max_concurrency=64,
        prefill_chunk=256,
        vision=RECIPE.parameters.vision,
    )

    ctx_mtp = ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2, root=mtp_params)
    ctx_dflash = ParameterContext(recipe=RECIPE, checkpoint=nano, gpus=gb10, world_size=2, root=dflash_params)
    offload_cls = dflash_params.tiered_moe_offload.__class__
    offload_on = offload_cls(enabled=True)
    base_bytes = 50 << 30
    assert offload_on.adjust_weights_bytes(base_bytes, ctx_mtp) == base_bytes - _NANO_OFFLOADED_EXPERT_BYTES // 2
    assert (
        offload_on.adjust_weights_bytes(base_bytes, ctx_dflash)
        == base_bytes - _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES // 2
    )

    cfg_mtp = PreparationConfig(parameters=mtp_params, devices=(0, 1))
    cfg_dflash = PreparationConfig(parameters=dflash_params, devices=(0, 1))
    assert _one_shot_all_reduce_tokens(cfg_dflash, 64, uses_prefill_dma=False) >= 64 * 16

    id_mtp = _preparation_identities({"dim": 3072}, ["h0"], cfg_mtp, 2)
    id_dflash = _preparation_identities({"dim": 3072}, ["h0"], cfg_dflash, 2)
    assert id_mtp[0] != id_dflash[0]
    assert id_mtp[2] != id_dflash[2]


def test_dflash2_draft_snapshot_multihost_and_reproduction_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rank-0 local/Hub resolution, peer rank > 0 handling, and HF org/repo preservation."""
    from hyperflare_recipes.components.draft_snapshot import (
        resolve_draft_snapshot as resolve_shared_draft_snapshot,
    )
    from hyperflare_recipes.recipes.mistral5.draft_config import (
        REPOSITORY,
        REVISION,
        draft_source,
        resolve_rank0_draft_snapshot,
    )
    from hyperflare_recipes.recipes.mistral5.recipe import LocalSparkParameters

    # 1. draft_source keeps REVISION only for the pinned default repo.
    assert draft_source(None) == (REPOSITORY, REVISION)
    assert draft_source(REPOSITORY) == (REPOSITORY, REVISION)
    assert draft_source("org/custom-dflash2") == ("org/custom-dflash2", None)

    # 2. reproduction_args keeps HF org/repo intact while shortening local paths.
    p_hub = LocalSparkParameters(draft_model="org/custom-dflash2")
    assert p_hub.reproduction_args(SimpleNamespace(root=None)) == ["--draft-model", "org/custom-dflash2"]
    p_local = LocalSparkParameters(draft_model="/opt/models/my-dflash2")
    assert p_local.reproduction_args(SimpleNamespace(root=None)) == ["--draft-model", "my-dflash2"]

    # 3. Missing explicit local path fails fast on rank 0.
    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        resolve_rank0_draft_snapshot(tmp_path, draft_model=str(missing))

    # 4. Embedded snapshot/dflash2 returns is_local=True and remote peer fails fast if missing.
    model_dir = tmp_path / "target"
    embedded = model_dir / "dflash2"
    embedded.mkdir(parents=True)
    (embedded / "config.json").write_text("{}", encoding="utf-8")
    (embedded / "model.safetensors").write_bytes(b"ok")
    got_path, is_local = resolve_rank0_draft_snapshot(model_dir)
    assert got_path == embedded.resolve()
    assert is_local is True

    with pytest.raises(FileNotFoundError):
        resolve_shared_draft_snapshot(
            tmp_path / "remote-missing",
            repository=REPOSITORY,
            revision=REVISION,
            rank=1,
            hosts=("h0", "h1"),
            local_subdir=tmp_path / "peer-missing",
            expect_local_subdir=True,
        )

    # 5. Custom HF repo on peer rank > 0 passes revision=None (never default REVISION).
    seen: list[tuple[str, str | None]] = []

    def _fake_download(repo, revision=None, cache_dir=None, allow_patterns=None):
        seen.append((repo, revision))
        out = tmp_path / "hub-dl"
        out.mkdir(exist_ok=True)
        return str(out)

    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_download)
    repo, rev = draft_source("org/custom-dflash2")
    resolve_shared_draft_snapshot(
        tmp_path / "nonexistent-r0",
        repository=repo,
        revision=rev,
        rank=1,
        hosts=("h0", "h1"),
        expect_local_subdir=False,
    )
    assert seen == [("org/custom-dflash2", None)]


def test_dflash2_bootstrap_no_silent_body_requant_and_standalone_head_annotation() -> None:
    """--draft-head-quantization mxfp8 must not silently requantize DraftWeights body."""
    import inspect
    from hyperflare_recipes.recipes.mistral5 import bootstrap
    from hyperflare_recipes.recipes.mistral5.weights import annotate_mistral5_weights

    src = inspect.getsource(bootstrap.prepare_rank)
    assert "online_mxfp8=(config.draft_head_quantization" not in src
    assert "draft_config.validate_context(config.context)" in src
    # Verify weights.draft_head branch exists inside annotate_mistral5_weights.
    assert "weights.draft_head" in inspect.getsource(annotate_mistral5_weights)


def test_dflash2_batch_bounds_validation() -> None:
    """gdp_records_for and conv_state_for_batch reject out-of-range batch sizes."""
    from hyperflare_recipes.recipes.mistral5.dflash import SpeculativePreparation

    prep = SpeculativePreparation.__new__(SpeculativePreparation)
    prep.requests_capacity = 4
    with pytest.raises(ValueError):
        prep.gdp_records_for(0, 8)
    with pytest.raises(ValueError):
        prep.gdp_records_for(5, 8)
    with pytest.raises(ValueError):
        prep.conv_state_for_batch(0, 8)
    with pytest.raises(ValueError):
        prep.conv_state_for_batch(5, 8)
