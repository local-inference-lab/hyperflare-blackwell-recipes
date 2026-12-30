# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flash Next proposal-state geometry and preparation option boundaries."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout, HybridStatePool, checkpoint_copy_layout


@pytest.mark.parametrize("world", [1, 2, 4])
def test_dflash_rings_belong_to_complete_continuation_rows(world):
    config = SimpleNamespace(layers=5, attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000, 2048))
    layout = HybridStateLayout.build(speculative_tokens=7, world_size=world, draft_config=config)
    assert layout.row_bytes == RECIPE.speculative_methods["dflash2"].ranks[world].state_row_bytes
    assert layout.rotary_region == "rope_delta"
    for layer in range(5):
        for field in ("key", "value"):
            ring = layout.region(f"draft{layer}.{field}")
            assert ring.shape == (2048, 8 // world, 128)
            assert ring.dtype == torch.float8_e4m3fn
    assert not any(region.name.startswith(("draft_", "target_residual")) for region in layout.regions)
    transfers = checkpoint_copy_layout(layout, block=256)
    for region in layout.regions:
        if region.name.startswith("draft"):
            first, last = region.offset // 256, (region.offset + region.nbytes + 255) // 256
            assert not transfers[first:last].any()
    assert layout.region("gdn.0.convolution").shape[-1] == 10
    assert layout.region("ple_convolution").shape[-1] == 16
    pool = HybridStatePool.allocate(3, "meta", speculative_tokens=7, world_size=world, draft_config=config)
    assert pool.reserved_region("draft0.key").shape == (3, 2048, 8 // world, 128)
    mtp = HybridStateLayout.build(speculative_tokens=7, world_size=world)
    assert mtp.region("target_residual").shape == (10240,)
    assert mtp.region("draft_raw_anchor").shape == (1,)


def test_dflash_preparation_options_validate_before_weight_loading():
    from dataclasses import replace
    from ignition.parameters import MixedPrefillParameters

    base_params = PreparationConfig().parameters
    dflash_params = replace(
        base_params,
        speculation=replace(RECIPE.speculation, method="dflash2"),
    )
    config = PreparationConfig(
        parameters=replace(
            dflash_params,
            online_mxfp8=replace(dflash_params.online_mxfp8, enabled=True),
            draft_quantization=replace(dflash_params.draft_quantization, draft_head_quantization="nvfp4"),
            force_moe_decode_a16=True,
        ),
        draft_snapshot=Path("draft"),
    )
    assert config.speculative_method == "dflash2" and config.online_mxfp8
    with pytest.raises(ValueError, match="at least one state row"):
        PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"), snapshot_budget_bytes=142_821_119)
    with pytest.raises(ValueError, match="separate prefill"):
        PreparationConfig(
            parameters=replace(dflash_params, mixed_prefill=MixedPrefillParameters(enabled=True)),
            draft_snapshot=Path("draft"),
        )
    mtp_params = replace(base_params, speculation=RECIPE.speculation)
    with pytest.raises(ValueError, match="require DFlash2"):
        PreparationConfig(parameters=replace(mtp_params, online_mxfp8=replace(mtp_params.online_mxfp8, enabled=True)))
    with pytest.raises(ValueError, match="require DFlash2"):
        PreparationConfig(
            parameters=replace(
                mtp_params,
                draft_quantization=replace(mtp_params.draft_quantization, draft_head_quantization="mxfp8"),
            )
        )


def test_prefix_identity_separates_draft_context_and_target_arithmetic():
    from dataclasses import replace
    from hyperflare_recipes.parameters import NativeDenseActivationsParameters
    from hyperflare_recipes.recipes.qwen38.bootstrap import _identity

    manifest = SimpleNamespace(headers_sha256={"model": "header"},
                               metadata_sha256={"config.json": "config"})
    draft = SimpleNamespace(text={"hidden_size": 2560, "sliding_window": 2048})
    ordinary = PreparationConfig()
    mtp = replace(ordinary, parameters=replace(ordinary.parameters, speculation=RECIPE.speculation))
    dflash = replace(
        mtp,
        parameters=replace(mtp.parameters, speculation=replace(RECIPE.speculation, method="dflash2")),
        draft_snapshot=Path("draft"),
    )
    def identity(config, draft_config=None):
        return _identity(manifest, config=config, draft_config=draft_config)
    baseline = identity(dflash, draft)
    variants = [
        identity(ordinary),
        identity(mtp),
        baseline,
        identity(replace(dflash, parameters=replace(dflash.parameters, online_mxfp8=replace(dflash.parameters.online_mxfp8, enabled=True))), draft),
        identity(replace(dflash, parameters=replace(dflash.parameters, force_moe_decode_a16=True)), draft),
        identity(replace(dflash, parameters=replace(dflash.parameters, native_dense_activations=NativeDenseActivationsParameters(enabled=True))), draft),
        identity(dflash, SimpleNamespace(text={"hidden_size": 2560, "sliding_window": 1024})),
    ]
    assert len(set(variants)) == len(variants)
    assert identity(
        replace(
            dflash,
            parameters=replace(
                dflash.parameters,
                speculation=replace(dflash.parameters.speculation, draft_tokens=0, mtp_only=False, graph_budget=None),
            ),
        ),
        draft,
    ) == baseline


def test_prefix_identity_uses_static_contract_without_hashing_python_sources(monkeypatch):
    from dataclasses import replace
    import hashlib
    import json
    from ignition.parameters import VisionParameters
    from hyperflare_recipes.parameters import (
        ExpertScaleCompressionParameters,
        NativeDenseActivationsParameters,
    )
    from hyperflare_recipes.recipes.qwen38.bootstrap import _identity
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import REVISION

    manifest = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        headers_sha256="headers-a",
        metadata_sha256={"config.json": "config-a"},
    )
    qwen4_manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="headers-a",
        metadata_sha256={"config.json": "config-a"},
    )
    headers_manifest = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        headers_sha256="headers-b",
        metadata_sha256={"config.json": "config-a"},
    )
    config_manifest = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        headers_sha256="headers-a",
        metadata_sha256={"config.json": "config-b"},
    )
    base_cfg = PreparationConfig()
    dflash_cfg = replace(
        base_cfg,
        parameters=replace(base_cfg.parameters, speculation=replace(RECIPE.speculation, method="dflash2")),
        draft_snapshot=Path("draft"),
    )
    draft_a = SimpleNamespace(text={"hidden_size": 2560, "sliding_window": 2048})
    draft_b = SimpleNamespace(text={"hidden_size": 2560, "sliding_window": 1024})
    force_moe_a16_cfg = replace(base_cfg, parameters=replace(base_cfg.parameters, force_moe_decode_a16=True))
    moe_prefill_a16_cfg = replace(
        base_cfg,
        parameters=replace(
            base_cfg.parameters,
            force_moe_decode_a16=True,
            moe_prefill_activation="a16",
        ),
    )
    arithmetic_variants = (
        replace(
            base_cfg,
            parameters=replace(
                base_cfg.parameters,
                native_dense_activations=NativeDenseActivationsParameters(enabled=True),
            ),
        ),
        force_moe_a16_cfg,
        moe_prefill_a16_cfg,
        replace(base_cfg, parameters=replace(base_cfg.parameters, force_dense_a16=True)),
        replace(
            base_cfg,
            parameters=replace(
                base_cfg.parameters,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
            ),
        ),
        replace(
            base_cfg,
            parameters=replace(base_cfg.parameters, vision=VisionParameters(language_model_only=True)),
        ),
        replace(
            base_cfg,
            parameters=replace(base_cfg.parameters, target_head_quantization="mxfp8"),
        ),
    )
    tp2_cfg = replace(base_cfg, devices=(0, 1))
    tp2_sharded_hc_cfg = replace(
        tp2_cfg,
        parameters=replace(tp2_cfg.parameters, shard_hyperconnections=True),
    )

    def _forbid_source_io(*_args, **_kwargs):
        raise AssertionError("_identity must not glob or read Python source files")

    expected_minimal = hashlib.sha256(
        json.dumps(
            {
                "checkpoint": REVISION,
                "headers": "headers-a",
                "config": "config-a",
                "contract": "qwen38.graph-inputs.v1",
                "kv_dtype": "float8_e4m3fn",
                "page_size": 64,
                "world_size": 1,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()

    with monkeypatch.context() as mp:
        mp.setattr(Path, "glob", _forbid_source_io)
        mp.setattr(Path, "read_bytes", _forbid_source_io)

        minimal = _identity(manifest, world_size=1)
        assert minimal == expected_minimal
        assert _identity(manifest, world_size=1) == minimal

        baseline = _identity(manifest, world_size=1, config=base_cfg)
        tp2_baseline = _identity(manifest, world_size=2, config=tp2_cfg)
        assert _identity(qwen4_manifest, world_size=1, config=base_cfg) != baseline
        assert _identity(headers_manifest, world_size=1, config=base_cfg) != baseline
        assert _identity(config_manifest, world_size=1, config=base_cfg) != baseline
        assert tp2_baseline != baseline
        assert _identity(manifest, world_size=2, config=tp2_sharded_hc_cfg) != tp2_baseline
        assert _identity(manifest, world_size=1, config=base_cfg, steering_sha256="ab" * 32) != baseline
        variant_identities = [_identity(manifest, world_size=1, config=variant) for variant in arithmetic_variants]
        assert baseline not in variant_identities
        assert len(set(variant_identities)) == len(variant_identities)

        dflash_a = _identity(manifest, world_size=1, config=dflash_cfg, draft_config=draft_a)
        dflash_b = _identity(manifest, world_size=1, config=dflash_cfg, draft_config=draft_b)
        assert dflash_a != baseline
        assert dflash_b != dflash_a


def test_qwen38_hybrid_pool_selects_rotary_batch_for_dflash_rounds(monkeypatch):
    from hyperflare_recipes.components import paged_batch
    from hyperflare_recipes.components.paged_batch import (
        Metadata, RotaryBatch, prepare_batch, rotary_offset_region, row_rotary_offsets,
    )
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs

    pool = HybridStatePool.allocate(4, "cpu", speculative_tokens=7)
    pool.rope_delta[1, 0] = -42
    pool.rope_delta[2, 0] = 17
    assert rotary_offset_region(pool) is not None
    assert rotary_offset_region(pool).shape == (4, 1)

    class FakeTokenState:
        def __init__(self, *args, **kwargs):
            self.active = torch.tensor([True, False], dtype=torch.bool)
            self.positions = torch.tensor([100, 0], dtype=torch.int64)
            self.pending_tokens = torch.tensor([5, 0], dtype=torch.int64)

        def prepare(self):
            return self

        def functional(self):
            return self

        def gather(self):
            return self.pending_tokens, self.positions, None, self.active

    monkeypatch.setattr(paged_batch, "PreparedTokenState", FakeTokenState)
    inputs = DecoderInputs.allocate("cpu", context=256, tokens=8, capacity=2)
    inputs.row_slot_ids.copy_(torch.tensor([0, -1], dtype=torch.int32))
    inputs.request_state_rows[0, 0] = 1
    inputs.page_tables[0, :2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.query_lengths.copy_(torch.tensor([1, 0], dtype=torch.int32))
    inputs.live_rows.fill_(1)
    pool.memory_capacity.copy_(torch.tensor([4, 8], dtype=torch.int64))
    requests = DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2)
    requests.status[0] = 1
    batch = prepare_batch(
        inputs, requests, Metadata.allocate(2, 2, 4, "cpu"),
        mode="decode", shard=SimpleNamespace(world_size=1), pool=pool, page_tokens=64,
    )
    assert isinstance(batch, RotaryBatch)
    totals, present = batch.validate()
    validated = batch.begin(totals, present=present)
    assert validated.positions.tolist() == [100, -1]
    assert validated.rotary_positions[:, 0].tolist() == [58, -1]
    assert row_rotary_offsets(validated).tolist() == [-42, 0]


def test_qwen38_prefill_absorption_passes_mrope_and_validated_lengths():
    from hyperflare_recipes.components.dflash2 import PreparedContext, _rotary
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedQwenContextAbsorption

    key_dim, value_dim, window, tokens = 8, 4, 16, 4
    written = []
    context = object.__new__(PreparedContext)
    context.compact, context.window = False, window
    context.kv_heads, context.key_dim, context.value_dim = 1, key_dim, value_dim
    context.project = context.gather = context.norm = context.project_kv = lambda value: value
    context.inverse = 1.0 / (10000 ** (torch.arange(0, key_dim, 2, dtype=torch.float32) / key_dim))
    context.layers = [(lambda value: value, lambda key, value, slots: written.append((key, value, slots)))]

    rope_positions = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 2], [2, 2, 2]], dtype=torch.int64)
    query_positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    auxiliary = torch.randn((tokens, key_dim + value_dim), generator=torch.Generator().manual_seed(13)).bfloat16()
    observed = []

    def make_decoder(query_start_loc, raw_query_lengths):
        runtime = SimpleNamespace(
            qsa=SimpleNamespace(
                query_positions=query_positions,
                rope_positions=rope_positions,
                request_ids=torch.zeros(tokens, dtype=torch.int64),
            ),
            gdn=SimpleNamespace(
                convolution_slots=torch.tensor([1], dtype=torch.int64),
                query_start_loc=query_start_loc,
            ),
            values={"positions": torch.tensor([0], dtype=torch.int64)},
        )

        class FakeDecoder:
            embedding_injection = None
            state = SimpleNamespace(
                rows=1,
                inputs=SimpleNamespace(query_lengths=raw_query_lengths),
                begin_runtime=lambda: runtime,
            )

            def functional(self, **kwargs):
                return self

            def release_outputs(self):
                pass

            def __call__(self, rt):
                observed.append(rt.capture_metadata)
                return None, None, SimpleNamespace(draft_features=auxiliary), None

        return FakeDecoder()

    active_op = PreparedQwenContextAbsorption(
        make_decoder(torch.tensor([0, tokens], dtype=torch.int32), torch.tensor([tokens], dtype=torch.int32)),
        context, session=None,
    )
    active_op()
    assert observed[-1].lengths.tolist() == [tokens]
    assert torch.equal(observed[-1].rotary_positions, rope_positions)
    (key, value, slots), = written
    assert slots.tolist() == [window, window + 1, window + 2, window + 3]
    assert torch.equal(key, _rotary(auxiliary[:, :key_dim].view(tokens, 1, key_dim), rope_positions[:, 0], context.inverse))
    assert not torch.equal(key, _rotary(auxiliary[:, :key_dim].view(tokens, 1, key_dim), query_positions, context.inverse))

    written.clear()
    # A rejected prefill leaves query_start_loc at [0, 0] even when the raw upload buffer still holds a stale length.
    rejected_op = PreparedQwenContextAbsorption(
        make_decoder(torch.tensor([0, 0], dtype=torch.int32), torch.tensor([tokens], dtype=torch.int32)),
        context, session=None,
    )
    rejected_op()
    assert observed[-1].lengths.tolist() == [0]
    assert written[-1][2].tolist() == [-1, -1, -1, -1]


def test_dflash_rejects_context_above_draft_limit(tmp_path):
    from dataclasses import replace
    import json
    from ignition import planning
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import inspect_replacement

    base_params = PreparationConfig().parameters
    dflash_params = replace(base_params, speculation=replace(RECIPE.speculation, method="dflash2"))
    with pytest.raises(ValueError, match="max_position_embeddings 262,144"):
        PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"), context=524288)
    qwen4_cfg = PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"),
                                  geometry=QWEN4_35B_GEOMETRY, context=524288)
    assert qwen4_cfg.context == 524288

    yarn = {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
            "rope_theta": 10000000, "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": yarn}}))
    scaled = inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    gpu = planning.Gpu(0, "GPU", "GPU-0", 192 << 30, 188 << 30, (12, 0))
    with pytest.raises(UsageError, match="max_position_embeddings 262,144"):
        planning.plan(RECIPE, scaled, (gpu,), selected=(0,),
                      parameters=replace(RECIPE.parameters, max_concurrency=1,
                                         speculation=replace(RECIPE.speculation, method="dflash2")))

    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.recipes.qwen38.draft_config import EXPECTED
    import copy

    raw = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
               dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
               use_sliding_window=True, is_causal=False, layer_types=["sliding_attention"] * 5) | copy.deepcopy(EXPECTED)
    draft_config = DFlash2Config.from_dict(raw, target_hidden=2560, target_vocabulary=248320,
                                           target_layers=48, expected=EXPECTED)
    with pytest.raises(ValueError, match="max_position_embeddings 262,144"):
        draft_config.validate_context(524288)


def test_pinned_flash_next_dflash2_config_parses_with_expected_profile(tmp_path):
    """Exact config.json published at incoai/Qwen3.8-Flash-Next-DFlash2 rev a22a1744."""
    import json
    from hyperflare_recipes.recipes.qwen38 import draft_config

    pinned = {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248077,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [5, 15, 25, 35, 45],
        },
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "initializer_range": 0.02,
        "intermediate_size": 7680,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 5,
        "max_position_embeddings": 262144,
        "max_window_layers": 5,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 48,
        "pad_token_id": None,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
        "sliding_window": 2048,
        "tie_word_embeddings": False,
        "transformers_version": "5.12.1",
        "use_cache": False,
        "use_sliding_window": True,
        "vocab_size": 248320,
    }
    (tmp_path / "config.json").write_text(json.dumps(pinned))
    loaded = draft_config.load(tmp_path)
    assert loaded.max_position_embeddings == 262144
    assert (loaded.block_size, loaded.conv_kernel_size, loaded.conv_group_size) == (8, 2, 16)
    assert loaded.attention.window == 2048


def test_dflash_context_type_error_precedes_range_check():
    from dataclasses import replace

    base_params = PreparationConfig().parameters
    dflash_params = replace(base_params, speculation=replace(RECIPE.speculation, method="dflash2"))
    with pytest.raises(TypeError, match="context must be an integer"):
        PreparationConfig(parameters=dflash_params, draft_snapshot=Path("draft"), context="262144")


def test_prepared_target_state_handles_grown_state_rows_and_rotary_metadata():
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState

    base = HybridStatePool.allocate(4, "cpu", speculative_tokens=7)
    reserved = torch.zeros((10, base.layout.row_bytes), dtype=torch.uint8)
    region = base.layout.region("rope_delta")
    reserved_delta = reserved[:, region.offset:region.offset + region.nbytes].view(torch.int64).view(10, 1)
    high_row = 7
    reserved_delta[high_row, 0] = -35
    grown_pool = SimpleNamespace(
        backing=reserved[:4],
        reserved_backing=reserved,
        layout=base.layout,
        rope_delta=reserved_delta[:4],
        reserved_region=lambda name: reserved[
            :, base.layout.region(name).offset:base.layout.region(name).offset + base.layout.region(name).nbytes
        ].view(base.layout.region(name).dtype).view(10, *base.layout.region(name).shape),
    )

    state = object.__new__(PreparedTargetState)
    state.rows, state.tokens = 2, 4
    state.owner = SimpleNamespace(
        inputs=SimpleNamespace(row_slot_ids=torch.tensor([0, -1], dtype=torch.int32)),
        requests=SimpleNamespace(capacity=2),
        pool=grown_pool,
        previous_accepted=torch.tensor([1, 1], dtype=torch.int32),
    )
    state.token_state = SimpleNamespace(
        gather=lambda: (None, None, torch.zeros((2, 2), dtype=torch.int64), None)
    )

    # Path 1: Metadata carrying rotary_positions from RotaryBatch.
    with_rotary = Metadata.pack(
        torch.tensor([60, 0], dtype=torch.int64),
        torch.tensor([3, 0], dtype=torch.int32),
        torch.tensor([high_row, 0], dtype=torch.int64),
        torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32),
        torch.tensor([[10, 11, 12], [0, 0, 0]], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        max_query_tokens=3,
        rotary_offset=torch.tensor([-35, 0], dtype=torch.int64),
    )
    rt = state.begin_runtime(with_rotary)
    assert rt.qsa.rope_positions[:, 0].tolist() == [25, 26, 27, -1]

    # Path 2: Metadata without rotary_positions falls back to reserved_region("rope_delta").
    without_rotary = Metadata.pack(
        torch.tensor([60, 0], dtype=torch.int64),
        torch.tensor([3, 0], dtype=torch.int32),
        torch.tensor([high_row, 0], dtype=torch.int64),
        torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32),
        torch.tensor([[10, 11, 12], [0, 0, 0]], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        max_query_tokens=3,
    )
    rt_fallback = state.begin_runtime(without_rotary)
    assert rt_fallback.qsa.rope_positions[:, 0].tolist() == [25, 26, 27, -1]


def test_qwen38_compact_prefill_absorption_retains_trailing_window_mrope():
    from hyperflare_recipes.components.dflash2 import PreparedContext, PreparedContextCapture, _rotary
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedQwenContextAbsorption

    key_dim, value_dim, window, tokens, live = 8, 4, 4, 8, 6
    written = []
    context = object.__new__(PreparedContext)
    context.compact, context.window = True, window
    context.kv_heads, context.key_dim, context.value_dim = 1, key_dim, value_dim
    context.project = context.gather = context.norm = context.project_kv = lambda value: value
    context.inverse = 1.0 / (10000 ** (torch.arange(0, key_dim, 2, dtype=torch.float32) / key_dim))
    context.layers = [(lambda value: value, lambda key, value, slots: written.append((key, value, slots)))]

    query_positions = torch.tensor([0, 1, 2, 3, 4, 5, -1, -1], dtype=torch.int64)
    rope_positions = torch.tensor(
        [[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 2, 2], [3, 3, 3], [-1, -1, -1], [-1, -1, -1]],
        dtype=torch.int64,
    )
    request_ids = torch.tensor([0, 0, 0, 0, 0, 0, -1, -1], dtype=torch.int64)
    full_features = torch.randn((tokens, key_dim + value_dim), generator=torch.Generator().manual_seed(29)).bfloat16()
    capture = PreparedContextCapture(
        SimpleNamespace(positions=query_positions, starts=torch.tensor([0], dtype=torch.int64)),
        key_dim + value_dim, window, compact_prefill=True,
    )
    runtime = SimpleNamespace(
        qsa=SimpleNamespace(query_positions=query_positions, rope_positions=rope_positions, request_ids=request_ids),
        gdn=SimpleNamespace(convolution_slots=torch.tensor([1], dtype=torch.int64),
                            query_start_loc=torch.tensor([0, live], dtype=torch.int32)),
        values={"positions": torch.tensor([0], dtype=torch.int64)},
    )

    class CompactDecoder:
        embedding_injection = None
        state = SimpleNamespace(rows=1, inputs=SimpleNamespace(query_lengths=torch.tensor([live], dtype=torch.int32)),
                                begin_runtime=lambda: runtime)

        def functional(self, **kwargs):
            return self

        def release_outputs(self):
            pass

        def __call__(self, rt):
            state = capture.begin(rt.capture_metadata)
            capture(state, full_features, 0)
            return None, None, SimpleNamespace(draft_features=state[0]), None

    PreparedQwenContextAbsorption(CompactDecoder(), context, session=None)()
    (key, value, slots), = written
    retained = torch.arange(live - window, live)
    assert slots.tolist() == (window + retained.remainder(window)).tolist()
    assert torch.equal(
        key,
        _rotary(full_features[retained, :key_dim].view(window, 1, key_dim), rope_positions[retained, 0], context.inverse),
    )
    assert torch.equal(value, full_features[retained, key_dim:].view(window, 1, value_dim))


@pytest.mark.skipif(
    __import__("os").environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA GPU",
)
@torch.no_grad()
def test_qwen38_dflash_mrope_rotary_batch_and_target_state_cuda_graph():
    """HybridStatePool's declared rope_delta drives RotaryBatch and PreparedTargetState across grown rows in a CUDA graph."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.paged_batch import (
        Metadata, RotaryBatch, prepare_batch, row_rotary_offsets,
    )
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission

    device = torch.device("cuda:0")
    draft_cfg = SimpleNamespace(layers=1, attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000., 64))
    pool = HybridStatePool.allocate(4, device, speculative_tokens=7, draft_config=draft_cfg)
    # Simulate Helios dynamically extending STATE_ROWS past the initial backing height.
    grown_slots = 8
    reserved = torch.zeros((grown_slots, pool.layout.row_bytes), dtype=torch.uint8, device=device)
    reserved[:4].copy_(pool.backing)
    grown_pool = HybridStatePool(
        reserved[:4],
        pool.layout,
        torch.tensor([grown_slots, 16], dtype=torch.int64, device=device),
        pool.gdn,
        pool.ple_convolution,
        pool.last_hidden,
        pool.consumed_tokens,
        pool.ple_history,
        pool.rope_delta,
        backed_slots=4,
        reserved_backing=reserved,
    )

    requests = DeviceRequestState.allocate(device, vocab_size=128, capacity=2)
    requests.admit(0, RequestAdmission(7, 19, eos_token_ids=(127,)), [1, 2] * 32, consumed_tokens=62)
    requests.pending_token[0] = 42
    inputs = DecoderInputs.allocate(device, context=256, tokens=16, capacity=2)
    inputs.row_slot_ids.copy_(torch.tensor([0, -1], device=device, dtype=torch.int32))
    inputs.row_generations.fill_(7)
    inputs.live_rows.fill_(1)
    inputs.query_lengths.copy_(torch.tensor([3, 0], device=device, dtype=torch.int32))
    inputs.page_tables[0, :4].copy_(torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32))
    high_row = 6
    inputs.request_state_rows[0, 0] = high_row

    batch = prepare_batch(
        inputs, requests, Metadata.allocate(2, 2, 4, device),
        mode="decode", shard=SimpleNamespace(world_size=1), pool=grown_pool,
        verification_width=4, page_tokens=64,
    )
    assert isinstance(batch, RotaryBatch)
    batch.functional()

    owner = SimpleNamespace(
        inputs=inputs, requests=requests, pool=grown_pool,
        previous_accepted=torch.ones(2, dtype=torch.int32, device=device),
        context=256,
    )
    verify_template = Metadata.allocate(8, 2, 4, device, samples=8, max_query_tokens=4)
    target_state = PreparedTargetState(owner, verify_template).functional()

    out_offsets = torch.zeros((2,), dtype=torch.int64, device=device)
    out_verify_rope = torch.zeros((8,), dtype=torch.int64, device=device)
    out_qsa_rope = torch.zeros((8, 3), dtype=torch.int64, device=device)
    candidates = torch.tensor([[42, 43, 44, 0], [0, 0, 0, 0]], dtype=torch.int64, device=device)

    def step():
        totals, present = batch.validate()
        validated = batch.begin(totals, present=present)
        offsets = row_rotary_offsets(validated)
        active = validated.lengths > 0
        limits = torch.where(active, inputs.query_lengths[:2], 0)
        states = inputs.request_state_rows[:2, 0]
        verify_meta = Metadata.pack(
            requests.consumed_tokens[:2], limits, states, inputs.page_tables[:2],
            candidates, inputs.live_rows, token_capacity=8, sample_count=8,
            max_query_tokens=4, rotary_offset=offsets,
        )
        rt = target_state.begin_runtime(verify_meta)
        out_offsets.copy_(offsets)
        out_verify_rope.copy_(verify_meta.rotary_positions[:, 0])
        out_qsa_rope.copy_(rt.qsa.rope_positions)

    compiled = compile_forward(step)
    reserved_delta = grown_pool.reserved_region("rope_delta")
    reserved_delta[high_row, 0] = -25
    compiled()

    graph = torch.cuda.CUDAGraph()
    with PreparationSession(device=device, autotune=False).capture(), torch.cuda.graph(graph):
        compiled()

    for delta in (-25, 0, -50, 14):
        reserved_delta[high_row, 0] = delta
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        assert out_offsets.tolist() == [delta, 0]
        expected_rope = [62 + delta, 63 + delta, 64 + delta, -1, -1, -1, -1, -1]
        assert out_verify_rope.tolist() == expected_rope
        for axis in range(3):
            assert out_qsa_rope[:, axis].tolist() == expected_rope
    graph.reset()


@pytest.mark.skipif(
    __import__("os").environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA GPU",
)
@torch.no_grad()
def test_qwen38_dflash_prefill_context_and_draft_attention_mrope_cuda_graph():
    """PreparedContext and DraftAttention match exact M-RoPE noncausal sliding attention under CUDA graph replay."""
    import torch.nn.functional as F
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.dflash2 import (
        DraftAttention, DraftScratch, PreparedContext, _draft_templates, _rotary,
    )
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.dflash import CaptureMetadata

    torch.manual_seed(709)
    device = torch.device("cuda:0")
    window, hidden, kv_heads, q_heads, head_dim, block = 16, 128, 2, 4, 64, 4
    geometry = DraftAttentionGeometry(q_heads, kv_heads, head_dim, head_dim, head_dim, 10000., window)
    draft_cfg = SimpleNamespace(
        layers=1, block_size=block, attention=geometry,
        text=dict(
            hidden_size=hidden, intermediate_size=256, vocab_size=64, rms_norm_eps=1e-6,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=4),
        ),
    )
    qkv_w = (torch.randn((q_heads * head_dim + 2 * kv_heads * head_dim, hidden), device=device) * 0.05).bfloat16()
    layer_w = SimpleNamespace(
        qkv=qkv_w,
        output=(torch.randn((hidden, q_heads * head_dim), device=device) * 0.05).bfloat16(),
        query_norm=torch.ones(head_dim, device=device, dtype=torch.bfloat16),
        key_norm=torch.ones(head_dim, device=device, dtype=torch.bfloat16),
    )
    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 1),
        config=SimpleNamespace(draft=draft_cfg),
        draft=SimpleNamespace(
            projection=(torch.randn((hidden, hidden), device=device) * 0.05).bfloat16(),
            hidden_norm=torch.ones(hidden, device=device, dtype=torch.bfloat16),
            context_kv=qkv_w[q_heads * head_dim:].contiguous(),
            layers=(layer_w,),
        ),
    )

    ring_k = torch.zeros((2, window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    ring_v = torch.zeros((2, window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    pool = SimpleNamespace(
        reserved_region=lambda name: ring_k if name == "draft0.key" else ring_v,
    )

    prefill_tokens = 6
    aux = (torch.randn((prefill_tokens, hidden), device=device) * 0.2).bfloat16()
    prefill_positions = torch.arange(prefill_tokens, device=device, dtype=torch.int64)
    # Simulate an image spanning tokens 1..4 on temporal position 1, followed by text at temporal position 2.
    prefill_mrope = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1], [2, 2, 2]],
        device=device, dtype=torch.int64,
    )
    prefill_meta = CaptureMetadata(
        positions=prefill_positions,
        starts=torch.tensor([0], device=device, dtype=torch.int64),
        lengths=torch.tensor([prefill_tokens], device=device, dtype=torch.int32),
        requests=torch.zeros(prefill_tokens, device=device, dtype=torch.int64),
        state_rows=torch.tensor([1], device=device, dtype=torch.int64),
        query_start_loc=torch.tensor([0, prefill_tokens], device=device, dtype=torch.int32),
        rotary_positions=prefill_mrope,
    )
    # Next decode token continues at logical position 6 with rope_delta = 3 - 6 = -3 -> rotary positions 3, 4, 5, 6.
    rope_delta = -3
    draft_meta = Metadata.pack(
        torch.tensor([prefill_tokens], device=device, dtype=torch.int64),
        torch.tensor([block], device=device, dtype=torch.int32),
        torch.tensor([1], device=device, dtype=torch.int64),
        torch.zeros((1, 1), device=device, dtype=torch.int32),
        torch.zeros((1, block), device=device, dtype=torch.int64),
        torch.tensor([1], device=device, dtype=torch.int32),
        token_capacity=block, sample_count=block,
        rotary_offset=torch.tensor([rope_delta], device=device, dtype=torch.int64),
    )
    draft_source = (torch.randn((block, hidden), device=device) * 0.2).bfloat16()
    out_attn = torch.empty((block, hidden), device=device, dtype=torch.bfloat16)

    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        ctx = PreparedContext(
            weights, aux, prefill_meta, pool,
            session=session, name="ctx", workspace=arena, runtime=None, coordinator=None,
        )
        scratch = DraftScratch.allocate(draft_cfg, weights.shard, block, device)
        templates = _draft_templates(draft_cfg, weights.shard, scratch, device)
        attn = DraftAttention(
            0, layer_w, templates.normalized, draft_cfg, weights.shard, templates, draft_meta, pool,
            runtime=None, coordinator=None, session=session, name="attn", workspace=arena,
        )
        arena.finalize()

        def step():
            ctx(aux, prefill_meta.lengths, prefill_meta)
            out_attn.copy_(attn(draft_source, draft_meta))

        compiled = compile_forward(step)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()

        ring_k.zero_()
        ring_v.zero_()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        graph.reset()

    # Verify exact reference: prefill keys rotate at prefill_mrope[:, 0]; draft Q/K rotate at logical + rope_delta.
    inverse = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    def rms(x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()

    proj = rms(F.linear(aux, weights.draft.projection))
    ctx_kv = F.linear(proj, weights.draft.context_kv)
    ctx_k, ctx_v = ctx_kv.split(kv_heads * head_dim, dim=-1)
    ref_ctx_k = _rotary(rms(ctx_k.view(prefill_tokens, kv_heads, head_dim)), prefill_mrope[:, 0], inverse)
    ref_ctx_k_fp8 = ref_ctx_k.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    ref_ctx_v_fp8 = ctx_v.view(prefill_tokens, kv_heads, head_dim).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    torch.testing.assert_close(ring_k[1, :prefill_tokens].float(), ref_ctx_k_fp8.float(), rtol=0, atol=0)
    torch.testing.assert_close(ring_v[1, :prefill_tokens].float(), ref_ctx_v_fp8.float(), rtol=0, atol=0)

    qkv = F.linear(draft_source, qkv_w)
    dq, dk, dv = qkv.split((q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), dim=-1)
    draft_rope = torch.arange(prefill_tokens, prefill_tokens + block, device=device) + rope_delta
    dq = _rotary(rms(dq.view(block, q_heads, head_dim)), draft_rope, inverse)
    dk_fp8 = _rotary(rms(dk.view(block, kv_heads, head_dim)), draft_rope, inverse).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dv_fp8 = dv.view(block, kv_heads, head_dim).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    all_k = torch.cat((ref_ctx_k_fp8.float(), dk_fp8.float()), dim=0).repeat_interleave(q_heads // kv_heads, dim=1)
    all_v = torch.cat((ref_ctx_v_fp8.float(), dv_fp8.float()), dim=0).repeat_interleave(q_heads // kv_heads, dim=1)
    scores = torch.einsum("qhd,khd->hqk", dq.float(), all_k) / (head_dim ** 0.5)
    attended = torch.einsum("hqk,khd->qhd", scores.softmax(-1), all_v).bfloat16()
    expected = F.linear(attended.flatten(1), layer_w.output)
    torch.testing.assert_close(out_attn, expected, rtol=3e-2, atol=2.5e-2)


def test_qwen38_dflash_enables_vocabulary_topk_and_local_lm_head():
    """Qwen3.8 DFlash2 derives vocabulary_top_k=32 and wires local-only PreparedVocabularyProjection."""
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
    from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

    assert bounded_vocabulary_top_k(RECIPE.sampling_defaults) == 32
    assert bounded_vocabulary_top_k(QWEN4_35B_RECIPE.sampling_defaults) == 32

    # PreparedVocabularyProjection(..., gather=False) keeps local_only=True with no all-gather handle.
    source = torch.zeros((16, 64), dtype=torch.bfloat16)
    weight = torch.zeros((128, 64), dtype=torch.bfloat16)
    local_out = torch.zeros((16, 128), dtype=torch.bfloat16)
    dummy_session = SimpleNamespace(prepare=lambda *a, **kw: None)
    proj = PreparedVocabularyProjection(
        source, weight, local_out, local_out,
        runtime=SimpleNamespace(world_size=2), session=dummy_session, coordinator=None,
        name="qwen38.target.lm_head", gather=False,
    )
    assert proj.local_only is True
    assert not hasattr(proj, "gather")


@pytest.mark.parametrize("width", [1, 8])
def test_parallel_draft_round_vocabulary_topk_wires_sharded_target_sparse_verify_and_parallel_logprobs(
    monkeypatch, width,
):
    """PreparedParallelDraftRound with vocabulary_top_k uses local logits, sparse verification, and parallel logprobs."""
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_recipes.components import parallel_draft, vocabulary_logprobs, vocabulary_topk
    from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance, SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedSparseChainVerification,
        PreparedVocabularyTopKDistributions,
    )
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs

    batch, vocab, local_vocab, world = 4, 256, 128, 2
    device = torch.device("cpu")
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    inputs = DecoderInputs.allocate(device, context=256, tokens=batch * width, capacity=batch)
    inputs.query_lengths.fill_(width)
    completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    pool = SimpleNamespace(backing=torch.zeros((batch, 16), dtype=torch.uint8, device=device), memory_capacity=torch.tensor([batch, 8]))

    decoder_kwargs_seen = []

    class FakeDecoder:
        def __init__(self, **kwargs):
            decoder_kwargs_seen.append(kwargs)
            self.auxiliary = None
            self.local_logits = torch.zeros((batch * width, local_vocab), dtype=torch.bfloat16, device=device)
            self.scratch = SimpleNamespace(logits=torch.zeros((batch * width, vocab), dtype=torch.bfloat16, device=device))

        def release_outputs(self):
            self.local_logits = None

    class FakeDraft:
        selector = None
        recurrent = None
        logit_shape = (batch * 8, vocab)
        logit_dtype = torch.bfloat16

        def release_outputs(self):
            pass

    class FakeBatch:
        validation_input = torch.zeros((1,), dtype=torch.int32, device=device)
        validation_sum = torch.zeros((1,), dtype=torch.int32, device=device)

        def functional(self):
            return self

    class FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeAllGather:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeBroadcast:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeDraftDist:
        broadcast = None

        def __init__(self, *args, **kwargs):
            self.proposal = self
            self.bound_write_dense = None

        def bind_logits(self, *args, **kwargs):
            pass

        def bind_support(self, ids, probs, *, write_dense=True):
            self.bound_write_dense = write_dense

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(parallel_draft, "prepare_batch", lambda *a, **kw: FakeBatch())
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(parallel_draft, "PreparedDraftDistribution", FakeDraftDist)
    monkeypatch.setattr(vocabulary_topk, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(vocabulary_logprobs, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(
        __import__("hyperflare_recipes.components.collectives", fromlist=["PreparedBroadcast"]),
        "PreparedBroadcast",
        FakeBroadcast,
    )
    monkeypatch.setattr(PreparedVocabularyTopKDistributions, "prepare", lambda self: setattr(self, "operations", (SimpleNamespace(args=(), local_slots=()),)))
    monkeypatch.setattr(PreparedSparseChainVerification, "prepare", lambda self: setattr(self, "kernel", SimpleNamespace(args=tuple(range(23)), local_slots=())))
    monkeypatch.setattr(PreparedVocabularyParallelLogprobs, "prepare", lambda self: setattr(self, "operations", (SimpleNamespace(args=(), local_slots=()),)))

    class FakeScratch:
        def rows(self, tokens, samples):
            return SimpleNamespace(tokens=tokens, samples=samples)

    fake_rt = SimpleNamespace(world_size=world)
    owner = SimpleNamespace(
        pool=pool,
        inputs=inputs,
        requests=requests,
        completion=completion,
        frame=frame,
        sequence=sequence,
        rng=rng,
        tables=None,
        scratch=FakeScratch(),
        draft_scratch=FakeScratch(),
        session=None,
        workspace=None,
        page_tokens=64,
        block_size=8,
        logit_offset=1,
        collectives=dict(runtime=None, vocabulary_runtime=fake_rt, coordinator=None),
        weights=SimpleNamespace(
            shard=TensorParallelShard(1, world),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        forwards=SimpleNamespace(
            decoder=lambda *a, **kw: FakeDecoder(**kw),
            context=lambda *a, **kw: SimpleNamespace(functional=lambda: None),
            draft=lambda *a, **kw: FakeDraft(),
            markov=None,
        ),
        markov_runtime=None,
        result_runtime=fake_rt,
        block_proposal_broadcast=True,
        vocabulary_top_k=32,
        target_topk_runtime=fake_rt,
        logprob_runtime=fake_rt,
    )

    round_op = PreparedParallelDraftRound(owner, batch, width, f"test.w{width}")
    assert round_op.sparse_verification is True
    assert round_op.probabilities is None
    assert decoder_kwargs_seen[0].get("vocabulary_parallel") is True

    round_op.prepare()
    target, proposals, verify, commit = round_op.operations
    assert isinstance(target, PreparedVocabularyTopKDistributions)
    assert int(target.vocabulary_offset.item()) == local_vocab
    assert isinstance(verify, PreparedSparseChainVerification)
    assert isinstance(commit.logprobs, PreparedVocabularyParallelLogprobs)
    assert int(commit.logprobs.offset.item()) == local_vocab
    if width > 1:
        assert isinstance(round_op.proposal_block, PreparedDraftBlockBroadcast)
        assert round_op.proposal_block.write_dense is False
        assert all(p.bound_write_dense is False for p in proposals)
    else:
        assert round_op.proposal_block is None
        assert proposals == ()


@pytest.mark.parametrize("geometry_attr", ["QWEN38_GEOMETRY", "QWEN4_35B_GEOMETRY"])
def test_qwen38_prepare_model_resolves_peer_dflash2_snapshot_and_wires_loaders(
    tmp_path, monkeypatch, geometry_attr
):
    from dataclasses import replace as dc_replace
    from pathlib import Path

    from hyperflare_recipes.components import dflash2_weights
    from hyperflare_recipes.recipes.qwen38 import bootstrap, draft_config as draft_config_mod
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
    from ignition.parameters import SpeculationParameters

    geometry = getattr(bootstrap, geometry_attr)
    expected_spec = draft_config_mod.draft_spec(geometry)
    rank0_only = tmp_path / "rank0-only-usb-cache" / "draft"
    peer_resolved = tmp_path / "peer-local-cache" / "draft"
    peer_resolved.mkdir(parents=True)
    peer_hub_cache = str(tmp_path / "peer-hf-hub")
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_cache)

    fake_manifest = SimpleNamespace(
        geometry=geometry,
        quantized_layers=(),
        shard_paths=(),
    )
    fake_weights = SimpleNamespace(
        tree=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=torch.zeros((8, 4), dtype=torch.bfloat16))
                )
            ),
            lm_head=SimpleNamespace(weight=torch.zeros((8, 4), dtype=torch.bfloat16)),
        ),
        target_lm_head=torch.zeros((8, 4), dtype=torch.bfloat16),
        steering=None,
    )
    observations = {}
    stop = RuntimeError("stop after DraftWeights.load wiring check")

    def fake_snapshot_download(repo, *, revision, cache_dir, allow_patterns):
        observations["download"] = (repo, revision, cache_dir, allow_patterns)
        return str(peer_resolved)

    def fake_load_draft_config(path, *, geometry):
        observations["load_draft_config_path"] = Path(path)
        observations["load_draft_config_geometry"] = geometry
        return SimpleNamespace(validate_context=lambda ctx: observations.setdefault("validated_ctx", ctx))

    def fake_draft_weights_load(path, cfg, device, shard, **kwargs):
        observations["draft_weights_load_path"] = Path(path)
        observations["draft_weights_load_rank"] = shard.rank
        raise stop

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(bootstrap, "inspect_qwen38_checkpoint", lambda snapshot: fake_manifest)
    monkeypatch.setattr(bootstrap.ModelWeights, "load", lambda *a, **kw: fake_weights)
    monkeypatch.setattr(
        "hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment.configure",
        classmethod(lambda cls, *a, **kw: SimpleNamespace(packer=None, bind_weights=lambda *ba, **bkw: None)),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=False),
    )
    monkeypatch.setattr(draft_config_mod, "load", fake_load_draft_config)
    monkeypatch.setattr(dflash2_weights.DraftWeights, "load", fake_draft_weights_load)

    params = dc_replace(
        Qwen38Parameters(),
        speculation=SpeculationParameters(draft_tokens=7, method="dflash2"),
    )
    config = bootstrap.PreparationConfig(
        parameters=params,
        devices=(0, 1),
        hosts=("host0", "host1"),
        draft_snapshot=rank0_only,
    )

    with pytest.raises(RuntimeError) as raised:
        bootstrap._prepare_model(
            tmp_path / "target",
            config,
            rank=1,
            group=object(),
        )

    assert raised.value is stop
    assert observations["download"] == (
        expected_spec.repository,
        expected_spec.revision,
        peer_hub_cache,
        ("config.json", "model.safetensors"),
    )
    assert observations["load_draft_config_path"] == peer_resolved
    assert observations["load_draft_config_geometry"] is geometry
    assert observations["draft_weights_load_path"] == peer_resolved
    assert observations["draft_weights_load_rank"] == 1
