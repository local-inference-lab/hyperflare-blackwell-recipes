# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the single-GPU GB300 SM103 GLM-5.4-NVFP4 Parallax recipe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.glm54_gb300.config import (
    CYCLE1_RING_TOKENS,
    Glm54Config,
    INDEX_RECORD_BYTES,
    KV_ROW_BYTES,
    PAGE_TOKENS,
)
from hyperflare_recipes.recipes.glm54_gb300.contract import checkpoint_encoding
from hyperflare_recipes.recipes.glm54_gb300.frontend import chat_template_asset, prepare_glm54_frontend
from hyperflare_recipes.recipes.glm54_gb300.pool import continuation_layout
from hyperflare_recipes.recipes.glm54_gb300.recipe import Glm54Parameters, RECIPE
from hyperflare_recipes.recipes.glm54_gb300.weights import Glm54ParallaxConfig, plan_glm54_expert_placements
from ignition.preparation import runtime_core_pb2 as contract_proto


def test_global_pool_placement_pins_only_loop_layers_and_keeps_all_47_prelude_coda_dynamic():
    cfg = Glm54Config()
    # Inject large layer-mean bias offsets on early prelude and late coda layers to ensure
    # global_pool placement never starves mid layers before empirical calibration.
    gen = torch.Generator().manual_seed(7)
    biases = {
        idx: torch.randn(cfg.n_routed_experts, generator=gen)
        + (0.9 if idx < 8 or idx > 68 else -0.5)
        for idx in range(3, cfg.num_hidden_layers)
    }
    placements = plan_glm54_expert_placements(
        cfg,
        biases,
        total_hbm_expert_slots=9_888 - 16,
        spare_slots=0,
        min_slots_per_layer=16,
        pin_loop_layers=True,
        global_pool=True,
    )
    full_layers = sorted(idx for idx, pl in placements.items() if len(pl.host) == 0)
    dyn_layers = sorted(idx for idx, pl in placements.items() if len(pl.host) > 0)
    assert full_layers == list(range(cfg.loop_start, cfg.loop_end))
    assert len(full_layers) == 28
    assert len(dyn_layers) == 47
    assert sum(len(placements[i].hbm) for i in dyn_layers) == 2_704
    assert all(16 <= len(placements[i].hbm) < cfg.n_routed_experts for i in dyn_layers)


def test_continuation_layout_and_checkpoint_encodings():
    from ignition.preparation import contract as c
    from hyperflare_recipes.recipes.glm54_gb300.dflash import EXPECTED_GLM54_DFLASH2, normalize_glm54_dflash2_dict
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    cfg = Glm54Config()
    layout_plain = continuation_layout(cfg, mtp=False)
    layout_mtp = continuation_layout(cfg, mtp=True)
    dcfg = DFlash2Config.from_dict(
        normalize_glm54_dflash2_dict(
            {
                "architectures": ["DFlash2DraftModel"],
                "aux_hidden_state_layer_ids": [82, 88, 94, 100, 106],
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "dtype": "bfloat16",
                "mask_token_id": 154856,
                "selector_rank": 256,
                "selector_top_k": 16,
                "sliding_window_non_causal": True,
                "tie_word_embeddings": False,
                "transformer_layer_config": {
                    "model_type": "qwen3",
                    "hidden_act": "silu",
                    "hidden_size": 6144,
                    "intermediate_size": 12288,
                    "num_hidden_layers": 5,
                    "num_attention_heads": 96,
                    "num_key_value_heads": 12,
                    "head_dim": 64,
                    "layer_types": ["sliding_attention"] * 5,
                    "max_position_embeddings": 1_048_576,
                    "rms_norm_eps": 1e-5,
                    "rope_parameters": {"rope_theta": 8_000_000.0, "rope_type": "default"},
                    "sliding_window": 2048,
                    "use_sliding_window": True,
                    "vocab_size": cfg.vocab_size,
                    "attention_bias": False,
                    "attention_dropout": 0.0,
                },
            },
            cfg,
        ),
        target_hidden=cfg.hidden_size,
        target_vocabulary=cfg.vocab_size,
        target_layers=cfg.effective_num_hidden_layers,
        expected=EXPECTED_GLM54_DFLASH2,
        allow_final_norm_tap=True,
    )
    layout_dflash = continuation_layout(cfg, mtp=False, dflash_config=dcfg)
    plain_names = {r.name for r in layout_plain.regions}
    mtp_names = {r.name for r in layout_mtp.regions}
    dflash_names = {r.name for r in layout_dflash.regions}
    assert "rotary_offset" in plain_names
    assert "last_hidden" in plain_names
    assert "draft.kv_page" not in plain_names
    assert "draft.kv_page" in mtp_names
    assert "draft.index_page" in mtp_names
    assert "draft.kv_page" not in dflash_names
    for idx in range(5):
        assert f"draft{idx}.key" in dflash_names
        assert f"draft{idx}.value" in dflash_names
        assert layout_dflash.region(f"draft{idx}.key").shape == (2048, 12, 64)
    assert layout_plain.region("layer26.c1_ring").shape == (CYCLE1_RING_TOKENS, KV_ROW_BYTES)

    assert checkpoint_encoding("layer0.kv", torch.uint8, (PAGE_TOKENS * KV_ROW_BYTES,)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("layer0.kv_page", torch.uint8, (PAGE_TOKENS, KV_ROW_BYTES)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("layer0.index", torch.uint8, (PAGE_TOKENS * INDEX_RECORD_BYTES,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("layer0.index_page", torch.uint8, (PAGE_TOKENS, INDEX_RECORD_BYTES)) == c.CodecEncoding.INDEX_132


def test_recipe_parameters_and_parallax_defaults():
    params = RECIPE.parameters
    assert isinstance(params, Glm54Parameters)
    assert params.total_hbm_expert_slots == 11_136
    assert params.max_concurrency == 4
    assert params.max_concurrency_limit == 4
    assert params.prefill_chunk == 8192
    assert params.speculation is not None
    assert params.speculation.method == "dflash2"
    assert params.speculation.draft_tokens == 7
    assert params.speculation.token_capacity == 16
    assert params.global_pool is True
    assert params.shadow_lookahead is True
    assert params.mxfp8_dense is True
    assert params.mxfp8_shared_dense is True
    assert params.mxfp8_lm_head is False
    assert params.moe_quant_format == "nvfp4_static"
    assert params.prefill_stager_rows == 86
    assert params.host_embed_tokens is True
    assert params.host_vision is True
    assert params.calibrate is True
    assert RECIPE.context == 1_048_576
    assert RECIPE.sampling_defaults.temperature == pytest.approx(1.0)
    assert RECIPE.sampling_defaults.top_p == pytest.approx(0.95)
    pcfg = Glm54ParallaxConfig()
    assert pcfg.total_hbm_expert_slots == 11_136
    assert pcfg.shadow_admit is True
    assert pcfg.shadow_next_lookahead is True
    assert pcfg.shadow_top_k == 8
    assert pcfg.shadow_max_prefetch == 4
    assert pcfg.host_vision is True
    assert pcfg.mxfp8_shared_dense is True
    assert pcfg.mxfp8_lm_head is False
    assert pcfg.moe_quant_format == "nvfp4_static"


def test_chat_template_patch_asset_and_frontend_contract():
    from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC
    from hyperflare_recipes.recipes.glm54_gb300.contract import FRONTEND, VIDEO_SETTINGS

    patch_path = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "glm54" / "assets" / "chat_template.patch.json"
    assert patch_path.is_file()
    patch_data = json.loads(patch_path.read_text(encoding="utf-8"))
    assert len(patch_data["insertions"]) == 6
    assert all(isinstance(off, int) and off > 0 for off in patch_data["insertions"])
    assert len(patch_data["source_sha256"]) == 64
    assert len(patch_data["result_sha256"]) == 64

    assert GLM54_IMAGE_SPEC.profile == "glm"
    assert FRONTEND["reasoning_effort"] == {"values": ["low", "high", "max"], "default_value": "max"}
    assert VIDEO_SETTINGS["framing"] == getattr(contract_proto, "TIMESTAMPED_BRACKETED_VIDEO_FRAMING", 2)
    assert VIDEO_SETTINGS["temporal_patch_size"] == 2
    assert VIDEO_SETTINGS["chunk_frames"] == 2
    assert VIDEO_SETTINGS["max_frames"] == 512


def test_declare_glm54_weights_zero_global_pools_and_explicit_pool_shards():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.glm54_gb300.bootstrap import _EphemeralGlobalMoeLayerView, declare_glm54_weights

    p0 = SimpleNamespace(
        w13_hbm=torch.zeros(4, dtype=torch.uint8),
        w2_hbm=torch.zeros(4, dtype=torch.uint8),
        csf_hbm=torch.zeros(4, dtype=torch.uint8),
        slot_owner=torch.full((4,), -1, dtype=torch.int32),
    )
    p1 = SimpleNamespace(
        w13_hbm=torch.zeros(4, dtype=torch.uint8),
        w2_hbm=torch.zeros(4, dtype=torch.uint8),
        csf_hbm=torch.zeros(4, dtype=torch.uint8),
        slot_owner=torch.full((4,), -1, dtype=torch.int32),
    )
    l0 = SimpleNamespace(
        experts=SimpleNamespace(
            is_global_pool=True,
            w13_hbm=p0.w13_hbm,
            w2_hbm=p0.w2_hbm,
            csf_hbm=p0.csf_hbm,
            w13_alpha_all=torch.ones(4),
            host_tier=SimpleNamespace(device_views=(torch.zeros(4, dtype=torch.uint8),)),
        )
    )
    l1 = SimpleNamespace(
        experts=SimpleNamespace(
            is_global_pool=True,
            w13_hbm=p1.w13_hbm,
            w2_hbm=p1.w2_hbm,
            csf_hbm=p1.csf_hbm,
            w13_alpha_all=torch.ones(4),
            host_tier=SimpleNamespace(device_views=(torch.zeros(4, dtype=torch.uint8),)),
        )
    )
    weights = SimpleNamespace(
        layers=(l0, l1),
        global_moe_pools=(p0, p1),
        mtp=None,
        dflash=SimpleNamespace(norm=torch.zeros(4)),
        vision=None,
    )
    # Default zero_global_pools=True omits duplicate global HBM pool weight shards.
    decl_zero = declare_glm54_weights(weights)
    comp_zero = dict(decl_zero.components)
    assert "moe_pool_0" not in comp_zero
    assert "moe_pool_1" not in comp_zero
    assert comp_zero["dflash"] == "draft"
    assert dict(decl_zero.aliases) == {}
    wrapped_root = decl_zero.roots["weights"]
    assert isinstance(wrapped_root.layers[0].experts, _EphemeralGlobalMoeLayerView)
    assert isinstance(wrapped_root.layers[1].experts, _EphemeralGlobalMoeLayerView)

    # Explicit zero_global_pools=False retains separate layer-079/layer-080 pool shards.
    decl = declare_glm54_weights(weights, zero_global_pools=False)
    comp_map = dict(decl.components)
    assert comp_map["moe_pool_0"] == "layer-079"
    assert comp_map["moe_pool_1"] == "layer-080"
    assert comp_map["dflash"] == "draft"
    alias_map = dict(decl.aliases)
    assert alias_map["weights.layers[0].experts.w13_hbm"] == "moe_pool_0.w13_hbm"
    assert alias_map["weights.layers[1].experts.w13_hbm"] == "moe_pool_1.w13_hbm"
    assert alias_map["weights.layers[1].experts.csf_hbm"] == "moe_pool_1.csf_hbm"


def test_parallax_predictor_config_defaults_and_overrides():
    pcfg = Glm54ParallaxConfig()
    pred = pcfg.predictor_config()
    assert pred.decay_shift == 5
    assert pred.promote_threshold == 1024
    assert pred.min_age_steps == 4
    assert pred.interval_steps == 16
    assert pred.cooldown_steps == 4
    assert pred.max_enqueues == 0
    assert pred.max_score_multiplier == 0
    assert pcfg.shadow_admit is True
    assert pcfg.shadow_next_lookahead is True
    assert pcfg.shadow_top_k == 8
    assert pcfg.shadow_max_prefetch == 4
    assert pcfg.prefill_stager_rows == 86
    assert pcfg.host_vision is True


def test_vision_scratch_backing_slabs_aliasing_and_fallback():
    from hyperflare_recipes.recipes.glm54_gb300.vision import (
        VISION_HIDDEN,
        VISION_INTERMEDIATE,
        VISION_OUT_HIDDEN,
        VisionScratch,
    )

    patches = 64
    tokens = patches // 4
    slab_ab = torch.zeros((2 * patches * VISION_INTERMEDIATE,), dtype=torch.bfloat16)
    slab_hc = torch.zeros((2 * patches * VISION_HIDDEN + tokens * VISION_OUT_HIDDEN,), dtype=torch.bfloat16)
    aliased = VisionScratch.allocate(patches, "cpu", backing_slabs=(slab_ab, slab_hc))
    assert aliased._backing[2].data_ptr() == slab_ab.data_ptr()
    assert aliased.hidden.data_ptr() == slab_hc.data_ptr()
    assert aliased.output.untyped_storage().data_ptr() == slab_hc.untyped_storage().data_ptr()
    # Views within backing_slabs must be disjoint.
    aliased.hidden.fill_(1.0)
    aliased.normed.fill_(2.0)
    aliased.output.fill_(3.0)
    assert float(aliased.hidden[0, 0]) == 1.0
    assert float(aliased.normed[0, 0]) == 2.0
    assert float(aliased.output[0, 0]) == 3.0

    # Undersized backing_slabs must fall back cleanly to standalone buffers.
    tiny = torch.zeros((16,), dtype=torch.bfloat16)
    standalone = VisionScratch.allocate(patches, "cpu", backing_slabs=(tiny, tiny))
    assert standalone.hidden.data_ptr() != tiny.data_ptr()
    assert standalone.output.shape == (tokens, VISION_OUT_HIDDEN)
