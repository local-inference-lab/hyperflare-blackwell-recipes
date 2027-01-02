# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SM103 dynamic expert mover configuration and predictor validation."""

import json
from types import SimpleNamespace

import pytest

from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.components.sm103_expert_mover import PredictorConfig
from hyperflare_recipes.recipes.deepseek41.sm103 import DynamicExpertMoverConfig, SM103Config


def _sample_placements(layers=2, experts=256, hbm_count=128):
    return tuple(
        (f"layers.{i}.ffn", ExpertPlacement(experts, tuple(range(hbm_count, experts)), tuple(range(hbm_count))))
        for i in range(layers)
    )


def test_dynamic_mover_config_json_roundtrip_and_budget(tmp_path):
    default_mover = DynamicExpertMoverConfig()
    assert default_mover.predictor_config() == PredictorConfig(
        decay_shift=6,
        promote_threshold=256,
        min_age_steps=64,
        interval_steps=8,
        cooldown_steps=16,
        max_enqueues=1,
        max_predict_rows=128,
    )
    cfg = SM103Config(
        placements=_sample_placements(layers=2, experts=256, hbm_count=128),
        host_lane_clusters=0,
        dynamic_mover=DynamicExpertMoverConfig(
            worker_sm_count=8,
            spare_slots=2,
            min_age_steps=32,
            interval_steps=4,
            max_enqueues=2,
        ),
    )
    path = tmp_path / "sm103_dynamic.json"
    path.write_text(json.dumps(cfg.to_dict()))
    loaded = SM103Config.load(path)
    assert loaded == cfg
    assert loaded.dynamic_mover.predictor_config() == PredictorConfig(
        min_age_steps=32, interval_steps=4, max_enqueues=2, max_predict_rows=128
    )

    # Legacy JSON without max_score_multiplier defaults to 16; explicit 0 round-trips cleanly.
    omitted_dict = cfg.to_dict()
    omitted_dict["dynamic_mover"].pop("max_score_multiplier")
    omitted_path = tmp_path / "sm103_dynamic_legacy.json"
    omitted_path.write_text(json.dumps(omitted_dict))
    assert SM103Config.load(omitted_path).dynamic_mover.max_score_multiplier == 16

    tinylfu_dict = cfg.to_dict()
    tinylfu_dict["dynamic_mover"]["max_score_multiplier"] = 0
    tinylfu_path = tmp_path / "sm103_dynamic_tinylfu.json"
    tinylfu_path.write_text(json.dumps(tinylfu_dict))
    assert SM103Config.load(tinylfu_path).dynamic_mover.max_score_multiplier == 0

    fake_model = SimpleNamespace(
        layers=2,
        text={"n_routed_experts": 256, "hidden_size": 6144, "moe_intermediate_size": 2048},
        draft=SimpleNamespace(layers=0, experts=0),
    )
    bytes_map = loaded.expert_bytes(fake_model, dspark=False)
    per_expert = (3 * 6144 * 2048) // 2 + (3 * 6144 * 2048) // 32
    assert bytes_map["host"] == 2 * 128 * per_expert
    assert bytes_map["hbm"] == 2 * (128 + 2) * per_expert


def test_dynamic_mover_config_validation_rejects_invalid():
    with pytest.raises(ValueError, match="worker_sm_count"):
        DynamicExpertMoverConfig(worker_sm_count=0)
    with pytest.raises(ValueError, match="spare"):
        DynamicExpertMoverConfig(spare_slots=0)
    with pytest.raises(ValueError, match="power of two"):
        DynamicExpertMoverConfig(queue_capacity=100)
    with pytest.raises(ValueError, match="min_age_steps"):
        DynamicExpertMoverConfig(min_age_steps=-1)
    with pytest.raises(ValueError, match="min_age_steps"):
        DynamicExpertMoverConfig(min_age_steps=1 << 31)
    with pytest.raises(ValueError, match="interval_steps"):
        DynamicExpertMoverConfig(interval_steps=0)
    with pytest.raises(ValueError, match="cooldown_steps"):
        DynamicExpertMoverConfig(cooldown_steps=0)
    with pytest.raises(ValueError, match="max_enqueues"):
        DynamicExpertMoverConfig(max_enqueues=5)
    with pytest.raises(ValueError, match="max_score_multiplier"):
        DynamicExpertMoverConfig(max_score_multiplier=-1)
    assert DynamicExpertMoverConfig(max_score_multiplier=0).predictor_config().max_score_multiplier == 0
    assert DynamicExpertMoverConfig().predictor_config().max_score_multiplier == 16

    # Combining dynamic_mover with prefill_staging roundtrips cleanly and accounts for staging scratch
    combined = SM103Config(
        placements=_sample_placements(layers=2, experts=256, hbm_count=128),
        host_lane_clusters=0,
        prefill_staging=PrefillExpertStaging(min_rows=1024, min_cold_experts=8),
        dynamic_mover=DynamicExpertMoverConfig(),
    )
    assert combined.prefill_staging == PrefillExpertStaging(min_rows=1024, min_cold_experts=8)
    assert combined.dynamic_mover.max_predict_rows == 128
    fake_model = SimpleNamespace(
        layers=2,
        text={"n_routed_experts": 256, "hidden_size": 6144, "moe_intermediate_size": 2048},
        draft=SimpleNamespace(layers=0, experts=0),
    )
    assert combined.staging_bytes(fake_model) == 3 * 128 * (3 * 6144 * 2048 * 17 // 32)

    # HBM active + spare_slots cannot exceed total canonical experts
    with pytest.raises(ValueError, match="exceeds total canonical experts"):
        SM103Config(
            placements=(("layers.0.ffn", ExpertPlacement(64, (63,), tuple(range(63)))),),
            dynamic_mover=DynamicExpertMoverConfig(spare_slots=2),
        )

    # Must have at least one tiered target layer with host experts
    with pytest.raises(ValueError, match="at least one tiered target layer"):
        SM103Config(
            placements=(("layers.0.ffn", ExpertPlacement(64, (), tuple(range(64)))),),
            dynamic_mover=DynamicExpertMoverConfig(spare_slots=2),
        )


def test_dynamic_mover_shadow_lookahead_and_knapsack_deepseek_config(tmp_path):
    from hyperflare_recipes.recipes.deepseek41.sm103 import plan_deepseek41_sm103_config

    # Invalid shadow lookahead parameters are rejected.
    for kwargs in (
        {"shadow_lookahead_distance": -1},
        {"shadow_lookahead_distance": 9},
        {"shadow_lookahead_distance": True},
        {"shadow_lookahead_max_prefetch": 0},
        {"shadow_lookahead_max_prefetch": 5},
        {"shadow_lookahead_max_rows": 0},
        {"shadow_lookahead_max_rows": 65},
    ):
        with pytest.raises(ValueError):
            DynamicExpertMoverConfig(**kwargs)

    # Disabled shadow lookahead omits keys in to_dict() for legacy JSON compatibility.
    default_d = DynamicExpertMoverConfig().to_dict()
    assert "shadow_lookahead_distance" not in default_d

    # Knapsack builder produces a valid 40-layer + 3-MTP SM103Config with inline_csf, host_embed, and lookahead.
    route_counts = {
        f"layers.{i}.ffn": (
            [100] * 384 if i < 4 else [500] * 128 + [10] * 256
        )
        for i in range(40)
    }
    cfg = plan_deepseek41_sm103_config(
        route_counts,
        total_hbm_slots=12000,
        min_slots_per_layer=128,
        dspark=True,
    )
    assert cfg.host_lane_clusters == 8
    assert cfg.inline_csf is True
    assert cfg.host_embed_tokens is True
    assert cfg.zero_trim_hbm_cache is True
    assert cfg.dynamic_mover is not None
    assert cfg.dynamic_mover.shadow_lookahead_distance == 2
    assert cfg.dynamic_mover.interval_steps == 4
    assert cfg.dynamic_mover.promote_threshold == 512
    assert cfg.dynamic_mover.max_enqueues == 1

    # High-entropy layers 0..3 must be promoted to full-HBM (host=()).
    by_name = dict(cfg.placements)
    for i in range(4):
        assert by_name[f"layers.{i}.ffn"].host == ()
        assert len(by_name[f"layers.{i}.ffn"].hbm) == 384
    for i in range(3):
        assert by_name[f"mtp.{i}.ffn"] == ExpertPlacement(128, (), tuple(range(128)))

    physical_target_slots = sum(
        p.experts if not p.host else len(p.hbm) + cfg.dynamic_mover.spare_slots
        for name, p in cfg.placements
        if name.startswith("layers.")
    )
    assert physical_target_slots <= 12000

    # JSON roundtrip preserves shadow lookahead and zero_trim_hbm_cache fields.
    path = tmp_path / "deepseek_knapsack.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert SM103Config.load(path) == cfg

    # zero_trim_hbm_cache requires dynamic_mover.
    with pytest.raises(ValueError, match="zero_trim_hbm_cache requires dynamic_mover"):
        SM103Config(
            placements=_sample_placements(layers=2, experts=256, hbm_count=128),
            dynamic_mover=None,
            zero_trim_hbm_cache=True,
        )

    # When total_hbm_slots covers every expert across all 40 layers, all layers are full-HBM and mover is None.
    full_cfg = plan_deepseek41_sm103_config(
        route_counts,
        total_hbm_slots=40 * 384,
        min_slots_per_layer=128,
        dspark=False,
    )
    assert full_cfg.dynamic_mover is None
    assert full_cfg.zero_trim_hbm_cache is False
    assert all(p.host == () and len(p.hbm) == 384 for _, p in full_cfg.placements)
