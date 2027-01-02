# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash DFly2.1 draft port: shard tensors, pure-torch reference, capture plan, recipe."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from ignition.parameters import ParameterContext, SpeculationParameters

from hyperflare_recipes.recipes.hy41 import capture_plan, dfly, dfly_weights
from hyperflare_recipes.recipes.hy41.config import (
    DFLY_LOGIT_CORRECTION_RANK,
    DFLY_LOGIT_CORRECTION_SLOTS,
    DFLY_MASK_TOKEN_ID,
    DFLY_MTP_FUSION,
    DFLY_NUM_LAYERS,
    DFLY_TARGET_KV_LAYERS,
    ModelConfig,
)
from hyperflare_recipes.recipes.hy41.recipe import RECIPE, Hy41Parameters

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
EXL3_SNAPSHOT = Path(os.environ.get("FLARE_HY41_EXL3_SNAPSHOT", ""))
_DFLY_SHARD_ENV = os.environ.get("FLARE_HY41_DFLY_SHARD", "")
def _resolve_shard(raw: str) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path / dfly_weights.DFLY_SHARD_FILE if path.is_dir() else path


DFLY_SHARD = _resolve_shard(_DFLY_SHARD_ENV)


def _draft_config() -> ModelConfig:
    """Published config geometry (with the `dfly_*` fields from the checkpoint config)."""
    raw = json.loads(FIXTURE.read_text())
    raw = dict(raw)
    for key, value in {
        "dfly_num_hidden_layers": DFLY_NUM_LAYERS,
        "dfly_mask_token_id": DFLY_MASK_TOKEN_ID,
        "dfly_mtp_fusion": DFLY_MTP_FUSION,
        "dfly_use_mtp_fuse012": True,
        "dfly_logit_correction_rank": DFLY_LOGIT_CORRECTION_RANK,
        "dfly_logit_correction_num_slots": DFLY_LOGIT_CORRECTION_SLOTS,
        "dfly_logit_correction_intermediate_size": 3072,
        "dfly_enable_logit_correction": True,
        "dfly_enable_hidden_correction": False,
        "dfly_target_kv_layers": list(DFLY_TARGET_KV_LAYERS),
        "dfly_target_index_layer": list(DFLY_TARGET_KV_LAYERS),
        "dfly_target_index_topk": 2048,
        "dfly_mlp_type": "dense",
        "dfly_attn_causal": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_enable_ihc": False,
        "dfly_has_own_lm_head": False,
        "dfly_sample_from_anchor": True,
        "dfly_intermediate_size": 9216,
        "dfly_rms_norm_eps": 1e-5,
        "dfly_block_size": 8,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
    }.items():
        raw[key] = value
    return ModelConfig.from_dict(raw)


def test_dfly_shard_has_all_91_tensors_with_expected_shapes():
    if DFLY_SHARD is None or not DFLY_SHARD.is_file():
        pytest.skip("Hy4.1-flash DFly shard is not present")
    manifest = dfly_weights.load_dfly_manifest(DFLY_SHARD)
    expected = dfly_weights.expected_dfly_shapes()
    assert len(manifest) == 91 and len(expected) == 91
    assert set(manifest) == set(expected)
    for name, (shape, dtype) in expected.items():
        actual_shape, actual_dtype = manifest[name]
        assert actual_shape == shape, f"{name}: {actual_shape} != {shape}"
        assert actual_dtype == "BF16", f"{name}: dtype {actual_dtype}"
    from safetensors import safe_open

    with safe_open(str(DFLY_SHARD), framework="pt", device="cpu") as handle:
        assert dfly_weights.validate_dfly_manifest(handle) == []
    weights = dfly_weights.load_dfly_weights(DFLY_SHARD)
    assert len(weights.layers) == DFLY_NUM_LAYERS
    assert weights.layers[0].kv_b_proj.shape == (32 * (192 + 256), 512)
    assert weights.mtp_fusion.gate1.shape == (3072,)
    assert weights.logit_correction.slot_scale.shape == (7,)
    assert weights.confidence_head.weight.shape == (1, 3200)
    assert weights.final_norm.shape == (3072,)


def test_dfly_config_parses_published_dfly_fields():
    cfg = _draft_config()
    assert cfg.draft is not None
    assert cfg.draft.layers == 5
    assert cfg.draft.target_kv_layers == DFLY_TARGET_KV_LAYERS
    assert cfg.draft.mask_token_id == 120009
    assert cfg.draft.logit_correction_rank == 128
    assert cfg.draft.logit_correction_num_slots == 7
    assert cfg.draft.mtp_fusion == "fuse012"
    assert cfg.draft.query_width(6) == 5
    assert cfg.draft.slot_offset == 0
    # The EXL3 fixture has no dfly fields, so the draft stays absent there.
    plain = ModelConfig.from_dict(json.loads(FIXTURE.read_text()))
    assert plain.draft is None


def test_dfly_acceptance_rule_accepts_and_rejects():
    # Row 0: both drafts accepted (target >= draft), bonus from last target row.
    # Row 1: first draft rejected; replacement sampled from the residual.
    draft_probs = torch.tensor([[[0.4, 0.3, 0.3], [0.2, 0.4, 0.4]],
                                [[0.5, 0.3, 0.2], [0.3, 0.3, 0.4]]], dtype=torch.float32)
    draft_tokens = torch.tensor([[0, 1], [0, 2]], dtype=torch.int64)
    target_probs = torch.tensor([[[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.0, 1.0, 0.0]],
                                 [[0.2, 0.3, 0.5], [0.3, 0.3, 0.4], [1.0, 0.0, 0.0]]],
                                dtype=torch.float32)
    emitted, accepted = dfly.draft_acceptance(draft_probs, draft_tokens, target_probs, seed=3)
    assert emitted.shape == (2, 3) and accepted.shape == (2,)
    assert emitted[0, 0].item() == 0 and emitted[0, 1].item() == 1
    assert emitted[0, 2].item() == 1 and accepted[0].item() == 2
    assert emitted[1, 0].item() in (1, 2) and emitted[1, 1].item() == -1 and emitted[1, 2].item() == -1
    assert accepted[1].item() == 0


def test_dfly_resolve_logical_slots_and_three_way_lse():
    logical = torch.tensor([[0, 129, -1, 5000], [127, 128, 256, 383]], dtype=torch.int64)
    page_tables = torch.tensor([[3, -1, 5, 0], [1, 2, 3, 4]], dtype=torch.int64)
    active = torch.tensor([True, True])
    slots = dfly.resolve_logical_slots(logical, page_tables, active, page_tokens=128)
    assert slots[0].tolist() == [384, -1, -1, -1]  # page 0 -> 3*128; page 1 unbacked -> -1
    assert slots[1].tolist() == [255, 256, 384, 511]
    inactive = dfly.resolve_logical_slots(logical, page_tables, torch.tensor([False, False]), page_tokens=128)
    assert (inactive == -1).all()
    # Sink-only history: combining all -inf history with block lse and sink returns block.
    out_hist = torch.zeros(1, 2, 4)
    lse_hist = torch.full((1, 2), float("-inf"))
    out_blk = torch.ones(1, 2, 4)
    lse_blk = torch.full((1, 2), float("-inf"))
    sink = torch.zeros(2)
    combined = dfly.combine_three_way_lse(out_hist, lse_hist, out_blk, lse_blk, sink,
                                          torch.zeros(1, dtype=torch.int32))
    assert torch.isfinite(combined).all()


def test_dfly_reference_cpu_forward_shapes_and_acceptance():
    """End-to-end pure-torch draft forward at published geometry (needs the shard).

    Runs one ``width=2`` block, projects the DFly2.1 logit correction, and feeds
    the resulting distribution to the reference acceptance rule.
    """
    if DFLY_SHARD is None or not DFLY_SHARD.is_file() or not str(EXL3_SNAPSHOT) or not EXL3_SNAPSHOT.is_dir():
        pytest.skip("Hy4.1-flash DFly shard or target snapshot is not present")
    weights = dfly_weights.load_dfly_weights(DFLY_SHARD)
    gen = torch.Generator().manual_seed(11)
    # Synthetic target embedding / lm_head (dequantised head is not needed for
    # shape/finiteness; use small random BF16 tables of the real geometry).
    g = weights.config
    embed = (torch.randn(120832, 3072, generator=gen) * 0.02).to(torch.bfloat16)
    lm_head = (torch.randn(120832, 3072, generator=gen) * 0.02).to(torch.bfloat16)

    ref = dfly.DFlyReference(weights, embed, lm_head)
    b, width, slot_count = 1, 2, 8
    anchor = torch.tensor([42], dtype=torch.int64)
    before = torch.tensor([4], dtype=torch.int64)
    target_hidden = torch.zeros((b, 3072), dtype=torch.bfloat16)
    # Top-2048 logical selection for all 5 anchor layers, sparse (6 valid + pads).
    logical = torch.full((b, 5, 2048), -1, dtype=torch.int64)
    for layer in range(5):
        logical[0, layer, :6] = torch.tensor([0, 1, 2, 3, 4, 5])
    page_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    # Target latent cache: [slots, 576] BF16 records, page 0 holds slots 0..127.
    target_kv = {layer: (torch.randn(slot_count * 128, 576, generator=gen) * 0.05).to(torch.bfloat16)
                 for layer in DFLY_TARGET_KV_LAYERS}
    block_hidden = ref.encode_block(
        anchor, before, target_hidden, width=width,
        target_indices=logical, page_tables=page_tables, target_kv=target_kv,
    )
    assert block_hidden.shape == (b, width, 3072)
    assert bool(torch.isfinite(block_hidden).all())
    step_logits = ref.logits(block_hidden, anchor)
    assert step_logits.shape == (b, width, 120832)
    # With sample_from_anchor, width=2 -> query_width must be >= 2; check finite logits.
    assert bool(torch.isfinite(step_logits).all())

    # Acceptance rule on the draft distribution vs a synthetic target distribution.
    draft_probs = torch.softmax(step_logits.float(), dim=-1)
    draft_tokens = draft_probs.argmax(dim=-1)
    target_probs = torch.softmax(torch.randn(b, width + 1, 120832, generator=gen), dim=-1)
    emitted, accepted = dfly.draft_acceptance(draft_probs, draft_tokens, target_probs, seed=1)
    assert emitted.shape == (b, width + 1) and bool(torch.isfinite(draft_probs).all())
    assert 0 <= int(accepted[0]) <= width
    assert int(accepted[0]) == int((emitted[0, :width] == draft_tokens[0]).sum())


def test_capture_plan_carries_draft_nodes_and_speculative_graphs_without_changing_default():
    config = _draft_config()
    plain = capture_plan.capture_plan(config, max_concurrency=4, prefill_chunk=4096)
    assert plain.draft_layers == ()
    assert "speculative" not in {graph["kind"] for graph in plain.graphs}
    assert all("speculation_enabled" not in graph for graph in plain.graphs)

    spec = SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=48, method="dfly2")
    plan = capture_plan.capture_plan(config, max_concurrency=4, prefill_chunk=4096, speculation=spec)
    assert len(plan.draft_layers) == 5
    assert [node.target_kv_layer for node in plan.draft_layers] == list(DFLY_TARGET_KV_LAYERS)
    assert all(node.heads == 32 and node.dense_mlp for node in plan.draft_layers)
    kinds = [graph["kind"] for graph in plan.graphs]
    assert kinds.count("speculative") > 0
    spec_rounds = [g for g in plan.graphs if g["kind"] == "speculative"]
    assert any(g["token_capacity"] == 1 and g["draft_tokens"] == 0 for g in spec_rounds)
    assert any(g["token_capacity"] == 6 and g["draft_tokens"] == 5 for g in spec_rounds)
    assert all(g["speculation_enabled"] for g in spec_rounds)
    # No speculation-enabled decode graphs: draft rounds replace them.
    assert not [g for g in plan.graphs if g["kind"] == "decode" and g["speculation_enabled"]]
    json.dumps(plan.to_dict())


def test_recipe_accepts_speculation_parameters():
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0],
                               root=RECIPE.parameters, defaults=RECIPE.parameters)
    # DFly2.1 is the declared default so the speculation CLI flags exist.
    assert RECIPE.parameters.speculation is not None
    assert RECIPE.parameters.speculation.method == "dfly2"
    RECIPE.parameters.speculation.validate(context)
    # --no-mtp clears it (text-only catalog).
    replace(RECIPE.parameters, speculation=None).validate(context)
    assert "dfly2" in RECIPE.speculative_methods
    method = RECIPE.speculative_methods["dfly2"]
    assert method.draft_bytes == 1_704_230_480
    assert method.ranks[1].state_row_bytes % 256 == 0
    # A wrong method or >7 drafts is rejected.
    from ignition.errors import UsageError

    with pytest.raises(UsageError, match="DFly2.1"):
        replace(RECIPE.parameters, speculation=SpeculationParameters(
            draft_tokens=3, method="dspark")).validate(context)
    with pytest.raises(UsageError, match="seven draft tokens"):
        replace(RECIPE.parameters, speculation=SpeculationParameters(
            draft_tokens=3, max_draft_tokens=8)).validate(context)


def test_prepared_dfly_matches_reference_on_small_geometry():
    """The prepared draft body + correction match ``dfly.DFlyReference`` on a small shape."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41.config import DFlyConfig, PAGE_TOKENS
    from hyperflare_recipes.recipes.hy41.dfly import DFlyGeometry
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights, PreparedDFly
    from hyperflare_recipes.recipes.hy41.dfly_weights import (
        DFlyConfidenceHeadWeights, DFlyLayerWeights, DFlyLogitCorrectionWeights,
        DFlyMTPFusionWeights, DFlyWeights,
    )

    gen = torch.Generator().manual_seed(0)
    hidden, vocab, q_rank, kv_rank, nope, rope, v_dim, heads, inter, rank, slots = (
        16, 32, 8, 8, 4, 64, 4, 2, 12, 4, 3)
    geom = DFlyGeometry(hidden=hidden, vocab=vocab, q_lora_rank=q_rank, kv_lora_rank=kv_rank,
                        qk_nope=nope, qk_rope=rope, v_dim=v_dim, heads=heads,
                        sm_scale=256 ** -0.5)

    def bf(*shape, scale=0.08):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    def make_layer():
        return DFlyLayerWeights(
            input_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            post_attn_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            q_a_norm=(torch.randn(q_rank, generator=gen) * 0.1 + 1).bfloat16(),
            kv_a_norm=(torch.randn(kv_rank, generator=gen) * 0.1 + 1).bfloat16(),
            post_proj_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            sink=torch.randn(heads, generator=gen) * 0.3,
            q_a_proj=bf(q_rank, hidden), q_b_proj=bf(heads * (nope + rope), q_rank),
            kv_a_proj_with_mqa=bf(kv_rank + rope, hidden), kv_b_proj=bf(heads * (nope + v_dim), kv_rank),
            linear_gate=bf(heads * v_dim, hidden), o_proj=bf(hidden, heads * v_dim),
            mlp_gate=bf(inter, hidden), mlp_up=bf(inter, hidden), mlp_down=bf(hidden, inter))

    layers_n, topk = 2, 8
    weights = DFlyWeights(
        config=DFlyConfig(layers=layers_n, intermediate_size=inter, mask_token_id=vocab - 1,
                          target_kv_layers=tuple(range(layers_n)),
                          target_index_layers=tuple(range(layers_n)), target_index_topk=topk),
        layers=tuple(make_layer() for _ in range(layers_n)),
        mtp_fusion=DFlyMTPFusionWeights(
            enorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            hnorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            eh_proj=bf(hidden, 2 * hidden), gate=torch.randn(hidden, generator=gen) * 0.1,
            gate1=torch.randn(hidden, generator=gen) * 0.1, gate2=torch.randn(hidden, generator=gen) * 0.1),
        logit_correction=DFlyLogitCorrectionWeights(
            hidden_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            embed_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            gate_proj=bf(inter, 2 * hidden), up_proj=bf(inter, 2 * hidden),
            down_proj=bf(rank, inter), out_proj=bf(vocab, rank),
            slot_scale=torch.randn(slots, generator=gen) * 0.1),
        confidence_head=DFlyConfidenceHeadWeights(weight=bf(1, hidden + rank), bias=torch.zeros(1)),
        final_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16())
    embed, lm_head = bf(vocab, hidden, scale=0.2), bf(vocab, hidden, scale=0.2)
    rec = kv_rank + rope
    latents = {i: (torch.randn(2 * PAGE_TOKENS, rec, generator=gen) * 0.05).bfloat16()
               for i in range(layers_n)}
    sel = torch.full((layers_n, topk), -1, dtype=torch.int64)
    for i in range(layers_n):
        sel[i, :5] = torch.tensor([0, 1, 2, 3, 4])

    class _Pool(SimpleNamespace):
        def draft_index(self, ordinal):
            return sel[ordinal]

    pool = _Pool(
        pages={f"layer{i}.latent_page": latents[i].view(torch.uint8).view(2, PAGE_TOKENS, rec * 2)
               for i in range(layers_n)},
        last_hidden=torch.randn(2, hidden, generator=gen).bfloat16())
    meta = SimpleNamespace(starts=torch.tensor([0], dtype=torch.int64), max_query_tokens=2,
                           state_rows=torch.tensor([0], dtype=torch.int64),
                           page_table=torch.tensor([[0, 1]], dtype=torch.int32))
    draft_weights = DFlyDraftWeights(config=SimpleNamespace(), draft=weights, embed_tokens=embed,
                                     lm_head=lm_head, last_hidden=pool.last_hidden,
                                     draft_index=sel, geometry=geom)
    prepared = PreparedDFly(draft_weights, metadata=meta, pool=pool, session=None)
    anchor = torch.tensor([3], dtype=torch.int64)
    before = torch.tensor([10], dtype=torch.int64)
    target_hidden = pool.last_hidden[0:1]
    got = prepared.encode_block(anchor, before, target_hidden=target_hidden,
                                target_indices=sel.view(1, layers_n, topk),
                                page_tables=meta.page_table)
    reference = dfly.DFlyReference(weights, embed, lm_head, geometry=geom)
    expected = reference.encode_block(
        anchor, before, target_hidden, width=2, target_indices=sel.view(1, layers_n, topk),
        page_tables=meta.page_table,
        target_kv={i: latents[i].to(torch.bfloat16) for i in range(layers_n)})
    assert got.shape == expected.shape == (1, 2, hidden)
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), expected.float().flatten(), dim=0)
    assert float(cos) > 0.9999
    assert (got.float() - expected.float()).abs().max().item() < 0.02
    got_logits = prepared.logits(got, anchor)
    expected_logits = reference.logits(expected, anchor)
    assert got_logits.shape == expected_logits.shape == (1, 2, vocab)
    assert (got_logits - expected_logits).abs().max().item() < 0.02


def test_prepared_dfly_uses_rotary_positions_for_block_rope():
    """With three-axis vision prompts the draft block RoPE base is the absolute
    rotary position (row anchor token's ``rotary_positions[:, 0]``), not the
    logical ``starts``; text-only metadata has no column and is unchanged."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41.config import DFlyConfig, PAGE_TOKENS
    from hyperflare_recipes.recipes.hy41.dfly import DFlyGeometry
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights, PreparedDFly
    from hyperflare_recipes.recipes.hy41.dfly_weights import (
        DFlyConfidenceHeadWeights, DFlyLayerWeights, DFlyLogitCorrectionWeights,
        DFlyMTPFusionWeights, DFlyWeights,
    )

    gen = torch.Generator().manual_seed(1)
    hidden, vocab, q_rank, kv_rank, nope, rope, v_dim, heads, inter, rank, slots = (
        16, 32, 8, 8, 4, 64, 4, 2, 12, 4, 3)
    geom = DFlyGeometry(hidden=hidden, vocab=vocab, q_lora_rank=q_rank, kv_lora_rank=kv_rank,
                        qk_nope=nope, qk_rope=rope, v_dim=v_dim, heads=heads,
                        sm_scale=256 ** -0.5)

    def bf(*shape, scale=0.08):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    def make_layer():
        return DFlyLayerWeights(
            input_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            post_attn_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            q_a_norm=(torch.randn(q_rank, generator=gen) * 0.1 + 1).bfloat16(),
            kv_a_norm=(torch.randn(kv_rank, generator=gen) * 0.1 + 1).bfloat16(),
            post_proj_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            sink=torch.randn(heads, generator=gen) * 0.3,
            q_a_proj=bf(q_rank, hidden), q_b_proj=bf(heads * (nope + rope), q_rank),
            kv_a_proj_with_mqa=bf(kv_rank + rope, hidden), kv_b_proj=bf(heads * (nope + v_dim), kv_rank),
            linear_gate=bf(heads * v_dim, hidden), o_proj=bf(hidden, heads * v_dim),
            mlp_gate=bf(inter, hidden), mlp_up=bf(inter, hidden), mlp_down=bf(hidden, inter))

    layers_n, topk, width = 2, 8, 2
    weights = DFlyWeights(
        config=DFlyConfig(layers=layers_n, intermediate_size=inter, mask_token_id=vocab - 1,
                          target_kv_layers=tuple(range(layers_n)),
                          target_index_layers=tuple(range(layers_n)), target_index_topk=topk),
        layers=tuple(make_layer() for _ in range(layers_n)),
        mtp_fusion=DFlyMTPFusionWeights(
            enorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            hnorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            eh_proj=bf(hidden, 2 * hidden), gate=torch.randn(hidden, generator=gen) * 0.1,
            gate1=torch.randn(hidden, generator=gen) * 0.1, gate2=torch.randn(hidden, generator=gen) * 0.1),
        logit_correction=DFlyLogitCorrectionWeights(
            hidden_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            embed_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            gate_proj=bf(inter, 2 * hidden), up_proj=bf(inter, 2 * hidden),
            down_proj=bf(rank, inter), out_proj=bf(vocab, rank),
            slot_scale=torch.randn(slots, generator=gen) * 0.1),
        confidence_head=DFlyConfidenceHeadWeights(weight=bf(1, hidden + rank), bias=torch.zeros(1)),
        final_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16())
    embed, lm_head = bf(vocab, hidden, scale=0.2), bf(vocab, hidden, scale=0.2)
    rec = kv_rank + rope
    latents = {i: (torch.randn(2 * PAGE_TOKENS, rec, generator=gen) * 0.05).bfloat16()
               for i in range(layers_n)}
    sel = torch.full((layers_n, topk), -1, dtype=torch.int64)
    for i in range(layers_n):
        sel[i, :5] = torch.tensor([0, 1, 2, 3, 4])

    class _Pool(SimpleNamespace):
        def draft_index(self, ordinal):
            # Per-continuation-row selection region: [rows, topk].
            return sel[ordinal].expand(2, topk)

    pool = _Pool(
        pages={f"layer{i}.latent_page": latents[i].view(torch.uint8).view(2, PAGE_TOKENS, rec * 2)
               for i in range(layers_n)},
        last_hidden=torch.randn(width, hidden, generator=gen).bfloat16())
    starts = torch.tensor([10, 20], dtype=torch.int64)
    page_table = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    draft_weights = DFlyDraftWeights(config=SimpleNamespace(), draft=weights, embed_tokens=embed,
                                     lm_head=lm_head, last_hidden=pool.last_hidden,
                                     draft_index=sel, geometry=geom)
    meta = SimpleNamespace(starts=starts, max_query_tokens=width,
                           state_rows=torch.tensor([0, 1], dtype=torch.int64),
                           page_table=page_table,
                           token_ids=torch.tensor([3, vocab - 1, 4, vocab - 1], dtype=torch.int64),
                           lengths=torch.tensor([width, width], dtype=torch.int32),
                           query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32),
                           rotary_positions=None)
    prepared = PreparedDFly(draft_weights, metadata=meta, pool=pool, session=None)
    meta.rotary_positions = None
    _, _, plain = prepared(meta)
    # A vision prompt advances the cursor: absolute = logical + 8 for both rows.
    meta.rotary_positions = (starts + 8)[:, None].expand(2, width).reshape(-1, 1).contiguous()
    _, _, absolute = prepared(meta)
    assert not torch.equal(plain["hidden"], absolute["hidden"])
    anchor = meta.token_ids.view(2, width)[:, 0]
    direct = prepared.encode_block(anchor, starts, target_hidden=pool.last_hidden,
                                   page_tables=page_table,
                                   active=meta.lengths > 0,
                                   state_rows=meta.state_rows,
                                   rope_base=starts + 8)
    assert torch.allclose(absolute["hidden"].view(2, width, hidden), direct, atol=1e-2)
    # The pure-torch reference honors the same rope_base contract: equal to its
    # default when the base is the logical starts, different when offset.
    reference = dfly.DFlyReference(weights, embed, lm_head, geometry=geom)
    target_kv = {i: latents[i].to(torch.bfloat16) for i in range(layers_n)}
    # History KV records are rotated at absolute positions, so the block's RoPE base
    # matters only when the reference attends target history (target_indices given).
    ref_indices = sel.view(1, layers_n, topk).expand(2, layers_n, topk).contiguous()
    expected_plain = reference.encode_block(
        anchor, starts, pool.last_hidden, width=width, target_indices=ref_indices,
        page_tables=page_table, active=meta.lengths > 0, rope_base=starts, target_kv=target_kv)
    expected_default = reference.encode_block(
        anchor, starts, pool.last_hidden, width=width, target_indices=ref_indices,
        page_tables=page_table, active=meta.lengths > 0, target_kv=target_kv)
    expected_shift = reference.encode_block(
        anchor, starts, pool.last_hidden, width=width, target_indices=ref_indices,
        page_tables=page_table, active=meta.lengths > 0, rope_base=starts + 8, target_kv=target_kv)
    assert torch.equal(expected_plain, expected_default)
    assert not torch.equal(expected_default, expected_shift)
    cos = torch.nn.functional.cosine_similarity(
        absolute["hidden"].view(2, width, hidden).float().flatten(),
        expected_shift.float().flatten(), dim=0)
    assert float(cos) > 0.999


def test_dfly_correction_recurrent_begin_step_round_trip():
    """``begin()``/``step()`` thread a slot tuple the parallel-draft loop can unpack.

    The proposal loop calls ``step(state, ...)`` for each draft depth and feeds the
    returned state back; a mismatched tuple shape only surfaced at GPU compile
    (dynamo: ``'int' object is not iterable``).
    """
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41.dfly import DFlyGeometry
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights, PreparedDFlyCorrection
    from hyperflare_recipes.recipes.hy41.dfly_weights import (
        DFlyConfidenceHeadWeights, DFlyLogitCorrectionWeights, DFlyWeights,
    )

    gen = torch.Generator().manual_seed(1)
    hidden, vocab, inter, rank, slots = 16, 32, 12, 4, 3
    geom = DFlyGeometry(hidden=hidden, vocab=vocab, q_lora_rank=8, kv_lora_rank=8,
                        qk_nope=4, qk_rope=64, v_dim=4, heads=2, sm_scale=256 ** -0.5)

    def bf(*shape):
        return (torch.randn(shape, generator=gen) * 0.08).to(torch.bfloat16)

    weights = DFlyWeights(
        config=SimpleNamespace(rms_norm_eps=1e-5), layers=(),
        mtp_fusion=None,
        logit_correction=DFlyLogitCorrectionWeights(
            hidden_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            embed_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            gate_proj=bf(inter, 2 * hidden), up_proj=bf(inter, 2 * hidden),
            down_proj=bf(rank, inter), out_proj=bf(vocab, rank),
            slot_scale=torch.randn(slots, generator=gen) * 0.1),
        confidence_head=DFlyConfidenceHeadWeights(weight=bf(1, hidden + rank), bias=torch.zeros(1)),
        final_norm=torch.ones(hidden, dtype=torch.bfloat16))
    embed, lm_head = bf(vocab, hidden), bf(vocab, hidden)
    bundle = DFlyDraftWeights(config=SimpleNamespace(), draft=weights, embed_tokens=embed,
                              lm_head=lm_head, last_hidden=torch.zeros(2, hidden, dtype=torch.bfloat16),
                              draft_index=torch.full((1, 8), -1, dtype=torch.int64), geometry=geom)
    correction = PreparedDFlyCorrection(bundle, tokens=2, session=None)
    hidden_rows = bf(2, hidden)
    previous = torch.tensor([3, 4], dtype=torch.int64)
    state = correction.begin(None)
    for depth in range(slots):
        state, logits = correction.step(state, previous, hidden_rows, None, None)
        assert logits.shape == (2, vocab)
        assert state == (depth + 1,)


def test_default_catalog_graphs_unchanged_without_speculation():
    """``draft_graphs`` is empty and the default capture plan carries no draft graphs."""
    plain = capture_plan.capture_plan(max_concurrency=4, prefill_chunk=4096)
    assert plain.draft_layers == ()
    assert all(graph["kind"] != "speculative" for graph in plain.graphs)
    assert capture_plan.draft_graphs(max_concurrency=4, speculation=None) == ()
    spec = SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=48, method="dfly2")
    draft_graphs = capture_plan.draft_graphs(max_concurrency=4, speculation=spec)
    assert draft_graphs and all(g["kind"] == "speculative" and g["draft_layers"] == 5 for g in draft_graphs)


def _small_dfly_weights(seed=0):
    """Small synthetic DFly weights/pool/metadata inputs for CPU CPU-oracle checks."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41.config import DFlyConfig, PAGE_TOKENS
    from hyperflare_recipes.recipes.hy41.dfly import DFlyGeometry
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights
    from hyperflare_recipes.recipes.hy41.dfly_weights import (
        DFlyConfidenceHeadWeights, DFlyLayerWeights, DFlyLogitCorrectionWeights,
        DFlyMTPFusionWeights, DFlyWeights,
    )

    gen = torch.Generator().manual_seed(seed)
    hidden, vocab, q_rank, kv_rank, nope, rope, v_dim, heads, inter, rank, slots = (
        16, 32, 8, 8, 4, 64, 4, 2, 12, 4, 3)
    geom = DFlyGeometry(hidden=hidden, vocab=vocab, q_lora_rank=q_rank, kv_lora_rank=kv_rank,
                        qk_nope=nope, qk_rope=rope, v_dim=v_dim, heads=heads,
                        sm_scale=256 ** -0.5)

    def bf(*shape, scale=0.08):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    def make_layer():
        return DFlyLayerWeights(
            input_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            post_attn_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            q_a_norm=(torch.randn(q_rank, generator=gen) * 0.1 + 1).bfloat16(),
            kv_a_norm=(torch.randn(kv_rank, generator=gen) * 0.1 + 1).bfloat16(),
            post_proj_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            sink=torch.randn(heads, generator=gen) * 0.3,
            q_a_proj=bf(q_rank, hidden), q_b_proj=bf(heads * (nope + rope), q_rank),
            kv_a_proj_with_mqa=bf(kv_rank + rope, hidden), kv_b_proj=bf(heads * (nope + v_dim), kv_rank),
            linear_gate=bf(heads * v_dim, hidden), o_proj=bf(hidden, heads * v_dim),
            mlp_gate=bf(inter, hidden), mlp_up=bf(inter, hidden), mlp_down=bf(hidden, inter))

    layers_n, topk = 2, 8
    weights = DFlyWeights(
        config=DFlyConfig(layers=layers_n, intermediate_size=inter, mask_token_id=vocab - 1,
                          target_kv_layers=tuple(range(layers_n)),
                          target_index_layers=tuple(range(layers_n)), target_index_topk=topk),
        layers=tuple(make_layer() for _ in range(layers_n)),
        mtp_fusion=DFlyMTPFusionWeights(
            enorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            hnorm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            eh_proj=bf(hidden, 2 * hidden), gate=torch.randn(hidden, generator=gen) * 0.1,
            gate1=torch.randn(hidden, generator=gen) * 0.1, gate2=torch.randn(hidden, generator=gen) * 0.1),
        logit_correction=DFlyLogitCorrectionWeights(
            hidden_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            embed_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16(),
            gate_proj=bf(inter, 2 * hidden), up_proj=bf(inter, 2 * hidden),
            down_proj=bf(rank, inter), out_proj=bf(vocab, rank),
            slot_scale=torch.randn(slots, generator=gen) * 0.1),
        confidence_head=DFlyConfidenceHeadWeights(weight=bf(1, hidden + rank), bias=torch.zeros(1)),
        final_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1).bfloat16())
    embed, lm_head = bf(vocab, hidden, scale=0.2), bf(vocab, hidden, scale=0.2)
    rec = kv_rank + rope
    latents = {i: (torch.randn(2 * PAGE_TOKENS, rec, generator=gen) * 0.05).bfloat16()
               for i in range(layers_n)}
    sel = torch.full((layers_n, topk), -1, dtype=torch.int64)
    for i in range(layers_n):
        sel[i, :5] = torch.tensor([0, 1, 2, 3, 4])

    class _Pool(SimpleNamespace):
        def draft_index(self, ordinal):
            return sel[ordinal].expand(2, topk)

    pool = _Pool(
        pages={f"layer{i}.latent_page": latents[i].view(torch.uint8).view(2, PAGE_TOKENS, rec * 2)
               for i in range(layers_n)},
        last_hidden=torch.randn(2, hidden, generator=gen).bfloat16())
    draft_weights = DFlyDraftWeights(config=SimpleNamespace(), draft=weights, embed_tokens=embed,
                                     lm_head=lm_head, last_hidden=pool.last_hidden,
                                     draft_index=sel, geometry=geom)
    return draft_weights, pool, hidden, vocab


def test_dfly_call_indexes_compacted_metadata_by_query_start_loc():
    """``PreparedDFly.__call__`` reads anchor/rope from ``query_start_loc``, not ``view(b, w)``.

    ``Metadata.pack`` compacts active lanes from token offset 0 and pads
    inactive lanes at the tail, so with ``active=[False, True]`` row 1's anchor
    sits at ``token_ids[query_start_loc[1]]``. The active lane's draft output
    must match the equivalent b=1 single-active-lane call.
    """
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.hy41.dfly_gpu import PreparedDFly, draft_block_positions

    draft_weights, pool, hidden, vocab = _small_dfly_weights()
    width = 2
    mask = vocab - 1
    # Row 0 inactive (length 0), row 1 active (length 2, anchor token 3).
    starts = torch.tensor([5, 7], dtype=torch.int64)
    lengths = torch.tensor([0, 2], dtype=torch.int32)
    state_rows = torch.tensor([0, 1], dtype=torch.int64)
    pages = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    tokens = torch.tensor([[11, 12], [3, mask]], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    rotary_offset = torch.tensor([100, 8], dtype=torch.int64)
    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=4, sample_count=4, max_query_tokens=width,
        rotary_offset=rotary_offset)
    assert packed.query_start_loc.tolist() == [0, 0, 2]
    assert packed.token_ids.tolist()[:2] == [3, mask]

    active, anchors, rope_base = draft_block_positions(packed, batch=2, width=width)
    assert active.tolist() == [False, True]
    assert anchors.tolist() == [0, 3]
    assert rope_base.tolist() == [5, 15]

    prepared = PreparedDFly(draft_weights, metadata=packed, pool=pool, session=None)
    _, _, batched = prepared(packed)

    single_starts = torch.tensor([7], dtype=torch.int64)
    single_lengths = torch.tensor([2], dtype=torch.int32)
    single_states = torch.tensor([1], dtype=torch.int64)
    single_pages = torch.tensor([[0, 1]], dtype=torch.int32)
    single_tokens = torch.tensor([[3, mask]], dtype=torch.int64)
    single_live = torch.tensor([1], dtype=torch.int32)
    single = Metadata.pack(
        single_starts, single_lengths, single_states, single_pages, single_tokens, single_live,
        token_capacity=2, sample_count=2, max_query_tokens=width,
        rotary_offset=torch.tensor([8], dtype=torch.int64))
    single_prepared = PreparedDFly(draft_weights, metadata=single, pool=pool, session=None)
    _, _, alone = single_prepared(single)

    got = batched["hidden"].view(2, width, hidden)[1]
    expected = alone["hidden"].view(1, width, hidden)[0]
    assert torch.allclose(got, expected, atol=1e-2)


def test_prepared_dfly_uses_host_row_gather_for_host_embedded_embedding():
    """A ``--host-embedding`` table routes both draft call sites through ``HostRowGather``."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.host_embedding import HostRowGather
    from hyperflare_recipes.recipes.hy41 import byte_levers as B
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights, PreparedDFly

    plain_weights, pool, hidden, vocab = _small_dfly_weights(seed=3)
    tagged_embed = B.mark_host_embedded(plain_weights.embed_tokens.clone())
    assert B.is_host_embedded(tagged_embed)
    host_weights = DFlyDraftWeights(
        config=plain_weights.config, draft=plain_weights.draft, embed_tokens=tagged_embed,
        lm_head=plain_weights.lm_head, last_hidden=plain_weights.last_hidden,
        draft_index=plain_weights.draft_index, geometry=plain_weights.geometry)

    meta = SimpleNamespace(starts=torch.tensor([0], dtype=torch.int64), max_query_tokens=2,
                           state_rows=torch.tensor([0], dtype=torch.int64),
                           page_table=torch.tensor([[0, 1]], dtype=torch.int32))
    plain = PreparedDFly(plain_weights, metadata=meta, pool=pool, session=None)
    host = PreparedDFly(host_weights, metadata=meta, pool=pool, session=None)
    assert plain.block_embedding is None and plain.correction.host_embedding is None
    assert isinstance(host.block_embedding, HostRowGather)
    assert isinstance(host.correction.host_embedding, HostRowGather)
    assert host.block_embedding.noise_token == plain_weights.draft.config.mask_token_id

    layers_n = plain_weights.draft.config.layers
    target_indices = torch.stack([pool.draft_index(i)[0] for i in range(layers_n)]).view(
        1, layers_n, -1)
    anchor = torch.tensor([3], dtype=torch.int64)
    before = torch.tensor([10], dtype=torch.int64)
    target_hidden = pool.last_hidden[0:1]
    kwargs = dict(target_hidden=target_hidden, target_indices=target_indices,
                  page_tables=meta.page_table)
    hidden_plain = plain.encode_block(anchor, before, **kwargs)
    hidden_host = host.encode_block(anchor, before, **kwargs)
    assert torch.equal(hidden_host, hidden_plain)

    block_hidden = torch.randn((1, 2, hidden), generator=torch.Generator().manual_seed(5))
    block_hidden = block_hidden.to(torch.bfloat16)
    assert torch.equal(host.logits(block_hidden, anchor), plain.logits(block_hidden, anchor))


def test_no_mtp_graph_suffix_only_when_mtp_declared():
    """``-no-mtp`` graph suffix appears only when MTP is declared and the mode disables it."""
    from hyperflare_recipes.recipes.hy41 import bootstrap

    assert bootstrap.graph_suffix(mtp=False, enabled=None) == ""
    assert bootstrap.graph_suffix(mtp=False, enabled=False) == ""
    assert bootstrap.graph_suffix(mtp=True, enabled=True) == ""
    assert bootstrap.graph_suffix(mtp=True, enabled=False) == "-no-mtp"
    assert bootstrap.graph_suffix(mtp=True, enabled=None) == ""

    # Text-only catalog (no speculation): no graph gets the suffix.
    plain = capture_plan.graph_catalog_signatures(max_concurrency=4, prefill_chunk=4096)
    assert all("-no-mtp" not in graph["name"] for graph in plain)

    # Speculation with no-mtp graphs: names match the bootstrap suffix rule.
    spec = SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=48,
                                 method="dfly2", mtp_only=False)
    catalog = capture_plan.graph_catalog_signatures(max_concurrency=4, prefill_chunk=4096,
                                                    speculation=spec)
    by_enabled = {}
    for graph in catalog:
        if "speculation_enabled" in graph and graph["speculation_enabled"] is not None:
            by_enabled.setdefault(graph["speculation_enabled"], []).append(graph["name"])
    assert by_enabled[True] and by_enabled[False]
    assert all(not name.endswith("-no-mtp") for name in by_enabled[True])
    assert all(name.endswith("-no-mtp") for name in by_enabled[False])
    assert all(name.endswith(bootstrap.graph_suffix(True, False)) for name in by_enabled[False])
