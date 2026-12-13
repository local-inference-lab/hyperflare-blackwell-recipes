# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Qwen3.8/Qwen4 --language-model-only separable vision and padded-vocabulary bounds."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.components.completion import MAX_TOP_LOGPROBS
from ignition.errors import CapacityError, UsageError
from ignition.parameters import MixedPrefillParameters, VisionParameters

from hyperflare_recipes.components.prompt_logprobs import PromptOutputs, PreparedPromptReduction
from ignition.registry import ResolvedModel
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import expected_tensors
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    _GRAPH_BYTES,
    _GRAPH_BYTES_QWEN4_35B,
    _VISION_FEATURES,
    _VISION_INPUT_BYTES,
    _VISION_TOWER_BYTES_QWEN38,
    _VISION_TOWER_BYTES_QWEN4_35B,
)
from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def _cuda_test_enabled() -> bool:
    import os

    return os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


@pytest.mark.parametrize(
    ("recipe", "alias", "geometry", "graph_table", "tower_bytes"),
    [
        (RECIPE, "qwen3.8-flash", QWEN38_GEOMETRY, _GRAPH_BYTES, _VISION_TOWER_BYTES_QWEN38),
        (QWEN4_35B_RECIPE, "qwen4-35b-a3b", QWEN4_35B_GEOMETRY, _GRAPH_BYTES_QWEN4_35B, _VISION_TOWER_BYTES_QWEN4_35B),
    ],
)
def test_qwen_language_model_only_cli_planning_and_relief(recipe, alias, geometry, graph_table, tower_bytes):
    import math

    dtype_bytes = {"U8": 1, "F8_E4M3": 1, "U16": 2, "BF16": 2, "U32": 4, "F32": 4, "I64": 8}
    schema_tower_bytes = sum(
        math.prod(shape) * dtype_bytes[dtype]
        for name, dtype, shape in expected_tensors(geometry=geometry)
        if name.startswith("model.visual.")
    )
    assert tower_bytes == schema_tower_bytes
    assert recipe.parameters.vision.separable_encoder is True
    assert geometry.valid_vocab_size == 248077

    model = ResolvedModel(recipe, recipe.checkpoints[0], None)
    args_default = parse_args(["export", alias], recipes=recipes())
    resolved_default = preparation.resolve_parameters(model, args_default)
    assert resolved_default.vision.language_model_only is False
    assert resolved_default.vision.effective_image_concurrency(resolved_default.max_concurrency) == 4

    args_lmo = parse_args(["export", alias, "--language-model-only"], recipes=recipes())
    resolved_lmo = preparation.resolve_parameters(model, args_lmo)
    assert resolved_lmo.vision.language_model_only is True
    assert resolved_lmo.vision.effective_image_concurrency(resolved_lmo.max_concurrency) == 0

    args_conflict = parse_args(
        ["export", alias, "--language-model-only", "--image-concurrency", "2"], recipes=recipes()
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        preparation.resolve_parameters(model, args_conflict)

    slot_bytes = _VISION_FEATURES * geometry.vision_out_hidden_size * 2
    expected_graph_saving_tp1 = _VISION_INPUT_BYTES + 4 * slot_bytes
    expected_total_lmo_saving = tower_bytes + _VISION_INPUT_BYTES + 4 * slot_bytes

    for world_size in (1, 2, 4):
        gpus = tuple(
            planning.Gpu(idx, "GB10", f"GPU-{idx}", 192 << 30, 190 << 30, (12, 1))
            for idx in range(world_size)
        )
        selected = tuple(range(world_size))
        plan_default = planning.plan(
            recipe, recipe.checkpoints[0], gpus, selected=selected, parameters=resolved_default, reserve_bytes=0
        )
        plan_lmo = planning.plan(
            recipe, recipe.checkpoints[0], gpus, selected=selected, parameters=resolved_lmo, reserve_bytes=0
        )
        if world_size == 1:
            assert plan_default.costs.graph_bytes == graph_table[1]
            assert plan_default.costs.graph_bytes - plan_lmo.costs.graph_bytes == expected_graph_saving_tp1
            assert plan_default.weights_bytes - plan_lmo.weights_bytes == tower_bytes
        assert plan_default.fixed_bytes - plan_lmo.fixed_bytes == expected_total_lmo_saving
        assert (plan_lmo.language_model_only, plan_lmo.image_concurrency, plan_lmo.max_images) == (True, 0, 0)

    gpu = planning.Gpu(0, "GB10", "GPU-test", 192 << 30, 190 << 30, (12, 1))
    plan_default = planning.plan(
        recipe, recipe.checkpoints[0], (gpu,), selected=(0,), parameters=resolved_default, reserve_bytes=0
    )
    plan_lmo = planning.plan(
        recipe, recipe.checkpoints[0], (gpu,), selected=(0,), parameters=resolved_lmo, reserve_bytes=0
    )

    # A GPU sized tightly between language-model-only and 4-slot vision surfaces --language-model-only relief.
    need_default = (
        plan_default.fixed_bytes
        + plan_default.minimum_pages * plan_default.costs.page_bytes
        + plan_default.headroom_bytes
    )
    need_lmo = (
        plan_lmo.fixed_bytes + plan_lmo.minimum_pages * plan_lmo.costs.page_bytes + plan_lmo.headroom_bytes
    )
    tight_gpu = planning.Gpu(0, "GB10", "GPU-tight", 192 << 30, (need_default + need_lmo) // 2, (12, 1))
    with pytest.raises(CapacityError, match="--language-model-only"):
        planning.plan(
            recipe, recipe.checkpoints[0], (tight_gpu,), selected=(0,), parameters=resolved_default, reserve_bytes=0
        )


def test_qwen_language_model_only_weight_selection_identity_and_native_contract():
    from tests.preparation.test_native_recipe_contract import _recipe_metadata

    fake_manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="hdr",
        metadata_sha256={"config.json": "cfg"},
        tensors={
            "model.language_model.embed_tokens.weight": SimpleNamespace(component="decoder_other", nbytes=1024),
            "model.visual.patch_embed.proj.weight": SimpleNamespace(component="vision", nbytes=2048),
            "mtp.layers.40.norm.weight": SimpleNamespace(component="mtp", nbytes=512),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": SimpleNamespace(
                component="ple_tables", nbytes=4096
            ),
        },
    )
    loader_vis = object.__new__(QwenWeightLoader)
    loader_vis.manifest = fake_manifest
    loader_vis.prefixes = None
    loader_vis.language_model_only = False
    assert loader_vis._selected_names() == {
        "model.language_model.embed_tokens.weight",
        "model.visual.patch_embed.proj.weight",
    }

    loader_lmo = object.__new__(QwenWeightLoader)
    loader_lmo.manifest = fake_manifest
    loader_lmo.prefixes = None
    loader_lmo.language_model_only = True
    assert loader_lmo._selected_names() == {"model.language_model.embed_tokens.weight"}

    cfg_vis = PreparationConfig(geometry=QWEN4_35B_GEOMETRY, parameters=QWEN4_35B_RECIPE.parameters)
    cfg_lmo = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=replace(
            QWEN4_35B_RECIPE.parameters,
            vision=VisionParameters(separable_encoder=True, language_model_only=True),
        ),
    )
    cfg_zero_img = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=replace(
            QWEN4_35B_RECIPE.parameters,
            vision=VisionParameters(separable_encoder=True, image_concurrency=0),
        ),
    )
    assert _identity(fake_manifest, 1, config=cfg_vis) != _identity(fake_manifest, 1, config=cfg_lmo)
    assert _identity(fake_manifest, 1, config=cfg_zero_img) == _identity(fake_manifest, 1, config=cfg_lmo)

    params_lmo = replace(
        RECIPE.parameters,
        mixed_prefill=MixedPrefillParameters(enabled=True),
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    config, contract, manifest = _recipe_metadata("qwen38", config_options=dict(parameters=params_lmo))
    assert config.image_concurrency == 0
    assert contract["vision"] == dict(
        feature_slots=0, patch_features=0, features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[]
    )
    assert contract["frontend"]["position_dimensions"] == 0
    assert not contract["frontend"].get("image_preparation")
    assert all(graph["kind"] != "vision" for graph in manifest["graphs"])
    for graph in contract["graphs"]:
        sources = {inp["source"] for inp in graph["inputs"]}
        assert not (sources & {qwen38_contract.p.PROMPT_POSITION, qwen38_contract.p.IMAGE_FEATURE_INDEX})


def test_qwen_language_model_only_passes_native_contract_validator():
    from tests.preparation.test_native_recipe_contract import _recipe_metadata, _require_contract_validator

    params_lmo = replace(
        RECIPE.parameters,
        mixed_prefill=MixedPrefillParameters(enabled=True),
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    _, contract, manifest = _recipe_metadata("qwen38", config_options=dict(parameters=params_lmo))
    _require_contract_validator()(manifest, json.dumps(contract))


@pytest.mark.skipif(not _cuda_test_enabled(), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_decoder_state_text_only_prefill_computes_1d_mrope_without_prefill_positions():
    device = torch.device("cuda:0")
    inputs = DecoderInputs.allocate(device, context=256, tokens=16, capacity=4, vision=False)
    assert inputs.prefill_positions is None
    assert inputs.vision_token_indices is None
    assert inputs.vision_feature_slot is None
    assert not ({"prefill_positions", "vision_token_indices", "vision_feature_slot"} & set(inputs.buffers()))

    requests = DeviceRequestState.allocate(device, capacity=4)
    pool = HybridStatePool.allocate(8, device, speculative_tokens=0, world_size=1, geometry=QWEN4_35B_GEOMETRY)
    requests.admit(0, RequestAdmission(generation=1, seed=42, max_new_tokens=8), [10, 11, 12, 13, 14], consumed_tokens=2)
    inputs.request_state_rows[0, 0] = 1
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 1
    inputs.live_rows[0] = 1
    inputs.query_lengths[0] = 3
    inputs.token_ids[:3].copy_(torch.tensor([12, 13, 14], dtype=torch.int64, device=device))
    inputs.page_tables[0, 0] = 0
    inputs.sample_enabled[0] = 1

    state = PreparedDecoderState(inputs, requests, pool, tokens=16, rows=1, mode="prefill", maintain_draft_state=False)
    state.prepare_hidden(
        torch.zeros((16, QWEN4_35B_GEOMETRY.hidden_size), dtype=torch.bfloat16, device=device),
        torch.zeros((1, QWEN4_35B_GEOMETRY.hidden_size), dtype=torch.bfloat16, device=device),
    )
    state.functional()
    rt = state.begin_runtime()
    expected_pos = torch.tensor([2, 3, 4], dtype=torch.int64, device=device)
    assert torch.equal(rt.qsa.query_positions[:3], expected_pos)
    assert torch.equal(rt.qsa.rope_positions[:3], expected_pos[:, None].expand(3, 3))

    # Even when vision buffers exist, decode-mode metadata does not bind prefill_positions.
    vis_inputs = DecoderInputs.allocate(device, context=256, tokens=16, capacity=4, vision=True)
    assert vis_inputs.prefill_positions is not None
    dec_state = PreparedDecoderState(vis_inputs, requests, pool, tokens=4, rows=4, mode="decode", maintain_draft_state=False)
    dec_state.functional(dynamic_inputs=True)
    assert "input.prefill_positions" not in dec_state._runtime_metadata[-1].values()


@pytest.mark.skipif(not _cuda_test_enabled(), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_prompt_reduction_masks_padded_vocabulary_candidates_while_keeping_full_log_softmax():
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    vocab, valid_vocab, rows = 2048, 1805, 4
    torch.manual_seed(1234)
    logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device=device)
    # Spike padded rows >= valid_vocab so an unbounded top-K would emit untokenizable IDs >= 1805.
    logits[:, valid_vocab : valid_vocab + 8] = 64.0

    outputs = PromptOutputs(rows, device)
    outputs.targets.copy_(torch.tensor([17, 42, 1804, 1805], dtype=torch.int32, device=device))
    frame = torch.zeros(1, dtype=torch.int32, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint="test-plp-valid", workload_schema="plp", numerical_policy="default", autotune_effort="off"
    ) as session:
        red = PreparedPromptReduction(
            logits, outputs.targets, outputs.values, frame,
            start=0, vocabulary=vocab, valid_vocabulary=valid_vocab,
            offset=0, runtime=None, session=session, coordinator=None, name="plp",
        ).functional(session=session)
        red(logits)

    ref_lse = torch.logsumexp(logits.float(), dim=-1)
    vals = outputs.values[0]
    for r in range(3):
        tgt = int(outputs.targets[r].item())
        got_lp = vals[r, 1].view(torch.float32).item()
        exp_lp = (logits[r, tgt].float() - ref_lse[r]).item()
        assert abs(got_lp - exp_lp) < 1e-4
        top_ids = vals[r, 3 : 3 + 2 * MAX_TOP_LOGPROBS : 2].tolist()
        assert all(0 <= tid < valid_vocab for tid in top_ids), top_ids
        # Rank counts only valid tokens (< valid_vocab) strictly exceeding chosen logprob.
        valid_lps = logits[r, :valid_vocab].float() - ref_lse[r]
        exp_rank = 1 + int((valid_lps > got_lp).sum().item())
        assert int(vals[r, 2].item()) == exp_rank
    # Out-of-valid-vocabulary target (1805 == valid_vocab) is marked invalid (-1, NaN).
    assert int(vals[3, 0].item()) == -1
    assert torch.isnan(vals[3, 1].view(torch.float32))


@pytest.mark.skipif(not _cuda_test_enabled(), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_fused_selector_draft_walk_masks_padded_ids_above_valid_vocabulary():
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.draft_sampling import (
        PreparedDraftBlockBroadcast,
        can_fused_selector_draft_walk,
        can_prepare_fused_selector_walk,
        fused_selector_draft_walk,
    )
    from ignition.components.sampling import DeviceRequestState as BaseState, RUNNING

    device = torch.device("cuda:0")
    batch, depth, vocab, valid_vocab, support, rank_dim = 2, 4, 128, 100, 8, 32
    gen = torch.Generator(device=device).manual_seed(2026)
    weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, device=device, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, device=device, dtype=torch.bfloat16),
        "projection": torch.randn((rank_dim, 64), generator=gen, device=device, dtype=torch.bfloat16),
    }
    selector = object.__new__(PreparedCandidateSelector)
    selector.weights = weights
    selector.top_k = support
    selector.post_softcap = None
    selector.valid_vocabulary = valid_vocab

    state = BaseState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(1)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    state.top_k.fill_(1)
    assert can_prepare_fused_selector_walk(selector, batch, depth, state)

    features = torch.zeros((batch, depth, rank_dim), dtype=torch.bfloat16, device=device)
    unary = torch.full((batch, depth, support), -10.0, dtype=torch.float32, device=device)
    # Place high-scoring padded IDs (>= valid_vocab) alongside a deterministic best valid ID (valid_vocab - 1).
    ids = torch.randint(0, valid_vocab - 1, (batch, depth, support), generator=gen, device=device, dtype=torch.int64)
    ids[:, :, 0] = valid_vocab + 5
    unary[:, :, 0] = 50.0
    ids[:, :, 1] = valid_vocab - 1
    unary[:, :, 1] = 25.0

    initial_pred = torch.tensor([3, 7], dtype=torch.int64, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = torch.tensor([111, 222], dtype=torch.int64, device=device)
    base_offset = torch.zeros(batch, dtype=torch.int64, device=device)
    active = torch.ones(batch, dtype=torch.bool, device=device)
    limits = torch.full((batch,), depth + 1, dtype=torch.int32, device=device)

    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    valid = torch.zeros((batch, depth), dtype=torch.bool, device=device)
    block = PreparedDraftBlockBroadcast(
        (), drafts, None, valid, torch.zeros(batch, dtype=torch.int64, device=device),
        runtime=None, session=None, coordinator=None, name="compact.vv",
        write_dense=False, support_width=support, compact=True,
    )
    bstate = block.begin(device, drafts=drafts, valid=valid)
    assert can_fused_selector_draft_walk(
        weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, bstate,
        active=active, limits=limits, compact=True, valid_vocabulary=valid_vocab,
    )
    fused_selector_draft_walk(
        weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, bstate,
        active=active, limits=limits, compact=True, valid_vocabulary=valid_vocab,
    )
    torch.cuda.synchronize()
    assert bool(bstate["valid"].all())
    assert bool((bstate["sampled"] == valid_vocab - 1).all())
    assert bool((bstate["support_ids"] < valid_vocab).all())
