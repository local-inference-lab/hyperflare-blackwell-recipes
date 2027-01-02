# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash captured-forward plan, contract, and token budget (CPU only)."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from ignition.preparation import contract as c
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.recipes.hy41 import budget, capture_plan, contract, pool
from hyperflare_recipes.recipes.hy41.config import (
    INDEX_KPOOL,
    PAGE_TOKENS,
    SPARSE_LAYER_IDS,
    ModelConfig,
    page_bytes,
    state_row_bytes,
)
from hyperflare_recipes.recipes.hy41.recipe import RECIPE

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
GIB = 1 << 30


def _config() -> ModelConfig:
    return ModelConfig.from_dict(json.loads(FIXTURE.read_text()))


def test_capture_plan_registers_42_layer_nodes():
    plan = capture_plan.capture_plan(max_concurrency=4, prefill_chunk=4096)
    assert plan.layer_count == 42 and plan.page_tokens == PAGE_TOKENS
    sparse = {n.index for n in plan.layers if n.attention == "sparse"}
    assert sparse == set(SPARSE_LAYER_IDS)
    assert {n.index for n in plan.layers if n.heads == 32} == sparse
    assert {n.index for n in plan.layers if n.heads == 64} == set(range(42)) - sparse
    assert {n.index for n in plan.layers if n.dense_mlp} == {0}
    assert {n.index for n in plan.layers if n.has_engram} == {1, 11, 21, 31}
    assert all(n.register_name == f"layer{n.index}" for n in plan.layers)
    assert all(n.has_indexer is (n.index in sparse) for n in plan.layers)
    # Every layer carries the two pre-only iHC nodes; all components are verified.
    roles = {n.index: [component.role for component in n.components] for n in plan.layers}
    assert all("attention_ihc" in roles[i] and "ffn_ihc" in roles[i] for i in range(42))
    assert roles[0] == ["attention_ihc", "attention", "indexer", "ffn_ihc", "mlp"]
    assert roles[2] == ["attention_ihc", "attention", "ffn_ihc", "latent_moe"]
    assert roles[1][0] == "engram"
    assert plan.ready_layers == tuple(range(42))
    assert plan.missing_kernels == ()
    # Serializable to plain dicts/JSON for the catalog-only report.
    json.dumps(plan.to_dict())


def test_capture_plan_graph_catalog_covers_serving_modes():
    plan = capture_plan.capture_plan(max_concurrency=4, prefill_chunk=4096)
    kinds = [graph["kind"] for graph in plan.graphs]
    assert set(kinds) == {"prefill", "terminal_prefill", "decode", "resume", "init", "restore", "snapshot"}
    assert "speculative" not in kinds and "scored_prefill" not in kinds
    # 4096 chunk -> 6 prefill capacities; the 5 above 256 split into terminal pairs.
    prefills = [g for g in plan.graphs if g["kind"] in ("prefill", "terminal_prefill")]
    assert sum(1 for g in prefills if g["kind"] == "prefill") == 6
    assert sum(1 for g in prefills if g["kind"] == "terminal_prefill") == 5
    decode = sorted(g["batch_capacity"] for g in plan.graphs if g["kind"] == "decode")
    assert decode == [1, 2, 4]
    with_scored = capture_plan.capture_plan(max_concurrency=4, prefill_chunk=4096, prompt_logprobs=True)
    scored = [g for g in with_scored.graphs if g["kind"] == "scored_prefill"]
    assert len(scored) == 4 and all(g["rows"] == 1 for g in scored)
    with pytest.raises(ValueError, match="multiple of 64"):
        capture_plan.capture_plan(prefill_chunk=100)


def test_contract_declares_hy41_pages_and_hy_frontend():
    config = _config()
    pool_obj = pool.ContinuationPool.allocate(config, 5, 4, "cpu")
    fields = tuple(c.text_inputs("decode"))
    buffers = {
        "request_state_rows": torch.zeros((4, 8), dtype=torch.int64),
        "row_slot_ids": torch.zeros(4, dtype=torch.int32),
        "row_generations": torch.zeros(4, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "page_tables": torch.zeros((4, 8), dtype=torch.int64),
        "draft_page_tables": torch.zeros((4, 8), dtype=torch.int64),
        "sampling_grammar_mask": torch.zeros((4, (contract.VOCABULARY + 31) // 32), dtype=torch.int32),
        "sample_enabled": torch.ones(4, dtype=torch.int32),
        "query_lengths": torch.zeros(4, dtype=torch.int32),
        "request_pending_token": torch.zeros(4, dtype=torch.int64),
        "state_pool": pool_obj.backing,
        "memory_capacity": pool_obj.memory_capacity,
    }
    buffers.update(pool_obj.pages)
    signatures = {"decode1": GraphSignature("decode", 1, 1, fields)}
    result = contract.prepare(signatures, buffers, pool_obj)
    assert result["version"] == 3
    assert result["vocabulary"] == 120_832 and result["cache"]["page_tokens"] == PAGE_TOKENS
    assert result["frontend"]["assistant_marker"] == "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
    assert result["frontend"]["reasoning"]["open"] == "<think:opensource>"
    from ignition.preparation import runtime_core_pb2 as p

    assert result["frontend"]["tools"]["kind"] == p.GLM_ARGUMENT_TAGS
    assert result["frontend"]["tools"]["open"] == "<tool_call:opensource>"
    assert result["frontend"]["tools"]["close"] == "</tool_call:opensource>"
    regions = result["cache"]["regions"]
    assert len(regions) == 1 + 24  # continuation + 12 latent + 12 index pages
    assert regions[0]["kind"] == 5 and regions[0]["storage"]["nbytes"] == state_row_bytes()
    page_names = {r["storage"]["buffer"] for r in regions[1:]}
    assert "cache.layer0.latent_page" in page_names and "cache.layer0.index_page" in page_names
    assert "cache.layer2.latent_page" not in page_names
    assert result["graphs"][0]["kind"] == 5  # DECODE
    assert result["graphs"][0]["state"][0]["view"]["buffer"] == "state_pool"


def test_token_budget_single_card_and_host_spill():
    # 95.59 GiB free: 7,438 pages = 952,064 tokens fit; 1M needs 754 pages (1.31 GiB) on host.
    full = 97887 << 20  # reported total bytes of the RTX PRO 6000 Blackwell Max-Q
    b = budget.token_budget(full, concurrency=1)
    # Default includes the DFly2.1 draft (1,704,230,480 B).
    assert b.weights_bytes == 85_044_788_100
    assert b.graph_bytes == 4 << 30
    assert b.page_bytes == page_bytes() == 1_867_776
    assert b.page_tokens == PAGE_TOKENS
    assert b.needed_pages == 8192
    assert b.device_pages == 6473 and b.device_tokens == 828_544
    assert b.host_spill_pages == 1719 and b.host_spill_bytes == 1719 * page_bytes()
    assert b.fixed_bytes + b.device_pages_bytes <= full
    assert b.fixed_bytes + b.needed_pages * page_bytes() > full
    assert b.fits
    # Concurrency 4 reserves five execution rows instead of two.
    c4 = budget.token_budget(int(95.5 * GIB), concurrency=4)
    assert c4.live_bytes > b.live_bytes
    assert c4.device_pages == 6230 and c4.device_tokens == 797_440
    assert c4.host_spill_pages == 1962
    # With the DFly2.1 draft resident, 99 GiB free fits the full 1M context without spill.
    roomy = budget.token_budget(99 * GIB, concurrency=1)
    assert roomy.host_spill_pages == 0 and roomy.device_tokens == 1_048_576
    with pytest.raises(ValueError, match="multiple of 128"):
        budget.token_budget(full, context=1_000_001)
    with pytest.raises(ValueError, match="nonnegative"):
        budget.token_budget(-1)


def test_catalog_only_flag_and_prepare_without_gpu(tmp_path):
    from ignition import planning
    from ignition.cli import parse_args
    from ignition.cli.preparation import resolve_parameters
    from hyperflare_recipes.recipes import recipes, resolve

    args = parse_args(["export", "hy4.1-flash-exl3", "--catalog-only"], recipes=recipes())
    model = resolve("hy4.1-flash-exl3")
    params = resolve_parameters(model, args)
    assert params.catalog_only is True
    gpu = planning.Gpu(0, "RTX PRO 6000 Blackwell", "GPU-0", 96 * GIB, 95 * GIB, (12, 0))
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=params)
    # A catalog-only plan can be prepared with no CUDA device and no core storage.
    snapshot = Path("/ai2/models/llm/Hy4.1-flash-EXL3-4.0bpw")
    if not (snapshot / "model.safetensors.index.json").is_file():
        pytest.skip("Hy4.1-flash EXL3 snapshot is not present")
    result = RECIPE.prepare(snapshot, plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert result["catalog_only"] is True
    assert result["shards"] == 11 and result["tensors"] == 255_354
    # The catalog size follows ignition's prefill_capacities(); derive it rather
    # than hardcoding (pinned 2048-chunk C=4 catalog is 24 graphs, newer is 26).
    from hyperflare_recipes.recipes.hy41.capture_plan import graph_catalog_signatures
    expected = len(graph_catalog_signatures(
        max_concurrency=params.max_concurrency, prefill_chunk=2048,
        prompt_logprobs=bool(getattr(params.prompt_logprobs, "enabled", False)),
        speculation=params.speculation,
        vision=bool(params.vision is not None and not params.vision.language_model_only)))
    assert len(result["layers"]) == 42 and len(result["graphs"]) == expected
    assert result["missing_kernels"] == [] and result["ready_layers"] == list(range(42))


def test_speculative_graph_records_are_unique_and_match_bootstrap_shapes():
    from hyperflare_recipes.recipes.hy41 import bootstrap

    for concurrency in (1, 4, 8):
        params = replace(RECIPE.parameters, max_concurrency=concurrency)
        config = bootstrap.PreparationConfig(parameters=params)
        expected = {f"speculative{batch}x{width}"
                    for batch, width, _ in config.speculative_round_shapes}
        plan = capture_plan.capture_plan(
            max_concurrency=concurrency, prefill_chunk=params.prefill_chunk,
            speculation=params.speculation)
        all_names = [graph["name"] for graph in plan.graphs]
        assert len(all_names) == len(set(all_names))
        speculative_names = [graph["name"] for graph in plan.graphs
                             if graph["kind"] == "speculative"]
        assert len(speculative_names) == len(set(speculative_names))
        assert set(speculative_names) == expected
        drafts = capture_plan.draft_graphs(
            max_concurrency=concurrency, speculation=params.speculation)
        assert len(drafts) == len(expected)
        assert len({graph["name"] for graph in drafts}) == len(expected)


def test_planning_accepts_dfly21_speculation_and_charges_draft_bytes():
    from ignition import planning
    from ignition.parameters import SpeculationParameters

    gpu = planning.Gpu(0, "RTX PRO 6000 Blackwell", "GPU-0", 96 * GIB, 95 * GIB, (12, 0))
    plain = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,),
                         parameters=replace(RECIPE.parameters, max_concurrency=1, speculation=None),
                         reserve_bytes=0)
    planned = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,),
                           parameters=replace(RECIPE.parameters, max_concurrency=1), reserve_bytes=0)
    assert planned.speculation is not None and planned.speculation.method == "dfly2"
    assert planned.costs.state_row_bytes > plain.costs.state_row_bytes


def test_inspect_snapshot_matches_declared_bytes_and_budget(tmp_path):
    from hyperflare_recipes.recipes.hy41 import inspect

    snapshot = Path("/ai2/models/llm/Hy4.1-flash-EXL3-4.0bpw")
    if not (snapshot / "model.safetensors.index.json").is_file():
        pytest.skip("Hy4.1-flash EXL3 snapshot is not present")
    report = inspect.inspect_snapshot(snapshot, free_bytes=97887 << 20, concurrency=1)
    assert report["estimator_matches_declared"] is True
    assert report["estimator_device_bytes"] == report["checkpoint_device_bytes"] == 83_340_557_620
    breakdown = report["estimator_breakdown"]
    assert sum(v for k, v in breakdown.items() if k != "engram_table_bytes_host_ram") == 83_340_557_620
    assert breakdown["routed_experts_bytes"] == 74_289_512_448
    assert breakdown["expert_scale_bytes"] == 580_386_816
    assert breakdown["engram_table_bytes_host_ram"] == 33_000_320_800
    budget = report["budget"]
    assert budget["needed_pages"] == 8192
    assert budget["device_pages"] == 6473 and budget["device_tokens"] == 828_544
    assert budget["host_spill_pages"] == 1719
    assert budget["host_spill_bytes"] == 1719 * page_bytes()
    assert budget["host_spill_bytes"] / (1 << 30) < 3.0
    assert report["capture_plan"]["layers"] == 42
    assert report["capture_plan"]["missing_kernels"] == []
    # CLI entry point emits the same JSON.
    import contextlib, io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert inspect.main(["--snapshot", str(snapshot), "--concurrency", "1"]) == 0
    assert json.loads(buffer.getvalue())["estimator_matches_declared"] is True


def test_full_plan_contract_passes_native_export_validation():
    """The 26-graph capture plan and Hy pages pass heliopause's serving-contract validator."""
    from ignition.preparation.core_proto import serving
    from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend
    from ignition.preparation.runtime_core_pb2 import ModelIndex

    snapshot = Path("/ai2/models/llm/Hy4.1-flash-EXL3-4.0bpw")
    if not (snapshot / "tokenizer.json").is_file():
        pytest.skip("Hy4.1-flash snapshot is not present")
    config = _config()
    plan = capture_plan.capture_plan(max_concurrency=4, prefill_chunk=4096)
    pool_obj = pool.ContinuationPool.allocate(config, 5, 4, "cpu")
    buffers = dict(pool_obj.pages)
    buffers.update(state_pool=pool_obj.backing, memory_capacity=pool_obj.memory_capacity)
    signatures = {
        f"graph{position:02d}-{g['kind']}-{g['batch_capacity']}x{g['token_capacity']}": GraphSignature(
            g["kind"], g["batch_capacity"], g["token_capacity"],
            tuple(c.text_inputs(g["kind"])))
        for position, g in enumerate(plan.graphs)
    }
    model_contract = contract.prepare(signatures, buffers, pool_obj, rows=1)
    assert len(model_contract["graphs"]) == 26
    frontend = prepare_frontend(snapshot, eos_token_ids=[120025], prompt_encoder=PromptEncoder.PROMPT_JINJA)
    index = ModelIndex()
    serving(index, {
        "identity": "00" * 32, "model_id": "Hy4.1-flash",
        "max_sequence_tokens": 1_048_576, "prefill_chunk_size": 4096,
        "pages": 4, "state_rows": 5, "snapshots": 0, "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "sampling_defaults": {"seed": 0, "temperature": 0.9, "top_p": 1.0, "top_k": -1,
                              "min_p": 0.0, "repetition_penalty": 1.0,
                              "presence_penalty": 0.0, "frequency_penalty": 0.0},
        "assets": frontend_assets(snapshot, prompt_encoder=PromptEncoder.PROMPT_JINJA),
        "model_contract": model_contract,
    })
    assert len(index.contract.model_contract.graphs) == 26
    assert index.frontend.eos_token_ids == [120025]
    assert index.frontend.prompt_encoder == PromptEncoder.PROMPT_JINJA.value
