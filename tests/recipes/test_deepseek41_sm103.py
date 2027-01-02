# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 preparation admits complete explicit placements and counts physical copies."""

from dataclasses import replace
import json
import struct
import subprocess
import sys

import pytest

from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _collective_runtimes
from hyperflare_recipes.recipes.deepseek41.sm103 import DynamicExpertMoverConfig, SM103Config
from .test_deepseek41_pool import config
from .test_deepseek41_csf_config import configuration


@pytest.fixture
def model():
    base = config()
    return replace(base, text={**base.text, "n_routed_experts": 384, "moe_intermediate_size": 2304,
        "num_nextn_predict_layers": 3, "dspark_block_size": 8, "dspark_noise_token_id": 1,
        "dspark_target_layer_ids": [2, 10, 20], "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3,
        "vocab_size": 129280, "compress_ratios": base.text["compress_ratios"] + [0, 0, 0]})


@pytest.fixture
def options():
    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40))
    placements += tuple((f"mtp.{i}.ffn", draft) for i in range(3))
    return SM103Config(placements)


def test_physical_accounting_includes_duplicate_host_and_hbm_copies(model, options):
    options.validate_model(model, dspark=True)
    per_expert = 3 * 5120 * 2304 * 17 // 32
    assert options.expert_bytes(model, dspark=True) == {
        "host": 40 * 224 * per_expert, "hbm": (40 * 256 + 3 * 128) * per_expert}
    assert options.placements[0][1].physical_rows == 480
    assert options.to_dict()["placements"]["layers.0.ffn"]["hbm"] == list(range(256))


def test_grammar_rows_use_the_captured_speculative_catalog(options, tmp_path):
    from hyperflare_recipes.components.grammar_delivery import recipe_max_packed_rows

    defaults = PreparationConfig().parameters
    spec = replace(defaults.speculation, draft_tokens=7, max_draft_tokens=7, token_capacity=32, graph_budget=28)
    params = replace(defaults, max_concurrency=16, speculation=spec)
    config = PreparationConfig(parameters=params)
    assert len(config.packed_speculative_shapes) == 28
    assert recipe_max_packed_rows(config.request_capacity, config) == 32
    assert config.packed_speculative_depth_shapes == ()

    # The same budget cannot cover every draft depth on SM103.
    with pytest.raises(ValueError, match="speculative graph budget"):
        sm103 = PreparationConfig(devices=(0,), sm103=options, kernel_cache=tmp_path, parameters=params)
        recipe_max_packed_rows(sm103.request_capacity, sm103)


@pytest.mark.parametrize("mutation", ["missing_target", "missing_draft", "wrong_count", "extra_draft"])
def test_incomplete_or_mismatched_model_coverage_fails_before_allocation(model, options, mutation):
    entries = dict(options.placements)
    if mutation == "missing_target":
        del entries["layers.0.ffn"]
    elif mutation == "missing_draft":
        del entries["mtp.0.ffn"]
    elif mutation == "wrong_count":
        entries["layers.0.ffn"] = ExpertPlacement(383, (), tuple(range(383)))
    with pytest.raises(ValueError, match="every enabled"):
        replace(options, placements=tuple(entries.items())).validate_model(model, dspark=mutation != "extra_draft")


def test_tp1_requires_explicit_local_sm103_configuration(options, tmp_path):
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    default_params = PreparationConfig().parameters
    with pytest.raises(ValueError, match="distinct GPUs"):
        PreparationConfig(devices=(0,))
    with pytest.raises(ValueError, match="explicit placement"):
        PreparationConfig(devices=(0,), sm103=options)
    with pytest.raises(ValueError, match="distinct GPUs"):
        PreparationConfig(devices=(0, 1, 2, 3), sm103=options, kernel_cache=tmp_path)
    with pytest.raises(ValueError, match="one local GPU"):
        PreparationConfig(devices=(0,), hosts=("gracie",), sm103=options, kernel_cache=tmp_path)
    csf_params = replace(default_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"))
    with pytest.raises(ValueError, match="expanded native expert scales"):
        PreparationConfig(devices=(0,), sm103=options, kernel_cache=tmp_path, parameters=csf_params)
    configuration = PreparationConfig(devices=(0,), sm103=options, kernel_cache=tmp_path)
    assert configuration.draft_tokens == 5
    assert _collective_runtimes(configuration, None, None, coordinator=None,
        core_storage=None, verification_samples=configuration.decode_tokens) == (None,) * 5


@pytest.mark.parametrize("experts,host,hbm", [(4, (0, 1), (2,)), (4, (0, 1), (1, 2, 4)),
    (4, (0, 0, 1), (2, 3)), (4, (), (0, 1, 2, True)), (4, (0, 1, 2, 3), ())])
def test_invalid_physical_expert_rows_are_rejected(experts, host, hbm):
    with pytest.raises(ValueError, match="complete canonical coverage"):
        ExpertPlacement(experts, host, hbm)


@pytest.fixture
def snapshot(tmp_path, configuration):
    """Small synthetic payloads exercise header accounting, not model execution."""
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(configuration))
    tensors = {
        "layers.0.attn.wq.weight": ("F8_E4M3", 1024),
        "layers.0.attn.wq.scale": ("U8", 32),
        "layers.0.ffn.experts.0.w1.weight": ("U8", 16),
        "layers.0.engram.embed.weight": ("U8", 32),
        "mtp.0.attn.wkv.weight": ("F8_E4M3", 1024),
    }
    offset, header = 0, {}
    for name, (dtype, size) in tensors.items():
        header[name] = dict(dtype=dtype, shape=[size], data_offsets=[offset, offset + size])
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
    return path


@pytest.mark.parametrize("staging", [None, PrefillExpertStaging(1024, 8)])
def test_configuration_roundtrip_preserves_row_order(options, tmp_path, staging):
    options = replace(options, prefill_staging=staging)
    value = options.to_dict()
    path = tmp_path / "sm103.json"
    path.write_text(json.dumps(value))
    assert SM103Config.load(path) == options


def test_staging_capacity_and_host_demand_are_admitted_explicitly(options, model, tmp_path):
    options = replace(options, prefill_staging=PrefillExpertStaging(1024, 8))
    default_params = PreparationConfig().parameters
    with pytest.raises(ValueError, match="threshold exceeds"):
        PreparationConfig(
            devices=(0,), sm103=options, kernel_cache=tmp_path,
            parameters=replace(default_params, prefill_chunk=256),
        )
    assert PreparationConfig(
        devices=(0,), sm103=options, kernel_cache=tmp_path,
        parameters=replace(default_params, prefill_chunk=8192),
    ).sm103.prefill_staging == options.prefill_staging
    with pytest.raises(ValueError, match="cold-demand threshold"):
        replace(options, prefill_staging=PrefillExpertStaging(1024, 385)).staging_bytes(model)


@pytest.mark.parametrize("staging", [True, {}, {"min_rows": 1024},
    {"min_rows": 1024, "min_cold_experts": 8, "unknown": 1},
    {"min_rows": True, "min_cold_experts": 8}, {"min_rows": 1024, "min_cold_experts": 0}])
def test_staging_json_rejects_incomplete_or_invalid_settings(options, tmp_path, staging):
    path = tmp_path / "sm103.json"
    path.write_text(json.dumps({**options.to_dict(), "prefill_staging": staging}))
    with pytest.raises(ValueError):
        SM103Config.load(path)


def test_single_rank_recipe_passes_placement_without_starting_peers(options, snapshot, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ignition import planning
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, usage
    from ignition.declaration import RankUsage
    from ignition.preparation import rank_group

    recipe, checkpoint = options.planning_inputs(RECIPE, RECIPE.checkpoints[0], snapshot, dspark=True)
    gpu = planning.Gpu(0, "GB300", "GPU-test", 256 << 30, 250 << 30, (10, 3))
    base_plan = planning.plan(
        recipe, checkpoint, (gpu,), selected=(0,),
        parameters=replace(recipe.parameters, max_concurrency=1, prefill_chunk=256, reserve_bytes=0),
    )
    if "sm103" in planning.Plan.__dataclass_fields__:
        plan = replace(base_plan, sm103=options)
    else:
        class _SM103Plan:
            def __init__(self, inner, sm103):
                self._inner = inner
                self.sm103 = sm103

            def __getattr__(self, name):
                return getattr(self._inner, name)

        plan = _SM103Plan(base_plan, options)
    prepared = SimpleNamespace(memory_report=dict(pages=64, free_device_bytes=1 << 30))
    storage = object()
    calls = []

    def prepare_rank(path, config, *, rank, group, progress, core_storage):
        calls.append((path, config, rank, group, core_storage))
        return prepared

    monkeypatch.setattr(bootstrap, "prepare_rank", prepare_rank)
    monkeypatch.setattr(rank_group, "prepare_group", lambda *a, **kw: pytest.fail("TP1 started peer orchestration"))
    assert recipe.prepare(snapshot, plan, compile_forwards=True, kernel_cache=tmp_path,
                          progress=None, core_storage=storage) is prepared
    assert len(calls) == 1
    path, config, rank, group, owner = calls[0]
    assert path == snapshot and rank == 0 and group is None and owner is storage
    assert config.sm103 == options and config.devices == (0,) and config.dspark
    assert usage(prepared) == (RankUsage(64, 1 << 30),)
    peers = SimpleNamespace(memory_report={"ranks": [prepared.memory_report] * 3})
    assert usage(peers) == (RankUsage(64, 1 << 30),) * 3


@pytest.mark.parametrize("change", ["version", "unknown", "bool_cluster", "duplicate", "incomplete"])
def test_invalid_json_configuration_is_rejected(options, tmp_path, change):
    value = options.to_dict()
    if change == "version":
        value["version"] = True
    elif change == "unknown":
        value["ignored"] = 1
    elif change == "bool_cluster":
        value["host_lane_clusters"] = True
    elif change == "incomplete":
        value["placements"]["layers.0.ffn"]["host"] = []
    text = json.dumps(value)
    if change == "duplicate":
        text = '{"version": 1, ' + text[1:]
    path = tmp_path / "sm103.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        SM103Config.load(path)


@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("staging", [False, True])
def test_planning_counts_native_experts_and_physical_cache_layout(options, snapshot, drafting, staging):
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.sm103 import _reference_cache_costs
    from ignition.parameters import ParameterContext

    if not drafting:
        options = replace(options, placements=options.placements[:40])
    if staging:
        options = replace(options, prefill_staging=PrefillExpertStaging())
    recipe, checkpoint = options.planning_inputs(RECIPE, RECIPE.checkpoints[0], snapshot, dspark=drafting)
    model = ModelConfig.load(snapshot)
    tier = options.expert_bytes(model, dspark=drafting)
    # FP8 projections reserve expanded scales and round up to allocation alignment.
    assert checkpoint.device_bytes == tier["hbm"] + 1536 + 512 + (1536 + 1056 if drafting else 0)
    assert checkpoint.mapped_host_bytes == tier["host"]
    assert checkpoint.expansion_bytes == 0
    assert not checkpoint.scale_compressed_device_bytes
    costs = recipe.ranks[1] if drafting else recipe.plain_ranks[1]
    width = RECIPE.parameters.speculation.max_draft_tokens + 1 if drafting else 1
    expected_row, expected_page = _reference_cache_costs(model, verification_width=width, dspark=drafting)
    assert costs.state_row_bytes == expected_row
    assert costs.page_bytes == expected_page
    assert costs.graph_bytes == (8 << 30) + (3 * 224 * 18_800_640 if staging else 0)
    # Explicit SM103 placement must not mutate ordinary recipe costs or non-offload TP admission.
    assert RECIPE.ranks[1] != costs
    assert 1 not in RECIPE.parameters.filter_world_sizes(tuple(RECIPE.ranks), ParameterContext())


@pytest.mark.parametrize("staging", [False, True])
def test_sm103_planning_inputs_do_not_import_torch(options, snapshot, tmp_path, staging):
    if staging:
        options = replace(options, prefill_staging=PrefillExpertStaging(min_rows=256))
    path = tmp_path / "sm103.json"
    path.write_text(json.dumps(options.to_dict()))
    # A separate process checks the planning boundary before CUDA or torch setup.
    script = '''
from dataclasses import replace
import sys
from pathlib import Path
from ignition import planning
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config
snapshot, placement = map(Path, sys.argv[1:])
loaded = SM103Config.load(placement)
recipe, checkpoint = loaded.planning_inputs(RECIPE, RECIPE.checkpoints[0], snapshot, dspark=True)
gpus = (planning.Gpu(0, "RTX", "GPU-rtx", 96 << 30, 95 << 30, (12, 0)),
        planning.Gpu(1, "GB300", "GPU-gb300", 256 << 30, 250 << 30, (10, 3)))
plan = planning.plan(recipe, checkpoint, gpus, selected=(1,),
                     parameters=replace(recipe.parameters, max_concurrency=1, prefill_chunk=256, reserve_bytes=0))
assert tuple(g.index for g in plan.gpus) == (1,)
assert plan.speculation == RECIPE.parameters.speculation
assert plan.parameters.expert_scale_compression.encoding is None
assert "torch" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", script, str(snapshot), str(path)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_reference_execution_configuration_and_planning_costs(options, snapshot, tmp_path):
    from ignition import planning
    from ignition.components.capacity import request_capacity
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.sm103 import _reference_cache_costs
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    reference = SM103Config(options.placements, host_lane_clusters=4, execution="reference", context=262144)
    path = tmp_path / "sm103-reference.json"
    path.write_text(json.dumps(reference.to_dict()))
    assert SM103Config.load(path) == reference
    assert "flashmla_library" not in reference.to_dict()
    staged_reference = replace(reference, prefill_staging=PrefillExpertStaging(1024, 8))
    staged_path = tmp_path / "sm103-reference-staged.json"
    staged_path.write_text(json.dumps(staged_reference.to_dict()))
    assert SM103Config.load(staged_path) == staged_reference
    assert staged_reference.to_dict()["prefill_staging"] == {"min_rows": 1024, "min_cold_experts": 8}
    with pytest.raises(ValueError, match="must be 'reference'"):
        SM103Config(options.placements, execution="hybrid")
    hybrid_path = tmp_path / "sm103-hybrid.json"
    hybrid_path.write_text(json.dumps({**reference.to_dict(), "flashmla_library": "libflashmla.so"}))
    with pytest.raises(ValueError, match="do not match reference execution"):
        SM103Config.load(hybrid_path)
    with pytest.raises(ValueError, match="128-aligned"):
        SM103Config(options.placements, execution="reference", context=300)

    recipe, checkpoint = reference.planning_inputs(RECIPE, RECIPE.checkpoints[0], snapshot,
                                                   dspark=True, draft_tokens=7)
    model = ModelConfig.load(snapshot)
    expected_spec, expected_page = _reference_cache_costs(model, verification_width=8, dspark=True)
    expected_plain, _ = _reference_cache_costs(model, verification_width=1, dspark=False)
    assert recipe.ranks[1].state_row_bytes == expected_spec == 3_311_616
    assert recipe.plain_ranks[1].state_row_bytes == expected_plain == 2_855_424
    assert recipe.ranks[1].page_bytes == expected_page == 113_920
    assert recipe.verification_rows == 0
    assert recipe.context == 262144
    default_params = PreparationConfig().parameters
    spec7 = replace(default_params.speculation, draft_tokens=7, max_draft_tokens=7, graph_budget=12)
    tp_cfg = PreparationConfig(parameters=replace(default_params, max_concurrency=8, speculation=spec7))
    assert len(tp_cfg.packed_speculative_shapes) == 12
    sm103_cfg = PreparationConfig(
        devices=(0,), sm103=reference, kernel_cache=tmp_path,
        parameters=replace(default_params, max_concurrency=8, speculation=replace(spec7, graph_budget=48)),
    )
    assert len(sm103_cfg.packed_speculative_depth_shapes) == 48
    gpu = planning.Gpu(0, "GB300", "GPU-gb300", 256 << 30, 250 << 30, (10, 3))
    plan = planning.plan(
        recipe, checkpoint, (gpu,), selected=(0,),
        parameters=replace(recipe.parameters, max_concurrency=16, prefill_chunk=8192, reserve_bytes=0),
    )
    assert plan.live_rows == 1 + request_capacity(16)
    assert plan.context == 262144


def test_reference_sm103_admits_quantized_draft_and_markov_heads(options, tmp_path):
    from hyperflare_recipes.parameters import DraftQuantizationParameters

    reference = SM103Config(options.placements, host_lane_clusters=4, execution="reference", context=262144)
    default_params = PreparationConfig().parameters
    for draft_q in (None, "nvfp4", "mxfp8"):
        for markov_q in (None, "fp8"):
            dq = DraftQuantizationParameters(
                draft_head_quantization=draft_q,
                markov_head_quantization=markov_q,
                draft_head_choices=default_params.draft_quantization.draft_head_choices,
                draft_body_choices=default_params.draft_quantization.draft_body_choices,
                markov_head_choices=default_params.draft_quantization.markov_head_choices,
            )
            cfg = PreparationConfig(
                devices=(0,), sm103=reference, kernel_cache=tmp_path,
                parameters=replace(default_params, draft_quantization=dq),
            )
            assert cfg.draft_head_quantization == draft_q
            assert cfg.markov_head_quantization == markov_q
    bad_markov = replace(
        default_params,
        draft_quantization=DraftQuantizationParameters(
            markov_head_quantization="nvfp4",
            draft_head_choices=default_params.draft_quantization.draft_head_choices,
            draft_body_choices=default_params.draft_quantization.draft_body_choices,
            markov_head_choices=default_params.draft_quantization.markov_head_choices,
        ),
    )
    with pytest.raises(ValueError, match="Markov head quantization"):
        PreparationConfig(devices=(0,), sm103=reference, kernel_cache=tmp_path, parameters=bad_markov)
    with pytest.raises(ValueError, match="vocabulary-parallel"):
        PreparationConfig(
            devices=(0,), sm103=reference, kernel_cache=tmp_path,
            parameters=replace(default_params, vocabulary_parallel_sampling=True),
        )


def test_contract_prepare_reads_reference_pool_geometry_ratios():
    from types import SimpleNamespace
    import torch
    from ignition.components.state import StateLayout
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.deepseek41 import contract

    layout = StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),))
    page_l2 = torch.zeros((2, 64, 1, 288), dtype=torch.uint8)
    page_l20 = torch.zeros((2, 128, 1, 288), dtype=torch.uint8)
    layers = [SimpleNamespace(ratio=0)] * 21
    layers[2] = SimpleNamespace(ratio=2)
    layers[20] = SimpleNamespace(ratio=1)
    pool = SimpleNamespace(
        pages={"layer2.compressed_kv": page_l2, "layer20.compressed_kv": page_l20},
        geometry=SimpleNamespace(layers=tuple(layers)),
        layout=layout,
    )
    buffers = {"cache.layer2.compressed_kv": page_l2, "cache.layer20.compressed_kv": page_l20}
    signatures = {"decode1": GraphSignature("decode", 1, 1, ("request_state_rows",), speculation_enabled=False)}
    result = contract.prepare(signatures, buffers, pool, page_tokens=128, draft_lag=None)
    assert result["version"] == 3
    by_buffer = {r["storage"]["buffer"]: r["tokens_per_record"] for r in result["cache"]["regions"]}
    assert by_buffer["cache.layer2.compressed_kv"] == 2
    assert by_buffer["cache.layer20.compressed_kv"] == 1


def test_merge_image_features_concatenates_valid_groups_and_zeroes_padding():
    import torch
    from hyperflare_recipes.components.deepseek_vision import merge_image_features

    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    indices = torch.tensor([[0, 2, -1], [1, -1, 0]], dtype=torch.int32)
    merged = merge_image_features(features, indices)
    expected = torch.tensor([
        [1.0, 5.0, 0.0, 2.0, 6.0, 0.0],
        [3.0, 0.0, 1.0, 4.0, 0.0, 2.0],
    ])
    assert torch.equal(merged, expected)


def test_engram_head_partitioning_enforces_64gb_shard_limit():
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41.reference_engram import (
        MAX_ENGRAM_PLANE_BYTES, ReferenceEngramDelivery, _partition_head_spans,
    )

    assert MAX_ENGRAM_PLANE_BYTES <= 64_000_000_000

    # Synthetic 24-head 98.31 GB table splits into two balanced 12-head spans <= 60 GB.
    primes = tuple(16_000_000 + 2 * i + 1 for i in range(24))
    offsets = []
    cur = 0
    for p in primes:
        offsets.append(cur)
        cur += p
    groups = _partition_head_spans(
        tuple(offsets), primes, cur, row_bytes=256, max_plane_bytes=MAX_ENGRAM_PLANE_BYTES
    )
    assert groups == ((0, 12), (12, 24))
    for start_h, end_h in groups:
        part_rows = sum(primes[start_h:end_h])
        assert part_rows * 256 <= MAX_ENGRAM_PLANE_BYTES < 64_000_000_000

    # Small tables remain unsplit unless max_plane_bytes is explicitly lowered.
    small_primes = (101, 103, 107, 109)
    small_offsets = (0, 101, 204, 311)
    small_total = sum(small_primes)
    assert _partition_head_spans(small_offsets, small_primes, small_total, row_bytes=256,
                                 max_plane_bytes=MAX_ENGRAM_PLANE_BYTES) == ((0, 4),)
    assert _partition_head_spans(small_offsets, small_primes, small_total, row_bytes=256,
                                 max_plane_bytes=60_000) == ((0, 2), (2, 4))

    snapshot_env = os.environ.get("FLARE_DEEPSEEK41_CSF_SNAPSHOT")
    if snapshot_env and Path(snapshot_env).is_dir():
        from deepinfer.hugging_face.config import model_config_from_dict
        from ignition.preparation.checkpoint import inspect_indexed_checkpoint
        from ignition.preparation.runtime_core import FileSource
        from hyperflare_recipes.recipes.deepseek41.reference_engram import _EngramPartition

        snap_path = Path(snapshot_env)
        raw = json.loads((snap_path / "config.json").read_text())
        raw["quantization_config"] = dict(
            quant_method="fp8", expert_dtype="fp4", activation_scheme="dynamic",
            weight_block_size=[32, 32], scale_fmt="ue8m0",
        )
        gpt = model_config_from_dict(raw, hf_dir=snap_path).gpt
        meta = ReferenceEngramDelivery.export_hash_metadata(gpt)
        assert set(meta["table_hashes"]) == set(gpt.engram.engram_layer_ids)

        manifest = inspect_indexed_checkpoint(snap_path)
        sources = {}
        layer_partitions = {}
        all_parts = []
        used_wire_layers = set()
        for layer_id in gpt.engram.engram_layer_ids:
            w_rec = manifest.tensors[f"layers.{layer_id}.engram.embed.weight"]
            s_rec = manifest.tensors[f"layers.{layer_id}.engram.embed.scale"]
            assert w_rec.nbytes > 64_000_000_000  # Raw unsplit table is 98.31 GB.
            rows = w_rec.shape[0]
            w_src = FileSource(snap_path / w_rec.shard, w_rec.offset, w_rec.nbytes)
            s_src = FileSource(snap_path / s_rec.shard, s_rec.offset, s_rec.nbytes)
            sources[layer_id] = (w_src, s_src)
            h_meta = meta["table_hashes"][layer_id]
            groups_real = _partition_head_spans(
                tuple(h_meta["offsets"]), tuple(h_meta["primes"]), rows,
                row_bytes=256, max_plane_bytes=MAX_ENGRAM_PLANE_BYTES,
            )
            assert groups_real == ((0, 12), (12, 24))
            parts = []
            for p_idx, (hs, he) in enumerate(groups_real):
                r_start = int(h_meta["offsets"][hs])
                r_cnt = (rows if he == 24 else int(h_meta["offsets"][he])) - r_start
                wl = int(layer_id) if p_idx == 0 else int(layer_id) + 1000 + p_idx
                used_wire_layers.add(wl)
                part = _EngramPartition(
                    key=f"{layer_id}_p{p_idx}", tag=f"{layer_id}_p{p_idx}",
                    layer=int(layer_id), wire_layer=wl, interval=len(all_parts),
                    head_start=hs, head_end=he, row_start=r_start, rows=r_cnt,
                    weight_source=FileSource(w_src.path, w_src.offset + r_start * 256, r_cnt * 256),
                    scale_source=FileSource(s_src.path, s_src.offset + r_start * 8, r_cnt * 8),
                )
                parts.append(part)
                all_parts.append(part)
            layer_partitions[layer_id] = tuple(parts)

        delivery_cpu = object.__new__(ReferenceEngramDelivery)
        delivery_cpu.sources = sources
        delivery_cpu.vocabulary = gpt.engram.tokenizer_vocab_size
        delivery_cpu.heads = 24
        delivery_cpu.width = 256
        delivery_cpu.token_map = meta["token_map"]
        delivery_cpu.pad_token_id = meta["pad_token_id"]
        delivery_cpu.compressed_vocabulary = meta["compressed_vocabulary"]
        delivery_cpu.table_hashes = meta["table_hashes"]
        delivery_cpu._partitions = tuple(all_parts)
        delivery_cpu._layer_partitions = layer_partitions

        exported = delivery_cpu.export_metadata()
        assert delivery_cpu.num_tables == 4
        assert len(exported["tables"]) == 4
        for idx, tbl in enumerate(exported["tables"]):
            w_span = tbl["weights"][0]
            s_span = tbl["scales"][0]
            assert w_span["nbytes"] <= MAX_ENGRAM_PLANE_BYTES < 64_000_000_000
            assert s_span["nbytes"] < 2_000_000_000
            if idx % 2 == 0:
                assert tbl["hash"]["offsets"][0] == 0
                assert tbl["hash"]["primes"][12:] == [2] * 12
                assert tbl["hash"]["offsets"][12:] == [0] * 12
            else:
                assert tbl["hash"]["offsets"][12] == 0
                assert tbl["hash"]["primes"][:12] == [2] * 12
                assert tbl["hash"]["offsets"][:12] == [0] * 12


def test_delivered_fp8_projection_split_validation_contracts():
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.components.delivered_fp8_projection import (
        DeliveredFP8Projection, DeliveredFP8Rows, DeliveredFP8SplitRows,
    )

    proj = object.__new__(DeliveredFP8Projection)
    torch.nn.Module.__init__(proj)
    proj.register_buffer("weight", torch.zeros((256, 512), dtype=torch.float8_e4m3fn))
    proj.register_buffer("weight_scales", torch.ones((256, 4), dtype=torch.int32))
    proj.events = (111, 222)
    proj.intervals = (0, 1)
    proj.timings = SimpleNamespace(
        timestamps=torch.zeros((1, 6), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )

    valid = torch.ones((4,), dtype=torch.bool)
    p0_rows = DeliveredFP8Rows(
        torch.zeros((4, 256), dtype=torch.float8_e4m3fn),
        torch.ones((4, 8), dtype=torch.uint8),
        valid,
        torch.zeros((4, 2), dtype=torch.int64),
        torch.zeros((9,), dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="DeliveredFP8SplitRows"):
        proj(p0_rows)

    bad_count = DeliveredFP8SplitRows(
        (p0_rows.values,), (p0_rows.scale_bytes,), valid, (p0_rows.hashes,), (p0_rows.mailbox,)
    )
    with pytest.raises(ValueError, match="prepared partition count"):
        proj(bad_count)

    bad_width = DeliveredFP8SplitRows(
        (torch.zeros((4, 128), dtype=torch.float8_e4m3fn), torch.zeros((4, 128), dtype=torch.float8_e4m3fn)),
        (torch.ones((4, 4), dtype=torch.uint8), torch.ones((4, 4), dtype=torch.uint8)),
        valid,
        (torch.zeros((4, 2), dtype=torch.int64), torch.zeros((4, 2), dtype=torch.int64)),
        (torch.zeros((9,), dtype=torch.int64), torch.zeros((9,), dtype=torch.int64)),
    )
    with pytest.raises(ValueError, match="sum to the projection input width"):
        proj(bad_width)


def test_ced_terminal_prefill_contract_and_non_terminal_reference_prefill():
    from types import SimpleNamespace
    import torch
    from ignition.components.state import StateLayout
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.deepseek41 import contract
    from hyperflare_recipes.recipes.deepseek41.reference_generation import ReferencePrefill

    layout = StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),))
    page_l2 = torch.zeros((2, 64, 1, 288), dtype=torch.uint8)
    page_l20 = torch.zeros((2, 128, 1, 288), dtype=torch.uint8)
    layers = [SimpleNamespace(ratio=0)] * 21
    layers[2] = SimpleNamespace(ratio=2)
    layers[20] = SimpleNamespace(ratio=1)
    pool = SimpleNamespace(
        pages={"layer2.compressed_kv": page_l2, "layer20.compressed_kv": page_l20},
        geometry=SimpleNamespace(layers=tuple(layers)),
        layout=layout,
    )
    buffers = {
        "cache.layer2.compressed_kv": page_l2,
        "cache.layer20.compressed_kv": page_l20,
        **{f"engram_hashes_{i}": torch.zeros((16, 12), dtype=torch.int64) for i in range(4)},
        **{f"engram_weights_{i}": torch.zeros((192, 256), dtype=torch.uint8) for i in range(4)},
        **{f"engram_scales_{i}": torch.zeros((192, 8), dtype=torch.uint8) for i in range(4)},
        **{f"engram_requests_{i}": torch.zeros((193,), dtype=torch.int64) for i in range(4)},
    }
    signatures = {}
    for cap in (128, 256, 512, 1024, 2048, 4096, 8192):
        signatures[f"prefill{cap}"] = GraphSignature("prefill", 1, cap, ("input_tokens",), speculation_enabled=True)
        if cap > 256:
            signatures[f"terminal_prefill{cap}"] = GraphSignature(
                "terminal_prefill", 1, cap, ("input_tokens",), speculation_enabled=True
            )
    signatures["decode1"] = GraphSignature("decode", 1, 1, ("input_tokens",), speculation_enabled=False)

    from ignition.preparation import runtime_core_pb2 as p

    result = contract.prepare(signatures, buffers, pool, page_tokens=128, draft_lag=0, embedding_tables=range(4))
    assert result["version"] == 3
    by_name = {g["graph"]: g for g in result["graphs"]}
    pf_caps = {int(name.removeprefix("prefill")) for name, g in by_name.items() if g["kind"] == p.PREFILL}
    tp_caps = {int(name.removeprefix("terminal_prefill")) for name, g in by_name.items() if g["kind"] == p.TERMINAL_PREFILL}
    assert pf_caps == {128, 256, 512, 1024, 2048, 4096, 8192}
    assert tp_caps == {512, 1024, 2048, 4096, 8192}
    assert max(pf_caps - tp_caps) == 256
    assert by_name["terminal_prefill512"]["embedding_tables"] == [0, 1, 2, 3]
    assert by_name["prefill512"]["embedding_tables"] == [0, 1, 2, 3]

    calls = []

    class FakeModel:
        cfg = SimpleNamespace(vocab_size=129280)
        model = SimpleNamespace(yoco_boundary_layer_idx=20)
        yoco_keep_tokens = 144

        def __call__(self, caches, metadata, *, hidden_states=None, speculation_enabled, terminal):
            calls.append((speculation_enabled, terminal))
            return None, None, None

    packed_obj = SimpleNamespace(
        token_ids=torch.zeros((512,), dtype=torch.int64),
        positions=torch.arange(512, dtype=torch.int64),
        lengths=torch.tensor([512], dtype=torch.int32),
    )
    counts = {"history": 0, "finish": 0, "complete": 0}

    non_terminal = object.__new__(ReferencePrefill)
    non_terminal.model = FakeModel()
    non_terminal.vision = None
    non_terminal.caches = ()
    non_terminal.batch = SimpleNamespace(
        validate=lambda: ("ok", True),
        begin=lambda val, present: packed_obj,
        finish=lambda p: counts.__setitem__("finish", counts["finish"] + 1),
    )
    non_terminal.history = SimpleNamespace(
        __call__=lambda p, images_seq_mask=None: SimpleNamespace(ngrams=torch.zeros((512, 3), dtype=torch.int64)),
        commit=lambda p, lengths, prep: counts.__setitem__("history", counts["history"] + 1),
    )
    # SimpleNamespace.__call__ must live on the type, so use a tiny callable wrapper.
    class FakeHistory:
        def __call__(self, p, *, images_seq_mask=None):
            return SimpleNamespace(ngrams=torch.zeros((512, 3), dtype=torch.int64))

        def commit(self, p, lengths, prep):
            counts["history"] += 1

    non_terminal.history = FakeHistory()
    non_terminal.metadata = lambda p, *, ngram_token_ids, images_seq_mask: SimpleNamespace(is_prompt=True)
    non_terminal.completion = lambda: counts.__setitem__("complete", counts["complete"] + 1)

    observed = non_terminal.observe()
    assert observed is packed_obj
    assert calls == [(False, False)]
    assert counts == {"history": 1, "finish": 1, "complete": 1}

    bad_batch = SimpleNamespace(shard=SimpleNamespace(world_size=4), mode="prefill", verification_width=1)
    with pytest.raises(ValueError, match="one GPU and a prefill batch"):
        ReferencePrefill(FakeModel(), bad_batch, None, None, None, None)
    no_yoco_model = SimpleNamespace(
        cfg=SimpleNamespace(vocab_size=129280), model=SimpleNamespace(yoco_boundary_layer_idx=None)
    )
    ok_batch = SimpleNamespace(
        shard=SimpleNamespace(world_size=1), mode="prefill", verification_width=1,
        requests=SimpleNamespace(vocab_size=129280),
    )
    with pytest.raises(ValueError, match="YOCO consumer boundary"):
        ReferencePrefill(no_yoco_model, ok_batch, None, None, None, None)


def test_sm103_16k_prefill_chunk_capacities_and_terminal_window(options, tmp_path):
    from hyperflare_recipes.recipes.deepseek41 import contract
    from ignition.components.state import StateLayout
    from ignition.parameters import SpeculationParameters
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature
    from types import SimpleNamespace
    import torch

    staged = replace(options, prefill_staging=PrefillExpertStaging(1024, 8))
    default_params = PreparationConfig().parameters
    cfg = PreparationConfig(
        devices=(0,),
        sm103=staged,
        kernel_cache=tmp_path,
        parameters=replace(
            default_params,
            max_concurrency=16,
            prefill_chunk=16384,
            speculation=SpeculationParameters(
                draft_tokens=7,
                max_draft_tokens=7,
                token_capacity=192,
                packed_verification=True,
                draft_prefix_selection="gpu",
                graph_budget=64,
            ),
        ),
    )
    assert cfg.prefill_capacities == (256, 512, 1024, 2048, 4096, 8192, 12288, 16384)
    assert cfg.decode_tokens == 128  # C=16 * width 8 == 128 <= 192

    layout = StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),))
    page_l2 = torch.zeros((2, 64, 1, 288), dtype=torch.uint8)
    page_l20 = torch.zeros((2, 128, 1, 288), dtype=torch.uint8)
    layers = [SimpleNamespace(ratio=0)] * 21
    layers[2] = SimpleNamespace(ratio=2)
    layers[20] = SimpleNamespace(ratio=1)
    pool = SimpleNamespace(
        pages={"layer2.compressed_kv": page_l2, "layer20.compressed_kv": page_l20},
        geometry=SimpleNamespace(layers=tuple(layers)),
        layout=layout,
    )
    buffers = {"cache.layer2.compressed_kv": page_l2, "cache.layer20.compressed_kv": page_l20}
    signatures = {}
    for cap in cfg.prefill_capacities:
        signatures[f"prefill{cap}"] = GraphSignature("prefill", 1, cap, ("input_tokens",), speculation_enabled=True)
        if cap > 256:
            signatures[f"terminal_prefill{cap}"] = GraphSignature(
                "terminal_prefill", 1, cap, ("input_tokens",), speculation_enabled=True
            )
    result = contract.prepare(signatures, buffers, pool, page_tokens=128, draft_lag=0, embedding_tables=range(4))
    by_name = {g["graph"]: g for g in result["graphs"]}
    pf_caps = {int(name.removeprefix("prefill")) for name, g in by_name.items() if g["kind"] == p.PREFILL}
    tp_caps = {int(name.removeprefix("terminal_prefill")) for name, g in by_name.items() if g["kind"] == p.TERMINAL_PREFILL}
    assert 16384 in pf_caps and 16384 in tp_caps
    assert len(tp_caps) == 7
    assert max(pf_caps - tp_caps) == 256


def test_reference_vision_partitions_padded_varlen_tail_and_preserves_compute_sms():
    import pickle
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.recipes.deepseek41.reference_vision import ReferenceVision

    observed = {}

    def fake_visual_encoder(patches, positions, cu, max_seqlen):
        observed["patches_shape"] = tuple(patches.shape)
        observed["cu"] = cu.tolist()
        observed["max_seqlen"] = max_seqlen
        return torch.ones((patches.shape[0], 16), dtype=torch.float32)

    fake_source = SimpleNamespace(
        visual_encoder=SimpleNamespace(
            patch_size=14,
            rope_table=torch.zeros((4096, 32)),
            __call__=fake_visual_encoder,
        ),
        aligner=SimpleNamespace(
            cfg=SimpleNamespace(downsample_ratio=3, projector_type="downsample_mlp_gelu"),
            layers=lambda x: x * 2.0,
        ),
    )
    fake_source.visual_encoder = type(
        "FakeViT", (), {"patch_size": 14, "rope_table": torch.zeros((4096, 32)), "__call__": staticmethod(fake_visual_encoder)}
    )()
    fake_inputs = SimpleNamespace(vision_pixel_values=torch.zeros((576, 588)))

    rv = ReferenceVision(fake_source, fake_inputs, capacity=576, compute_sm_count=144)
    assert rv._compute_sm_count == 144

    pixels = torch.zeros((576, 588), dtype=torch.float32)
    positions = torch.zeros((576, 2), dtype=torch.int64)
    cu = torch.tensor([0, 324], dtype=torch.int32)
    indices = torch.full((64, 9), -1, dtype=torch.int32)
    indices[:36] = torch.arange(324, dtype=torch.int32).view(36, 9)

    out = rv(pixels, positions, cu, indices)
    assert observed["patches_shape"] == (576, 3, 14, 14)
    assert observed["cu"] == [0, 324, 576]
    assert observed["max_seqlen"] == 576
    assert out.shape == (64, 144)
    assert torch.all(out[:36] == 2.0)
    assert torch.all(out[36:] == 0.0)

    state = rv.__dict__.copy()
    restored = ReferenceVision.__new__(ReferenceVision)
    restored.__setstate__(state)
    assert restored._compute_sm_count == 144


def test_low_latency_batched_wv_query_validation_and_sf_layout():
    import torch
    from hyperflare_recipes.components.sm103_batched_wv import (
        BATCHED_WV_MAX_ROWS,
        LowLatencyFP8BatchedWvQuery,
        batched_wv_weight_sf_to_f8_128x4,
    )

    q_min = LowLatencyFP8BatchedWvQuery(rows=1)
    q_max = LowLatencyFP8BatchedWvQuery(rows=BATCHED_WV_MAX_ROWS, quantize_output=False)
    assert q_min.groups == 8 and q_min.out_head_dim == 1024 and q_min.group_in_dim == 4096
    assert q_max.quantize_output is False

    for bad_kwargs in (
        dict(rows=0),
        dict(rows=BATCHED_WV_MAX_ROWS + 1),
        dict(rows=True),
        dict(rows=1, groups=0),
        dict(rows=1, out_head_dim=127),
        dict(rows=1, out_head_dim=0),
        dict(rows=1, group_in_dim=127),
        dict(rows=1, group_in_dim=0),
        dict(rows=1, quantize_output=1),
    ):
        with pytest.raises(ValueError, match="SM103 batched Wv"):
            LowLatencyFP8BatchedWvQuery(**bad_kwargs)

    groups, out_dim, in_dim = 2, 128, 256
    wv_sf = torch.arange(groups * out_dim * (in_dim // 128), dtype=torch.int32).reshape(
        groups, out_dim, in_dim // 128
    )
    swizzled = batched_wv_weight_sf_to_f8_128x4(wv_sf, groups, out_dim, in_dim)
    assert swizzled.dtype == torch.uint8
    assert swizzled.numel() == groups * out_dim * (in_dim // 32)
    with pytest.raises(ValueError, match="batched Wv scales"):
        batched_wv_weight_sf_to_f8_128x4(wv_sf.to(torch.float32), groups, out_dim, in_dim)
    with pytest.raises(ValueError, match="batched Wv scales"):
        batched_wv_weight_sf_to_f8_128x4(wv_sf[:, :64, :], groups, 64, in_dim)


def test_markov_proposals_batch1_pre_resolve_and_tile_masses_contract(monkeypatch):
    import torch
    import hyperflare_recipes.components.markov_sampling as ms
    from ignition.components.sampling import DeviceRequestState

    class FakePrepared:
        def __init__(self, kernel, args, grid, options):
            self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
            self.compiled = None

        def __call__(self):
            pass

    monkeypatch.setattr(ms, "prepare_triton", lambda kernel, args, grid, **opts: FakePrepared(kernel, args, grid, opts))
    batch, depth, vocab, rank = 1, 5, 1024, 256
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    tile_masses = torch.zeros((batch, depth, vocab // 256), dtype=torch.float32)

    op = ms.PreparedMarkovProposals(
        torch.zeros((batch, depth, vocab), dtype=torch.bfloat16),
        torch.zeros((vocab, rank), dtype=torch.bfloat16),
        torch.zeros((vocab, rank), dtype=torch.bfloat16),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch, depth), dtype=torch.int64),
        torch.zeros((batch, depth, vocab), dtype=torch.float32),
        torch.zeros((batch, depth), dtype=torch.bool),
        state,
        torch.arange(batch, dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.tensor([batch], dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch,), dtype=torch.int64),
        tile_masses=tile_masses,
    )
    op.prepare()
    assert op.pre_resolve is True
    assert op.has_masses is True
    assert op.step_ops[0].kernel is ms._markov_step
    assert all(sop.options["PRE_RESOLVED"] is True for sop in op.step_ops)
    assert op.norm_op.options["HAS_MASSES"] is True
    assert op.norm_op.options["BLOCKS"] == vocab // 256

    op.functional(session=None)
    assert op.has_masses is True
    assert op.tile_masses is None
    with pytest.raises(ValueError, match="proposal tile masses must match the prepared contract"):
        op.run(
            torch.zeros((batch, depth, vocab), dtype=torch.bfloat16),
            torch.zeros((batch,), dtype=torch.int64),
            torch.zeros((batch, depth), dtype=torch.int64),
            torch.zeros((batch, depth, vocab), dtype=torch.float32),
            torch.zeros((batch, depth), dtype=torch.bool),
            torch.zeros((batch,), dtype=torch.int64),
            torch.zeros((batch,), dtype=torch.int64),
        )


def test_sm103_swa_kv_overlap_uses_decoupled_aux_swa_stream(monkeypatch):
    from types import SimpleNamespace
    import hyperflare_recipes.components.sm103_mhc_overlap as mhc

    aux_mhc_stream = SimpleNamespace(cuda_stream=0x1111)
    aux_swa_stream = SimpleNamespace(cuda_stream=0x2222)

    class TargetAttn:
        use_swa = True
        kv_swa_norm = object()

        def _prepare_swa_kv(self, *args):
            return ("base_prepare", args)

        def _decode_attention(self, *args):
            return ("base_decode", args)

    class DraftAttn:
        kv_norm = object()

        def forward_drafts(self, *args):
            return ("base_drafts", args)

    target_attn = TargetAttn()
    draft_attn = DraftAttn()
    mhc.bind_swa_kv_overlap(target_attn, [1, 8, 32], aux_stream=aux_swa_stream, is_draft=False)
    mhc.bind_swa_kv_overlap(draft_attn, [1, 8], aux_stream=aux_swa_stream, is_draft=True)

    assert isinstance(target_attn._prepare_swa_kv, mhc._OverlappedPrepareSwaKv)
    assert target_attn._prepare_swa_kv.aux_stream_handle == aux_swa_stream.cuda_stream
    assert target_attn._prepare_swa_kv.aux_stream_handle != aux_mhc_stream.cuda_stream
    assert isinstance(target_attn._decode_attention, mhc._JoinSwaDecodeAttention)
    assert isinstance(draft_attn.forward_drafts, mhc._OverlappedDFlashForwardDrafts)
    assert draft_attn.forward_drafts.aux_stream_handle == aux_swa_stream.cuda_stream
    assert draft_attn.forward_drafts.aux_stream_handle != aux_mhc_stream.cuda_stream

    join_calls = []
    monkeypatch.setattr(mhc, "_swa_kv_join", lambda anchor, kv, cache, handle: join_calls.append((anchor, handle)))
    meta = SimpleNamespace(_aux_swa_pending=("kv", "cache", aux_swa_stream.cuda_stream))
    mhc.join_pending_swa_kv("anchor", meta)
    assert join_calls == [("anchor", aux_swa_stream.cuda_stream)]
    assert meta._aux_swa_pending is None
    mhc.join_pending_swa_kv("anchor", meta)
    assert len(join_calls) == 1


def test_restore_reference_process_globals_patches_dsa_short_context(monkeypatch):
    import types
    import torch
    from hyperflare_recipes.recipes.deepseek41.reference_model import _restore_reference_process_globals

    pg_init_calls = []

    class FakePG:
        world = None

        @classmethod
        def initialize_local(cls):
            cls.world = object()
            pg_init_calls.append(True)

    parallel_state = types.ModuleType("deepinfer.model_executor.parallel_utils.parallel_state")
    parallel_state.PG = FakePG
    timer_mod = types.ModuleType("deepinfer.timer")
    timer_mod.cpu_timer = types.SimpleNamespace(active=True)
    timer_mod.cuda_graph_timer = types.SimpleNamespace(active=True)
    timer_mod.cuda_timer = types.SimpleNamespace(active=True)

    index_ops = types.ModuleType("deepinfer.model_executor.layers.index_ops")
    index_ops._align = lambda n, align: ((n + align - 1) // align) * align
    index_ops._metadata_size = lambda *a, **kw: -1

    orig_calls = []

    class FakeMQA:
        topk_tokens = 4
        kv_compress_ratio = 2
        ratio_key = "r2"

        def _topk_decode(self, q_fp8or4, q_sf, weights, kv_cache, input_metadata, cross_layer_runtime=None):
            orig_calls.append(q_fp8or4)
            return "orig_topk"

    index_attn = types.ModuleType("deepinfer.model_executor.models.v4_modules.index_attn")
    index_attn.MQA = FakeMQA

    for name, mod in (
        ("deepinfer", types.ModuleType("deepinfer")),
        ("deepinfer.model_executor", types.ModuleType("deepinfer.model_executor")),
        ("deepinfer.model_executor.parallel_utils", types.ModuleType("deepinfer.model_executor.parallel_utils")),
        ("deepinfer.model_executor.parallel_utils.parallel_state", parallel_state),
        ("deepinfer.timer", timer_mod),
        ("deepinfer.model_executor.layers", types.ModuleType("deepinfer.model_executor.layers")),
        ("deepinfer.model_executor.layers.index_ops", index_ops),
        ("deepinfer.model_executor.models", types.ModuleType("deepinfer.model_executor.models")),
        ("deepinfer.model_executor.models.v4_modules", types.ModuleType("deepinfer.model_executor.models.v4_modules")),
        ("deepinfer.model_executor.models.v4_modules.index_attn", index_attn),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    _restore_reference_process_globals(0)
    assert pg_init_calls == [True]
    assert not (timer_mod.cpu_timer.active or timer_mod.cuda_graph_timer.active or timer_mod.cuda_timer.active)
    assert index_ops._sm103_dsa_patched is True
    assert FakeMQA._sm103_dsa_patched is True

    # Paged candidates (2 rows, 16 blocks, block_size=8, split_kv=256 -> per_split=32 -> splits=2).
    sz = index_ops._metadata_size(torch.zeros((2, 16)), torch.float8_e4m3fn, 8, True, 144)
    assert sz == 16 + 2 * (16 + 32 * 8) + 144 * 16

    mqa = FakeMQA()
    kv_cache = torch.empty((4, 2, 16), dtype=torch.uint8)
    block_tables = torch.tensor([[3, 5], [7, 9]], dtype=torch.int32)
    short_meta = types.SimpleNamespace(
        klen={"r2": torch.tensor([3, 1], dtype=torch.int32)},
        block_tables=block_tables,
        max_klen_by_ratio={"r2": 4},
    )
    short_slots = mqa._topk_decode("q", None, None, kv_cache, short_meta)
    assert short_slots.tolist() == [[6, 7, 10, -1], [14, -1, -1, -1]]
    assert orig_calls == []

    long_meta = types.SimpleNamespace(
        klen={"r2": torch.tensor([5, 1], dtype=torch.int32)},
        block_tables=block_tables,
        max_klen_by_ratio={"r2": 6},
    )
    assert mqa._topk_decode("q_long", None, None, kv_cache, long_meta) == "orig_topk"
    assert orig_calls == ["q_long"]

    patched_fn = FakeMQA._topk_decode
    _restore_reference_process_globals(0)
    assert FakeMQA._topk_decode is patched_fn


def test_vmm_dynamic_region_release_and_restore_roundtrip():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _release_dynamic_regions,
        _restore_dynamic_regions,
    )

    events = []

    class FakeCuda:
        def __init__(self, name):
            self.name = name

        def call(self, fn, addr, sz):
            events.append(("unmap", self.name, addr.value, sz.value))

    class FakeRegion:
        def __init__(self, name, mappings):
            self.name = name
            self.mappings = list(mappings)
            self.nbytes = sum(sz for _, sz in mappings)
            self.cuda = FakeCuda(name)

        def grow(self, target_bytes):
            events.append(("grow", self.name, target_bytes))
            self.mappings.append((0x9000, target_bytes - self.nbytes))
            self.nbytes = target_bytes

    r_kv = FakeRegion("kv", [(0x1000, 4096), (0x2000, 8192)])
    r_empty = FakeRegion("empty", [])
    r_state = FakeRegion("state", [(0x3000, 2048)])
    storage = SimpleNamespace(dynamic_regions=(r_kv, r_empty, r_state))

    unbacked = []
    _release_dynamic_regions(storage, unbacked)
    assert [(r.name, n) for r, n in unbacked] == [("kv", 12288), ("state", 2048)]
    assert r_kv.nbytes == 0 and r_kv.mappings == []
    assert r_state.nbytes == 0 and r_state.mappings == []
    assert events[:3] == [
        ("unmap", "kv", 0x2000, 8192),
        ("unmap", "kv", 0x1000, 4096),
        ("unmap", "state", 0x3000, 2048),
    ]

    _restore_dynamic_regions(unbacked)
    assert unbacked == []
    assert r_kv.nbytes == 12288
    assert r_state.nbytes == 2048
    assert events[3:] == [
        ("grow", "state", 2048),
        ("grow", "kv", 12288),
    ]


def test_sm103_inline_csf_and_host_embed_config_and_numpy_packer(options, snapshot, tmp_path):
    import numpy as np
    from hyperflare_recipes.components.megamoe_weights import pack_mxfp4_csf_layer_numpy
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    cfg = SM103Config(
        options.placements,
        host_lane_clusters=4,
        execution="reference",
        context=262144,
        prefill_staging=PrefillExpertStaging(256, 8),
        dynamic_mover=DynamicExpertMoverConfig(),
        inline_csf=True,
        host_embed_tokens=True,
    )
    path = tmp_path / "sm103-csf.json"
    path.write_text(json.dumps(cfg.to_dict()))
    loaded = SM103Config.load(path)
    assert loaded == cfg
    assert loaded.inline_csf is True
    assert loaded.host_embed_tokens is True

    model = ModelConfig.load(snapshot)
    base_cfg = replace(cfg, inline_csf=False, host_embed_tokens=False)
    assert cfg.expert_bytes(model, dspark=True)["hbm"] < base_cfg.expert_bytes(model, dspark=True)["hbm"]
    assert cfg.staging_bytes(model) < base_cfg.staging_bytes(model)

    rng = np.random.default_rng(7)
    hidden, inter, experts = 256, 128, 2
    l1_cols, l2_cols = hidden // 32, inter // 32
    l1_bb, l2_bb = (l1_cols + 7) // 8, (l2_cols + 7) // 8
    l1_sw, l2_sw = 16 + 16 * l1_bb, 16 + 16 * l2_bb

    def synth(rows, cols, bb, sw):
        bases = rng.integers(100, 140, size=(rows // 16, 16), dtype=np.uint8)
        bits = rng.integers(0, 256, size=(rows // 16, 16 * bb), dtype=np.uint8)
        fixed = np.concatenate([bases, bits], axis=1)
        exc_pos = np.array([0, 7, 13 * cols + 3, (rows - 1) * cols + (cols - 1)], dtype=np.uint32)
        # Exercise both inline (<=64) and overflow (>64) exceptions in the first N-tile
        exc_pos = np.array([r * cols + (r % cols) for r in range(min(72, rows))], dtype=np.uint32)
        exc_val = np.array([180 + (i % 50) for i in range(len(exc_pos))], dtype=np.uint32)
        exc = (exc_val << 24) | exc_pos
        expanded = np.empty((rows, cols), dtype=np.uint8)
        bview = bits.reshape(rows // 16, 16, bb)
        for s in range(rows // 16):
            for r in range(16):
                for c in range(cols):
                    expanded[s * 16 + r, c] = bases[s, r] + ((int(bview[s, r, c // 8]) >> (c & 7)) & 1)
        for p, v in zip(exc_pos, exc_val):
            expanded[int(p) // cols, int(p) % cols] = int(v)
        return fixed.reshape(-1), exc, expanded

    w1_f, w1_e, w1_exp, w3_f, w3_e, w3_exp, w2_f, w2_e, w2_exp = [], [], [], [], [], [], [], [], []
    for _ in range(experts):
        a, b, c = synth(inter, l1_cols, l1_bb, l1_sw)
        w1_f.append(a); w1_e.append(b); w1_exp.append(c)
        a, b, c = synth(inter, l1_cols, l1_bb, l1_sw)
        w3_f.append(a); w3_e.append(b); w3_exp.append(c)
        a, b, c = synth(hidden, l2_cols, l2_bb, l2_sw)
        w2_f.append(a); w2_e.append(b); w2_exp.append(c)

    l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_layer_numpy(
        w1_f, w1_e, w3_f, w3_e, w2_f, w2_e, hidden_size=hidden, intermediate_size=inter,
    )
    assert l1_pkt.shape[1] % 16 == 0 and l2_pkt.shape[1] % 16 == 0
    assert l1_ovf.size % 4 == 0 and l2_ovf.size % 4 == 0

    def decode_all(pkts, ovf, shape_n, shape_k):
        n_tiles, k_tiles = shape_n // 128, shape_k // 128
        hdr_off = 128 + k_tiles * 64
        out = np.zeros((experts, shape_n, k_tiles), dtype=np.uint32)
        for e in range(experts):
            for nb in range(n_tiles):
                nt = e * n_tiles + nb
                pkt = pkts[nt]
                bases_u32 = pkt[:128].view(np.uint32)
                bits_u16 = pkt[128:hdr_off].view(np.uint16).reshape(k_tiles, 32)
                hdr = pkt[hdr_off:hdr_off + 16].view(np.uint32)
                mask64 = int(hdr[0]) | (int(hdr[1]) << 32)
                exc_cnt = int(hdr[2])
                ovf_off = int(hdr[3])
                inline_exc = pkt[hdr_off + 16:hdr_off + 16 + 64 * 4].view(np.uint32)
                exc_pos = 0
                for kb in range(k_tiles):
                    tile_u32 = np.zeros(128, dtype=np.uint32)
                    for lane in range(32):
                        base4 = int(bases_u32[lane])
                        b16 = int(bits_u16[kb, lane])
                        for i in range(4):
                            base = (base4 >> (i * 8)) & 0xFF
                            nib = (b16 >> (i * 4)) & 0xF
                            val = (base * 0x01010101 + ((nib * 0x00204081) & 0x01010101)) & 0xFFFFFFFF
                            tile_u32[lane * 4 + i] = np.uint32(val)
                    if (mask64 >> kb) & 1:
                        tile_u8 = tile_u32.view(np.uint8)
                        while exc_pos < exc_cnt:
                            rec = int(inline_exc[exc_pos]) if exc_pos < 64 else int(ovf[ovf_off + exc_pos - 64])
                            if (rec >> 24) != kb:
                                break
                            tile_u8[rec & 0x1FF] = np.uint8((rec >> 16) & 0xFF)
                            exc_pos += 1
                    out[e, nb * 128:(nb + 1) * 128, kb] = tile_u32
                assert exc_pos == exc_cnt
        return out

    def utccp(u8):
        n, cols = u8.shape
        u32 = u8.reshape(n, cols // 4, 4).view(np.uint32).squeeze(-1)
        return u32.reshape(n // 128, 4, 32, cols // 4).transpose(0, 2, 1, 3).reshape(n, cols // 4)

    got_l1 = decode_all(l1_pkt, l1_ovf, 2 * inter, hidden)
    got_l2 = decode_all(l2_pkt, l2_ovf, hidden, inter)
    for e in range(experts):
        interleaved = np.stack([w1_exp[e].reshape(inter // 8, 8, l1_cols), w3_exp[e].reshape(inter // 8, 8, l1_cols)], axis=1).reshape(2 * inter, l1_cols)
        assert np.array_equal(got_l1[e], utccp(interleaved))
        assert np.array_equal(got_l2[e], utccp(w2_exp[e]))


def test_sm103_deepgemm_preseed_includes_external_stream_wrappers(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _preseed_streams_with_external,
        _seed_reference_deepgemm_workspaces,
    )

    class _FakeNativeStream:
        def __init__(self, name: str, handle: int):
            self.name = name
            self.cuda_stream = handle
            self.sync_calls = 0

        def synchronize(self):
            self.sync_calls += 1

        def __repr__(self):
            return f"Native({self.name}, 0x{self.cuda_stream:x})"

    class _FakeExternalStream:
        def __init__(self, handle: int, *, device=None):
            self.cuda_stream = int(handle)
            self.device = device
            self.sync_calls = 0

        def synchronize(self):
            self.sync_calls += 1

        def __repr__(self):
            return f"External(0x{self.cuda_stream:x}, device={self.device})"

    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeExternalStream, raising=False)

    device = torch.device("cpu")
    capture_stream = _FakeNativeStream("capture", 0x1000)
    aux_stream = _FakeNativeStream("aux_mhc", 0x2000)
    aux_kv_stream = _FakeNativeStream("aux_kv", 0x3000)
    warm_stream = _FakeExternalStream(0x4000, device=device)
    default_stream = _FakeNativeStream("default", 0)
    alias_aux_stream = _FakeNativeStream("aux_mhc_alias", 0x2000)
    existing_ext = _FakeExternalStream(0x5000, device=device)

    expanded = _preseed_streams_with_external(
        (None, capture_stream, capture_stream, aux_stream, alias_aux_stream, default_stream, existing_ext),
        device,
    )
    assert expanded[0] is capture_stream
    assert isinstance(expanded[1], _FakeExternalStream) and expanded[1].cuda_stream == 0x1000 and expanded[1].device == device
    assert expanded[2] is aux_stream
    assert isinstance(expanded[3], _FakeExternalStream) and expanded[3].cuda_stream == 0x2000 and expanded[3].device == device
    assert expanded[4] is alias_aux_stream
    assert expanded[5] is default_stream
    assert expanded[6] is existing_ext
    assert len(expanded) == 7

    state = {"stream": None, "pool": None, "transient": False}
    events = []
    created_externals = []

    def _make_external(handle: int, *, device=None):
        ext = _FakeExternalStream(handle, device=device)
        created_externals.append(ext)
        return ext

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        prev = state["stream"]
        state["stream"] = s
        try:
            yield
        finally:
            state["stream"] = prev

    @contextlib.contextmanager
    def _fake_pool_ctx(pool, *, device=None):
        prev = state["pool"]
        state["pool"] = (pool, device)
        try:
            yield
        finally:
            state["pool"] = prev

    class _FakeCoreStorage:
        @contextlib.contextmanager
        def transient(self, *, allow_pinned: bool = False):
            assert allow_pinned is True
            state["transient"] = True
            try:
                yield
            finally:
                state["transient"] = False

    def _record(op_name):
        def _fn(*args, **kwargs):
            del args, kwargs
            cur = state["stream"]
            kind = "ext" if isinstance(cur, _FakeExternalStream) else "native"
            events.append((op_name, kind, cur.cuda_stream, cur, state["pool"], state["transient"]))

        return _fn

    fake_dg = SimpleNamespace(
        mega_mhc=_record("mega_mhc"),
        bf16_mega_gate=_record("bf16_mega_gate"),
        get_sparse_mqa_logits_metadata=_record("get_sparse_mqa_logits_metadata"),
        cublaslt_gemm_nt=_record("cublaslt_gemm_nt"),
    )
    warm_pool = object()
    model = SimpleNamespace(
        cfg=SimpleNamespace(hidden_size=128, hc_mult=4),
        _sm103_aux_stream=aux_stream,
        _sm103_aux_kv_stream=aux_kv_stream,
    )

    monkeypatch.setattr(torch.cuda, "ExternalStream", _make_external, raising=False)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", _fake_pool_ctx, raising=False)

    _seed_reference_deepgemm_workspaces(
        model,
        device=device,
        stream=capture_stream,
        warm_stream=warm_stream,
        warm_pool=warm_pool,
        core_storage=_FakeCoreStorage(),
        deep_gemm_mod=fake_dg,
    )

    mhc_calls = [(kind, handle, pool, tr) for op, kind, handle, _, pool, tr in events if op == "mega_mhc"]
    assert mhc_calls == [
        ("native", 0x1000, None, False),
        ("ext", 0x1000, None, False),
        ("native", 0x2000, None, False),
        ("ext", 0x2000, None, False),
        ("ext", 0x4000, (warm_pool, device), False),
    ]

    gate_streams = [cur for op, _, _, cur, _, tr in events if op == "bf16_mega_gate" and not tr]
    meta_streams = [cur for op, _, _, cur, _, tr in events if op == "get_sparse_mqa_logits_metadata" and not tr]
    assert gate_streams == [capture_stream, warm_stream]
    assert meta_streams == [capture_stream, warm_stream]

    cublaslt_calls = [(kind, handle, pool, tr) for op, kind, handle, _, pool, tr in events if op == "cublaslt_gemm_nt"]
    assert cublaslt_calls == [
        ("native", 0x3000, None, False),
        ("ext", 0x3000, None, False),
    ]

    assert capture_stream.sync_calls == 1
    assert aux_stream.sync_calls == 1
    assert aux_kv_stream.sync_calls == 1
    assert warm_stream.sync_calls == 1
    assert [(ext.cuda_stream, ext.device, ext.sync_calls) for ext in created_externals] == [
        (0x1000, device, 1),
        (0x2000, device, 1),
        (0x3000, device, 1),
    ]

    # When ExternalStream is unavailable, fall back cleanly to the native streams.
    monkeypatch.delattr(torch.cuda, "ExternalStream", raising=False)
    assert _preseed_streams_with_external((capture_stream, aux_stream, None), device) == (
        capture_stream,
        aux_stream,
    )


def test_restore_reference_process_globals_ignores_non_int_compute_sm_count(monkeypatch):
    import types
    import torch
    from hyperflare_recipes.recipes.deepseek41.reference_model import (
        ReferenceModel,
        _restore_reference_process_globals,
    )
    from hyperflare_recipes.recipes.deepseek41.reference_vision import ReferenceVision

    class _Missing:
        """Sentinel matching PyTorch Dynamo's _GuardPickler missing-attribute placeholder."""

    pdl_calls = []
    sms_calls = []
    fake_dg = types.ModuleType("deep_gemm")
    fake_dg.set_pdl = lambda enabled: pdl_calls.append(enabled)
    fake_dg.set_num_sms = lambda count: sms_calls.append(count)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg)

    for sentinel in (_Missing(), None, True, False, 0, -4):
        _restore_reference_process_globals(sentinel)
    assert pdl_calls == [True] * 6
    assert sms_calls == []

    _restore_reference_process_globals(144)
    assert sms_calls == [144]

    # Unpickling ReferenceModel and ReferenceVision with a Dynamo _Missing sentinel must not raise TypeError.
    pdl_calls.clear()
    sms_calls.clear()
    model = ReferenceModel.__new__(ReferenceModel)
    model.__setstate__({"_compute_sm_count": _Missing()})
    vision = ReferenceVision.__new__(ReferenceVision)
    vision.__setstate__({"_compute_sm_count": _Missing()})
    assert pdl_calls == [True, True]
    assert sms_calls == []

    model_valid = ReferenceModel.__new__(ReferenceModel)
    model_valid.__setstate__({"_compute_sm_count": 132})
    assert sms_calls == [132]

def test_reference_shadow_lookahead_binding_and_forward_cpu(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch
    import hyperflare_recipes.components.sm103_shadow_lookahead as sla
    from hyperflare_recipes.recipes.deepseek41.reference_experts import ReferenceExperts
    from hyperflare_recipes.recipes.deepseek41.reference_model import ReferenceModel

    class _FakeWorkspace:
        def __init__(self, *, max_rows, max_experts, device, workspace_bytes=4096):
            self.out_logits = torch.zeros((max_rows, max_experts), dtype=torch.bfloat16)
            self.workspace_buffer = torch.zeros((workspace_bytes,), dtype=torch.uint8)

    monkeypatch.setattr(sla, "ShadowLookaheadWorkspace", _FakeWorkspace)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def _make_mlp(experts, hidden, top_k, *, host_tier=None):
        ws = SimpleNamespace(
            buffer=torch.zeros((1,), dtype=torch.uint8),
            geometry=SimpleNamespace(experts=experts, hidden=hidden, top_k=top_k, shared_experts=0),
        )
        ops = {}
        for rows in (1, 4, 16):
            ids = torch.zeros((rows, top_k), dtype=torch.int32)
            probs = torch.zeros((rows, top_k), dtype=torch.float32)

            class _Op:
                def __init__(self, r, ids_t, probs_t):
                    self.workspace = ws
                    self.matrices = ()
                    self.host_tier = host_tier
                    self.plan = SimpleNamespace(query=SimpleNamespace(rows=r, indirection=False), handle=r)
                    self._ids = ids_t
                    self._probs = probs_t

                def encoded_inputs(self):
                    return (None, None, self._ids, self._probs, None, 0)

                def encoded(self, x_bf16, x_out, *, staged=None, layer_entered=False):
                    events.append(("megamoe", int(x_bf16.shape[0]), staged is not None))
                    return x_out

            ops[rows] = _Op(rows, ids, probs)
        w = torch.arange(experts * hidden, dtype=torch.bfloat16).view(experts, hidden).contiguous()
        b = torch.arange(experts, dtype=torch.float32).contiguous()
        p = torch.arange(experts, dtype=torch.int32).view(experts, 1).contiguous()
        mlp = ReferenceExperts(ops, weight=w, bias=b, image_bias=None, placement=p, scaling=1.0, scoring_func="sqrtsoftplus")
        mlp._run_gate = lambda *a, **kw: events.append(("gate", int(a[0].shape[0])))
        return mlp

    events = []
    # L0: full-HBM; L1: dynamic (identity internal_order); L2: dynamic (non-identity internal_order: host=(2,3), pinned=(0,1)).
    tier1 = SimpleNamespace(rows=4, live_slot_map=torch.tensor([0, 1, -1, -1], dtype=torch.int32))
    tier2 = SimpleNamespace(rows=2, live_slot_map=torch.tensor([-1, -1, 0, 1], dtype=torch.int32))
    mlps = [
        _make_mlp(4, 8, 2, host_tier=None),
        _make_mlp(4, 8, 2, host_tier=tier1),
        _make_mlp(4, 8, 2, host_tier=tier2),
    ]
    queue_header = torch.zeros((64,), dtype=torch.uint8)
    fake_model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=torch.zeros((1,), dtype=torch.bfloat16)),
            layers=[SimpleNamespace(mlp=m) for m in mlps],
        ),
        experts=SimpleNamespace(
            weights={
                "layers.0.ffn": SimpleNamespace(host_tier=None, host_experts=(), hbm_experts=(0, 1, 2, 3)),
                "layers.1.ffn": SimpleNamespace(host_tier=tier1, host_experts=(0, 1, 2, 3), hbm_experts=(0, 1)),
                "layers.2.ffn": SimpleNamespace(host_tier=tier2, host_experts=(2, 3), hbm_experts=(0, 1)),
            },
            # mover.layers contains ONLY dynamic layers [tier1 (idx 0), tier2 (idx 1)], skipping full-HBM L0.
            mover=SimpleNamespace(layers=[(tier1, None), (tier2, None)], queue_header=queue_header),
        ),
    )

    # Distance 1: L0 -> L1 (mover_idx=0, identity -> zero-copy alias), L1 -> L2 (mover_idx=1, permuted [2,3,0,1]).
    res = ReferenceModel.bind_sm103_shadow_lookahead(
        fake_model, distance=1, max_prefetch=2, max_rows=4, kernel_cache=tmp_path,
    )
    assert len(res) == 1
    b0 = mlps[0]._sm103_shadow_lookahead
    b1 = mlps[1]._sm103_shadow_lookahead
    assert b0 is not None and b1 is not None and mlps[2]._sm103_shadow_lookahead is None

    # L0 targets L1 -> mover index 0, sqrtsoftplus, zero-copy weight & bias aliasing.
    assert b0[0].target_layer_idx == 0
    assert b0[0].router_kind == "sqrtsoftplus"
    assert b0[0].num_host_experts == 4
    assert b0[1] is mlps[1].weight
    assert b0[3] is mlps[1].bias

    # L1 targets L2 -> mover index 1, internal_order = (2, 3, 0, 1), num_host_experts = 2.
    assert b1[0].target_layer_idx == 1
    assert b1[0].num_host_experts == 2
    assert torch.equal(b1[1], mlps[2].weight[torch.tensor([2, 3, 0, 1])])
    assert torch.equal(b1[3], mlps[2].bias[torch.tensor([2, 3, 0, 1])])

    # Forward runs shadow before MegaMoE and joins aux_stream after MegaMoE for rows <= max_rows (4), skipping rows=16 and staged.
    monkeypatch.setattr(
        sla,
        "run_sm103_shadow_lookahead",
        lambda h, **kw: events.append(("shadow", int(h.shape[0]), kw["config"].target_layer_idx, kw["aux_stream"])),
    )
    monkeypatch.setattr(
        sla,
        "join_sm103_shadow_lookahead",
        lambda anchor, h, vm, aux: events.append(("join", int(h.shape[0]), aux)),
    )
    mlps[0].bind_sm103_aux_stream(0xABCD)
    meta4 = SimpleNamespace(valid_token_mask=torch.tensor([True, True, False, False]), images_seq_mask=None)
    mlps[0](torch.zeros((4, 8), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16), meta4)
    assert events == [("gate", 4), ("shadow", 4, 0, 0xABCD), ("megamoe", 4, False), ("join", 4, 0xABCD)]

    events.clear()
    meta16 = SimpleNamespace(valid_token_mask=torch.ones((16,), dtype=torch.bool), images_seq_mask=None)
    mlps[0](torch.zeros((16, 8), dtype=torch.bfloat16), torch.zeros((16, 8), dtype=torch.bfloat16), meta16)
    assert events == [("gate", 16), ("megamoe", 16, False)]

    events.clear()
    mlps[0](torch.zeros((4, 8), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16), meta4, expert_stage=object())
    assert events == [("gate", 4), ("megamoe", 4, True)]


def test_sm103_inline_csf_supports_csf32_and_native_ue8m0_bit_exact():
    import numpy as np
    from b12x.loader._csf_blocks import export_csf_blocks
    from hyperflare_recipes.components.megamoe_weights import (
        pack_mxfp4_csf_layer_from_csf32_numpy,
        pack_mxfp4_csf_layer_from_native_numpy,
    )

    rng = np.random.default_rng(1214)
    hidden, inter, experts = 256, 128, 2
    l1_cols, l2_cols = hidden // 32, inter // 32
    l1_bb, l2_bb = (l1_cols + 7) // 8, (l2_cols + 7) // 8

    def synth_pair(rows, cols, bb):
        bases = rng.integers(100, 140, size=(rows // 16, 16), dtype=np.uint8)
        bits_v = rng.integers(0, 256, size=(rows // 16, 16, bb), dtype=np.uint8)
        if cols % 8:
            bits_v[:, :, -1] &= np.uint8((1 << (cols % 8)) - 1)
        bits = bits_v.reshape(rows // 16, 16 * bb)
        fixed = np.concatenate([bases, bits], axis=1)
        exc_pos = np.array([r * cols + (r % cols) for r in range(min(72, rows))], dtype=np.uint32)
        # Include edge value 255 to prove optimal base search never overflows base+1.
        exc_val = np.array([255 if i == 0 else (180 + (i % 50)) for i in range(len(exc_pos))], dtype=np.uint32)
        exc = (exc_val << 24) | exc_pos
        plane = export_csf_blocks(fixed, exc, rows=rows, columns=cols, quantization="mxfp4")
        expanded = np.empty((rows, cols), dtype=np.uint8)
        bview = bits.reshape(rows // 16, 16, bb)
        for s in range(rows // 16):
            for r in range(16):
                for c in range(cols):
                    expanded[s * 16 + r, c] = bases[s, r] + ((int(bview[s, r, c // 8]) >> (c & 7)) & 1)
        for p, v in zip(exc_pos, exc_val):
            expanded[int(p) // cols, int(p) % cols] = int(v)
        return plane, expanded

    w1_p, w3_p, w2_p = [], [], []
    w1_n, w3_n, w2_n = [], [], []
    for _ in range(experts):
        p1, n1 = synth_pair(inter, l1_cols, l1_bb)
        p3, n3 = synth_pair(inter, l1_cols, l1_bb)
        p2, n2 = synth_pair(hidden, l2_cols, l2_bb)
        w1_p.append(p1); w3_p.append(p3); w2_p.append(p2)
        w1_n.append(n1); w3_n.append(n3); w2_n.append(n2)

    def decode_all(pkts, ovf, shape_n, shape_k):
        n_tiles, k_tiles = shape_n // 128, shape_k // 128
        hdr_off = 128 + k_tiles * 64
        out = np.zeros((experts, shape_n, k_tiles), dtype=np.uint32)
        for e in range(experts):
            for nb in range(n_tiles):
                nt = e * n_tiles + nb
                pkt = pkts[nt]
                bases_u32 = pkt[:128].view(np.uint32)
                bits_u16 = pkt[128:hdr_off].view(np.uint16).reshape(k_tiles, 32)
                hdr = pkt[hdr_off:hdr_off + 16].view(np.uint32)
                mask64 = int(hdr[0]) | (int(hdr[1]) << 32)
                exc_cnt = int(hdr[2])
                ovf_off = int(hdr[3])
                inline_exc = pkt[hdr_off + 16:hdr_off + 16 + 64 * 4].view(np.uint32)
                exc_pos = 0
                for kb in range(k_tiles):
                    tile_u32 = np.zeros(128, dtype=np.uint32)
                    for lane in range(32):
                        base4 = int(bases_u32[lane])
                        b16 = int(bits_u16[kb, lane])
                        for i in range(4):
                            base = (base4 >> (i * 8)) & 0xFF
                            nib = (b16 >> (i * 4)) & 0xF
                            val = (base * 0x01010101 + ((nib * 0x00204081) & 0x01010101)) & 0xFFFFFFFF
                            tile_u32[lane * 4 + i] = np.uint32(val)
                    if (mask64 >> kb) & 1:
                        tile_u8 = tile_u32.view(np.uint8)
                        while exc_pos < exc_cnt:
                            rec = int(inline_exc[exc_pos]) if exc_pos < 64 else int(ovf[ovf_off + exc_pos - 64])
                            if (rec >> 24) != kb:
                                break
                            tile_u8[rec & 0x1FF] = np.uint8((rec >> 16) & 0xFF)
                            exc_pos += 1
                    out[e, nb * 128:(nb + 1) * 128, kb] = tile_u32
                assert exc_pos == exc_cnt
        return out

    def utccp(u8):
        n, cols = u8.shape
        u32 = u8.reshape(n, cols // 4, 4).view(np.uint32).squeeze(-1)
        return u32.reshape(n // 128, 4, 32, cols // 4).transpose(0, 2, 1, 3).reshape(n, cols // 4)

    for label, packed in (
        ("csf32", pack_mxfp4_csf_layer_from_csf32_numpy(w1_p, w3_p, w2_p, hidden_size=hidden, intermediate_size=inter)),
        ("native", pack_mxfp4_csf_layer_from_native_numpy(w1_n, w3_n, w2_n, hidden_size=hidden, intermediate_size=inter)),
    ):
        l1_pkt, l1_ovf, l2_pkt, l2_ovf = packed
        got_l1 = decode_all(l1_pkt, l1_ovf, 2 * inter, hidden)
        got_l2 = decode_all(l2_pkt, l2_ovf, hidden, inter)
        for e in range(experts):
            interleaved = np.stack(
                [w1_n[e].reshape(inter // 8, 8, l1_cols), w3_n[e].reshape(inter // 8, 8, l1_cols)], axis=1
            ).reshape(2 * inter, l1_cols)
            assert np.array_equal(got_l1[e], utccp(interleaved)), f"{label} L1 mismatch on expert {e}"
            assert np.array_equal(got_l2[e], utccp(w2_n[e])), f"{label} L2 mismatch on expert {e}"


def test_declare_reference_weights_omits_routed_for_zero_trimmed_layers():
    from types import SimpleNamespace
    import torch
    from ignition.preparation.rebuild_manifest import declared_views
    from hyperflare_recipes.components import weights as _registered_containers
    from hyperflare_recipes.components.megamoe_tiers import MegaMoeDynamicHostTier, MegaMoeLayerWeights
    from hyperflare_recipes.components.megamoe_weights import MegaMoeCsfScales, MegaMoeWeights
    from hyperflare_recipes.recipes.deepseek41.reference_model import declare_reference_weights

    del _registered_containers

    def _make_layer_w(val: int):
        routed = MegaMoeWeights(
            (torch.full((2, 4), val, dtype=torch.int8), torch.empty((0,), dtype=torch.int32)),
            (torch.full((2, 4), val + 1, dtype=torch.int8), torch.empty((0,), dtype=torch.int32)),
        )
        shared = MegaMoeWeights(
            (torch.full((4, 4), val + 2, dtype=torch.int8), torch.ones((4, 1), dtype=torch.int32)),
            (torch.full((4, 4), val + 3, dtype=torch.int8), torch.ones((4, 1), dtype=torch.int32)),
        )
        host_tier = object.__new__(MegaMoeDynamicHostTier)
        host_tier.weights = MegaMoeWeights(
            (torch.full((4, 4), val + 4, dtype=torch.int8), torch.empty((0,), dtype=torch.int32)),
            (torch.full((4, 4), val + 5, dtype=torch.int8), torch.empty((0,), dtype=torch.int32)),
        )
        csf_scales = MegaMoeCsfScales(
            l1_packets=torch.full((4, 8), val + 6, dtype=torch.uint8),
            l1_overflow=torch.full((4, 2), val + 7, dtype=torch.uint8),
            l2_packets=torch.full((4, 8), val + 8, dtype=torch.uint8),
            l2_overflow=torch.full((4, 2), val + 9, dtype=torch.uint8),
        )
        return MegaMoeLayerWeights(
            routed, shared, None, host_tier, torch.arange(4, dtype=torch.int32), csf_scales=csf_scales,
        )

    w0 = _make_layer_w(1)
    w1 = _make_layer_w(10)
    fake_model = SimpleNamespace(
        model=SimpleNamespace(layers=[object(), object()]),
        draft=None,
        parameters=lambda: (),
        named_parameters=lambda **kw: (),
        named_buffers=lambda **kw: (),
        named_modules=lambda: (),
        experts=SimpleNamespace(weights={"layers.0.ffn": w0, "layers.1.ffn": w1}),
    )

    decl = declare_reference_weights(fake_model, zero_trim_layers=("layers.1.ffn",))
    view_names = {name for name, *_ in declared_views(decl)}
    # Layer 0 declares routed + shared + host_tier + csf_scales; Layer 1 omits routed HBM cache
    # while preserving permanently resident HBM csf_scales.
    assert any(n.startswith("weights.layers[0].routed.") for n in view_names)
    assert any(n.startswith("weights.layers[0].shared.") for n in view_names)
    assert any(n.startswith("weights.layers[0].host_tier.") for n in view_names)
    assert any(n.startswith("weights.layers[0].csf_scales.") for n in view_names)
    assert not any(n.startswith("weights.layers[1].routed.") for n in view_names)
    assert any(n.startswith("weights.layers[1].shared.") for n in view_names)
    assert any(n.startswith("weights.layers[1].host_tier.") for n in view_names)
    for field in ("l1_packets", "l1_overflow", "l2_packets", "l2_overflow"):
        assert f"weights.layers[1].csf_scales.{field}" in view_names


def test_sm103_config_tiled_weights_roundtrip_and_validation(options, tmp_path):
    tiled = replace(options, tiled_weights=True)
    data = tiled.to_dict()
    assert data["tiled_weights"] is True
    path = tmp_path / "sm103-tiled.json"
    path.write_text(json.dumps(data))
    assert SM103Config.load(path) == tiled

    with pytest.raises(ValueError, match="must be booleans"):
        SM103Config(options.placements, tiled_weights=1)
    bad_path = tmp_path / "sm103-bad-tiled.json"
    bad_path.write_text(json.dumps({**data, "tiled_weights": "yes"}))
    with pytest.raises(ValueError, match="must be booleans"):
        SM103Config.load(bad_path)


def test_sm103_prefill_optimizations_binding_and_capability_gate(monkeypatch):
    import sys
    import types
    from hyperflare_recipes.components.sm103_mhc_overlap import (
        _CachedKvIndexPrefillAttn,
        _CachedMqaPrefillPSum,
        _PrefillSwaOverlapForward,
        bind_sm103_prefill_optimizations,
    )

    def _make_attn():
        idx = types.SimpleNamespace(_compute_prefill_p_sum=lambda *a, **kw: None)
        return types.SimpleNamespace(
            use_swa=True,
            has_packed_kv=True,
            is_sparse=True,
            kv_swa_norm=object(),
            _prepare_prefill_kv=lambda *a, **kw: None,
            _prefill_attention=lambda *a, **kw: None,
            forward=lambda *a, **kw: None,
            index_attn=idx,
        )

    # Older deep_gemm lacking get_mqa_logits_metadata/schedule_meta skips _CachedMqaPrefillPSum cleanly.
    old_dg = types.ModuleType("deep_gemm")
    old_dg.fp8_fp4_mqa_logits = lambda q, kv, weights, starts, ends, max_seqlen_k=0: None
    monkeypatch.setitem(sys.modules, "deep_gemm", old_dg)
    attn_old = _make_attn()
    bind_sm103_prefill_optimizations(attn_old)
    assert isinstance(attn_old.forward, _PrefillSwaOverlapForward)
    assert isinstance(attn_old._prefill_attention, _CachedKvIndexPrefillAttn)
    assert not isinstance(attn_old.index_attn._compute_prefill_p_sum, _CachedMqaPrefillPSum)

    # deep_gemm exposing both get_mqa_logits_metadata and schedule_meta binds _CachedMqaPrefillPSum.
    capable_dg = types.ModuleType("deep_gemm")
    capable_dg.get_mqa_logits_metadata = lambda starts, ends, num_kv, num_heads: None
    capable_dg.fp8_fp4_mqa_logits = lambda q, kv, weights, starts, ends, max_seqlen_k=0, schedule_meta=None: None
    monkeypatch.setitem(sys.modules, "deep_gemm", capable_dg)
    attn_new = _make_attn()
    bind_sm103_prefill_optimizations(attn_new)
    assert isinstance(attn_new.forward, _PrefillSwaOverlapForward)
    assert isinstance(attn_new._prefill_attention, _CachedKvIndexPrefillAttn)
    assert isinstance(attn_new.index_attn._compute_prefill_p_sum, _CachedMqaPrefillPSum)


def test_sm103_prefill_custom_op_fake_contracts(monkeypatch):
    import sys
    import types
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import sm103_mhc_overlap as mhc

    fake_dg = types.ModuleType("deep_gemm")
    fake_dg.get_num_sms = lambda: 148
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg)

    with FakeTensorMode():
        m, h = 16, 128
        x = torch.empty((m, h), dtype=torch.bfloat16)
        res = torch.empty((m, 4, h), dtype=torch.bfloat16)
        pre = torch.empty((m, 4, 1), dtype=torch.float32)
        post = torch.empty((m, 4, 1), dtype=torch.float32)
        comb = torch.empty((m, 4, 4), dtype=torch.float32)
        fn = torch.empty((4 * h, 24), dtype=torch.bfloat16)
        scales = torch.empty((3,), dtype=torch.float32)
        bases = torch.empty((24,), dtype=torch.float32)
        nw = torch.empty((h,), dtype=torch.bfloat16)
        y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn)
        y_sf = torch.empty((m, h // 128), dtype=torch.int32)
        torch.ops.flare.sm103_mega_mhc_no_bf16(
            x, res, pre, post, comb, fn, scales, bases,
            4, 1e-20, 1e-6, 2.0, 1e-6, 20, nw, 1e-20, 1.0,
            res.clone(), pre.clone(), post.clone(), comb.clone(), y_fp8, y_sf,
        )

        kv_swa = torch.empty((m, 1, h), dtype=torch.bfloat16)
        positions = torch.empty((m,), dtype=torch.int32)
        cos_sin = torch.empty((64, 64), dtype=torch.float32)
        swa_cache = torch.empty((4, 128, h), dtype=torch.uint8)
        load_seg = torch.empty((3, 4), dtype=torch.int32)
        slot_map = torch.empty((m,), dtype=torch.int32)
        kv = torch.empty((128 + m, 1, h), dtype=torch.bfloat16)
        q_b = torch.empty((m, 4, h), dtype=torch.bfloat16)
        torch.ops.flare.sm103_swa_kv_prefill_aux(
            kv_swa, nw, positions, cos_sin, swa_cache, load_seg, slot_map, kv,
            128, 1e-6, 64, True, 64, 128, 0,
        )
        # Join retains all transient metadata inputs read by aux_swa_stream.
        torch.ops.flare.sm103_swa_kv_prefill_join(
            q_b, kv_swa, positions, load_seg, slot_map, swa_cache, kv, 0,
        )

        starts = torch.empty((1024,), dtype=torch.int32)
        ends = torch.empty((1024,), dtype=torch.int32)
        meta = torch.ops.flare.sm103_mqa_logits_metadata(starts, ends, 2048, 32)
        expected_words = ((3 * 148 + 1) // 2) * 2 + 2 * (1024 // (128 // 32))
        assert tuple(meta.shape) == (expected_words,)
        assert meta.dtype == torch.int32

        q = torch.empty((1024, 32, 128), dtype=torch.float8_e4m3fn)
        qs = torch.empty((1024, 32, 1), dtype=torch.float32)
        k = torch.empty((2048, 128), dtype=torch.float8_e4m3fn)
        ks_sf = torch.empty((2048, 1), dtype=torch.float32)
        weights = torch.empty((1024, 32), dtype=torch.bfloat16)
        logits = torch.ops.flare.sm103_index_dense_scheduled(
            q, qs, k, ks_sf, weights, starts, ends, 2048, meta,
        )
        assert tuple(logits.shape) == (1024, 2048)
        assert logits.dtype == torch.bfloat16
    assert mhc._swa_kv_prefill_join is not None


def test_sm103_prefill_caches_isolate_metadata_and_key_on_ks_ke_identity(monkeypatch):
    import sys
    import types
    import torch
    from hyperflare_recipes.components import sm103_mhc_overlap as mhc

    # _CachedKvIndexPrefillAttn must not mutate input_metadata.mlp_relu_schedule_metadata.
    cat_calls = []
    attn_backend = types.ModuleType("deepinfer.model_executor.layers.attention_backend")
    attn_backend.prefill_attn_varlen_sparse = lambda q_b, kv, kv_index, scale, **kw: (kv_index, None)
    kv_index_mod = types.ModuleType("deepinfer.model_executor.layers.tilelang_ops.kv_index_cat")

    def _fake_kv_index_cat(swa_idx, ca_idx, cached, cur):
        cat_calls.append((swa_idx, ca_idx, cached, cur))
        return torch.full((4,), len(cat_calls), dtype=torch.int32)

    kv_index_mod.kv_index_cat = _fake_kv_index_cat
    for name, mod in (
        ("deepinfer", types.ModuleType("deepinfer")),
        ("deepinfer.model_executor", types.ModuleType("deepinfer.model_executor")),
        ("deepinfer.model_executor.layers", types.ModuleType("deepinfer.model_executor.layers")),
        ("deepinfer.model_executor.layers.attention_backend", attn_backend),
        ("deepinfer.model_executor.layers.tilelang_ops", types.ModuleType("deepinfer.model_executor.layers.tilelang_ops")),
        ("deepinfer.model_executor.layers.tilelang_ops.kv_index_cat", kv_index_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    attn_stub = types.SimpleNamespace(
        use_swa=True,
        has_packed_kv=True,
        is_sparse=True,
        softmax_scale=1.0,
        attn_sink_params=None,
        _fused_norm_rope_cast_kwargs=lambda pos: {},
    )
    wrapper = mhc._CachedKvIndexPrefillAttn(attn_stub)
    meta_sentinel = {"existing": 1}
    im = types.SimpleNamespace(positions=torch.arange(4, dtype=torch.int32), mlp_relu_schedule_metadata=meta_sentinel)
    ca_idx = torch.zeros((4, 2), dtype=torch.int32)
    swa_idx = torch.zeros((4, 2), dtype=torch.int32)
    out1 = wrapper(torch.zeros((4, 1)), torch.zeros((8, 1)), ca_idx, swa_idx, 128, 4, im)
    out2 = wrapper(torch.zeros((4, 1)), torch.zeros((8, 1)), ca_idx, swa_idx, 128, 4, im)
    assert len(cat_calls) == 1
    assert torch.equal(out1, out2)
    assert im.mlp_relu_schedule_metadata == {"existing": 1}

    # _CachedMqaPrefillPSum must distinguish distinct ks/ke tensors and tolerate None cache.
    meta_calls = []
    monkeypatch.setattr(
        mhc,
        "_mqa_logits_metadata",
        lambda ks, ke, num_kv, num_heads: (meta_calls.append((id(ks), id(ke))), torch.tensor([len(meta_calls)]))[1],
    )
    monkeypatch.setattr(
        mhc,
        "_index_dense_scheduled",
        lambda q, qs, k, ksf, w, ks, ke, width, sched: sched,
    )
    idx_stub = types.SimpleNamespace(ratio_key="2", max_kv_len=2048)
    psum = mhc._CachedMqaPrefillPSum(idx_stub)
    q = (torch.zeros((1024, 32, 8)), torch.zeros((1024, 32, 1)))
    kv = (torch.zeros((2048, 8)), torch.zeros((2048, 1)))
    weights = torch.zeros((1024, 32))
    chunk = slice(0, 1024)
    clr = types.SimpleNamespace(candidate_mqa_schedule_metadata={})
    im_enc = types.SimpleNamespace(ks={"2": torch.zeros(1024, dtype=torch.int32)}, ke={"2": torch.ones(1024, dtype=torch.int32)})
    im_cons = types.SimpleNamespace(ks={"2": torch.zeros(1024, dtype=torch.int32)}, ke={"2": torch.ones(1024, dtype=torch.int32)})
    r1 = psum(q, kv, weights, im_enc, chunk, None, 0, clr)
    r2 = psum(q, kv, weights, im_enc, chunk, None, 0, clr)
    r3 = psum(q, kv, weights, im_cons, chunk, None, 0, clr)
    assert int(r1.item()) == int(r2.item()) == 1
    assert int(r3.item()) == 2
    assert len(meta_calls) == 2

    # candidate_mqa_schedule_metadata=None computes metadata directly without raising.
    clr_none = types.SimpleNamespace(candidate_mqa_schedule_metadata=None)
    r4 = psum(q, kv, weights, im_enc, chunk, None, 0, clr_none)
    assert int(r4.item()) == 3


def test_sm103_prefill_8192_ladder_and_small_rows(options, tmp_path):
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.components.sm103_projection import LOW_LATENCY_FP8_MAX_ROWS
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig

    default_params = PreparationConfig().parameters
    cfg = PreparationConfig(
        devices=(0,),
        sm103=options,
        kernel_cache=tmp_path,
        parameters=replace(
            default_params,
            max_concurrency=16,
            prefill_chunk=8192,
            speculation=SpeculationParameters(
                draft_tokens=7,
                max_draft_tokens=7,
                token_capacity=192,
                packed_verification=True,
                draft_prefix_selection="gpu",
                graph_budget=64,
            ),
        ),
    )
    assert cfg.prefill_capacities == (128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
    assert 128 <= LOW_LATENCY_FP8_MAX_ROWS
    target_small_rows = sorted({
        *(r for r in cfg.batch_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
        *(r for r in cfg.prefill_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
    })
    assert 128 in target_small_rows
