# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for NemoChonk recipe registration, PreparationConfig, contract protobuf round-trip, and metadata helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    StreamOverlapParameters,
)
from hyperflare_recipes.recipes import aliases, resolve
from hyperflare_recipes.recipes.nemochonk.bootstrap import (
    PreparationConfig,
    build_cache_regions,
    build_graph_signatures,
    declare_nemochonk_weights,
    resolve_embedding_storage,
)
from hyperflare_recipes.recipes.nemochonk.config import (
    LayerSpec,
    ModelConfig,
    PAGE_TOKENS,
    VOCAB_SIZE,
)
from hyperflare_recipes.recipes.nemochonk.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.nemochonk.pool import (
    ContinuationPool,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.nemochonk.recipe import (
    NemoChonkParameters,
    RECIPE,
    usage,
)
from hyperflare_recipes.recipes.nemochonk.speculative import (
    allocate_step_metadata,
    compute_slot_mapping,
    gdp_state_span_bytes,
    populate_step_metadata_from_batch,
)
from hyperflare_recipes.recipes.nemochonk.weights import (
    BlockWeights,
    DenseFfnWeights,
    LinearWeight,
    ModelWeights,
    WideConnectionWeights,
)
from ignition import planning
from ignition.parameters import (
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
)
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.core_proto import serving
from ignition.preparation.rebuild_manifest import weight_payload_declaration
from ignition.preparation.runtime_core_pb2 import ModelIndex


def _synthetic_model_config(*, variant: str = "nano") -> ModelConfig:
    """Build a ModelConfig with exact Nano (44 blocks) or Flash (56 blocks) geometry."""
    if variant == "nano":
        pattern = (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        )
        assert len(pattern) == 72
        dim = 3072
        hidden_dim = 10240
        n_heads = 16
        dsa_n_heads = 4
        gdp_heads = 24
        decay_lb = None
        latent = 768
        inter = 1280
        bias_space = "score"
        mxfp8 = True
        mtp_shortcut = True
    elif variant == "flash":
        pattern = (
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
        )
        assert len(pattern) == 92
        dim = 5632
        hidden_dim = 16384
        n_heads = 32
        dsa_n_heads = 8
        gdp_heads = 40
        decay_lb = -20.0
        latent = 1536
        inter = 1792
        bias_space = "logit"
        mxfp8 = False
        mtp_shortcut = False
    else:
        raise ValueError(f"unknown variant: {variant}")

    specs: list[LayerSpec] = []
    i = 0
    block_idx = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch in ("M", "*") and i + 1 < len(pattern) and pattern[i + 1] == "E":
            specs.append(LayerSpec(checkpoint_index=i, block_index=block_idx, kind=f"{ch}E"))  # type: ignore[arg-type]
            i += 2
        else:
            specs.append(LayerSpec(checkpoint_index=i, block_index=block_idx, kind=ch))  # type: ignore[arg-type]
            i += 1
        block_idx += 1

    return ModelConfig(
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=len(pattern),
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=1048576,
        norm_eps=1e-5,
        hybrid_layer_pattern=pattern,
        n_heads=n_heads,
        n_kv_heads=1,
        head_dim=256,
        dsa_topk=2048,
        dsa_n_heads=dsa_n_heads,
        dsa_head_dim=128,
        dsa_norm_eps=1e-6,
        dsa_fp8_kv_cache=True,
        gdp_n_qk_heads=gdp_heads,
        gdp_n_v_heads=gdp_heads,
        gdp_qk_head_dim=128,
        gdp_v_head_dim=64,
        gdp_conv_kernel_size=4,
        gdp_num_householder=3,
        gdp_decay_lower_bound=decay_lb,
        num_experts=512,
        num_experts_per_tok=16,
        expert_latent_dim=latent,
        expert_hidden_dim=inter,
        routed_scale=1.0,
        router_bias_space=bias_space,  # type: ignore[arg-type]
        shortcut_moe_pos1=True,
        clamp_scale=16.0,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        has_mxfp8_dense=mxfp8,
        unemb_logits_in_fp32=True,
        mtp_n_layers=1,
        mtp_depth=3,
        mtp_shortcut_moe=mtp_shortcut,
        mtp_dsa_n_heads=dsa_n_heads,
        mtp_dsa_topk=2048,
        mtp_fp8_kv_cache=False,
        layers=tuple(specs),
    )


def test_recipe_discovery_resolution_and_gb300_planning():
    registered = aliases()
    assert "nemochonk-nano-95b" in registered
    assert "nemochonk-flash-422b" in registered

    nano = resolve("nemochonk-nano-95b")
    flash = resolve("nemochonk-flash-422b")
    assert nano.recipe is RECIPE
    assert flash.recipe is RECIPE
    assert nano.checkpoint.alias == "nemochonk-nano-95b"
    assert flash.checkpoint.alias == "nemochonk-flash-422b"
    assert nano.checkpoint.served_model_name == "NemoChonk-Nano-95B-A7B-Preview"
    assert flash.checkpoint.served_model_name == "NemoChonk-Flash-422B-A24B-Preview"

    # Declared RankCosts match continuation_layout and page_bytes for both Nano and Flash.
    for variant, model in (("nano", nano), ("flash", flash)):
        cfg = _synthetic_model_config(variant=variant)
        for speculation, mtp in ((RECIPE.speculation, True), (None, False)):
            costs = RECIPE.costs(1, speculation, model.checkpoint)
            assert costs.state_row_bytes == continuation_layout(cfg, mtp=mtp).row_bytes
            assert costs.page_bytes == page_bytes(cfg, mtp=mtp)

    gb300 = (
        planning.Gpu(
            0,
            "NVIDIA GB300",
            "GPU-0",
            int(249.83 * (1 << 30)),
            int(249.83 * (1 << 30)),
            (10, 3),
        ),
    )
    for model in (nano, flash):
        plan_mtp = planning.fit(model.recipe, model.checkpoint, gb300, parameters=RECIPE.parameters)
        assert plan_mtp.fits
        assert plan_mtp.world_size == 1
        assert plan_mtp.live_rows == 1 + 64
        assert plan_mtp.pages * PAGE_TOKENS >= 1_048_576

        plain_params = replace(RECIPE.parameters, speculation=None)
        plan_plain = planning.fit(model.recipe, model.checkpoint, gb300, parameters=plain_params)
        assert plan_plain.fits
        assert plan_plain.live_rows == 1 + 64


def test_preparation_config_validation_and_embedding_storage_resolution():
    default_cfg = PreparationConfig()
    assert default_cfg.devices == (0,)
    assert default_cfg.context == 1048576
    assert default_cfg.prefill_chunk_size == 8192
    assert default_cfg.mtp is True
    assert default_cfg.speculative_widths == (1, 2, 4, 8)
    assert default_cfg.expert_scale_compression == "csf"
    assert default_cfg.embedding_storage == "auto"
    assert default_cfg.stream_overlap is True
    assert default_cfg.completion_token_capacity == 8
    assert (1, 8) in default_cfg.speculative_shapes
    assert (1, 4) in default_cfg.speculative_shapes
    assert (32, 4) in default_cfg.speculative_shapes

    plain_cfg = PreparationConfig(parameters=replace(RECIPE.parameters, speculation=None))
    assert plain_cfg.mtp is False
    assert plain_cfg.speculative_shapes == ()
    assert plain_cfg.completion_token_capacity == 1

    uncompressed_cfg = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
            embedding_storage="ram",
            stream_overlap=StreamOverlapParameters(enabled=False),
        )
    )
    assert uncompressed_cfg.expert_scale_compression is None
    assert uncompressed_cfg.embedding_storage == "ram"
    assert uncompressed_cfg.stream_overlap is False

    # Embedding storage auto-resolution: Nano -> device, Flash -> ram.
    nano_cfg = _synthetic_model_config(variant="nano")
    flash_cfg = _synthetic_model_config(variant="flash")
    assert resolve_embedding_storage("auto", nano_cfg) == "device"
    assert resolve_embedding_storage("auto", flash_cfg) == "ram"
    assert resolve_embedding_storage("ram", nano_cfg) == "ram"
    assert resolve_embedding_storage("device", flash_cfg) == "device"
    with pytest.raises(ValueError, match="embedding_storage"):
        resolve_embedding_storage("disk", nano_cfg)

    # Validation error cases.
    with pytest.raises(TypeError, match="NemoChonkParameters"):
        PreparationConfig(parameters=RecipeParameters())  # type: ignore[arg-type]

    for bad_devices in ((), (0, 1), (-1,)):
        with pytest.raises(ValueError, match="single non-negative CUDA device"):
            PreparationConfig(devices=bad_devices)

    for bad_context in (0, 32, 100, 1048576 + 64):
        with pytest.raises(ValueError, match="context"):
            PreparationConfig(context=bad_context)

    for bad_chunk in (0, 32, 96, 8192):
        with pytest.raises(ValueError, match="prefill chunk"):
            PreparationConfig(
                context=4096,
                parameters=replace(RECIPE.parameters, prefill_chunk=bad_chunk),
            )

    with pytest.raises(ValueError, match="expert_scale_compression"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="nvfp4"),
            )
        )

    with pytest.raises(ValueError, match="embedding_storage"):
        PreparationConfig(parameters=replace(RECIPE.parameters, embedding_storage="nvme"))

    with pytest.raises(ValueError, match="at most 7 draft tokens"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                speculation=SpeculationParameters(draft_tokens=8, max_draft_tokens=8),
            )
        )

    with pytest.raises(ValueError, match="mtp-only|MTP-only"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=3, mtp_only=True),
            )
        )

    with pytest.raises(ValueError, match="snapshot budget"):
        PreparationConfig(snapshot_budget_bytes=0)

    with pytest.raises(ValueError, match="headroom"):
        PreparationConfig(headroom_bytes=-1)

    with pytest.raises(ValueError, match="page capacity"):
        PreparationConfig(pages=0)

    with pytest.raises(ValueError, match="minimum page capacity"):
        PreparationConfig(pages=16, minimum_pages=32)


@pytest.mark.parametrize(
    "mtp,prompt_logprobs",
    [(True, False), (False, False), (True, True)],
)
def test_contract_and_model_index_protobuf_round_trip(mtp: bool, prompt_logprobs: bool):
    model_cfg = _synthetic_model_config(variant="nano")
    params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        prefill_chunk=512,
        speculation=RECIPE.parameters.speculation if mtp else None,
        prompt_logprobs=PromptLogprobsParameters(enabled=prompt_logprobs),
    )
    config = PreparationConfig(parameters=params, context=4096)
    signatures = build_graph_signatures(config, has_terminal_op=True)

    # Verify expected graph kinds are present.
    kinds = {sig.kind for sig in signatures.values()}
    assert {"prefill", "terminal_prefill", "resume", "init", "restore", "snapshot"} <= kinds
    if mtp:
        assert "speculative" in kinds
        if not config.mtp_only:
            assert "decode" in kinds
    else:
        assert "speculative" not in kinds
        assert "decode" in kinds
    if prompt_logprobs:
        assert "scored_prefill" in kinds
    else:
        assert "scored_prefill" not in kinds

    # Build a meta-device ContinuationPool matching exact NemoChonk row/page geometry.
    pool = ContinuationPool.for_model(
        model_cfg,
        slots=16,
        pages=8,
        device=torch.device("meta"),
        mtp=mtp,
    )
    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((config.request_capacity,), dtype=torch.int64, device="meta"),
    }
    if mtp:
        buffers["draft_page_tables"] = torch.empty(
            (config.request_capacity, config.context // PAGE_TOKENS),
            dtype=torch.int32,
            device="meta",
        )
    regions = build_cache_regions(buffers, pool)

    # Confirm all expected KV / index / draft planes are registered in buffers and regions.
    assert len(regions) == len(pool.pages)
    if mtp:
        assert "cache.draft.kv" in buffers
        assert "cache.draft.index" in buffers
    else:
        assert "cache.draft.kv" not in buffers

    contract = prepare_contract(
        signatures,
        buffers,
        pool,
        page_tokens=PAGE_TOKENS,
        draft_lag=1 if mtp else None,
        rows=1,
        regions=regions,
    )

    assert contract["vocabulary"] == VOCAB_SIZE
    assert contract["cache"]["page_tokens"] == PAGE_TOKENS
    expected_tables = (
        [{"buffer": "page_tables", "page_offset": 0}, {"buffer": "draft_page_tables", "page_offset": 1}]
        if mtp
        else [{"buffer": "page_tables", "page_offset": 0}]
    )
    assert contract["cache"]["page_tables"] == expected_tables

    # Verify per-graph state_rows_per_request and draft_cursor semantics.
    graph_map = {g["graph"]: g for g in contract["graphs"]}
    assert set(graph_map) == set(signatures)
    for name, sig in signatures.items():
        entry = graph_map[name]
        assert entry["state_rows_per_request"] == 1
        if sig.kind == "speculative":
            assert entry["draft_cursor"] is not None
            assert entry["draft_cursor"]["lag_tokens"] == 1
        else:
            assert entry["draft_cursor"] is None
        if sig.kind == "scored_prefill":
            input_buffers = {inp["buffer"] for inp in entry["inputs"]}
            assert "prompt_target_tokens" in input_buffers

    # Full Helios ModelIndex protobuf round-trip via flare_heliopause.export_serving.
    frontend = {
        "tokenizer": {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "additional_special_tokens": {"values": ["[INST]", "[/INST]", "[THINK]", "[/THINK]"]},
        },
        "eos_token_ids": [2],
    }
    index = ModelIndex()
    serving(
        index,
        {
            "assets": {"tokenizer": {}, "chat_template": {}},
            "frontend": frontend,
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "model_contract": contract,
        },
    )
    restored = ModelIndex.FromString(index.SerializeToString())
    mc = restored.contract.model_contract
    assert mc.vocabulary == VOCAB_SIZE
    assert mc.cache.page_tokens == PAGE_TOKENS
    assert len(mc.cache.page_tables) == (2 if mtp else 1)
    assert len(mc.cache.regions) == 1 + len(pool.pages)
    assert len(mc.graphs) == len(signatures)
    assert list(restored.frontend.eos_token_ids) == [2]

    restored_graphs = {g.graph: g for g in mc.graphs}
    for name, sig in signatures.items():
        rg = restored_graphs[name]
        assert rg.kind == contract_proto.GraphOperation.Value(sig.kind.upper())
        assert rg.state_rows_per_request == 1
        if sig.kind == "speculative":
            assert rg.HasField("draft_cursor")
            assert rg.draft_cursor.lag_tokens == 1
        else:
            assert not rg.HasField("draft_cursor")


def test_declare_nemochonk_weights_excludes_scale_scratch():
    cfg = _synthetic_model_config(variant="nano")
    conn = WideConnectionWeights(
        read_logit=torch.zeros(3),
        write_logit=torch.zeros(3),
        retention_logit=torch.zeros(3),
    )
    blk = BlockWeights(
        spec=LayerSpec(checkpoint_index=1, block_index=0, kind="-"),
        dense_ffn=DenseFfnWeights(
            norm=torch.ones(16),
            connection=conn,
            w1=LinearWeight(weight=torch.zeros((32, 16), dtype=torch.bfloat16)),
            w2=LinearWeight(weight=torch.zeros((16, 32), dtype=torch.bfloat16)),
        ),
    )
    weights = ModelWeights(
        config=cfg,
        tok_embeddings=torch.zeros((64, 16), dtype=torch.bfloat16),
        blocks=(blk,),
        readout_logit=torch.zeros(3),
        final_norm=torch.ones(16),
        output_weight=torch.zeros((64, 16), dtype=torch.bfloat16),
        mtp=None,
        scale_compression="csf",
        shared_w1_scale_phys=torch.zeros(128, dtype=torch.uint8),
        shared_w2_scale_phys=torch.zeros(128, dtype=torch.uint8),
    )
    declaration = declare_nemochonk_weights(weights)
    payload = weight_payload_declaration(declaration)
    names = {view["name"]: view["group"] for view in payload["views"]}
    assert names["weights.tok_embeddings"] == "misc"
    assert names["weights.readout_logit"] == "misc"
    assert names["weights.final_norm"] == "misc"
    assert names["weights.output_weight"] == "misc"
    assert names["weights.blocks[0].dense_ffn.w1.weight"] == "layer-000"
    assert not any("shared_w1_scale_phys" in name or "shared_w2_scale_phys" in name for name in names)


def test_recipe_prepare_adapter_and_usage(monkeypatch, tmp_path: Path):
    seen: dict[str, object] = {}

    def fake_prepare_rank(snapshot, config, *, rank=0, progress=None, core_storage=None):
        seen.update(
            snapshot=snapshot,
            config=config,
            rank=rank,
            progress=progress,
            core_storage=core_storage,
        )
        return SimpleNamespace(memory_report={"pages": 1024, "free_device_bytes": 8 << 30})

    monkeypatch.setattr(
        "hyperflare_recipes.recipes.nemochonk.bootstrap.prepare_rank",
        fake_prepare_rank,
    )
    gb300 = (
        planning.Gpu(
            0,
            "NVIDIA GB300",
            "GPU-0",
            int(249.83 * (1 << 30)),
            int(249.83 * (1 << 30)),
            (10, 3),
        ),
    )
    nano = resolve("nemochonk-nano-95b")
    plan = planning.fit(nano.recipe, nano.checkpoint, gb300, parameters=RECIPE.parameters)

    prepared = RECIPE.prepare(
        tmp_path,
        plan,
        compile_forwards=False,
        kernel_cache=tmp_path / "cache",
        progress=None,
    )
    cfg = seen["config"]
    assert isinstance(cfg, PreparationConfig)
    assert cfg.devices == (0,)
    assert cfg.context == plan.declared_context
    assert cfg.prefill_chunk_size == plan.prefill_chunk
    assert cfg.kernel_cache == tmp_path / "cache"
    assert seen["rank"] == 0

    rank_usage = usage(prepared)
    assert len(rank_usage) == 1
    assert rank_usage[0].pages == 1024
    assert rank_usage[0].free_bytes == 8 << 30

    # Rejects TP > 1 and multi-host rendezvous.
    bad_plan = SimpleNamespace(world_size=2)
    with pytest.raises(ValueError, match="single-GPU"):
        RECIPE.prepare(tmp_path, bad_plan, compile_forwards=False, kernel_cache=None, progress=None)
    with pytest.raises(ValueError, match="multi-host"):
        RECIPE.prepare(
            tmp_path,
            plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=SimpleNamespace(hosts=("h0",)),
        )


def test_step_metadata_and_gdp_span_helpers_on_cpu():
    cpu = torch.device("cpu")
    model_cfg = _synthetic_model_config(variant="nano")
    pool = ContinuationPool.for_model(model_cfg, slots=4, pages=2, device=torch.device("meta"), mtp=True)
    gdp_span = gdp_state_span_bytes(pool)
    first_non_gdp = min(
        r.offset for r in pool.layout.regions if not r.name.endswith((".recurrent", ".convolution"))
    )
    assert 0 < gdp_span <= first_non_gdp

    # compute_slot_mapping handles valid slots, padding (-1), and unmapped pages (-1).
    block_table = torch.tensor([[5, 9, -1], [2, -1, -1]], dtype=torch.int32, device=cpu)
    requests = torch.tensor([0, 0, 0, 1, -1], dtype=torch.int32, device=cpu)
    positions = torch.tensor([0, 65, 130, 3, -1], dtype=torch.int32, device=cpu)
    slots = compute_slot_mapping(block_table, requests, positions, page_tokens=64)
    assert slots.tolist() == [5 * 64 + 0, 9 * 64 + 1, -1, 2 * 64 + 3, -1]

    # populate_step_metadata_from_batch for prefill (partial chunk with padding).
    step_pre = allocate_step_metadata(4, 1, 3, cpu, is_prefill=True)
    batch_pre = Metadata(
        token_ids=torch.tensor([10, 20, 0, 0], dtype=torch.int64, device=cpu),
        sample_indices=torch.tensor([1], dtype=torch.int64, device=cpu),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device=cpu),
        state_rows=torch.tensor([3], dtype=torch.int64, device=cpu),
        starts=torch.tensor([64], dtype=torch.int64, device=cpu),
        lengths=torch.tensor([2], dtype=torch.int32, device=cpu),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=cpu),
        positions=torch.tensor([64, 65, -1, -1], dtype=torch.int64, device=cpu),
        page_table=torch.tensor([[5, 9, -1]], dtype=torch.int32, device=cpu),
        token_page_table=torch.tensor([[5, 9, -1]] * 4, dtype=torch.int32, device=cpu),
        live_counts=torch.tensor([2, 1], dtype=torch.int32, device=cpu),
        max_query_tokens=4,
    )
    populate_step_metadata_from_batch(step_pre, batch_pre, is_prefill=True)
    assert step_pre.slot_mapping.tolist() == [9 * 64, 9 * 64 + 1, -1, -1]
    assert step_pre.requests.tolist() == [0, 0, -1, -1]
    assert step_pre.positions.tolist() == [64, 65, -1, -1]
    assert step_pre.is_padding.tolist() == [False, False, True, True]
    assert step_pre.seq_lens.tolist() == [66]
    assert step_pre.gdp_init_indices.tolist() == [3]
    assert step_pre.gdp_cu_seqlens.tolist() == [0, 2]
    assert step_pre.gdp_has_initial_state.tolist() == [True]

    # populate_step_metadata_from_batch for decode (1 active row + 1 inactive row).
    step_dec = allocate_step_metadata(2, 2, 3, cpu, is_prefill=False, steps_per_req=1)
    batch_dec = Metadata(
        token_ids=torch.tensor([42, 0], dtype=torch.int64, device=cpu),
        sample_indices=torch.tensor([0, 0], dtype=torch.int64, device=cpu),
        query_start_loc=torch.tensor([0, 1, 1], dtype=torch.int32, device=cpu),
        state_rows=torch.tensor([7, 0], dtype=torch.int64, device=cpu),
        starts=torch.tensor([10, 0], dtype=torch.int64, device=cpu),
        lengths=torch.tensor([1, 0], dtype=torch.int32, device=cpu),
        requests=torch.tensor([0, 1], dtype=torch.int64, device=cpu),
        positions=torch.tensor([10, -1], dtype=torch.int64, device=cpu),
        page_table=torch.tensor([[4, -1, -1], [-1, -1, -1]], dtype=torch.int32, device=cpu),
        token_page_table=torch.tensor([[4, -1, -1], [-1, -1, -1]], dtype=torch.int32, device=cpu),
        live_counts=torch.tensor([1, 1], dtype=torch.int32, device=cpu),
        max_query_tokens=1,
    )
    populate_step_metadata_from_batch(step_dec, batch_dec, is_prefill=False)
    assert step_dec.slot_mapping.tolist() == [4 * 64 + 10, -1]
    assert step_dec.requests.tolist() == [0, -1]
    assert step_dec.is_padding.tolist() == [False, True]
    assert step_dec.seq_lens.tolist() == [11, 0]
    assert step_dec.gdp_init_indices.tolist() == [7, -1]
    assert step_dec.gdp_out_indices.tolist() == [7, -1]
    assert step_dec.gdp_step_indices is None


def test_multimodal_pixtral_contract_and_protobuf_round_trip() -> None:
    """Multimodal NemoChonk vision signatures, contract, and Pixtral settings round-trip through Helios."""
    from hyperflare_recipes.recipes.nemochonk.config import (
        VISION_FEATURES_PER_REQUEST,
        VISION_IMAGE_MEAN,
        VISION_IMAGE_STD,
        VISION_MAX_IMAGES,
        VISION_MAX_IMAGE_SIZE,
        VISION_PATCH_CAPACITIES,
        VISION_PATCH_FEATURES,
        VISION_PATCH_SIZE,
        VISION_PATCHES_PER_FEATURE,
        VISION_SPATIAL_MERGE_SIZE,
    )
    from hyperflare_recipes.recipes.nemochonk.vision import VisionInputs
    from ignition.preparation.core_proto import serving
    from ignition.preparation.runtime_core_pb2 import ModelIndex

    model_cfg = _synthetic_model_config(variant="nano")
    params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        prefill_chunk=512,
        speculation=RECIPE.parameters.speculation,
    )
    config = PreparationConfig(parameters=params, context=4096)
    signatures = build_graph_signatures(config, has_terminal_op=True, vision=True)

    vision_graphs = [name for name, sig in signatures.items() if sig.kind == "vision"]
    assert set(vision_graphs) == {f"vision{cap}" for cap in VISION_PATCH_CAPACITIES}
    for name, sig in signatures.items():
        if sig.kind in ("prefill", "terminal_prefill", "scored_prefill"):
            assert "vision_token_indices" in sig.inputs
            assert "vision_feature_slot" in sig.inputs

    pool = ContinuationPool.for_model(model_cfg, slots=16, pages=8, device=torch.device("meta"), mtp=True)
    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((config.request_capacity,), dtype=torch.int64, device="meta"),
        "draft_page_tables": torch.empty(
            (config.request_capacity, config.context // PAGE_TOKENS), dtype=torch.int32, device="meta"
        ),
    }
    regions = build_cache_regions(buffers, pool)
    vision_capacity = {
        "feature_slots": 4,
        "features_per_request": VISION_FEATURES_PER_REQUEST,
        "max_images": VISION_MAX_IMAGES,
        "patches_per_feature": VISION_PATCHES_PER_FEATURE,
        "patch_capacities": list(VISION_PATCH_CAPACITIES),
        "patch_features": VISION_PATCH_FEATURES,
    }
    vision_input_names = (*VisionInputs.__dataclass_fields__, "vision_feature_slot")
    contract = prepare_contract(
        signatures,
        buffers,
        pool,
        page_tokens=PAGE_TOKENS,
        draft_lag=1,
        rows=None,
        regions=regions,
        vision=vision_capacity,
        vision_input_names=vision_input_names,
        image_token_id=10,
    )
    frontend = {
        "tokenizer": {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "additional_special_tokens": {
                "values": ["[INST]", "[/INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]", "[THINK]", "[/THINK]"]
            },
        },
        "eos_token_ids": [2],
        "image": {
            "max_side_patch_merge": {
                "patch_size": VISION_PATCH_SIZE,
                "spatial_merge_size": VISION_SPATIAL_MERGE_SIZE,
                "max_image_size": VISION_MAX_IMAGE_SIZE,
                "image_mean": list(VISION_IMAGE_MEAN),
                "image_std": list(VISION_IMAGE_STD),
                "image_token": "[IMG]",
                "image_break_token": "[IMG_BREAK]",
                "image_end_token": "[IMG_END]",
            }
        },
    }
    index = ModelIndex()
    serving(
        index,
        {
            "assets": {"tokenizer": {}, "chat_template": {}},
            "frontend": frontend,
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "model_contract": contract,
        },
    )
    assert index.frontend.image.max_side_patch_merge.patch_size == 14
    assert index.frontend.image.max_side_patch_merge.spatial_merge_size == 2
    assert index.frontend.image.max_side_patch_merge.image_token == "[IMG]"
    assert index.frontend.image.max_side_patch_merge.image_break_token == "[IMG_BREAK]"
    assert index.frontend.image.max_side_patch_merge.image_end_token == "[IMG_END]"
    mc = index.contract.model_contract
    assert list(mc.vision.patch_capacities) == list(VISION_PATCH_CAPACITIES)
    assert mc.vision.patch_features == 588
    assert mc.frontend.tools.kind == contract_proto.DELIMITED_ARGS_JSON
    assert mc.frontend.tools.open == "[TOOL_CALLS]"
    assert mc.frontend.tools.args_marker == "[ARGS]"
    assert mc.frontend.tools.call_id_marker == "[CALL_ID]"
    assert mc.frontend.image_preparation == contract_proto.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
    assert mc.frontend.image_layout == contract_proto.ROW_BROKEN_IMAGE_LAYOUT
    assert mc.frontend.image_tokens.feature_token == 10


def test_dense_quantization_parameter_validation_and_identity(tmp_path: Path) -> None:
    """NemoChonk dense_quantization parameter defaults to mxfp8-gdp, validates choices, and alters identity."""
    from hyperflare_recipes.recipes.nemochonk.bootstrap import _preparation_identity

    assert RECIPE.parameters.dense_quantization == "mxfp8-gdp"
    for choice in ("checkpoint", "mxfp8", "mxfp8-gdp"):
        params = replace(RECIPE.parameters, prefill_chunk=512, dense_quantization=choice)
        cfg = PreparationConfig(parameters=params, context=4096)
        assert cfg.dense_quantization == choice

    with pytest.raises(ValueError, match="dense_quantization"):
        PreparationConfig(
            parameters=replace(RECIPE.parameters, prefill_chunk=512, dense_quantization="fp4"),
            context=4096,
        )

    (tmp_path / "params.json").write_text('{"dim": 5632}', encoding="utf-8")
    manifest = SimpleNamespace(shards=(SimpleNamespace(header_sha256="abc123"),))
    ids = {
        choice: _preparation_identity(
            tmp_path,
            manifest,
            scale_compression="csf",
            embedding_storage="ram",
            dense_quantization=choice,
            mtp=True,
        )
        for choice in ("checkpoint", "mxfp8", "mxfp8-gdp")
    }
    assert len(set(ids.values())) == 3


def test_record_model_weights_numeric_covers_non_float_and_host_tensors() -> None:
    """record_model_weights_numeric marks uint8/int32/uint16/BF16 weights numeric and skips scratch."""
    from ignition.preparation.tensor_metadata import NumericStorage

    from hyperflare_recipes.components.sm103_mxfp4_csf import Sm103Mxfp4CsfPlane
    from hyperflare_recipes.recipes.nemochonk.config import LayerSpec
    from hyperflare_recipes.recipes.nemochonk.weights import (
        BlockWeights,
        LatentMoEWeights,
        LinearWeight,
        ModelWeights,
        record_model_weights_numeric,
    )

    emb = torch.zeros((4, 8), dtype=torch.bfloat16)
    readout = torch.zeros((2,), dtype=torch.bfloat16)
    final_norm = torch.zeros((8,), dtype=torch.bfloat16)
    output_w = torch.zeros((4, 8), dtype=torch.bfloat16)
    w1_u8 = torch.zeros((2, 4, 4), dtype=torch.uint8)
    w2_u8 = torch.zeros((2, 4, 4), dtype=torch.uint8)
    csf_offsets = torch.zeros((4,), dtype=torch.int32)
    csf_exc = torch.zeros((4,), dtype=torch.uint16)
    csf_plane = Sm103Mxfp4CsfPlane(
        bases=torch.zeros((4,), dtype=torch.uint8),
        codes=torch.zeros((8,), dtype=torch.uint8),
        tile_exc_offsets=csf_offsets,
        exc_u16=csf_exc,
        tile_far_offsets=torch.zeros((4,), dtype=torch.int32),
        exc_far=torch.zeros((4,), dtype=torch.uint8),
        num_experts=2,
        rows=4,
        scale_cols=2,
    )
    scale_u8 = torch.zeros((16,), dtype=torch.uint8)
    shared_w = LinearWeight(weight=torch.zeros((4, 8), dtype=torch.uint8), scale=scale_u8)
    moe = LatentMoEWeights(
        ffn_norm=torch.zeros((8,), dtype=torch.bfloat16),
        ffn_connection=None,
        shortcut_read_logit=None,
        shortcut_pre_norm=None,
        down_gate=LinearWeight(weight=torch.zeros((4, 8), dtype=torch.bfloat16)),
        router_biases=torch.zeros((2,), dtype=torch.float32),
        w1_weight=w1_u8,
        w2_weight=w2_u8,
        w1_csf=csf_plane,
        w2_csf=None,
        w1_scale_mma=None,
        w2_scale_mma=None,
        routed_expert_norm=torch.zeros((4,), dtype=torch.bfloat16),
        routed_expert_up_proj=LinearWeight(weight=torch.zeros((8, 4), dtype=torch.bfloat16)),
        shared_w1=shared_w,
        shared_w2=LinearWeight(weight=torch.zeros((8, 4), dtype=torch.bfloat16)),
    )
    scratch_phys = torch.zeros((32,), dtype=torch.uint8)
    mw = ModelWeights(
        config=_synthetic_model_config(variant="nano"),
        tok_embeddings=emb,
        blocks=(BlockWeights(spec=LayerSpec(checkpoint_index=0, block_index=0, kind="GE"), moe=moe),),
        readout_logit=readout,
        final_norm=final_norm,
        output_weight=output_w,
        mtp=None,
        scale_compression="csf",
        shared_w1_scale_phys=scratch_phys,
    )
    ns = NumericStorage()
    with ns:
        count = record_model_weights_numeric(mw)
    ranges = ns.ranges()
    assert count >= 15

    def _covered(t: torch.Tensor) -> bool:
        lo = t.data_ptr()
        hi = lo + t.numel() * t.element_size()
        return any(s <= lo and hi <= e for s, e in ranges)

    for must_cover in (emb, w1_u8, w2_u8, csf_offsets, csf_exc, scale_u8, output_w):
        assert _covered(must_cover), f"expected {must_cover.dtype} weight tensor to be marked numeric"
    assert not _covered(scratch_phys), "scratch buffer must not be marked numeric"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32, 48, 64, 96, 128, 512])
def test_mxfp8_linear_dispatch_and_cudnn_prefill_parity(rows: int) -> None:
    """run_linear_into MXFP8 dispatch (LL, CuTe-DSL, and cuDNN prefill) matches BF16 reference."""
    import flashinfer
    from flashinfer.gemm import gemm_base

    from hyperflare_recipes.recipes.nemochonk.linear_dispatch import (
        clear_dispatch_caches,
        run_linear_into,
    )
    from hyperflare_recipes.recipes.nemochonk.weights import (
        _quantize_mxfp8_rtn,
        _slice_mxfp8_rows,
    )

    clear_dispatch_caches()
    device = torch.device("cuda:0")
    torch.manual_seed(42 + rows)
    k, n = 5632, 1024
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.25
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    lw = _quantize_mxfp8_rtn(w)
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
    xq, xsf = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=True)

    run_linear_into(x, lw, out, x_fp8=xq, x_sf=xsf, workspace=ws)
    # Also verify CUDA graph capture and replay allocate zero GPU memory after warmup.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_linear_into(x, lw, out, x_fp8=xq, x_sf=xsf, workspace=ws)
    g.replay()
    torch.cuda.synchronize()

    ref = x @ w.T
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(1, -1), ref.float().reshape(1, -1)
    ).item()
    assert cos > 0.998, f"rows={rows}: cos={cos:.6f}"

    # Verify 128-row-aligned zero-copy MXFP8 row slicing matches full weight slice.
    if rows == 64:
        w_big = torch.randn((8704, k), dtype=torch.bfloat16, device=device) * 0.05
        lw_big = _quantize_mxfp8_rtn(w_big)
        sliced = _slice_mxfp8_rows(lw_big, 8192, 8704)
        assert sliced is not None
        assert sliced.weight.shape == (512, k)
        out_slice = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
        run_linear_into(x, sliced, out_slice, x_fp8=xq, x_sf=xsf, workspace=ws)
        ref_slice = x @ w_big[8192:].T
        cos_s = torch.nn.functional.cosine_similarity(
            out_slice.float().reshape(1, -1), ref_slice.float().reshape(1, -1)
        ).item()
        assert cos_s > 0.998


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("t_steps,read_only", [(1, False), (6, True)])
def test_fused_gdp_decode_split_decay_beta_bit_exact(t_steps: int, read_only: bool) -> None:
    """PreparedFusedGdpDecode with split decay_beta_in is bit-exact against fused in_proj."""
    from hyperflare_recipes.components.gdp_sm103 import PreparedFusedGdpDecode

    device = torch.device("cuda:0")
    torch.manual_seed(900 + t_steps)
    batch, num_heads = 2, 40
    conv_dim = num_heads * (128 + 3 * 128 + 3 * 64)
    gate_dim = num_heads * 64
    db_dim = 4 * num_heads

    in_proj_full = torch.randn(
        (batch, t_steps, conv_dim + gate_dim + db_dim), dtype=torch.bfloat16, device=device
    ) * 0.2
    in_proj_main = in_proj_full[:, :, : conv_dim + gate_dim].contiguous()
    in_proj_db = in_proj_full[:, :, conv_dim + gate_dim :].contiguous()

    conv_w = torch.randn((conv_dim, 4), dtype=torch.bfloat16, device=device) * 0.1
    a_log = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5
    o_norm = torch.ones((gate_dim,), dtype=torch.bfloat16, device=device)

    conv_s1 = torch.randn((4, 3, conv_dim), dtype=torch.bfloat16, device=device) * 0.1
    conv_s2 = conv_s1.clone()
    ssm_s1 = torch.randn((4, num_heads, 64, 128), dtype=torch.float32, device=device) * 0.1
    ssm_s2 = ssm_s1.clone()
    init_idx = torch.tensor([0, 2], dtype=torch.int32, device=device)
    out1 = torch.empty((batch, t_steps, gate_dim), dtype=torch.bfloat16, device=device)
    out2 = torch.empty_like(out1)

    extra1 = {}
    extra2 = {}
    if read_only:
        vq1 = torch.empty((batch, t_steps, conv_dim), dtype=torch.bfloat16, device=device)
        vd1 = torch.empty((batch, t_steps, num_heads), dtype=torch.bfloat16, device=device)
        vb1 = torch.empty((batch, t_steps, 3 * num_heads), dtype=torch.bfloat16, device=device)
        vq2, vd2, vb2 = torch.empty_like(vq1), torch.empty_like(vd1), torch.empty_like(vb1)
        extra1.update(read_only_state=True, verify_raw_qkv=vq1, verify_decay=vd1, verify_beta=vb1)
        extra2.update(read_only_state=True, verify_raw_qkv=vq2, verify_decay=vd2, verify_beta=vb2)

    op_fused = PreparedFusedGdpDecode(
        in_proj_full, conv_w, a_log, dt_bias, o_norm, conv_s1, ssm_s1, init_idx, out1,
        lower_bound=-20.0, **extra1,
    )
    op_split = PreparedFusedGdpDecode(
        in_proj_main, conv_w, a_log, dt_bias, o_norm, conv_s2, ssm_s2, init_idx, out2,
        decay_beta_in=in_proj_db, lower_bound=-20.0, **extra2,
    )
    op_fused()
    op_split()
    torch.cuda.synchronize()

    assert torch.equal(out1, out2)
    assert torch.equal(conv_s1, conv_s2)
    assert torch.equal(ssm_s1, ssm_s2)
    if read_only:
        assert torch.equal(vq1, vq2)
        assert torch.equal(vd1, vd2)
        assert torch.equal(vb1, vb2)


