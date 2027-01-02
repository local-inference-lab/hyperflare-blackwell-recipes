# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, catalog, validation, metadata-packing, and VRAM-deduplication tests for Mistral 5 MIXED prefill."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.mixed_batch import (
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.attention import SparseMQAMetadata
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.dcp import ContextShards
from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch, Mistral5Metadata
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    MixedGDPPacking,
)
from hyperflare_recipes.recipes.mistral5.mixed import (
    populate_mixed_metadata,
    split_and_validate_mixed_submission,
)
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, continuation_layout, page_specs
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    _MAX_MIXED_PREFILL_CAPACITY,
    _Mistral5MixedPrefillParameters,
)
from hyperflare_recipes.recipes.mistral5.speculative_state import ConvSpeculativeState
from hyperflare_recipes.recipes.mistral5.vision_state import PATCH_CAPACITIES
from ignition import planning
from ignition.components.capacity import serving_modes, speculative_token_capacity
from ignition.components.completion import VECTOR_TOKENS_FIELD
from ignition.components.sampling import RUNNING
from ignition.parameters import MixedPrefillParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature, PreparedExecution

_PINNED_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_PINNED_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_SNAPSHOT_CANDIDATE = (
    Path.home()
    / ".cache/huggingface/hub"
    / f"models--{_PINNED_REPO.replace('/', '--')}"
    / "snapshots"
    / _PINNED_REVISION
)


def _test_gpu(*, gib: int = 96) -> planning.Gpu:
    return planning.Gpu(
        index=0,
        name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition" if gib == 96 else "NVIDIA RTX PRO 5000 72GB Blackwell",
        uuid="GPU-00000000-0000-0000-0000-000000000000",
        total_bytes=gib << 30,
        free_bytes=(gib - 1) << 30,
        capability=(12, 0),
    )


def _make_cpu_inputs(
    *,
    tokens: int,
    blocks: int,
    capacity: int,
    steering: bool = False,
    mixed: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_state_rows=torch.zeros((capacity, 8), dtype=torch.int64),
        row_slot_ids=torch.full((capacity,), -1, dtype=torch.int32),
        row_generations=torch.zeros(capacity, dtype=torch.int64),
        live_rows=torch.zeros(1, dtype=torch.int32),
        query_lengths=torch.zeros(capacity, dtype=torch.int32),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        page_tables=torch.full((capacity, blocks), -1, dtype=torch.int32),
        sample_enabled=torch.zeros(capacity, dtype=torch.int32),
        steering_scales=torch.zeros(capacity, dtype=torch.float32) if steering else None,
        prefill_row=torch.full((1,), -1, dtype=torch.int32) if mixed else None,
    )


def _make_role_inputs(inputs: SimpleNamespace, *, rows: int, tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        request_state_rows=inputs.request_state_rows,
        row_slot_ids=torch.full((rows,), -1, dtype=torch.int32),
        row_generations=torch.zeros(rows, dtype=torch.int64),
        live_rows=torch.zeros(1, dtype=torch.int32),
        query_lengths=torch.zeros(rows, dtype=torch.int32),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        page_tables=inputs.page_tables,
        sample_enabled=torch.zeros(rows, dtype=torch.int32),
        steering_scales=None if inputs.steering_scales is None else torch.zeros(rows, dtype=torch.float32),
        prefill_row=None,
    )


def _make_cpu_requests(*, capacity: int, vocab_size: int = 1024) -> SimpleNamespace:
    return SimpleNamespace(
        capacity=capacity,
        vocab_size=vocab_size,
        generation=torch.ones(capacity, dtype=torch.int64),
        status=torch.full((capacity,), RUNNING, dtype=torch.int32),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
        pending_token=torch.full((capacity,), -1, dtype=torch.int64),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )


def _tiny_mistral5_config() -> Mistral5Config:
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 2,
            "head_dim": 128,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 512,
            "tied_embeddings": False,
            "max_position_embeddings": 1024,
            "nope": "nope",
            "hybrid_layer_pattern": "M*",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 2,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": False,
                "nope": "nope",
                "shortcut_moe": False,
            },
        }
    )


def test_mixed_prefill_defaults_off_and_bounded_catalog_policy() -> None:
    assert isinstance(RECIPE.parameters.mixed_prefill, _Mistral5MixedPrefillParameters)
    assert RECIPE.parameters.mixed_prefill.enabled is False
    assert RECIPE.parameters.mixed_prefill.shapes(8, 4096, RECIPE.parameters.speculation) == ()

    # Plain MixedPrefillParameters is normalized to _Mistral5MixedPrefillParameters.
    normalized = replace(RECIPE.parameters, mixed_prefill=MixedPrefillParameters(enabled=True))
    assert isinstance(normalized.mixed_prefill, _Mistral5MixedPrefillParameters)
    assert normalized.mixed_prefill.enabled is True

    # Concurrency=1 cannot form mixed batches (requires batch >= 2).
    assert normalized.mixed_prefill.shapes(1, 4096, RECIPE.parameters.speculation) == ()

    # Default C=8, chunk=4096, widths=(1, 2, 3, 4), mtp_only=True: bounded P <= 1024, anchor=1024 -> T=1052.
    shapes_default = normalized.mixed_prefill.shapes(8, 4096, RECIPE.parameters.speculation)
    assert len(shapes_default) == len(set(shapes_default))
    assert len(shapes_default) == 24  # default SpeculationParameters has mtp_only=True
    assert all(en for en, _, _, _ in shapes_default)
    assert all(b >= 2 and p <= _MAX_MIXED_PREFILL_CAPACITY for _, b, _, p in shapes_default)
    assert max(mixed_token_capacity(b, w, p) for _, b, w, p in shapes_default) == 1052
    assert {(b, w, p) for en, b, w, p in shapes_default if en and w > 1} == {
        (b, w, 1024) for b in (2, 4, 6, 8) for w in (2, 3, 4)
    }

    # With mtp_only=False (--include-no-mtp): 24 MTP (enabled=True) + 12 plain (enabled=False) = 36.
    spec_both = replace(RECIPE.parameters.speculation, mtp_only=False)
    shapes_both = normalized.mixed_prefill.shapes(8, 4096, spec_both)
    assert len(shapes_both) == len(set(shapes_both))
    assert len(shapes_both) == 36
    assert all(w == 1 for en, _, w, _ in shapes_both if not en)

    # chunk=2048 -> anchor=512 (T=540 at C=8, W=4), while W=1 covers P in (256, 512, 1024) (max T=1031).
    shapes_2048 = normalized.mixed_prefill.shapes(8, 2048, spec_both)
    assert {(b, w, p) for en, b, w, p in shapes_2048 if en and w > 1} == {
        (b, w, 512) for b in (2, 4, 6, 8) for w in (2, 3, 4)
    }
    assert max(mixed_token_capacity(b, w, p) for _, b, w, p in shapes_2048 if w > 1) == 540
    assert max(mixed_token_capacity(b, w, p) for _, b, w, p in shapes_2048) == 1031

    # draft_tokens=0 disables MTP in Mistral 5 (modes=(False,)).
    spec_zero = replace(RECIPE.parameters.speculation, draft_tokens=0, mtp_only=False)
    shapes_zero = normalized.mixed_prefill.shapes(8, 4096, spec_zero)
    assert shapes_zero == normalized.mixed_prefill.shapes(8, 4096, None)
    assert all((not en) and w == 1 for en, _, w, _ in shapes_zero)


def _write_minimal_overlay(path: Path, keys: tuple[str, ...]) -> Path:
    header: dict[str, object] = {}
    offset = 0
    for key in keys:
        header[key] = {"dtype": "BF16", "shape": [2], "data_offsets": [offset, offset + 4]}
        offset += 4
    raw_header = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + bytes(offset))
    return path


def test_mixed_prefill_rejects_localspark_local_window_and_global_kv_tap_cpu(tmp_path: Path) -> None:
    """--mixed-prefill fails closed on --mtp-local-window and GlobalKVTap --mtp-overlay."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.mistral5.recipe import LocalSparkParameters
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    ctx = ParameterContext(checkpoint=RECIPE.checkpoints[0], world_size=1, gpus=(_test_gpu(),))

    # 1. --mixed-prefill + --mtp-local-window rejected by both CLI validation and PreparationConfig.
    p_local = replace(
        RECIPE.parameters,
        mixed_prefill=MixedPrefillParameters(enabled=True),
        localspark=LocalSparkParameters(mtp_local_window=64),
    )
    with pytest.raises(UsageError, match="--mixed-prefill cannot accompany --mtp-local-window"):
        p_local.validate(ctx)
    with pytest.raises(ValueError, match="--mixed-prefill cannot accompany --mtp-local-window"):
        PreparationConfig(parameters=p_local, devices=(0,))

    # 2. --mixed-prefill + GlobalKVTap --mtp-overlay rejected by both CLI validation and PreparationConfig.
    gkv_overlay = _write_minimal_overlay(
        tmp_path / "gkv.safetensors",
        ("mtp_norm.weight", "mtp_layers.0.global_kv_tap.in_norm.weight"),
    )
    p_gkv = replace(
        RECIPE.parameters,
        mixed_prefill=MixedPrefillParameters(enabled=True),
        localspark=LocalSparkParameters(mtp_overlay=str(gkv_overlay)),
    )
    with pytest.raises(UsageError, match="--mixed-prefill cannot accompany --mtp-overlay with GlobalKVTap"):
        p_gkv.validate(ctx)
    with pytest.raises(ValueError, match="--mixed-prefill cannot accompany --mtp-overlay with GlobalKVTap"):
        PreparationConfig(parameters=p_gkv, devices=(0,))

    # 3. Weight-only --mtp-overlay (no GlobalKVTap keys) remains compatible with --mixed-prefill.
    plain_overlay = _write_minimal_overlay(tmp_path / "plain_mtp.safetensors", ("mtp_norm.weight",))
    p_plain = replace(
        RECIPE.parameters,
        mixed_prefill=MixedPrefillParameters(enabled=True),
        localspark=LocalSparkParameters(mtp_overlay=str(plain_overlay)),
    )
    p_plain.validate(ctx)
    cfg_plain = PreparationConfig(parameters=p_plain, devices=(0,))
    assert cfg_plain.mixed_prefill is True
    assert cfg_plain.mtp_overlay == str(plain_overlay)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("chunk", [2048, 4096])
def test_plan_and_preparation_config_match_mixed_catalog(mixed: bool, chunk: int) -> None:
    bootstrap = pytest.importorskip("hyperflare_recipes.recipes.mistral5.bootstrap")
    PreparationConfig = bootstrap.PreparationConfig

    gpu = _test_gpu(gib=96)
    for speculation in (
        None,
        replace(RECIPE.parameters.speculation, draft_tokens=0, mtp_only=False),
        RECIPE.parameters.speculation,
        replace(RECIPE.parameters.speculation, mtp_only=False),
        replace(RECIPE.parameters.speculation, adaptive=False),
    ):
        params = replace(
            RECIPE.parameters,
            max_concurrency=8,
            prefill_chunk=chunk,
            speculation=speculation,
            mixed_prefill=MixedPrefillParameters(enabled=mixed),
        )
        plan = planning.plan(
            RECIPE,
            RECIPE.checkpoints[0],
            (gpu,),
            selected=(0,),
            parameters=params,
            reserve_bytes=0,
        )
        cfg = PreparationConfig(parameters=params, devices=(0,))
        assert cfg.mixed_prefill == plan.mixed_prefill == mixed
        assert cfg.mixed_shapes == plan.mixed_shapes
        if not mixed:
            assert cfg.mixed_shapes == ()
            assert cfg.mixed_max_tokens == 0
            assert cfg.mixed_max_samples == 0
        else:
            assert cfg.mixed_max_tokens <= chunk
            # Bounded P <= 1024 keeps mixed_max_tokens <= chunk, adding zero extra headroom surcharge.
            plain_plan = planning.plan(
                RECIPE,
                RECIPE.checkpoints[0],
                (gpu,),
                selected=(0,),
                parameters=replace(params, mixed_prefill=MixedPrefillParameters(enabled=False)),
                reserve_bytes=0,
            )
            assert plan.headroom_bytes == plain_plan.headroom_bytes
            if cfg.mtp:
                absorb_caps = set(bootstrap._absorb_capacities(cfg, cfg.request_capacity))
                decode_caps = set(bootstrap._decode_batch_capacities(cfg, cfg.request_capacity))
                for en, b, w, p_cap in cfg.mixed_shapes:
                    if en:
                        assert p_cap in absorb_caps
                        assert b * w in absorb_caps
                        if w > 1:
                            assert b in decode_caps

    # Verify collective sizing helpers cover mixed one-shot tokens and TP>1 W=1 vocab gather.
    params_mixed = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=4096,
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg_mixed_tp2 = PreparationConfig(parameters=params_mixed, devices=(0, 1))
    assert bootstrap._vocabulary_gather_rows(cfg_mixed_tp2, cfg_mixed_tp2.request_capacity, world_size=2) == 9
    assert bootstrap._one_shot_all_reduce_tokens(cfg_mixed_tp2, cfg_mixed_tp2.request_capacity, uses_prefill_dma=True) >= 519
    tuning_plain, _, id_plain = bootstrap._preparation_identities(
        {}, [], PreparationConfig(parameters=RECIPE.parameters, devices=(0,)), 1
    )
    tuning_mixed, _, id_mixed = bootstrap._preparation_identities(
        {}, [], PreparationConfig(parameters=params_mixed, devices=(0,)), 1
    )
    assert tuning_plain == tuning_mixed
    assert id_plain != id_mixed


@pytest.mark.parametrize(
    ("include_vision", "include_mtp"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_mixed_contract_signatures_text_only_and_native_helios_validation(
    tmp_path: Path,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    snap_path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(_SNAPSHOT_CANDIDATE)))
    has_snapshot = (snap_path / "params.json").is_file() and (snap_path / "tekken.json").is_file()
    model_cfg = Mistral5Config.load(snap_path) if has_snapshot else _tiny_mistral5_config()
    shard = TensorParallelShard(0, 1)
    params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        prefill_chunk=4096,
        vision=replace(RECIPE.parameters.vision, language_model_only=not include_vision),
        speculation=RECIPE.parameters.speculation if include_mtp else None,
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    mixed_shapes = params.mixed_prefill.shapes(4, 4096, params.speculation)
    assert mixed_shapes
    mixed_max_tokens = max(mixed_token_capacity(b, w, p_cap) for _, b, w, p_cap in mixed_shapes)
    slots = 4
    blocks = 1_048_576 // PAGE_TOKENS
    pages = 128
    max_draft = 3 if include_mtp else 0
    layout = continuation_layout(
        model_cfg,
        shard,
        speculative_tokens=max_draft,
        include_mtp=include_mtp,
        mtp_trailing_pages=include_mtp,
    )
    state_rows = slots + 2
    pool_pages = {
        name: torch.zeros((pages, *shape), dtype=torch.uint8)
        for name, shape in page_specs(model_cfg, shard, include_mtp=include_mtp)
    }
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((state_rows, layout.row_bytes), dtype=torch.uint8),
        memory_capacity=torch.tensor([state_rows, pages], dtype=torch.int64),
        pages=pool_pages,
        mtp_uses_fp8_kv=include_mtp and "mtp.key_scales" in pool_pages,
    )
    mask_words = (frontend.VOCABULARY + 31) // 32
    completion_cap = 4 if include_mtp else 1
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "prefill_row": torch.full((1,), -1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(max(4096, mixed_max_tokens), dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "state_request_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_source_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_destination_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_operation": torch.zeros(slots, dtype=torch.int32),
        "state_expected_consumed": torch.full((slots,), -1, dtype=torch.int64),
        "state_num_ops": torch.zeros(1, dtype=torch.int32),
        "admission_count": torch.zeros(1, dtype=torch.int32),
        "admission_slots": torch.full((slots,), -1, dtype=torch.int32),
        "admission_generations": torch.zeros(slots, dtype=torch.int64),
        "admission_seed_bits": torch.zeros(slots, dtype=torch.int64),
        "admission_parameters": torch.zeros((slots, 6), dtype=torch.float32),
        "admission_top_k": torch.zeros(slots, dtype=torch.int32),
        "admission_max_new_tokens": torch.zeros(slots, dtype=torch.int64),
        "admission_eos_token_ids": torch.full((slots, 8), -1, dtype=torch.int64),
        "admission_eos_count": torch.zeros(slots, dtype=torch.int32),
        "admission_histogram": torch.zeros((slots, frontend.VOCABULARY), dtype=torch.int32),
        "admission_grammar_mask": torch.full((slots, mask_words), -1, dtype=torch.int32),
        "admission_grammar_enabled": torch.zeros(slots, dtype=torch.int32),
        "state_pool": pool.backing,
        "memory_capacity": pool.memory_capacity,
        "sampling_grammar_mask": torch.full((slots, mask_words), -1, dtype=torch.int32),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
        "frame_index": torch.zeros(1, dtype=torch.int32),
        "submission_sequence": torch.zeros(1, dtype=torch.int64),
        "completion_records": torch.zeros((2, slots, VECTOR_TOKENS_FIELD + completion_cap), dtype=torch.int64),
    }
    if include_mtp:
        buffers["draft_page_tables"] = torch.full((slots, blocks), -1, dtype=torch.int32)
    if include_vision:
        buffers.update(
            {
                "vision_pixel_values": torch.zeros((max(PATCH_CAPACITIES), 588), dtype=torch.float32),
                "vision_position_ids": torch.zeros((max(PATCH_CAPACITIES), 2), dtype=torch.int64),
                "vision_cu_seqlens": torch.zeros(2, dtype=torch.int32),
                "vision_num_patches": torch.zeros(1, dtype=torch.int32),
                "vision_slot": torch.full((1,), -1, dtype=torch.int32),
                "vision_generation": torch.zeros(1, dtype=torch.int64),
                "vision_feature_offset": torch.zeros(1, dtype=torch.int32),
                "vision_token_indices": torch.full((4096,), -1, dtype=torch.int32),
                "vision_feature_slot": torch.full((1,), -1, dtype=torch.int32),
            }
        )

    signatures: dict[str, GraphSignature] = {}
    if include_vision:
        v_fields = (
            "vision_pixel_values",
            "vision_position_ids",
            "vision_cu_seqlens",
            "vision_num_patches",
            "vision_slot",
            "vision_generation",
            "vision_feature_offset",
            "vision_feature_slot",
        )
        for cap in PATCH_CAPACITIES:
            signatures[f"vision{cap}"] = GraphSignature("vision", 1, cap, v_fields)

    base_prefill = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    base_decode = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    spec_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        "draft_page_tables",
    )
    base_mixed = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "prefill_row",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(k for k in buffers if k.startswith("admission_"))
    command_fields = tuple(k for k in buffers if k.startswith("state_") and k != "state_pool")

    from ignition.components.capacity import batch_capacities, prefill_capacities, speculative_shapes

    for enabled in serving_modes(include_mtp, False):
        suffix = "-no-mtp" if include_mtp and not enabled else ""
        for cap in prefill_capacities(4096):
            p_fields = list(base_prefill)
            if enabled:
                p_fields.append("draft_page_tables")
            if include_vision:
                p_fields.extend(("vision_token_indices", "vision_feature_slot"))
            signatures[f"prefill{cap}{suffix}"] = GraphSignature(
                "prefill", 1, cap, tuple(p_fields), speculation_enabled=enabled
            )
        if not enabled:
            for b_cap in batch_capacities(4):
                signatures[f"decode{b_cap}"] = GraphSignature(
                    "decode", b_cap, 1, base_decode, speculation_enabled=False
                )
        for b_cap in batch_capacities(4):
            signatures[f"resume{b_cap}{suffix}"] = GraphSignature(
                "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask"), speculation_enabled=enabled
            )
            for mode in ("init", "restore", "snapshot"):
                m_fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission_fields)
                signatures[f"{mode}{b_cap}{suffix}"] = GraphSignature(
                    mode,
                    b_cap,
                    1,
                    (*m_fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *command_fields),
                    speculation_enabled=enabled,
                )
    if include_mtp:
        for b_cap, width in speculative_shapes(4, (1, 2, 4), 64):
            signatures[f"speculative{b_cap}x{width}"] = GraphSignature(
                "speculative", b_cap, width, spec_fields, speculation_enabled=True
            )
    for enabled, b_cap, width, p_cap in mixed_shapes:
        suffix = "-no-mtp" if include_mtp and not enabled else ""
        name = mixed_graph_name(b_cap, width, p_cap, suffix=suffix)
        fields = (*base_mixed, *(("draft_page_tables",) if enabled else ()))
        signatures[name] = GraphSignature(
            "mixed", b_cap, width, fields, speculation_enabled=enabled, prefill_capacity=p_cap
        )

    model_contract = contract.prepare(
        signatures,
        buffers,
        pool,
        image_slots=4 if include_vision else 0,
        vocabulary=frontend.VOCABULARY,
        draft_lag=1 if include_mtp else None,
        include_vision=include_vision,
        page_tokens=PAGE_TOKENS,
    )

    # Verify every MIXED graph contract entry has prefill_row, token_ids, and ZERO vision bindings.
    mixed_entries = [g for g in model_contract["graphs"] if g["kind"] == int(p.MIXED)]
    assert len(mixed_entries) == len(mixed_shapes)
    for entry in mixed_entries:
        by_buf = {inp["buffer"]: inp for inp in entry["inputs"]}
        assert "prefill_row" in by_buf
        assert by_buf["prefill_row"]["source"] == int(p.PREFILL_ROW)
        assert by_buf["prefill_row"]["indexing"] == int(p.SCALAR)
        assert "token_ids" in by_buf
        assert by_buf["token_ids"]["source"] == int(p.PROMPT_TOKEN)
        assert by_buf["token_ids"]["indexing"] == int(p.PACKED_TOKEN)
        assert "vision_token_indices" not in by_buf
        assert "vision_feature_slot" not in by_buf
        assert ("draft_page_tables" in by_buf) == (not entry["graph"].endswith("-no-mtp") and include_mtp)

    try:
        import flare_heliopause
    except ImportError:
        return
    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    validate_catalog = getattr(flare_heliopause, "validate_prepared_catalog", None)
    if validate_contract is None or validate_catalog is None:
        return

    bundle = PreparedExecution(
        buffers=buffers,
        signatures=signatures,
        graphs=dict.fromkeys(signatures),
        max_active=4,
        device=0,
        estimated_durations_ns=dict.fromkeys(signatures, 1),
    )
    bundle._validate_resources = lambda: (
        1,
        list(range(1, len(signatures) + 1)),
        [(tensor.data_ptr(), tensor.nbytes) for tensor in buffers.values()],
    )
    manifest = PreparedExecution.manifest(bundle, all_variants=False)
    validate_contract(manifest, json.dumps(model_contract))
    if not has_snapshot:
        return

    fe_settings = frontend.prepare(snap_path, language_model_only=not include_vision)
    assets = frontend.runtime_assets(snap_path)
    file_assets: dict[str, dict[str, str]] = {}
    for asset_name, payload in assets.items():
        dest = tmp_path / f"{asset_name}.asset"
        dest.write_text(payload["text"], encoding="utf-8")
        file_assets[asset_name] = {"path": str(dest), "sha256": payload["sha256"]}
    server_config: dict[str, object] = {
        "identity": "00" * 32,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": 1_048_576,
        "prefill_chunk_size": 4096,
        "pages": 4096,
        "state_rows": slots + 8,
        "snapshots": 8,
        "page_tokens": PAGE_TOKENS,
        "frontend": fe_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": file_assets,
        "model_contract": model_contract,
    }
    if include_mtp:
        server_config.update(
            speculative_widths=[1, 2, 4],
            speculative_token_capacity=speculative_token_capacity(4, 4, 64),
            speculative_fixed_width=None,
        )
    validate_catalog(manifest, json.dumps(server_config))


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("prefill_row", [-1, 0, 1, 2, 3])
def test_split_and_validate_mixed_submission_normal_and_edge_cases(
    width: int,
    prefill_row: int,
) -> None:
    batch, prefill, blocks, capacity = 4, 64, 4, 4
    tokens = mixed_token_capacity(batch, width, prefill)
    pages = torch.tensor([64], dtype=torch.int64)
    state_cap = torch.tensor([16], dtype=torch.int64)
    inputs = _make_cpu_inputs(tokens=tokens, blocks=blocks, capacity=capacity, steering=True)
    prompt_inputs = _make_role_inputs(inputs, rows=1, tokens=prefill)
    decode_inputs = _make_role_inputs(inputs, rows=batch, tokens=batch * width)
    requests = _make_cpu_requests(capacity=capacity, vocab_size=1024)
    draft_tables = torch.zeros((capacity, blocks), dtype=torch.int32)

    slot_perm = [2, 0, 3, 1]
    inputs.live_rows.fill_(batch)
    inputs.prefill_row.fill_(prefill_row)
    inputs.row_slot_ids.copy_(torch.tensor(slot_perm, dtype=torch.int32))
    inputs.row_generations.fill_(1)
    inputs.sample_enabled.copy_(torch.tensor([1, 1, 1, 1], dtype=torch.int32))
    inputs.steering_scales.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32))
    for s in range(capacity):
        inputs.request_state_rows[s, 0] = s + 1
        inputs.page_tables[s] = torch.arange(blocks, dtype=torch.int32) + s * blocks
        draft_tables[s] = torch.arange(blocks, dtype=torch.int32) + s * blocks

    prompt_len = 19
    for r, s in enumerate(slot_perm):
        if r == prefill_row:
            inputs.query_lengths[r] = prompt_len
            requests.consumed_tokens[s] = 0
            requests.pending_token[s] = -1
        else:
            inputs.query_lengths[r] = 1 if width == 1 else min(width, r + 1)
            requests.consumed_tokens[s] = 10 + r
            requests.pending_token[s] = 100 + s
    inputs.token_ids.copy_(torch.arange(tokens, dtype=torch.int64) % 500 + 10)

    val_in, present_slots, p_row, present = split_and_validate_mixed_submission(
        inputs,
        requests,
        prompt_inputs,
        decode_inputs,
        batch=batch,
        width=width,
        prefill=prefill,
        pages=pages,
        draft_tables=draft_tables,
        state_capacity=state_cap,
    )
    assert val_in[0, :capacity].sum().item() == 0.0
    assert present_slots.tolist() == [True, True, True, True]
    if prefill_row == -1:
        assert not bool(present.item())
        assert prompt_inputs.live_rows.item() == 0
        assert prompt_inputs.row_slot_ids[0].item() == -1
        assert prompt_inputs.sample_enabled[0].item() == 0
        assert decode_inputs.row_slot_ids.tolist() == slot_perm
        assert decode_inputs.live_rows.item() == batch
    else:
        assert bool(present.item())
        assert p_row.item() == prefill_row
        assert prompt_inputs.live_rows.item() == 1
        assert prompt_inputs.row_slot_ids[0].item() == slot_perm[prefill_row]
        assert prompt_inputs.query_lengths[0].item() == prompt_len
        start = int(inputs.query_lengths[:prefill_row].sum().item())
        assert prompt_inputs.token_ids[:prompt_len].tolist() == inputs.token_ids[start : start + prompt_len].tolist()
        assert decode_inputs.row_slot_ids[prefill_row].item() == -1
        assert decode_inputs.query_lengths[prefill_row].item() == 0
        for r in range(batch):
            if r != prefill_row:
                assert decode_inputs.row_slot_ids[r].item() == slot_perm[r]
                assert decode_inputs.query_lengths[r].item() == inputs.query_lengths[r].item()


def test_split_and_validate_rejects_duplicates_framing_and_bounds() -> None:
    batch, width, prefill, blocks, capacity = 4, 4, 64, 2, 4
    tokens = mixed_token_capacity(batch, width, prefill)
    pages = torch.tensor([16], dtype=torch.int64)
    state_cap = torch.tensor([8], dtype=torch.int64)

    def _fresh():
        inp = _make_cpu_inputs(tokens=tokens, blocks=blocks, capacity=capacity)
        p_in = _make_role_inputs(inp, rows=1, tokens=prefill)
        d_in = _make_role_inputs(inp, rows=batch, tokens=batch * width)
        req = _make_cpu_requests(capacity=capacity, vocab_size=512)
        dt = torch.zeros((capacity, blocks), dtype=torch.int32)
        inp.live_rows.fill_(4)
        inp.prefill_row.fill_(1)
        inp.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        inp.row_generations.fill_(1)
        inp.query_lengths.copy_(torch.tensor([2, 12, 3, 1], dtype=torch.int32))
        inp.token_ids.fill_(7)
        for s in range(capacity):
            inp.request_state_rows[s, 0] = s + 1
            inp.page_tables[s] = torch.tensor([s * 2, s * 2 + 1], dtype=torch.int32)
            dt[s] = torch.tensor([s * 2, s * 2 + 1], dtype=torch.int32)
            if s == 1:
                req.consumed_tokens[s] = 0
                req.pending_token[s] = -1
            else:
                req.consumed_tokens[s] = 8
                req.pending_token[s] = 11
        return inp, p_in, d_in, req, dt

    # 1. Cross-role duplicate physical slot (prompt row 1 and decode row 3 share slot 1).
    inp, p_in, d_in, req, dt = _fresh()
    inp.row_slot_ids[3] = 1
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 1].item() > 0.0
    assert val_in[0, 0].item() == 0.0 and val_in[0, 2].item() == 0.0

    # 2. Within-role duplicate physical slot (decode rows 0 and 2 share slot 0).
    inp, p_in, d_in, req, dt = _fresh()
    inp.row_slot_ids[2] = 0
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 0].item() > 0.0 and val_in[0, 1].item() == 0.0

    # 3. Framing errors: prefill_row >= live_rows, live_rows > batch, sum(lengths) > tokens.
    for mutate in (
        lambda i, _r, _d: i.prefill_row.fill_(4),
        lambda i, _r, _d: i.prefill_row.fill_(-2),
        lambda i, _r, _d: i.live_rows.fill_(5),
        lambda i, _r, _d: i.query_lengths.__setitem__(1, 9999),
        lambda i, _r, _d: i.query_lengths.__setitem__(0, -1),
    ):
        inp, p_in, d_in, req, dt = _fresh()
        mutate(inp, req, dt)
        val_in, _, _, present = split_and_validate_mixed_submission(
            inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
        )
        assert not bool(present.item())
        assert all(val_in[0, s].item() > 0.0 for s in range(4))
        assert d_in.live_rows.item() == 4
        assert int(d_in.query_lengths.max().item()) <= width

    # 4. Out-of-vocab prompt token, bad state_row==0, bad decode width > W, bad draft page table.
    inp, p_in, d_in, req, dt = _fresh()
    inp.token_ids[5] = 9999  # inside prompt slice [2..14)
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 1].item() > 0.0 and val_in[0, 0].item() == 0.0

    inp, p_in, d_in, req, dt = _fresh()
    inp.request_state_rows[2, 0] = 0
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 2].item() > 0.0 and val_in[0, 1].item() == 0.0

    inp, p_in, d_in, req, dt = _fresh()
    inp.query_lengths[0] = width + 1
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 0].item() > 0.0 and val_in[0, 1].item() == 0.0

    inp, p_in, d_in, req, dt = _fresh()
    dt[3, 0] = 99  # >= pages (16)
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 3].item() > 0.0 and val_in[0, 1].item() == 0.0

    # 5. Stale non-resident prompt row referencing a resident decode slot must not clobber decode in completion.merge.
    inp, p_in, d_in, req, dt = _fresh()
    inp.row_slot_ids[1] = 2  # prompt row 1 references slot 2 with stale generation
    inp.row_generations[1] = 999  # mismatches requests.generation[2] == 1
    val_in, _, _, _ = split_and_validate_mixed_submission(
        inp, req, p_in, d_in, batch=batch, width=width, prefill=prefill, pages=pages, draft_tables=dt, state_capacity=state_cap
    )
    assert val_in[0, 2].item() == 0.0  # resident decode row on slot 2 remains valid
    assert p_in.row_slot_ids[0].item() == -1  # non-resident prompt row cannot claim slot 2 in completion.merge
    assert d_in.row_slot_ids[2].item() == 2


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("scenario", ["mixed_row0", "mixed_row2", "decode_only", "prompt_only"])
def test_populate_mixed_metadata_isolation_and_padded_request_ids(width: int, scenario: str) -> None:
    batch, prefill, blocks, capacity = 4, 32, 4, 4
    tokens = mixed_token_capacity(batch, width, prefill)
    sample_rows = mixed_sample_rows(batch, width)
    inputs = _make_cpu_inputs(tokens=tokens, blocks=blocks, capacity=capacity, steering=True)
    prompt_inputs = _make_role_inputs(inputs, rows=1, tokens=prefill)
    decode_inputs = _make_role_inputs(inputs, rows=batch, tokens=batch * width)
    requests = _make_cpu_requests(capacity=capacity, vocab_size=1024)

    for s in range(capacity):
        inputs.request_state_rows[s, 0] = s + 1
        inputs.page_tables[s] = torch.arange(blocks, dtype=torch.int32) + s * blocks

    if scenario == "mixed_row0":
        prefill_row, live_rows = 0, 4
        slot_perm = [3, 1, 0, 2]
    elif scenario == "mixed_row2":
        prefill_row, live_rows = 2, 4
        slot_perm = [1, 3, 2, 0]
    elif scenario == "decode_only":
        prefill_row, live_rows = -1, 3
        slot_perm = [2, 0, 3, -1]
    else:
        prefill_row, live_rows = 0, 1
        slot_perm = [2, -1, -1, -1]

    inputs.live_rows.fill_(live_rows)
    inputs.prefill_row.fill_(prefill_row)
    inputs.row_slot_ids.copy_(torch.tensor(slot_perm, dtype=torch.int32))
    inputs.row_generations.fill_(1)
    inputs.steering_scales.copy_(torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float32))

    prompt_len = 11
    for r in range(live_rows):
        s = slot_perm[r]
        if r == prefill_row:
            inputs.query_lengths[r] = prompt_len
            requests.consumed_tokens[s] = 5
            requests.pending_token[s] = -1
        else:
            inputs.query_lengths[r] = 1 if width == 1 else min(width, r + 1)
            requests.consumed_tokens[s] = 20 + r
            requests.pending_token[s] = 300 + s
    inputs.token_ids.copy_(torch.arange(tokens, dtype=torch.int64) + 50)

    _, _, p_row, present = split_and_validate_mixed_submission(
        inputs,
        requests,
        prompt_inputs,
        decode_inputs,
        batch=batch,
        width=width,
        prefill=prefill,
        pages=torch.tensor([64], dtype=torch.int64),
    )
    prompt_active = present.reshape(1)
    prompt_safe = prompt_inputs.row_slot_ids[:1].long().clamp(0, capacity - 1)
    prompt_before = requests.consumed_tokens[prompt_safe]
    decode_slots = decode_inputs.row_slot_ids[:batch].long()
    decode_active = (torch.arange(batch) < decode_inputs.live_rows) & (decode_slots >= 0)
    decode_safe = decode_slots.clamp(0, capacity - 1)
    decode_before = requests.consumed_tokens[decode_safe]
    decode_limits = decode_inputs.query_lengths[:batch]
    decode_candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width) + 700

    mixed_meta = Mistral5Metadata.allocate(
        tokens, batch, blocks, "cpu", shared_page_table=False, logit_rows=sample_rows, steering=True
    )
    prompt_gdp = GDPMetadata.allocate(1, "cpu")
    decode_gdp = GDPMetadata.allocate(batch, "cpu")
    packing = MixedGDPPacking.allocate(prefill, batch * width, tokens, "cpu")

    populate_mixed_metadata(
        mixed_meta,
        prompt_gdp,
        decode_gdp,
        packing,
        inputs=inputs,
        prompt_inputs=prompt_inputs,
        decode_inputs=decode_inputs,
        prompt_active=prompt_active,
        prompt_before=prompt_before,
        prompt_safe=prompt_safe,
        decode_active=decode_active,
        decode_before=decode_before,
        decode_safe=decode_safe,
        decode_limits=decode_limits,
        decode_candidates=decode_candidates,
        p_row=p_row,
        batch=batch,
        width=width,
        prefill=prefill,
    )

    # Invariant: prompt row is completely masked out of decode_gdp.
    if prefill_row >= 0:
        assert decode_gdp.state_slot_ids[prefill_row].item() == -1
        assert decode_gdp.initial_state_indices[prefill_row].item() == 0
        assert decode_gdp.final_state_indices[prefill_row].item() == 0
        assert (
            decode_gdp.query_start_loc[prefill_row + 1].item() - decode_gdp.query_start_loc[prefill_row].item()
        ) == 0
        assert prompt_gdp.num_seqs.item() == 1
        assert prompt_gdp.num_tokens.item() == prompt_len
        assert prompt_gdp.state_slot_ids[0].item() == inputs.request_state_rows[slot_perm[prefill_row], 0].item()
    else:
        assert prompt_gdp.num_seqs.item() == 0
        assert prompt_gdp.num_tokens.item() == 0
        assert prompt_gdp.state_slot_ids[0].item() == -1
        assert prompt_gdp.initial_state_indices[0].item() == 0
        assert prompt_gdp.final_state_indices[0].item() == 0
        assert not bool(packing.prompt_valid.any().item())
        assert not bool(packing.is_prompt.any().item())

    if scenario == "prompt_only":
        assert decode_gdp.num_tokens.item() == 0
        assert (decode_gdp.state_slot_ids == -1).all()
        assert (decode_gdp.initial_state_indices == 0).all()
        assert (decode_gdp.final_state_indices == 0).all()
        assert not bool(packing.decode_valid.any().item())

    # Invariant: padded/inactive tokens strictly receive request_ids == -1 (never B - 1).
    total_live = int(mixed_meta.gdp.num_tokens.item())
    assert total_live < tokens
    assert (mixed_meta.sparse_mqa.request_ids[:total_live] >= 0).all()
    assert (mixed_meta.sparse_mqa.request_ids[total_live:] == -1).all()
    assert (mixed_meta.sparse_mqa.positions[total_live:] == -1).all()
    assert (mixed_meta.sparse_mqa.slots[total_live:] == -1).all()
    assert (mixed_meta.sparse_mqa.cache_lengths[total_live:] == 0).all()
    assert (mixed_meta.steering_scale[total_live:] == 0.0).all()

    # Invariant: packing gather/combine round-trip matches packed token_ids.
    p_toks = torch.where(packing.prompt_valid, mixed_meta.token_ids[packing.prompt_indices], -1)
    d_toks = torch.where(packing.decode_valid, mixed_meta.token_ids[packing.decode_indices], -1)
    recombined = torch.where(packing.is_prompt, p_toks[packing.prompt_source], d_toks[packing.decode_source])
    assert recombined[:total_live].tolist() == mixed_meta.token_ids[:total_live].tolist()

    # Invariant: logit_row_indices packs B*W decode rows followed by trailing prompt last-token row.
    assert mixed_meta.logit_row_indices is not None
    assert mixed_meta.logit_row_indices.numel() == batch * width + 1
    if prefill_row >= 0:
        expected_prompt_last = int(mixed_meta.gdp.query_start_loc[prefill_row + 1].item()) - 1
        assert mixed_meta.logit_row_indices[-1].item() == expected_prompt_last

    # Invariant: width=1 populates decode_inputs.token_ids for PreparedTokenState.consume().
    if width == 1:
        live_decode = int(decode_gdp.num_tokens.item())
        expected_d_toks = [
            int(decode_candidates[r, 0].item()) for r in range(batch) if bool(decode_active[r].item())
        ]
        assert decode_inputs.token_ids[:live_decode].tolist() == expected_d_toks


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("scenario", ["mixed_row1", "decode_only"])
def test_populate_mixed_metadata_dcp_interleaved_shards_cpu(width: int, scenario: str) -> None:
    """Exercise DCP ``shards`` packing in ``populate_mixed_metadata`` across both ranks of world=2."""
    world = 2
    batch, prefill, blocks, capacity = 4, 32, 4, 4
    tokens = mixed_token_capacity(batch, width, prefill)
    sample_rows = mixed_sample_rows(batch, width)
    page_tokens = PAGE_TOKENS * world  # 128 global tokens per logical page at TP2 DCP

    if scenario == "mixed_row1":
        prefill_row, live_rows = 1, 4
        slot_perm = [2, 0, 3, 1]
    else:
        prefill_row, live_rows = -1, 3
        slot_perm = [2, 3, 1, -1]

    # Positions intentionally exercise:
    # - pos=0 on row 0 (rank 1 owns 0 tokens yet -> cache_lengths=0, local_positions=-1)
    # - DCP logical page boundary 128 (page_col 0 -> 1) on prompt row 1 (124..132) and decode row 2 (127..130)
    prompt_len = 9
    row_consumed = {0: 0, 1: 124, 2: 127, 3: 5}
    row_lengths = {
        r: (prompt_len if r == prefill_row else (1 if width == 1 else (width if r != 3 else 2)))
        for r in range(live_rows)
    }

    per_rank_owned: list[torch.Tensor] = []
    expected_total_live = sum(row_lengths.values())
    assert expected_total_live < tokens

    for rank in range(world):
        shards = ContextShards.on(rank, world, "cpu")
        assert shards.page_tokens == page_tokens

        inputs = _make_cpu_inputs(tokens=tokens, blocks=blocks, capacity=capacity, steering=True)
        prompt_inputs = _make_role_inputs(inputs, rows=1, tokens=prefill)
        decode_inputs = _make_role_inputs(inputs, rows=batch, tokens=batch * width)
        requests = _make_cpu_requests(capacity=capacity, vocab_size=1024)

        for s in range(capacity):
            inputs.request_state_rows[s, 0] = s + 1
            inputs.page_tables[s] = torch.tensor([10 + s * 4 + b for b in range(blocks)], dtype=torch.int32)

        inputs.live_rows.fill_(live_rows)
        inputs.prefill_row.fill_(prefill_row)
        inputs.row_slot_ids.copy_(torch.tensor(slot_perm, dtype=torch.int32))
        inputs.row_generations.fill_(1)
        inputs.steering_scales.copy_(torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32))

        for r in range(live_rows):
            s = slot_perm[r]
            inputs.query_lengths[r] = row_lengths[r]
            requests.consumed_tokens[s] = row_consumed[r]
            requests.pending_token[s] = -1 if r == prefill_row else (400 + s)
        inputs.token_ids.copy_(torch.arange(tokens, dtype=torch.int64) + 100)

        val_in, _, p_row, present = split_and_validate_mixed_submission(
            inputs,
            requests,
            prompt_inputs,
            decode_inputs,
            batch=batch,
            width=width,
            prefill=prefill,
            pages=torch.tensor([64], dtype=torch.int64),
            page_tokens=shards.page_tokens,
        )
        assert float(val_in[0, :capacity].sum().item()) == 0.0

        prompt_active = present.reshape(1)
        prompt_safe = prompt_inputs.row_slot_ids[:1].long().clamp(0, capacity - 1)
        prompt_before = requests.consumed_tokens[prompt_safe]
        decode_slots = decode_inputs.row_slot_ids[:batch].long()
        decode_active = (torch.arange(batch) < decode_inputs.live_rows) & (decode_slots >= 0)
        decode_safe = decode_slots.clamp(0, capacity - 1)
        decode_before = requests.consumed_tokens[decode_safe]
        decode_limits = decode_inputs.query_lengths[:batch]
        decode_candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width) + 700

        mixed_meta = Mistral5Metadata.allocate(
            tokens,
            batch,
            blocks,
            "cpu",
            shared_page_table=False,
            use_local_positions=True,
            logit_rows=sample_rows,
            steering=True,
        )
        prompt_gdp = GDPMetadata.allocate(1, "cpu")
        decode_gdp = GDPMetadata.allocate(batch, "cpu")
        packing = MixedGDPPacking.allocate(prefill, batch * width, tokens, "cpu")

        populate_mixed_metadata(
            mixed_meta,
            prompt_gdp,
            decode_gdp,
            packing,
            inputs=inputs,
            prompt_inputs=prompt_inputs,
            decode_inputs=decode_inputs,
            prompt_active=prompt_active,
            prompt_before=prompt_before,
            prompt_safe=prompt_safe,
            decode_active=decode_active,
            decode_before=decode_before,
            decode_safe=decode_safe,
            decode_limits=decode_limits,
            decode_candidates=decode_candidates,
            p_row=p_row,
            batch=batch,
            width=width,
            prefill=prefill,
            shards=shards,
        )

        mqa = mixed_meta.sparse_mqa
        assert mqa.local_positions is not None
        assert int(mixed_meta.gdp.num_tokens.item()) == expected_total_live

        # Verify every live token's grouped-superpage slot (GROUP=16), local cache length, local position, and page table.
        group_tokens = 16
        t = 0
        for r in range(live_rows):
            s = slot_perm[r]
            for within in range(row_lengths[r]):
                gpos = row_consumed[r] + within
                expected_local_len = sum(1 for p in range(gpos + 1) if (p // group_tokens) % world == rank)
                grp = gpos // group_tokens
                if grp % world == rank:
                    local_idx = (grp // world) * group_tokens + (gpos % group_tokens)
                    pcol = local_idx // PAGE_TOKENS
                    phys = int(inputs.page_tables[s, pcol].item())
                    expected_slot = phys * PAGE_TOKENS + (local_idx % PAGE_TOKENS)
                else:
                    expected_slot = -1

                assert int(mqa.request_ids[t].item()) == r
                assert int(mqa.positions[t].item()) == gpos
                assert int(mqa.slots[t].item()) == expected_slot
                assert int(mqa.cache_lengths[t].item()) == expected_local_len
                assert int(mqa.local_positions[t].item()) == expected_local_len - 1
                assert torch.equal(mqa.token_page_table[t], inputs.page_tables[s])
                t += 1

        # Rank 1 at gpos=0 owns 0 local tokens yet, so local_positions[0] must be -1.
        if rank == 1:
            assert int(mqa.positions[0].item()) == 0
            assert int(mqa.slots[0].item()) == -1
            assert int(mqa.cache_lengths[0].item()) == 0
            assert int(mqa.local_positions[0].item()) == -1

        # Padded tail must strictly carry sentinel values.
        assert (mqa.request_ids[expected_total_live:] == -1).all()
        assert (mqa.positions[expected_total_live:] == -1).all()
        assert (mqa.slots[expected_total_live:] == -1).all()
        assert (mqa.cache_lengths[expected_total_live:] == 0).all()
        assert (mqa.local_positions[expected_total_live:] == -1).all()
        assert (mixed_meta.steering_scale[expected_total_live:] == 0.0).all()

        # Prompt row isolation in decode_gdp remains intact under DCP.
        if prefill_row >= 0:
            assert int(decode_gdp.state_slot_ids[prefill_row].item()) == -1
            assert int(prompt_gdp.num_tokens.item()) == prompt_len
        else:
            assert int(prompt_gdp.num_seqs.item()) == 0
            assert int(prompt_gdp.num_tokens.item()) == 0

        per_rank_owned.append(mqa.slots >= 0)

    # Every live token is owned by exactly one rank, and padded tokens are owned by neither.
    owned_sum = per_rank_owned[0].to(torch.int32) + per_rank_owned[1].to(torch.int32)
    assert (owned_sum[:expected_total_live] == 1).all()
    assert (owned_sum[expected_total_live:] == 0).all()


def test_vram_deduplication_views_and_shared_token_page_table() -> None:
    # 1. GDPMultiLayerRecords.view shares contiguous offset-zero storage across (batch, width) shapes.
    backing = GDPMultiLayerRecords.allocate(4, 32, 6, 1, "cpu", num_householder=3, key_head_dim=128, value_head_dim=64)
    for b, w in ((8, 4), (6, 4), (4, 4), (8, 2), (2, 2), (1, 1)):
        v = backing.view(b, w)
        assert v.delta_cache.shape == (4, b, 6, w, 3, 64)
        assert v.k_cache.shape == (4, b, 6, w, 3, 128)
        assert v.decay_cache.shape == (4, b, 6, w)
        assert v.delta_cache.is_contiguous() and v.k_cache.is_contiguous() and v.decay_cache.is_contiguous()
        assert v.delta_cache.data_ptr() == backing.delta_cache.data_ptr()
        assert v.k_cache.data_ptr() == backing.k_cache.data_ptr()
        assert v.decay_cache.data_ptr() == backing.decay_cache.data_ptr()
    with pytest.raises(ValueError, match="exceeds capacity"):
        backing.view(9, 4)

    # 2. ConvSpeculativeState shares a single backing snapshot[:, :batch] cleanly.
    shared_snap = torch.zeros((4, 8, 3, 64), dtype=torch.bfloat16)
    st_small = ConvSpeculativeState(
        num_layers=4, max_seqs=4, conv_dim=64, device="cpu", max_width=4, allocate_verify_inputs=False,
        snapshot=shared_snap[:, :4],
    )
    assert st_small.snapshot.data_ptr() == shared_snap.data_ptr()
    assert st_small.snapshot.shape == (4, 4, 3, 64)
    with pytest.raises(ValueError, match="snapshot must be BF16"):
        ConvSpeculativeState(
            num_layers=4, max_seqs=4, conv_dim=64, device="cpu", max_width=4, allocate_verify_inputs=False,
            snapshot=shared_snap[:, :2],
        )

    # 3. Caller-owned shared token_page_table aliases zero-copy across SparseMQAMetadata / Mistral5Metadata.
    shared_tpt = torch.zeros((1052, 128), dtype=torch.int32)
    m_big = Mistral5Metadata.allocate(1052, 8, 128, "cpu", shared_page_table=False, token_page_table=shared_tpt[:1052])
    m_small = Mistral5Metadata.allocate(540, 8, 128, "cpu", shared_page_table=False, token_page_table=shared_tpt[:540])
    assert m_big.sparse_mqa.token_page_table.data_ptr() == shared_tpt.data_ptr()
    assert m_small.sparse_mqa.token_page_table.data_ptr() == shared_tpt.data_ptr()
    with pytest.raises(ValueError, match="cannot be combined"):
        SparseMQAMetadata.allocate(64, 1, 128, "cpu", shared_page_table=True, token_page_table=shared_tpt[:64])

    # 4. Shared DecoderScratch slices solo prefill (logit_rows=1), mixed W=1 (gathered), and mixed W>1 (sharded).
    cfg = _tiny_mistral5_config()
    scratch = DecoderScratch.allocate(
        256, cfg, "cpu", world_size=2, logit_rows=33, full_logit_rows=9, gather_logits=True, allocate_mxfp8=False
    )
    assert scratch.local_logits is not None and scratch.local_logits.shape == (33, 256)
    assert scratch.logits is not None and scratch.logits.shape == (9, 512)
    s_pre = scratch.rows(128, logit_rows=1, gather_logits=True)
    assert s_pre.logits is not None and s_pre.logits.shape == (1, 512)
    assert s_pre.logits.data_ptr() == scratch.logits.data_ptr()
    s_w1 = scratch.rows(135, logit_rows=9, gather_logits=True)
    assert s_w1.logits is not None and s_w1.logits.shape == (9, 512)
    s_spec = scratch.rows(140, logit_rows=33, gather_logits=False)
    assert s_spec.logits is not None and s_spec.logits.shape == (33, 256)
    assert s_spec.logits.data_ptr() == scratch.local_logits.data_ptr()
    with pytest.raises(ValueError, match="exceed allocated full logit capacity"):
        scratch.rows(140, logit_rows=33, gather_logits=True)
