# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe registration, frontend asset packaging, Helios contract validation, and CLI planning tests for Mistral 5."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes import recipes
from hyperflare_recipes.components.packed_prefill import packed_prefill_graph_name
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import prefill_variants
from hyperflare_recipes.parameters import PackedPrefillParameters
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig, _terminal_prefill_capacities
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, continuation_layout, page_specs
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
from hyperflare_recipes.recipes.mistral5.vision_state import PATCH_CAPACITIES
from ignition import planning
from ignition.components.capacity import serving_modes, speculative_token_capacity
from ignition.components.completion import VECTOR_TOKENS_FIELD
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


def _require_snapshot() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(_SNAPSHOT_CANDIDATE)))
    if not (path / "params.json").is_file() or not (path / "tekken.json").is_file():
        pytest.skip(f"Mistral 5 pinned snapshot not cached at {path}")
    return path


def _synthetic_catalog(
    snapshot: Path,
    *,
    include_vision: bool = True,
    include_mtp: bool = True,
    packed_prefill: bool = False,
    world_size: int = 1,
    max_concurrency: int = 4,
    prefill_chunk: int = 4096,
):
    model_cfg = Mistral5Config.load(snapshot)
    shard = TensorParallelShard(0, world_size)
    params = replace(
        RECIPE.parameters,
        max_concurrency=max_concurrency,
        prefill_chunk=prefill_chunk,
        vision=replace(RECIPE.parameters.vision, language_model_only=not include_vision),
        speculation=RECIPE.parameters.speculation if include_mtp else None,
        packed_prefill=PackedPrefillParameters(enabled=packed_prefill),
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    slots = cfg.request_capacity
    blocks = cfg.context // PAGE_TOKENS
    pages = cfg.preparation_pages
    layout = continuation_layout(
        model_cfg,
        shard,
        speculative_tokens=cfg.max_draft_tokens,
        include_mtp=cfg.mtp,
        mtp_trailing_pages=cfg.mtp,
    )
    state_rows = slots + 2
    pool_pages = {
        name: torch.zeros((pages, *shape), dtype=torch.uint8)
        for name, shape in page_specs(model_cfg, shard, include_mtp=cfg.mtp)
    }
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((state_rows, layout.row_bytes), dtype=torch.uint8),
        memory_capacity=torch.tensor([state_rows, pages], dtype=torch.int64),
        pages=pool_pages,
    )
    mask_words = (frontend.VOCABULARY + 31) // 32
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int64),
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
        "completion_records": torch.zeros(
            (2, slots, VECTOR_TOKENS_FIELD + cfg.completion_token_capacity),
            dtype=torch.int64,
        ),
    }
    if cfg.mtp:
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
                "vision_token_indices": torch.full((cfg.prefill_chunk_size,), -1, dtype=torch.int32),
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
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(k for k in buffers if k.startswith("admission_"))
    command_fields = tuple(k for k in buffers if k.startswith("state_") and k != "state_pool")

    terminal_caps = frozenset(_terminal_prefill_capacities(cfg.prefill_capacities))
    for enabled in serving_modes(cfg.mtp, cfg.mtp_only):
        suffix = "-no-mtp" if cfg.mtp and not enabled else ""
        for cap in cfg.prefill_capacities:
            p_fields = list(base_prefill)
            if enabled:
                p_fields.append("draft_page_tables")
            if include_vision:
                p_fields.extend(("vision_token_indices", "vision_feature_slot"))
            for graph_kind, _ in prefill_variants("prefill", cap, terminal_caps):
                signatures[f"{graph_kind}{cap}{suffix}"] = GraphSignature(
                    graph_kind, 1, cap, tuple(p_fields), speculation_enabled=enabled
                )
        for b_rows, req_tokens, packed_tokens in cfg.packed_prefill_shapes:
            pp_fields = list(base_prefill)
            if enabled:
                pp_fields.append("draft_page_tables")
            signatures[packed_prefill_graph_name(b_rows, req_tokens, packed_tokens, suffix=suffix)] = GraphSignature(
                "terminal_prefill",
                b_rows,
                req_tokens,
                tuple(pp_fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
            )
        if not enabled:
            for b_cap in cfg.batch_capacities:
                signatures[f"decode{b_cap}"] = GraphSignature(
                    "decode", b_cap, 1, base_decode, speculation_enabled=False
                )
        for b_cap in cfg.batch_capacities:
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
    if cfg.mtp:
        for b_cap, width in cfg.speculative_shapes:
            signatures[f"speculative{b_cap}x{width}"] = GraphSignature(
                "speculative", b_cap, width, spec_fields, speculation_enabled=True
            )

    model_contract = contract.prepare(
        signatures,
        buffers,
        pool,
        image_slots=cfg.image_concurrency,
        vocabulary=frontend.VOCABULARY,
        draft_lag=1 if cfg.mtp else None,
        include_vision=include_vision,
        page_tokens=PAGE_TOKENS,
    )
    bundle = PreparedExecution(
        buffers=buffers,
        signatures=signatures,
        graphs=dict.fromkeys(signatures),
        max_active=cfg.max_active,
        device=0,
        estimated_durations_ns=dict.fromkeys(signatures, 1),
    )
    bundle._validate_resources = lambda: (
        1,
        list(range(1, len(signatures) + 1)),
        [(tensor.data_ptr(), tensor.nbytes) for tensor in buffers.values()],
    )
    manifest = PreparedExecution.manifest(bundle, all_variants=False)
    return cfg, model_contract, manifest


@pytest.mark.parametrize("alias", ["nemochonk-nano", "mistral5", _PINNED_REPO])
def test_recipe_resolution_aliases(alias: str) -> None:
    resolved = recipes.resolve(alias)
    assert resolved.recipe.name == "mistral5"
    assert resolved.checkpoint.repository == _PINNED_REPO
    assert resolved.checkpoint.revision == _PINNED_REVISION
    assert resolved.recipe.served_model_name == "NemoChonk-Nano-95B-A7B-Preview"
    defaults = resolved.recipe.sampling_defaults
    assert defaults is not None
    assert defaults.temperature == 1.0
    assert defaults.top_p == 1.0
    assert defaults.top_k == -1
    assert defaults.min_p == 0.005


def test_frontend_prepare_and_runtime_assets() -> None:
    snap = _require_snapshot()
    mm_settings = frontend.prepare(snap, language_model_only=False)
    assert mm_settings["eos_token_ids"] == [2]
    assert mm_settings["template_encoding"] == int(p.TEMPLATE_TOKEN_SEGMENTS)
    assert mm_settings["image"]["max_side_patch_merge"]["patch_size"] == 14
    assert mm_settings["image"]["max_side_patch_merge"]["spatial_merge_size"] == 2
    assert mm_settings["image"]["max_side_patch_merge"]["max_image_size"] == 1540
    assert mm_settings["image"]["max_side_patch_merge"]["image_token"] == "[IMG]"
    assert mm_settings["image"]["max_side_patch_merge"]["image_break_token"] == "[IMG_BREAK]"
    assert mm_settings["image"]["max_side_patch_merge"]["image_end_token"] == "[IMG_END]"

    text_settings = frontend.prepare(snap, language_model_only=True)
    assert "image" not in text_settings
    assert text_settings["template_encoding"] == int(p.TEMPLATE_TOKEN_SEGMENTS)

    assets = frontend.runtime_assets(snap)
    assert set(assets.keys()) == {"tokenizer", "chat_template"}
    assert not assets["chat_template"]["text"].startswith("{#")
    assert assets["chat_template"]["text"].startswith("{%- set ns =")
    assert len(assets["tokenizer"]["sha256"]) == 64
    assert len(assets["chat_template"]["sha256"]) == 64


@pytest.mark.parametrize(
    ("include_vision", "include_mtp"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_native_contract_and_catalog_validation(
    tmp_path: Path,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    import flare_heliopause

    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    validate_catalog = getattr(flare_heliopause, "validate_prepared_catalog", None)
    if validate_contract is None or validate_catalog is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    snap = _require_snapshot()
    cfg, model_contract, manifest = _synthetic_catalog(
        snap,
        include_vision=include_vision,
        include_mtp=include_mtp,
    )
    validate_contract(manifest, json.dumps(model_contract))

    # Verify domain-agnostic frontend primitives and codec layout.
    fc = model_contract["frontend"]
    assert fc["tools"]["kind"] == p.DELIMITED_ARGS_JSON
    assert fc["tools"]["open"] == "[TOOL_CALLS]"
    assert fc["tools"]["args_marker"] == "[ARGS]"
    assert fc["tools"]["call_id_marker"] == "[CALL_ID]"
    assert fc["reasoning"]["kind"] == p.THINK_TAGS
    assert fc["reasoning"]["open"] == "[THINK]"
    assert fc["reasoning"]["close"] == "[/THINK]"
    assert fc["reasoning"]["terminal_markers"] == ["[TOOL_CALLS]"]
    assert fc["assistant_marker"] == "[/INST]"
    if include_vision:
        assert fc["image_preparation"] == p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
        assert fc["image_layout"] == p.ROW_BROKEN_IMAGE_LAYOUT
        assert fc["image_tokens"]["feature_token"] == 10
        assert fc["image_tokens"]["span"]["max_tokens"] == 3080
        assert model_contract["vision"]["patch_capacities"] == [64, 256, 1024, 4096, 12100]
        assert model_contract["vision"]["patch_features"] == 588
    else:
        assert fc["image_preparation"] is None
        assert fc["image_layout"] is None
        assert fc["image_tokens"] is None
        assert model_contract["vision"]["max_images"] == 0

    # Verify INDEX_132 encoding is assigned to DSA index_k planes.
    codec_fields = model_contract["cache"]["codec_layout"]["fields"]
    index_fields = [f for f in codec_fields if f["buffer"].endswith(".index_k")]
    assert len(index_fields) == (9 if include_mtp else 8)
    assert all(f["encoding"] == int(contract.c.CodecEncoding.INDEX_132) for f in index_fields)

    fe_settings = frontend.prepare(snap, language_model_only=not include_vision)
    assets = frontend.runtime_assets(snap)
    # Bootstrap::load (in-process catalog validation) reads asset files by path; materialize the exact
    # verified inline payloads produced for export so Rust Helios loads our tokenizer and template.
    file_assets: dict[str, dict[str, str]] = {}
    for asset_name, payload in assets.items():
        dest = tmp_path / f"{asset_name}.asset"
        dest.write_text(payload["text"], encoding="utf-8")
        file_assets[asset_name] = {"path": str(dest), "sha256": payload["sha256"]}
    server_config: dict[str, object] = {
        "identity": "00" * 32,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": cfg.context,
        "prefill_chunk_size": cfg.prefill_chunk_size,
        "pages": 4096,
        "state_rows": cfg.request_capacity + 8,
        "snapshots": 8,
        "page_tokens": PAGE_TOKENS,
        "frontend": fe_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": file_assets,
        "model_contract": model_contract,
    }
    if include_mtp:
        server_config.update(
            speculative_widths=list(cfg.speculative_widths),
            speculative_token_capacity=speculative_token_capacity(
                cfg.max_active,
                max(cfg.speculative_widths),
                cfg.speculative_token_capacity,
            ),
            speculative_fixed_width=cfg.speculative_fixed_width,
        )
    validate_catalog(manifest, json.dumps(server_config))


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_memory_planning_tp1_tp2_tp4(world_size: int) -> None:
    resolved = recipes.resolve("nemochonk-nano")
    gpus = tuple(
        planning.Gpu(
            index=i,
            name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            capability=(12, 0),
            total_bytes=96 << 30,
            free_bytes=94 << 30,
            uuid=f"GPU-00000000-0000-0000-0000-00000000000{i}",
        )
        for i in range(world_size)
    )
    params = replace(resolved.recipe.parameters, max_concurrency=4, prefill_chunk=2048)
    plan = planning.plan(
        resolved.recipe,
        resolved.checkpoint,
        gpus,
        selected=tuple(range(world_size)),
        parameters=params,
    )
    from ignition.components.capacity import request_capacity

    assert plan.world_size == world_size
    assert plan.costs.page_bytes == 411_904
    assert plan.live_rows == 1 + request_capacity(params.max_concurrency)
    assert plan.costs.state_row_bytes == RECIPE.ranks[world_size].state_row_bytes


def test_frontend_contract_template_and_codec_encoding_cpu() -> None:
    """Verify bundled chat template stripping, domain-agnostic frontend contract, and KV codec rules without snapshot files."""
    template_body = frontend.chat_template_text()
    assert not template_body.startswith("{#")
    assert template_body.startswith("{%- set ns =")

    mm_contract = frontend.frontend_contract(include_vision=True)
    assert mm_contract["tools"]["kind"] == p.DELIMITED_ARGS_JSON
    assert mm_contract["tools"]["open"] == "[TOOL_CALLS]"
    assert mm_contract["tools"]["args_marker"] == "[ARGS]"
    assert mm_contract["tools"]["call_id_marker"] == "[CALL_ID]"
    assert mm_contract["reasoning"]["kind"] == p.THINK_TAGS
    assert mm_contract["reasoning"]["open"] == "[THINK]"
    assert mm_contract["reasoning"]["close"] == "[/THINK]"
    assert mm_contract["reasoning"]["terminal_markers"] == ["[TOOL_CALLS]"]
    assert mm_contract["assistant_marker"] == "[/INST]"
    assert mm_contract["image_preparation"] == p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
    assert mm_contract["image_layout"] == p.ROW_BROKEN_IMAGE_LAYOUT
    assert mm_contract["image_tokens"]["feature_token"] == 10
    assert mm_contract["image_tokens"]["span"]["max_tokens"] == 3080

    text_contract = frontend.frontend_contract(include_vision=False)
    assert text_contract["image_preparation"] is None
    assert text_contract["image_layout"] is None
    assert text_contract["image_tokens"] is None

    assert contract.checkpoint_encoding("cache.layer5.index_k", torch.uint8, (16, 8448)) == contract.c.CodecEncoding.INDEX_132
    assert contract.checkpoint_encoding("cache.mtp.key", torch.uint8, (16, 32768)) == contract.c.CodecEncoding.BFLOAT16
    assert contract.checkpoint_encoding("cache.mtp.value", torch.uint8, (16, 32768)) == contract.c.CodecEncoding.BFLOAT16


def test_exported_core_inspection_if_present() -> None:
    """Validate an exported Mistral 5 core with ``flare inspect`` when present on disk."""
    core_path = Path(os.environ.get("MISTRAL5_TEST_CORE", "/data/exports/mistral5-tp1.flare"))
    flare_bin_env = os.environ.get("FLARE_TEST_BIN")
    flare_bin = Path(flare_bin_env) if flare_bin_env else (Path(found) if (found := shutil.which("flare")) else None)
    if not core_path.is_file() or flare_bin is None or not flare_bin.is_file():
        pytest.skip("exported Mistral 5 core or flare binary not present")
    import subprocess

    proc = subprocess.run(
        [str(flare_bin), "inspect", str(core_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"flare inspect failed: {proc.stderr}"
    assert "NemoChonk" in proc.stdout or "mistral5" in proc.stdout.lower()


def _tiny_mistral5_config() -> Mistral5Config:
    """Build a minimal 2-block (1 GDP + 1 Sparse MQA+MoE) Mistral5Config with MTP for CPU unit tests."""
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 3,
            "head_dim": 128,
            "hidden_dim": 512,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 1024,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full,off",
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
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": 64,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )


def test_state_pool_snapshot_restore_mtp_trailing_pages_and_distinct_tables_cpu() -> None:
    """snapshot_slots and restore_slots index target vs shifted draft tables cleanly for mtp_trailing_pages=True/False."""
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool

    cfg = _tiny_mistral5_config()

    # Case 1: Production mtp_trailing_pages=True (2-page shifted draft region) with distinct target/draft tables.
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=8,
        device="cpu",
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
    )
    assert pool.mtp_trailing_pages is True
    assert pool.region("mtp.key").shape == (4, 2, 64 * 1 * 128 * 2)

    mqa = pool.sparse_mqa(1)
    mtp_view = pool.mtp()
    # consumed=91 -> target partial page 1 (physical page 1); draft parts 0 and 1 -> logical 0 (phys 2) & logical 1 (phys 3).
    mqa.key_cache[1].view(torch.uint8).fill_(42)
    mtp_view.key_cache[1].fill_(99.0)  # Must NOT be read when draft_page_tables maps logical 0->2, 1->3.
    mtp_view.key_cache[2].fill_(1.5)
    mtp_view.key_cache[3].fill_(2.5)
    mtp_view.index_k_cache[2].fill_(11)
    mtp_view.index_k_cache[3].fill_(22)

    target_src = torch.tensor([[0, 1, 4, 5]], dtype=torch.int32)
    draft_src = torch.tensor([[2, 3, 4, 5]], dtype=torch.int32)
    pool.snapshot_slots([1], [2], page_tables=target_src, draft_page_tables=draft_src, consumed_tokens=[91])

    target_dst = torch.tensor([[4, 5, 0, 1]], dtype=torch.int32)
    draft_dst = torch.tensor([[6, 7, 0, 1]], dtype=torch.int32)
    pool.restore_slots([2], [3], page_tables=target_dst, draft_page_tables=draft_dst, consumed_tokens=[91])

    assert torch.equal(mqa.key_cache[5].view(torch.uint8), torch.full_like(mqa.key_cache[5].view(torch.uint8), 42))
    assert torch.equal(mtp_view.key_cache[6], torch.full_like(mtp_view.key_cache[6], 1.5))
    assert torch.equal(mtp_view.key_cache[7], torch.full_like(mtp_view.key_cache[7], 2.5))
    assert torch.equal(mtp_view.index_k_cache[6], torch.full_like(mtp_view.index_k_cache[6], 11))
    assert torch.equal(mtp_view.index_k_cache[7], torch.full_like(mtp_view.index_k_cache[7], 22))
    # Target physical page 5 must NOT receive MTP data.
    assert float(mtp_view.key_cache[5].abs().max().item()) == 0.0

    # Boundary consumed=65 -> part 0 active (logical 0), part 1 inactive.
    mtp_view.key_cache.zero_()
    mtp_view.key_cache[2].fill_(3.25)
    pool.snapshot_slots([1], [2], page_tables=target_src, draft_page_tables=draft_src, consumed_tokens=[65])
    pool.restore_slots([2], [3], page_tables=target_dst, draft_page_tables=draft_dst, consumed_tokens=[65])
    assert torch.equal(mtp_view.key_cache[6], torch.full_like(mtp_view.key_cache[6], 3.25))
    assert float(mtp_view.key_cache[7].abs().max().item()) == 0.0

    # draft_page_tables=None copies only target partial pages without touching MTP pages.
    mtp_view.key_cache.zero_()
    mtp_view.key_cache[1].fill_(7.0)
    pool.snapshot_slots([1], [2], page_tables=target_src, consumed_tokens=[91])
    pool.restore_slots([2], [3], page_tables=target_dst, consumed_tokens=[91])
    assert float(mtp_view.key_cache[5].abs().max().item()) == 0.0

    # Case 2: mtp_trailing_pages=False with distinct shifted draft_page_tables.
    pool_single = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=8,
        device="cpu",
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=False,
    )
    mtp_s = pool_single.mtp()
    mtp_s.key_cache[3].fill_(4.5)
    pool_single.snapshot_slots([1], [2], page_tables=target_src, draft_page_tables=draft_src, consumed_tokens=[91])
    pool_single.restore_slots([2], [3], page_tables=target_dst, draft_page_tables=draft_dst, consumed_tokens=[91])
    assert torch.equal(mtp_s.key_cache[7], torch.full_like(mtp_s.key_cache[7], 4.5))
    assert float(mtp_s.key_cache[5].abs().max().item()) == 0.0


def test_sample_rows_never_undersizes_slots_and_mtp_indexer_table_uses_zero_stride_view_cpu() -> None:
    """Verify sample_rows >= slots, right-sized MTP absorb capacities, and 0-stride MTP prefill indexer table."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import _absorb_capacities, _sample_rows
    from hyperflare_recipes.recipes.mistral5.mtp import MTPMetadata

    # Force speculative_token_capacity < max_concurrency so max(b * w for w > 1) < slots.
    params = replace(
        RECIPE.parameters,
        max_concurrency=16,
        speculation=replace(RECIPE.parameters.speculation, token_capacity=8),
    )
    cfg = PreparationConfig(parameters=params)
    slots = cfg.request_capacity
    assert slots == 16
    assert 8 in _absorb_capacities(cfg, slots)
    assert _sample_rows(cfg, slots) == slots
    assert _sample_rows(SimpleNamespace(mtp=True, speculative_shapes=((1, 4), (2, 2))), slots=8) == 8

    # Verify MTPMetadata.allocate(batch=1) creates a 0-stride view (64 KiB backing, not 256 MiB).
    meta = MTPMetadata.allocate(4096, 16384, "cpu", batch=1)
    assert meta.shared_page_table is True
    assert meta.indexer_page_table.shape == (4096, 16384)
    assert meta.indexer_page_table.stride() == (0, 1)
    assert meta.indexer_page_table.untyped_storage().nbytes() == 16384 * 4


def test_speculative_validation_masks_inactive_rows_and_checks_draft_tables_cpu() -> None:
    """Inactive rows with stale row_slot_ids must not fault active requests; invalid draft_tables must fault."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import BatchInputs, _Mistral5Batch, _PreparedSpeculativeRound
    from hyperflare_recipes.recipes.mistral5.decoder import Mistral5Metadata
    from ignition.components.sampling import RUNNING, DeviceRequestState

    device = torch.device("cpu")
    slots, blocks, max_pages = 4, 4, 8
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=slots)
    inputs = BatchInputs.allocate(16, blocks, device, capacity=slots)
    pages_cap = torch.tensor([max_pages], dtype=torch.int64, device=device)
    shard = TensorParallelShard(0, 1)

    # Active RUNNING request at slot 0 with consumed=10, pending=5, valid page 1 in target and page 2 in draft.
    requests.status[0] = RUNNING
    requests.generation[0] = 7
    requests.consumed_tokens[0] = 10
    requests.pending_token[0] = 5
    inputs.live_rows.fill_(1)
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 7
    inputs.query_lengths[0] = 4
    inputs.page_tables[0, 0] = 1
    # Inactive row 1 has STALE row_slot_ids[1] == 0 and query_lengths[1] == 0 (< 1).
    inputs.row_slot_ids[1] = 0
    inputs.row_generations[1] = 7
    inputs.query_lengths[1] = 0

    def _cpu_batch(mode: str, metadata: Mistral5Metadata) -> _Mistral5Batch:
        batch = _Mistral5Batch.__new__(_Mistral5Batch)
        batch.inputs = inputs
        batch.requests = requests
        batch.metadata = metadata
        batch.mode = mode
        batch.shard = shard
        batch.pages = pages_cap
        batch.rows = int(metadata.gdp.state_slot_ids.numel())
        batch.tokens = int(metadata.token_ids.numel())
        batch.capacity = requests.capacity
        batch.blocks = int(inputs.page_tables.shape[1])
        batch.validate_prefill = None
        batch.shards = None
        batch.page_tokens = PAGE_TOKENS
        return batch

    meta_dec = Mistral5Metadata.allocate(2, 2, blocks, device)
    batch_dec = _cpu_batch("decode", meta_dec)
    draft_tables = torch.full_like(inputs.page_tables, -1)
    draft_tables[0, 0] = 2

    round_op = _PreparedSpeculativeRound.__new__(_PreparedSpeculativeRound)
    round_op.ctx = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        draft_tables=draft_tables,
        page_tokens=PAGE_TOKENS,
    )
    round_op.batch = 2
    round_op.width = 4
    round_op.validator = batch_dec

    row_slots = inputs.row_slot_ids[:2].long()
    safe = row_slots.clamp(0, slots - 1)
    limits = inputs.query_lengths[:2]
    assert batch_dec.present_rows().tolist() == [True, False]

    # Exercise production _PreparedSpeculativeRound._validate_round: stale inactive row 1 must NOT poison active slot 0.
    validation, present = round_op._validate_round(row_slots, safe, limits)
    assert bool(present[0].item()) is True
    assert float(validation[0, 0].item()) == 0.0

    # Out-of-range draft_tables on active row 0 (>= max_pages) must fault slot 0.
    draft_tables[0, 0] = max_pages
    validation_bad_draft, _ = round_op._validate_round(row_slots, safe, limits)
    assert float(validation_bad_draft[0, 0].item()) >= 1.0
    draft_tables[0, 0] = 2

    # Prefill with out-of-range draft_tables (>= max_pages) must flag slot 0 as bad.
    requests.pending_token[0] = -1
    requests.consumed_tokens[0] = 0
    inputs.query_lengths[0] = 4
    inputs.token_ids[:4] = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    meta_pre = Mistral5Metadata.allocate(16, 1, blocks, device, shared_page_table=True)
    batch_pre = _cpu_batch("prefill", meta_pre)
    val_ok, _ = batch_pre.validate(draft_tables=draft_tables)
    assert float(val_ok[0, 0].item()) == 0.0
    draft_tables[0, 0] = max_pages  # Out of bounds (>= pages_cap).
    val_oob, _ = batch_pre.validate(draft_tables=draft_tables)
    assert float(val_oob[0, 0].item()) == 1.0
    # Non-MTP prefill (draft_tables=None) ignores draft_tables.
    val_nomtp, _ = batch_pre.validate(draft_tables=None)
    assert float(val_nomtp[0, 0].item()) == 0.0


def test_rank_cleanup_releases_graphs_decoders_session_grammar_and_collectives_cpu() -> None:
    """_RankCleanup.close() resets graphs and closes decoders, session, grammar delivery, and collectives."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import _RankCleanup

    events: list[str] = []

    class _FakeGraph:
        def __init__(self, name: str) -> None:
            self.name = name

        def reset(self) -> None:
            events.append(f"graph:{self.name}")

    class _FakeClosable:
        def __init__(self, name: str) -> None:
            self.name = name

        def close(self) -> None:
            events.append(f"close:{self.name}")

    cleanup = _RankCleanup(torch.device("cpu"))
    shared_coll = _FakeClosable("collective")
    cleanup.graphs = {"decode1": _FakeGraph("decode1")}
    cleanup.decoders = [_FakeClosable("prefill"), _FakeClosable("verify")]
    cleanup.session = _FakeClosable("session")
    cleanup.grammar_delivery = _FakeClosable("grammar")
    cleanup.collectives = [shared_coll, shared_coll, _FakeClosable("vocab")]

    cleanup.close()
    assert events == [
        "graph:decode1",
        "close:prefill",
        "close:verify",
        "close:session",
        "close:grammar",
        "close:collective",
        "close:vocab",
    ]


def test_fp8_block128_kv_write_compile_job_declares_program_cpu(monkeypatch) -> None:
    """Verify _fp8_kv_write_plan declares a pickle-safe, coalesced CompileJob and loads a 1-row inactive slot."""
    from contextlib import nullcontext
    import pickle
    from typing import NamedTuple

    from b12x._lib.compile_plan import record_program
    from b12x.attention.qsa import _fp8_block128_kv as fp8_kv_mod
    from b12x.preparation import BackendConfig, plan_compile_jobs

    from hyperflare_recipes.recipes.mistral5 import attention as m5_attention
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool

    cfg = _tiny_mistral5_config()
    pool = Mistral5StatePool.for_model(cfg, slots=2, pages=4, device="cpu", include_mtp=False)
    cache = pool.sparse_mqa(1)
    assert cache.fp8_kv_cache and cache.key_scales is not None and cache.value_scales is not None

    q_size = cfg.n_heads * cfg.head_dim
    kv_size = cfg.n_kv_heads * cfg.head_dim
    qkv16 = torch.zeros((16, q_size + 2 * kv_size), dtype=torch.bfloat16)
    k16 = qkv16[:, q_size : q_size + kv_size].view(16, cfg.n_kv_heads, cfg.head_dim)
    v16 = qkv16[:, q_size + kv_size :].view(16, cfg.n_kv_heads, cfg.head_dim)
    slots16 = torch.full((16,), -1, dtype=torch.int64)

    qkv64 = torch.zeros((64, q_size + 2 * kv_size), dtype=torch.bfloat16)
    k64 = qkv64[:, q_size : q_size + kv_size].view(64, cfg.n_kv_heads, cfg.head_dim)
    v64 = qkv64[:, q_size + kv_size :].view(64, cfg.n_kv_heads, cfg.head_dim)
    slots64 = torch.full((64,), -1, dtype=torch.int64)

    plan16 = m5_attention._fp8_kv_write_plan(k16, v16, cache, slots16, device=torch.device("cpu"))
    plan64 = m5_attention._fp8_kv_write_plan(k64, v64, cache, slots64, device=torch.device("cpu"))
    assert plan16.query == plan64.query

    fake_dev = SimpleNamespace(ordinal=0)
    jobs = plan_compile_jobs(plan16, BackendConfig(backend="triton"), fake_dev)
    assert len(jobs) == 1
    roundtripped = pickle.loads(pickle.dumps(jobs[0], protocol=5))
    assert roundtripped.factory == "hyperflare_recipes.recipes.mistral5.attention:compile_fp8_block128_kv_write"

    class _FakeProgram(NamedTuple):
        dialect: str
        key: str
        name: str

    captured_calls: list[tuple[tuple[int, int], tuple[object, ...], dict[str, object]]] = []
    fake_program = _FakeProgram(dialect="triton", key="deadbeef", name="_write_fp8_block128_kv_kernel")

    def _fake_launch_triton(kernel, grid, *args, **kwargs):
        assert kernel is fp8_kv_mod._write_fp8_block128_kv_kernel
        captured_calls.append((grid, args, kwargs))
        record_program(fake_program)
        return fake_program

    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(fp8_kv_mod, "launch_triton", _fake_launch_triton)
    state = roundtripped.invoke()
    assert state.__b12x_programs__ == (fake_program,)
    assert len(captured_calls) == 1
    grid, args, kwargs = captured_calls[0]
    assert grid == (1, cfg.n_kv_heads)
    assert kwargs == {"HEAD_DIM": cfg.head_dim, "GROUP": 128, "num_warps": 1}
    expected_strides = (
        int(k16.stride(0)),
        int(k16.stride(1)),
        int(v16.stride(0)),
        int(v16.stride(1)),
        int(cache.key_cache.stride(0)),
        int(cache.key_cache.stride(1)),
        int(cache.key_cache.stride(2)),
        int(cache.value_cache.stride(0)),
        int(cache.value_cache.stride(1)),
        int(cache.value_cache.stride(2)),
        int(cache.key_scales.stride(0)),
        int(cache.key_scales.stride(1)),
        int(cache.key_scales.stride(2)),
        int(cache.value_scales.stride(0)),
        int(cache.value_scales.stride(1)),
        int(cache.value_scales.stride(2)),
    )
    assert args[7:23] == expected_strides
    assert int(args[23]) == PAGE_TOKENS

    # Materialize resolves cached program metadata and loads via a 1-row inactive-slot (-1) call.
    live_calls: list[tuple[torch.Tensor, ...]] = []
    monkeypatch.setattr(m5_attention, "write_fp8_block128_kv", lambda *a, **kw: live_calls.append(a))
    mat_state = plan16._materialize(SimpleNamespace(config=BackendConfig(backend="triton")), fake_dev)
    assert isinstance(mat_state, m5_attention._FP8KVWriteState)
    # First call is compile_only meta tensor call (no active preparation cache); second is 1-row inactive slot.
    assert len(live_calls) == 2
    assert tuple(live_calls[0][0].shape) == (1, cfg.n_kv_heads, cfg.head_dim)
    assert live_calls[0][0].is_meta
    assert tuple(live_calls[1][0].shape) == (1, cfg.n_kv_heads, cfg.head_dim)
    assert tuple(live_calls[1][6].shape) == (1,)
    assert live_calls[1][6].tolist() == [-1]


@pytest.mark.parametrize("max_draft_tokens", [1, 2, 3, 7])
def test_conv_state_for_batch_matches_max_draft_tokens_cpu(monkeypatch, max_draft_tokens: int) -> None:
    """_SpeculativeContext.conv_state_for_batch binds _tail_prog for supported draft depths up to 7."""
    from hyperflare_recipes.recipes.mistral5 import speculative_state as m5_spec
    from hyperflare_recipes.recipes.mistral5.bootstrap import _SpeculativeContext
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool

    cfg = _tiny_mistral5_config()
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=2,
        pages=2,
        device="cpu",
        speculative_tokens=max_draft_tokens,
        include_mtp=True,
    )
    def _fake_prepare_triton(kernel, args, grid, **opts):
        name = getattr(kernel, "__name__", str(kernel))
        return SimpleNamespace(compiled=f"compiled:{name}")

    launched: list[tuple[str, dict[str, object]]] = []

    def _fake_launch_triton(kernel, compiled, args, grid, **opts):
        launched.append((str(compiled), dict(opts)))

    monkeypatch.setattr(m5_spec, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(m5_spec, "launch_triton", _fake_launch_triton)

    ctx = _SpeculativeContext.__new__(_SpeculativeContext)
    ctx.weights = SimpleNamespace(config=cfg, shard=TensorParallelShard(0, 1))
    ctx.pool = pool
    ctx.max_width = max_draft_tokens + 1
    ctx.conv_states_by_batch = {}
    ctx._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())

    state = ctx.conv_state_for_batch(batch=2, max_width=2)
    assert state.max_width == max_draft_tokens + 1
    assert state._tail_prog == "compiled:_rollback_conv_tail_32l_kernel"
    assert state._tail_opts["MAX_WIDTH"] == max_draft_tokens + 1
    assert ctx.conv_state_for_batch(batch=2, max_width=max_draft_tokens + 1) is state

    slots = torch.tensor([1, 0], dtype=torch.int64)
    accepted = torch.tensor([max_draft_tokens + 1, 0], dtype=torch.int32)
    num_seqs = torch.tensor([1], dtype=torch.int32)
    state.rollback_speculative_tail(slots, accepted, num_seqs)
    assert launched == [("compiled:_rollback_conv_tail_32l_kernel", state._tail_opts)]


def test_selected_attention_contract_semantic_version_cpu() -> None:
    """PreparedSelectedAttention.CONTRACT uses semantic_version 5 with direct tactics (>=64 CTAs) and return_lse."""
    import inspect

    from b12x.attention.qsa import compile_sparse_paged_gqa, launch_sparse_paged_gqa

    from hyperflare_recipes.components import selected_attention

    assert selected_attention.CONTRACT.semantic_version == 5
    assert "return_lse" in selected_attention.CONTRACT.query_fields
    assert "output_contiguous" in selected_attention.CONTRACT.query_fields
    assert "return_lse" in inspect.signature(compile_sparse_paged_gqa).parameters
    assert "output_lse" in inspect.signature(launch_sparse_paged_gqa).parameters
    assert "direct" in inspect.signature(launch_sparse_paged_gqa).parameters


@pytest.mark.parametrize("world", [2, 4])
def test_context_shards_mapping_cpu(world: int) -> None:
    """ContextShards partitions logical pages across ranks with exact local counts and slots on CPU."""
    from hyperflare_recipes.recipes.mistral5.dcp import ContextShards

    device = torch.device("cpu")
    shards = [ContextShards.on(rank, world, device) for rank in range(world)]
    assert all(s.page_tokens == PAGE_TOKENS * world for s in shards)

    lengths = torch.tensor([0, 1, 5, 64, 127, 128, 129, 300], dtype=torch.int64)
    totals = sum(s.local_tokens(lengths) for s in shards)
    assert torch.equal(totals, lengths)

    # Every global token position maps to exactly one rank with consistent page/slot indexing.
    pt = PAGE_TOKENS * world
    pages = torch.tensor([[3, 7, 11]], dtype=torch.int32)
    positions = torch.arange(pt * 2 + 13, dtype=torch.int64)
    for rank, shard in enumerate(shards):
        slots = shard.token_slots(positions, pages)
        for pos in range(positions.numel()):
            owner = pos % world
            if owner == rank:
                logical_page = pos // pt
                local_in_page = (pos % pt) // world
                expected = int(pages[0, logical_page].item()) * PAGE_TOKENS + local_in_page
                assert int(slots[pos].item()) == expected
            else:
                assert int(slots[pos].item()) == -1


def test_state_pool_dcp_partial_page_snapshot_restore_cpu() -> None:
    """Mistral5StatePool snapshot/restore indexes partial pages by configured DCP page_tokens."""
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool

    cfg = _tiny_mistral5_config()
    cfg = replace(cfg, moe=replace(cfg.moe, expert_hidden_dim=256))
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=5,
        pages=8,
        device="cpu",
        shard=TensorParallelShard(0, 2),
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
        page_tokens=128,
    )
    assert pool.page_tokens == 128
    # Populate distinct bytes in physical pages 1 (logical 0) and 4 (logical 2).
    for _, plane in pool.target_partial_pages():
        plane[1].reshape(-1).view(torch.uint8).fill_(3)
        plane[4].reshape(-1).view(torch.uint8).fill_(7)
    page_tables = torch.full((2, 4), -1, dtype=torch.int32)
    page_tables[0, 0] = 1  # consumed=100 -> logical page 0 under page_tokens=128 (NOT page 1)
    page_tables[1, 2] = 4  # consumed=300 -> logical page 2 under page_tokens=128 (NOT page 4)

    pool.snapshot_slots([1, 2], [3, 4], page_tables=page_tables, consumed_tokens=[100, 300])
    for _, plane in pool.target_partial_pages():
        plane[1].reshape(-1).view(torch.uint8).zero_()
        plane[4].reshape(-1).view(torch.uint8).zero_()
    pool.restore_slots([3, 4], [1, 2], page_tables=page_tables, consumed_tokens=[100, 300])
    for _, plane in pool.target_partial_pages():
        assert torch.all(plane[1].reshape(-1).view(torch.uint8) == 3)
        assert torch.all(plane[4].reshape(-1).view(torch.uint8) == 7)


def test_dcp_scratch_single_vs_multi_slice_buffers_cpu() -> None:
    """Single-slice capacities (<= SLICE_ROWS) allocate 1 DCP buffer; multi-slice capacities allocate 2."""
    from hyperflare_recipes.recipes.mistral5.attention import (
        DSAIndexerScratch,
        SparseMQAScratch,
    )
    from hyperflare_recipes.recipes.mistral5.dcp import SLICE_ROWS

    cfg = _tiny_mistral5_config()
    idx_single = DSAIndexerScratch.allocate(16, cfg.dim, cfg.dsa, "cpu", context_world=2)
    idx_multi = DSAIndexerScratch.allocate(SLICE_ROWS + 16, cfg.dim, cfg.dsa, "cpu", context_world=2)
    assert idx_single.packed_scores is not None and idx_single.packed_scores.shape[0] == 1
    assert idx_single.gathered_scores is not None and idx_single.gathered_scores.shape[0] == 1
    assert idx_multi.packed_scores is not None and idx_multi.packed_scores.shape[0] == 2
    assert idx_multi.gathered_scores is not None and idx_multi.gathered_scores.shape[0] == 2

    mqa_single = SparseMQAScratch.allocate(16, cfg, "cpu", world_size=2, context_parallel=True)
    mqa_multi = SparseMQAScratch.allocate(SLICE_ROWS + 16, cfg, "cpu", world_size=2, context_parallel=True)
    assert mqa_single.query_slice is not None and mqa_single.query_slice.shape[0] == 1
    assert mqa_single.partial_attn_out is not None and mqa_single.partial_attn_out.shape[0] == 1
    assert mqa_multi.query_slice is not None and mqa_multi.query_slice.shape[0] == 2
    assert mqa_multi.partial_attn_out is not None and mqa_multi.partial_attn_out.shape[0] == 2

    from hyperflare_recipes.recipes.mistral5.attention import SparseMQAMetadata
    from hyperflare_recipes.recipes.mistral5.decoder import Mistral5Metadata

    meta_plain = SparseMQAMetadata.allocate(16, 1, 4, "cpu", shared_page_table=True)
    meta_dcp = SparseMQAMetadata.allocate(16, 1, 4, "cpu", shared_page_table=True, use_local_positions=True)
    assert meta_plain.local_positions is None
    assert meta_dcp.local_positions is not None and meta_dcp.local_positions.shape == (16,)
    assert torch.all(meta_dcp.local_positions == -1)

    dec_plain = Mistral5Metadata.allocate(16, 1, 4, "cpu", shared_page_table=True)
    dec_dcp = Mistral5Metadata.allocate(16, 1, 4, "cpu", shared_page_table=True, use_local_positions=True)
    assert dec_plain.sparse_mqa.local_positions is None
    assert dec_dcp.sparse_mqa.local_positions is not None and dec_dcp.sparse_mqa.local_positions.shape == (16,)


def test_preparation_config_and_recipe_dcp_planning_cpu() -> None:
    """PreparationConfig page_tokens, alignment, and RECIPE planning reflect TP1/TP2/TP4 DCP."""
    from hyperflare_recipes.parameters import ContextParallelParameters

    cfg_tp1 = PreparationConfig(devices=(0,))
    assert cfg_tp1.context_parallel is False
    assert cfg_tp1.page_tokens == 64
    assert cfg_tp1.preparation_pages >= -(-cfg_tp1.prefill_chunk_size // 64) + 2

    cfg_tp2 = PreparationConfig(devices=(0, 1))
    assert cfg_tp2.context_parallel is True
    assert cfg_tp2.page_tokens == 128

    cfg_tp4 = PreparationConfig(devices=(0, 1, 2, 3))
    assert cfg_tp4.context_parallel is True
    assert cfg_tp4.page_tokens == 256

    cfg_tp2_off = PreparationConfig(
        devices=(0, 1),
        parameters=replace(RECIPE.parameters, context_parallel=ContextParallelParameters(enabled=False)),
    )
    assert cfg_tp2_off.context_parallel is False
    assert cfg_tp2_off.page_tokens == 64

    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(devices=(0, 1), context=192)
    with pytest.raises(ValueError, match="256-aligned"):
        PreparationConfig(devices=(0, 1, 2, 3), context=384)

    for world_size, expected_dcp_pt in ((2, 128), (4, 256)):
        gpus = tuple(
            planning.Gpu(
                index=i,
                name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                capability=(12, 0),
                total_bytes=96 << 30,
                free_bytes=94 << 30,
                uuid=f"GPU-00000000-0000-0000-0000-00000000000{i}",
            )
            for i in range(world_size)
        )
        plan_dcp = planning.plan(
            RECIPE,
            RECIPE.checkpoints[0],
            gpus,
            selected=tuple(range(world_size)),
        )
        plan_nodcp = planning.plan(
            RECIPE,
            RECIPE.checkpoints[0],
            gpus,
            selected=tuple(range(world_size)),
            parameters=replace(RECIPE.parameters, context_parallel=ContextParallelParameters(enabled=False)),
        )
        assert plan_dcp.page_tokens == expected_dcp_pt
        assert plan_nodcp.page_tokens == 64


def test_uses_quantized_dense_activation_gating_cpu(monkeypatch) -> None:
    """Shared auto-MXFP8 predicate gates on activation_mode, row threshold, native flag, and SM103."""
    from hyperflare_recipes.components import sm103_projection
    from hyperflare_recipes.components.dense_epilogues import (
        SWIGLU_QUANT_MIN_AUTO_ROWS,
        uses_quantized_dense_activation,
    )

    monkeypatch.setattr(sm103_projection, "is_sm103", lambda dev: str(dev) == "cuda:1")
    default_session = SimpleNamespace(native_dense_activations=False)
    native_session = SimpleNamespace(native_dense_activations=True)

    assert uses_quantized_dense_activation(64, activation_mode="a16", session=default_session, device="cuda:0") is False
    assert (
        uses_quantized_dense_activation(64, activation_mode="quantized", session=default_session, device="cuda:0")
        is True
    )
    assert (
        uses_quantized_dense_activation(1, activation_mode="quantized", session=default_session, device="cuda:0")
        is True
    )
    assert (
        uses_quantized_dense_activation(
            SWIGLU_QUANT_MIN_AUTO_ROWS - 1,
            activation_mode="auto",
            session=default_session,
            device="cuda:0",
        )
        is False
    )
    assert (
        uses_quantized_dense_activation(
            SWIGLU_QUANT_MIN_AUTO_ROWS,
            activation_mode="auto",
            session=default_session,
            device="cuda:0",
        )
        is True
    )
    assert uses_quantized_dense_activation(1, activation_mode="auto", session=native_session, device="cuda:0") is True
    assert (
        uses_quantized_dense_activation(128, activation_mode="auto", session=native_session, device="cuda:1")
        is False
    )
    assert (
        uses_quantized_dense_activation(128, activation_mode="quantized", session=native_session, device="cuda:1")
        is False
    )


def test_decoder_and_ungated_mlp_scratch_rows_cpu() -> None:
    """Shared scratch slicing handles optional w2_mx/intermediate and logit_rows=None (including meta)."""
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPScratch

    cfg = _tiny_mistral5_config()

    # Fused scratch omits dead BF16 intermediate when w2_mx is allocated.
    fused_mlp = UngatedMLPScratch.allocate(64, 128, 256, "cpu", allocate_w2_mx=True)
    assert fused_mlp.w2_mx is not None
    assert fused_mlp.intermediate is None
    sub_mlp = fused_mlp.rows(16)
    assert sub_mlp.projected.shape == (16, 256)
    assert sub_mlp.intermediate is None
    assert sub_mlp.output.shape == (16, 128)
    assert sub_mlp.w2_mx is not None
    assert sub_mlp.w2_mx.values.shape == (16, 256)
    assert sub_mlp.w2_mx.values.data_ptr() == fused_mlp.w2_mx.values.data_ptr()

    # Non-fused scratch retains BF16 intermediate and slices it.
    plain_mlp = UngatedMLPScratch.allocate(64, 128, 256, "cpu", allocate_w2_mx=False)
    assert plain_mlp.w2_mx is None
    assert plain_mlp.intermediate is not None
    assert plain_mlp.rows(16).intermediate.shape == (16, 256)

    # DecoderScratch.rows slices local_logits & logits when logit_rows=None, preserving TP1 alias.
    sc_all = DecoderScratch.allocate(64, cfg, "cpu", world_size=1, logit_rows=None, compute_logits=True, allocate_w2_mx=True)
    assert sc_all.dense_ffn.intermediate is None
    assert sc_all.moe.shared.intermediate is None
    sub_all = sc_all.rows(16)
    assert sub_all.selected_hidden is sub_all.final_hidden
    assert sub_all.local_logits is not None and sub_all.local_logits.shape == (16, cfg.vocab_size)
    assert sub_all.logits is sub_all.local_logits

    # TP2 with logit_rows=None slices both local_logits and gathered logits independently.
    sc_tp2 = DecoderScratch.allocate(64, cfg, "cpu", world_size=2, logit_rows=None, compute_logits=True, allocate_w2_mx=False)
    sub_tp2 = sc_tp2.rows(16)
    assert sub_tp2.local_logits is not None and sub_tp2.local_logits.shape == (16, cfg.vocab_size // 2)
    assert sub_tp2.logits is not None and sub_tp2.logits.shape == (16, cfg.vocab_size)

    # Fixed logit_rows=1 stays unsliced, including on meta tensors where data_ptr() == 0.
    sc_meta = DecoderScratch.allocate(64, cfg, "meta", world_size=1, logit_rows=1, compute_logits=True, allocate_w2_mx=True)
    sub_meta = sc_meta.rows(16)
    assert sub_meta.selected_hidden.shape == (1, cfg.dim)
    assert sub_meta.local_logits is not None and sub_meta.local_logits.shape == (1, cfg.vocab_size)
    assert sub_meta.logits is sub_meta.local_logits


def test_moe_workspace_required_bytes_skips_serialized_decoders_cpu() -> None:
    """_moe_workspace_required_bytes sizes workspaces.moe only from stream_overlap=True decoders."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import _moe_workspace_required_bytes

    def _fake_decoder(overlap: bool, scratch_bytes: int):
        plan = SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=scratch_bytes))
        block = SimpleNamespace(moe=SimpleNamespace(experts=SimpleNamespace(plan=plan)))
        return SimpleNamespace(stream_overlap=overlap, blocks=(block,))

    prefill_serial = _fake_decoder(False, 512 * 1024 * 1024)
    decode_overlap = _fake_decoder(True, 32 * 1024 * 1024)
    verify_overlap = _fake_decoder(True, 48 * 1024 * 1024)
    assert _moe_workspace_required_bytes((prefill_serial, decode_overlap, verify_overlap)) == 48 * 1024 * 1024
    assert _moe_workspace_required_bytes((prefill_serial,)) == 0


def test_speculative_round_close_resources_deregisters_side_stream_task_cpu(monkeypatch) -> None:
    """PreparedModel close_resources includes speculative rounds and cleans side_streams._TASKS."""
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        _PreparedSpeculativeRound,
        _collect_close_resources,
    )

    monkeypatch.setattr(side_streams, "side_stream", lambda *args, **kwargs: SimpleNamespace(cuda_stream=7))
    task = side_streams.register(lambda inputs, outputs: None, "mistral5-spec-state", torch.device("cpu"))
    handle = task.handle
    assert handle in side_streams._TASKS

    round_op = _PreparedSpeculativeRound.__new__(_PreparedSpeculativeRound)
    round_op.commit_task = task
    closed: list[str] = []

    class _Closable:
        def __init__(self, label: str) -> None:
            self.label = label

        def close(self) -> None:
            closed.append(self.label)

    decoder = _Closable("decoder")
    collective = _Closable("collective")

    resources = _collect_close_resources((decoder,), (round_op,), None, collective)
    assert round_op in resources
    for resource in resources:
        resource.close()

    assert handle not in side_streams._TASKS
    assert round_op.commit_task is None
    assert closed == ["decoder", "collective"]
    # Second close is idempotent.
    round_op.close()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize(("tokens", "width"), [(37, 256), (131, 1024)])
def test_clamped_relu2_mxfp8_kernel_parity_cuda(tokens: int, width: int) -> None:
    """_clamped_relu2_mxfp8_kernel matches clamped_relu2 + b12x quantize_dense_rows bit-for-bit."""
    from b12x.quantization import mxfp8

    from hyperflare_recipes.recipes.mistral5.mlp import (
        _clamped_relu2_mxfp8_kernel,
        _mxfp8_block_cols,
        clamped_relu2,
    )
    from hyperflare_recipes.recipes.mistral5.wide_residual import allocate_mxfp8_activation

    device = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.randn((tokens, width), dtype=torch.bfloat16, device=device) * 8.0
    x[0, :32] = 0.0  # Zero block edge case.
    clamp_scale = 16.0

    ref_inter = clamped_relu2(x, clamp_scale)
    ref_mx = allocate_mxfp8_activation(tokens, width, device)
    ref_mx.scale_mma.zero_()
    ref_encoded = ref_mx.as_mxfp8_rows()
    plan = mxfp8.plan(
        mxfp8.query_from_call(
            ref_inter,
            ref_encoded.values,
            ref_encoded.scale_rows,
            ref_encoded.scale_mma,
        )
    )
    mxfp8.quantize_dense_rows(ref_inter, *ref_mx.bases, plan=plan)

    fused_mx = allocate_mxfp8_activation(tokens, width, device)
    fused_mx.scale_mma.zero_()
    block_cols = _mxfp8_block_cols(width)
    k_tiles = width // 128
    padded_rows = ((tokens + 127) // 128) * 128
    _clamped_relu2_mxfp8_kernel[(padded_rows, width // block_cols, 1)](
        x,
        fused_mx.values,
        fused_mx.scale_rows,
        fused_mx.scale_mma,
        int(x.stride(0)),
        tokens,
        clamp_scale,
        1.0 / clamp_scale,
        WIDTH=width,
        K_TILES=k_tiles,
        BLOCK_COLS=block_cols,
        WRITE_SCALE_ROWS=True,
        num_warps=4,
    )
    torch.cuda.synchronize()

    assert torch.equal(fused_mx.values.view(torch.uint8), ref_mx.values.view(torch.uint8))
    assert torch.equal(fused_mx.scale_rows, ref_mx.scale_rows)
    sf_k = width // 32
    ref_mma = ref_mx.scale_mma.view(-1)
    fused_mma = fused_mx.scale_mma.view(-1)
    for r in range(tokens):
        for g in range(sf_k):
            off = (r // 128) * (k_tiles * 512) + (g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)
            assert int(fused_mma[off].item()) == int(ref_mma[off].item())
    for r in range(tokens, padded_rows):
        for g in range(k_tiles * 4):
            off = (r // 128) * (k_tiles * 512) + (g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)
            assert int(fused_mma[off].item()) == 127

    # WRITE_SCALE_ROWS=False skips scale_rows writes while preserving values and scale_mma.
    no_rows_mx = allocate_mxfp8_activation(tokens, width, device)
    no_rows_mx.scale_rows.fill_(0xA5)
    no_rows_mx.scale_mma.zero_()
    _clamped_relu2_mxfp8_kernel[(padded_rows, width // block_cols, 1)](
        x,
        no_rows_mx.values,
        no_rows_mx.scale_rows,
        no_rows_mx.scale_mma,
        int(x.stride(0)),
        tokens,
        clamp_scale,
        1.0 / clamp_scale,
        WIDTH=width,
        K_TILES=k_tiles,
        BLOCK_COLS=block_cols,
        WRITE_SCALE_ROWS=False,
        num_warps=4,
    )
    torch.cuda.synchronize()
    assert torch.equal(no_rows_mx.values.view(torch.uint8), ref_mx.values.view(torch.uint8))
    assert (no_rows_mx.scale_rows == 0xA5).all()
    assert torch.equal(no_rows_mx.scale_mma.view(-1), fused_mx.scale_mma.view(-1))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("accepted_len", [0, 1, 2, 3, 4, 5, 6, 7])
def test_rollback_conv_tail_inplace_vs_copy_parity_cuda(accepted_len: int) -> None:
    """In-place rollback (k=0..7, including k == 1 fast path) matches cross-slot copy and snapshot layout."""
    from hyperflare_recipes.recipes.mistral5.speculative_state import _rollback_conv_tail_32l_kernel

    device = torch.device("cuda")
    torch.manual_seed(1 + accepted_len)
    slots, conv_dim, width = 4, 128, 10
    state_in = torch.randn((slots, conv_dim, width), dtype=torch.bfloat16, device=device)
    state_copy = state_in.clone()
    snapshot = torch.randn((1, 1, 3, conv_dim), dtype=torch.bfloat16, device=device)
    accepted = torch.tensor([accepted_len], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)

    for state, src, dst in ((state_in, 1, 1), (state_copy, 1, 2)):
        addrs = torch.tensor([state.data_ptr()], dtype=torch.int64, device=device)
        strides = torch.tensor([state.stride(0)], dtype=torch.int64, device=device)
        _rollback_conv_tail_32l_kernel[(1, 1, 1)](
            addrs,
            strides,
            snapshot,
            torch.tensor([src], dtype=torch.int64, device=device),
            torch.tensor([dst], dtype=torch.int64, device=device),
            accepted,
            num_seqs,
            snapshot.stride(0),
            snapshot.stride(1),
            snapshot.stride(2),
            NUM_LAYERS=1,
            MAX_SEQS=1,
            MAX_WIDTH=8,
            CONV_DIM=conv_dim,
            STATE_LEN=3,
            POS_STRIDE=state.stride(2),
            CHAN_STRIDE=state.stride(1),
            HAS_NULL_SLOT=True,
            NULL_SLOT=0,
            BLOCK_C=128,
            num_warps=4,
        )
    torch.cuda.synchronize()
    assert torch.equal(state_in[1, :, :3], state_copy[2, :, :3])
    if accepted_len == 0:
        assert torch.equal(state_in[1, :, :3], snapshot[0, 0].transpose(0, 1))


def test_shared_verify_scratch_logit_rows_and_mixed_intermediate_cpu() -> None:
    """Shared verify DecoderScratch slices explicit logit_rows and retains mixed BF16+MXFP8 scratch."""
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch

    cfg = _tiny_mistral5_config()

    # TP1 verify scratch with both w2_mx (for >=29 tok shapes) and intermediate (for <29 tok shapes).
    ver_tp1 = DecoderScratch.allocate(
        64,
        cfg,
        "cpu",
        world_size=1,
        logit_rows=64,
        compute_logits=True,
        allocate_w2_mx=True,
        allocate_intermediate=True,
    )
    assert ver_tp1.selected_hidden is not ver_tp1.final_hidden
    assert ver_tp1.dense_ffn.w2_mx is not None and ver_tp1.dense_ffn.intermediate is not None
    assert ver_tp1.moe.shared.w2_mx is not None and ver_tp1.moe.shared.intermediate is not None
    sub_tp1 = ver_tp1.rows(16, logit_rows=16)
    assert sub_tp1.selected_hidden.shape == (16, cfg.dim)
    assert sub_tp1.local_logits is not None and sub_tp1.local_logits.shape == (16, cfg.vocab_size)
    assert sub_tp1.logits is sub_tp1.local_logits
    assert sub_tp1.dense_ffn.intermediate is not None and sub_tp1.dense_ffn.intermediate.shape == (16, cfg.hidden_dim)
    assert sub_tp1.dense_ffn.w2_mx is not None and sub_tp1.dense_ffn.w2_mx.values.shape == (16, cfg.hidden_dim)

    # TP2 verify scratch slices local_logits and gathered logits independently without aliasing.
    ver_tp2 = DecoderScratch.allocate(
        64,
        cfg,
        "cpu",
        world_size=2,
        logit_rows=64,
        compute_logits=True,
        allocate_w2_mx=True,
        allocate_intermediate=True,
    )
    assert ver_tp2.logits is not ver_tp2.local_logits
    sub_tp2 = ver_tp2.rows(24, logit_rows=24)
    assert sub_tp2.selected_hidden.shape == (24, cfg.dim)
    assert sub_tp2.local_logits is not None and sub_tp2.local_logits.shape == (24, cfg.vocab_size // 2)
    assert sub_tp2.logits is not None and sub_tp2.logits.shape == (24, cfg.vocab_size)
    assert sub_tp2.logits is not sub_tp2.local_logits

    with pytest.raises(ValueError, match="logit_rows exceed allocated capacity"):
        ver_tp1.rows(16, logit_rows=65)


def test_wide_residual_num_warps_32_cpu() -> None:
    """Wide-residual kernels select 32 warps for block_size >= 4096 and tokens >= 1024."""
    from hyperflare_recipes.recipes.mistral5.wide_residual import _num_warps_for_block

    assert _num_warps_for_block(4096, 1024) == 32
    assert _num_warps_for_block(4096, 8192) == 32
    assert _num_warps_for_block(4096, 512) == 16
    assert _num_warps_for_block(4096, 64) == 16
    assert _num_warps_for_block(2048, 1024) == 8


def test_decoder_close_deregisters_mqa_kv_side_stream_task_cpu(monkeypatch) -> None:
    """PreparedMistral5Decoder.close() closes PreparedSparseMQA._kv_task and cleans side_streams._TASKS."""
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.mistral5.attention import MQA_KV_STREAM_PURPOSE, PreparedSparseMQA
    from hyperflare_recipes.recipes.mistral5.decoder import PreparedMistral5Decoder

    monkeypatch.setattr(side_streams, "side_stream", lambda *args, **kwargs: SimpleNamespace(cuda_stream=11))
    task = side_streams.register(lambda inputs, outputs: None, MQA_KV_STREAM_PURPOSE, torch.device("cpu"))
    handle = task.handle
    assert handle in side_streams._TASKS

    mixer = PreparedSparseMQA.__new__(PreparedSparseMQA)
    mixer._kv_task = task

    decoder = PreparedMistral5Decoder.__new__(PreparedMistral5Decoder)
    decoder.blocks = (SimpleNamespace(routed_task=None, mixer=mixer),)

    decoder.close()
    assert handle not in side_streams._TASKS
    assert mixer._kv_task is None
    # Second close is idempotent.
    decoder.close()


def test_preparation_config_max_draft_tokens_up_to_7_cpu() -> None:
    """Mistral 5 keeps draft_tokens=3 default while allowing opt-in recurrent drafts up to 7 (width <= 8)."""
    from dataclasses import replace

    from ignition.parameters import SpeculationParameters

    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    default_spec = RECIPE.parameters.speculation
    assert default_spec is not None
    assert default_spec.draft_tokens == 3
    assert default_spec.max_draft_tokens == 7
    assert default_spec.token_capacity == 64

    params_7 = replace(
        RECIPE.parameters,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=64),
    )
    cfg_7 = PreparationConfig(parameters=params_7)
    assert cfg_7.max_draft_tokens == 7
    assert max(cfg_7.speculative_widths) == 8

    params_8 = replace(
        RECIPE.parameters,
        speculation=SpeculationParameters(draft_tokens=8, max_draft_tokens=8, token_capacity=64),
    )
    with pytest.raises(ValueError, match="at most seven draft tokens"):
        PreparationConfig(parameters=params_8)


def test_w2_weight_and_decoder_fused_mxfp8_gating_cpu() -> None:
    """BF16 Tensor weights and non-CUDA devices never enable fused MXFP8 scratch elision."""
    from hyperflare_recipes.recipes.mistral5.decoder import decoder_weights_support_fused_w2_mxfp8
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights, w2_weight_supports_fused_mxfp8

    bf16_w2 = torch.zeros((256, 512), dtype=torch.bfloat16)
    assert w2_weight_supports_fused_mxfp8(bf16_w2, "cpu", 512) is False
    assert w2_weight_supports_fused_mxfp8(bf16_w2, "cuda:0", 512) is False

    cfg = _tiny_mistral5_config()
    fake_weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        blocks=(SimpleNamespace(ffn=UngatedMLPWeights(w1=bf16_w2, w2=bf16_w2)),),
    )
    assert decoder_weights_support_fused_w2_mxfp8(fake_weights, "cpu") is False
    assert decoder_weights_support_fused_w2_mxfp8(fake_weights, "cuda:0") is False


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
def test_wide_residual_num_warps_32_parity_cuda() -> None:
    """32-warp wide_residual prefill kernel matches 16-warp BF16 and MXFP8 outputs on CUDA."""
    from hyperflare_recipes.recipes.mistral5.wide_residual import (
        PreparedWideWriteDualRead,
        write_and_dual_read_norm,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    tokens, num_streams, hidden = 1024, 3, 3072
    streams = torch.randn((tokens, num_streams, hidden), dtype=torch.bfloat16, device=dev)
    upd = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
    wl = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    rl = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    r1 = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    r2 = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    w1 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)
    w2 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)

    pw = PreparedWideWriteDualRead(
        streams,
        r1,
        w1,
        update=upd,
        write_logit=wl,
        retention_logit=rl,
        read_logit_2=r2,
        norm_weight_2=w2,
        emit_mxfp8_1=True,
    )
    assert pw.options["num_warps"] == 32
    ns32, (o1_32, mx1_32), (o2_32, _) = write_and_dual_read_norm(
        streams, upd, wl, rl, r1, w1, read_logit_2=r2, norm_weight_2=w2, emit_mxfp8_1=True
    )
    ns16, (o1_16, mx1_16), (o2_16, _) = write_and_dual_read_norm(
        streams[:512], upd[:512], wl, rl, r1, w1, read_logit_2=r2, norm_weight_2=w2, emit_mxfp8_1=True
    )
    assert torch.equal(ns32[:512], ns16)
    assert (o1_32[:512] - o1_16).abs().max().item() <= 0.032
    assert (o2_32[:512] - o2_16).abs().max().item() <= 0.032
    assert mx1_32 is not None and mx1_16 is not None

    def _dequant(mx, n_rows: int) -> torch.Tensor:
        scales = torch.pow(2.0, mx.scale_rows[0, :n_rows].to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
        return mx.values[:n_rows].to(torch.float32) * scales

    dq32 = _dequant(mx1_32, 512)
    dq16 = _dequant(mx1_16, 512)
    assert torch.allclose(dq32, dq16, atol=0.125, rtol=0.0625)
    # Exercise a non-128-multiple row count with 32 warps (1030 rows -> padded to 1152).
    streams_pad = torch.cat((streams, streams[:6]), dim=0)
    upd_pad = torch.cat((upd, upd[:6]), dim=0)
    _, (_, mx_pad), _ = write_and_dual_read_norm(
        streams_pad, upd_pad, wl, rl, r1, w1, read_logit_2=r2, norm_weight_2=w2, emit_mxfp8_1=True
    )
    assert mx_pad is not None
    k_tiles = hidden // 128
    mma = mx_pad.scale_mma.view(-1)
    for r in range(1030, 1152):
        for g in range(k_tiles * 4):
            off = (r // 128) * (k_tiles * 512) + (g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)
            assert int(mma[off].item()) == 127


def test_selected_attention_direct_tactics_prefer_4_warps_cpu() -> None:
    """Direct-route selected attention defaults to 4 KV warps and adds direct FP8-TC when eligible."""
    from hyperflare_recipes.components import selected_attention

    q_facts = ((4096, 16, 256), (4096, 256, 1), "bfloat16")
    kv_facts = ((64, 64, 1, 256), (16384, 256, 256, 1), "float8_e4m3fn")
    scale_facts = ((64, 64, 1, 2), (128, 2, 2, 1), "float32")
    req_facts = ((4096,), (1,), "int32")
    sel_facts = ((4096, 2048), (2048, 1), "int32")

    per_tensor_query = selected_attention.Query(operands=(q_facts, kv_facts, kv_facts, req_facts, sel_facts))
    assert per_tensor_query.direct is True
    assert per_tensor_query.supports_fp8_direct is True
    assert selected_attention._tactics(per_tensor_query) == ((1, 4, False), (1, 2, False), (1, 1, False), (1, 2, True))

    block128_query = selected_attention.Query(
        operands=(q_facts, kv_facts, kv_facts, req_facts, sel_facts),
        key_scales=scale_facts,
        value_scales=scale_facts,
    )
    assert block128_query.supports_fp8_direct is True
    assert selected_attention._tactics(block128_query) == ((1, 4, False), (1, 2, False), (1, 1, False), (1, 2, True))

    lse_query = selected_attention.Query(
        operands=(q_facts, kv_facts, kv_facts, req_facts, sel_facts),
        key_scales=scale_facts,
        value_scales=scale_facts,
        return_lse=True,
    )
    assert lse_query.supports_fp8_direct is False
    assert selected_attention._tactics(lse_query) == ((1, 4, False), (1, 2, False), (1, 1, False))

    # Ineligible geometries (BF16 KV, head_dim != 256, multi-group selection, >16 heads/KV head)
    # must not include the direct FP8-TC tactic.
    bf16_kv_facts = ((64, 64, 1, 256), (16384, 256, 256, 1), "bfloat16")
    bf16_query = selected_attention.Query(operands=(q_facts, bf16_kv_facts, bf16_kv_facts, req_facts, sel_facts))
    assert bf16_query.supports_fp8_direct is False
    assert selected_attention._tactics(bf16_query) == ((1, 4, False), (1, 2, False), (1, 1, False))

    q192_facts = ((4096, 8, 192), (1536, 192, 1), "bfloat16")
    kv192_facts = ((16, 128, 1, 192), (24576, 192, 192, 1), "float8_e4m3fn")
    head192_query = selected_attention.Query(operands=(q192_facts, kv192_facts, kv192_facts, req_facts, sel_facts))
    assert head192_query.supports_fp8_direct is False
    assert selected_attention._tactics(head192_query) == ((1, 4, False), (1, 2, False), (1, 1, False))

    sel2_facts = ((4096, 2, 2048), (4096, 2048, 1), "int32")
    multi_group_query = selected_attention.Query(operands=(q_facts, kv_facts, kv_facts, req_facts, sel2_facts))
    assert multi_group_query.supports_fp8_direct is False
    assert selected_attention._tactics(multi_group_query) == ((1, 4, False), (1, 2, False), (1, 1, False))

    q32_facts = ((4096, 32, 256), (8192, 256, 1), "bfloat16")
    wide_gqa_query = selected_attention.Query(operands=(q32_facts, kv_facts, kv_facts, req_facts, sel_facts))
    assert wide_gqa_query.supports_fp8_direct is False
    assert selected_attention._tactics(wide_gqa_query) == ((1, 4, False), (1, 2, False), (1, 1, False))

    q_split_facts = ((4, 16, 256), (4096, 256, 1), "bfloat16")
    req_split_facts = ((4,), (1,), "int32")
    sel_split_facts = ((4, 2048), (2048, 1), "int32")
    split_query = selected_attention.Query(operands=(q_split_facts, kv_facts, kv_facts, req_split_facts, sel_split_facts))
    assert split_query.direct is False
    assert split_query.allows_direct is False
    assert split_query.supports_fp8_direct is False
    assert selected_attention._tactics(split_query) == tuple((n, 2, False) for n in (4, 8, 16, 32, 64))

    # Below split_row_limit(1)=128, M=64..128 (rows * kv_heads >= 64) retains the split default
    # first and appends direct tactics (including FP8-TC) for autotuning.
    for rows in (64, 96, 128):
        q_mid = ((rows, 16, 256), (4096, 256, 1), "bfloat16")
        req_mid = ((rows,), (1,), "int32")
        sel_mid = ((rows, 2048), (2048, 1), "int32")
        mid_query = selected_attention.Query(
            operands=(q_mid, kv_facts, kv_facts, req_mid, sel_mid),
            key_scales=scale_facts,
            value_scales=scale_facts,
        )
        assert mid_query.direct is False
        assert mid_query.allows_direct is True
        assert mid_query.supports_fp8_direct is True
        assert selected_attention._tactics(mid_query) == (
            (4, 2, False),
            (8, 2, False),
            (16, 2, False),
            (32, 2, False),
            (64, 2, False),
            (1, 4, False),
            (1, 2, False),
            (1, 1, False),
            (1, 2, True),
        )
        mid_lse_query = selected_attention.Query(
            operands=(q_mid, kv_facts, kv_facts, req_mid, sel_mid),
            key_scales=scale_facts,
            value_scales=scale_facts,
            return_lse=True,
        )
        assert mid_lse_query.direct is False
        assert mid_lse_query.allows_direct is True
        assert mid_lse_query.supports_fp8_direct is False
        assert selected_attention._tactics(mid_lse_query) == (
            (4, 2, False),
            (8, 2, False),
            (16, 2, False),
            (32, 2, False),
            (64, 2, False),
            (1, 4, False),
            (1, 2, False),
            (1, 1, False),
        )

    # Non-contiguous query or output must not expose direct tactics when rows <= split_row_limit.
    q_noncontig = ((64, 16, 256), (8192, 256, 1), "bfloat16")
    req_64 = ((64,), (1,), "int32")
    sel_64 = ((64, 2048), (2048, 1), "int32")
    noncontig_q_query = selected_attention.Query(
        operands=(q_noncontig, kv_facts, kv_facts, req_64, sel_64),
        key_scales=scale_facts,
        value_scales=scale_facts,
    )
    assert noncontig_q_query.allows_direct is False
    assert noncontig_q_query.supports_fp8_direct is False
    assert selected_attention._tactics(noncontig_q_query) == tuple((n, 2, False) for n in (4, 8, 16, 32, 64))

    q_64 = ((64, 16, 256), (4096, 256, 1), "bfloat16")
    noncontig_out_query = selected_attention.Query(
        operands=(q_64, kv_facts, kv_facts, req_64, sel_64),
        key_scales=scale_facts,
        value_scales=scale_facts,
        output_contiguous=False,
    )
    assert noncontig_out_query.allows_direct is False
    assert noncontig_out_query.supports_fp8_direct is False
    assert selected_attention._tactics(noncontig_out_query) == tuple((n, 2, False) for n in (4, 8, 16, 32, 64))

    # Multi-KV-head queries (kv_heads=2) reach 64 CTAs at M=32.
    kv2_facts = ((64, 64, 2, 256), (32768, 512, 256, 1), "float8_e4m3fn")
    scale2_facts = ((64, 64, 2, 2), (256, 4, 2, 1), "float32")
    q_32 = ((32, 16, 256), (4096, 256, 1), "bfloat16")
    req_32 = ((32,), (1,), "int32")
    sel_32 = ((32, 2048), (2048, 1), "int32")
    kv2_query = selected_attention.Query(
        operands=(q_32, kv2_facts, kv2_facts, req_32, sel_32),
        key_scales=scale2_facts,
        value_scales=scale2_facts,
    )
    assert kv2_query.direct is False
    assert kv2_query.allows_direct is True
    assert kv2_query.supports_fp8_direct is True
    assert (1, 2, True) in selected_attention._tactics(kv2_query)


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("include_mtp", [False, True])
def test_sharded_vocab_sampling_collectives_and_sizing_cpu(
    monkeypatch,
    world_size: int,
    include_mtp: bool,
) -> None:
    """TP > 1 with MTP enables sharded FP32 sampling, shrinks full-vocab gather to slots, and registers cleanup."""
    from hyperflare_recipes.components.vocabulary_sampling import sampling_policy_uses_filters
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap

    assert sampling_policy_uses_filters(RECIPE.sampling_defaults) is True

    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        speculation=RECIPE.parameters.speculation if include_mtp else None,
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    slots = cfg.request_capacity
    sample_rows = m5_bootstrap._sample_rows(cfg, slots)
    use_vp = m5_bootstrap._uses_vocabulary_parallel_sampling(cfg, world_size)
    assert use_vp is (include_mtp and world_size > 1)

    if use_vp:
        assert m5_bootstrap._vocabulary_gather_rows(cfg, slots, world_size=world_size) == slots
    else:
        assert m5_bootstrap._vocabulary_gather_rows(cfg, slots, world_size=world_size) == sample_rows

    assert m5_bootstrap._sampling_summary_columns(world_size, 4) == 64 * world_size
    assert m5_bootstrap._logprob_summary_columns(world_size) == 512 * world_size

    calls: list[dict[str, object]] = []

    class _FakeGather:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _group, _device, **kw: calls.append(kw) or _FakeGather(f"ag{len(calls)}"),
    )

    cleanup = m5_bootstrap._RankCleanup(torch.device("cpu"))
    ipc = object()
    group = None if world_size == 1 else object()
    sampling_rt, logprob_rt = m5_bootstrap._speculative_sampling_collectives(
        cfg,
        slots=slots,
        world_size=world_size,
        group=group,
        device=torch.device("cpu"),
        coordinator=None if group is None else SimpleNamespace(spans_hosts=False),
        collective=None,
        ipc=ipc,
        cleanup=cleanup,
    )
    if use_vp:
        assert sampling_rt is not None and logprob_rt is not None
        assert sampling_rt is not logprob_rt
        assert calls == [
            {"max_rows": sample_rows, "columns": 64 * world_size, "ipc": ipc},
            {"max_rows": sample_rows, "columns": 512 * world_size, "ipc": ipc},
        ]
        assert cleanup.collectives == [sampling_rt, logprob_rt]
        cleanup.close()
        assert sampling_rt.closed and logprob_rt.closed
    else:
        assert sampling_rt is None and logprob_rt is None
        assert calls == []

    # Multi-host RoCE reuses the shared RoCE collective without allocating extra channels.
    if use_vp:
        roce_rt = _FakeGather("roce")
        calls.clear()
        s_roce, l_roce = m5_bootstrap._speculative_sampling_collectives(
            cfg,
            slots=slots,
            world_size=world_size,
            group=group,
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=True),
            collective=roce_rt,
            ipc=None,
        )
        assert s_roce is roce_rt and l_roce is roce_rt
        assert calls == []


def test_mtp_collectives_skips_vocab_gather_and_decoder_scratch_local_logits_cpu(monkeypatch) -> None:
    """Sharded speculative mode skips MTP vocab_ag declaration and aliases local_logits in DecoderScratch."""
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch

    ag_calls: list[str] = []

    class _FakeAR:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def functional(self, **_kw):
            return self

    class _FakeAG:
        def __init__(self, *_a, name: str, **_kw) -> None:
            ag_calls.append(name)

        def functional(self, **_kw):
            return self

    monkeypatch.setattr(m5_bootstrap, "PreparedAllReduce", _FakeAR)
    monkeypatch.setattr(m5_bootstrap, "PreparedAllGather", _FakeAG)

    comm_sharded = m5_bootstrap._MTPCollectives(
        dim_row_counts=(8, 32, 4096),
        latent_row_counts=(8,),
        vocab_row_counts=(8,),
        dim=3072,
        latent_dim=768,
        vocab_size=256,
        local_vocab=128,
        logits_dtype=torch.float32,
        device=torch.device("cpu"),
        runtime=SimpleNamespace(world_size=2),
        vocabulary_runtime=SimpleNamespace(world_size=2),
        coordinator=None,
        session=SimpleNamespace(),
        name="mistral5.mtp",
        include_vocab_gather=False,
    )
    assert comm_sharded._vocab_ag == {}
    assert ag_calls == []

    # Verify DecoderScratch(gather_logits=False) omits the full-vocabulary FP32 allocation.
    cfg = _tiny_mistral5_config()
    scratch_local = DecoderScratch.allocate(
        4, cfg, "cpu", world_size=2, logit_rows=4, compute_logits=True, gather_logits=False
    )
    assert scratch_local.local_logits is not None
    assert scratch_local.logits is scratch_local.local_logits
    assert scratch_local.logits.shape == (4, cfg.vocab_size // 2)
    assert scratch_local.logits.dtype is torch.float32

    scratch_full = DecoderScratch.allocate(
        4, cfg, "cpu", world_size=2, logit_rows=4, compute_logits=True, gather_logits=True
    )
    assert scratch_full.logits is not scratch_full.local_logits
    assert scratch_full.logits.shape == (4, cfg.vocab_size)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
@pytest.mark.parametrize("width", [1, 4])
def test_sharded_fp32_vocab_sampling_and_verification_parity_cuda(width: int) -> None:
    """Deferred-norm PreparedVocabularySoftmax + BlockVerification + ParallelLogprobs match FP32 reference."""
    from hyperflare_recipes.components.speculation import (
        DRAFT_RNG_DOMAIN,
        PreparedSpeculativeCommit,
        SpeculativeRngState,
    )
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.components.vocabulary_sampling import (
        NORM_STATS_WORDS,
        PreparedVocabularyBlockVerification,
        PreparedVocabularySoftmax,
    )
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import RUNNING, DeviceRequestState

    device = torch.device("cuda", 0)
    batch, vocab = 2, 1024
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(5)
    state.max_new_tokens.fill_(16)
    state.consumed_tokens.fill_(4)
    state.pending_token.copy_(torch.tensor([3, 7], dtype=torch.int64, device=device))
    state.seed.copy_(torch.tensor([101, 202], dtype=torch.int64, device=device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(5)
    completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + max(width, 1)), device=device)
    completion.requested.fill_(1)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    gen = torch.Generator(device=device).manual_seed(77 + width)
    target_logits = torch.randn((batch, width, vocab), generator=gen, device=device, dtype=torch.float32) * 2.0
    draft_step_logits = torch.randn((batch, width - 1, vocab), generator=gen, device=device, dtype=torch.float32) * 2.0

    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
    q_buf = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
    q_valid = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
    q_ns = torch.zeros((batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device)
    p_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    p_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
    p_ns = torch.empty((batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device)
    raw_lse = torch.empty((batch, width), dtype=torch.float32, device=device)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros((batch,), dtype=torch.int64, device=device)

    proposal = None
    if width > 1:
        proposal = PreparedVocabularySoftmax(
            draft_step_logits[:, :1, :].expand(batch, width - 1, -1),
            q_buf,
            q_valid,
            state,
            slots,
            epochs,
            live,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"test.prop.w{width}",
            seeds=seeds,
            offsets=offsets,
            tokens=drafts,
            norm_stats=q_ns,
            token_limits=limits,
        )
        proposal.prepare()

    target = PreparedVocabularySoftmax(
        target_logits,
        p_buf,
        p_valid,
        state,
        slots,
        epochs,
        live,
        drafts,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name=f"test.tgt.w{width}",
        apply_filters=True,
        norm_stats=p_ns,
        raw_lse=raw_lse,
        logprob_requested=completion.requested,
        token_limits=limits,
    )
    target.prepare()

    verify = PreparedVocabularyBlockVerification(
        q_buf,
        drafts,
        p_buf,
        state,
        slots,
        epochs,
        live,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name=f"test.ver.w{width}",
        rng=rng,
        draft_valid=q_valid,
        target_valid=p_valid,
        token_limits=limits,
        draft_norm_stats=q_ns,
        target_norm_stats=p_ns,
    )
    verify.prepare()

    logprobs = PreparedVocabularyParallelLogprobs(
        target_logits,
        completion,
        slots,
        epochs,
        live,
        frame,
        vocabulary=vocab,
        offset=0,
        runtime=None,
        session=None,
        coordinator=None,
        name=f"test.lp.w{width}",
        raw_lse=raw_lse,
    )
    candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
    commit = PreparedSpeculativeCommit(
        state,
        verify.output,
        candidates_example,
        slots,
        epochs,
        live,
        completion,
        frame,
        sequence,
        logprobs=logprobs,
        rng=rng,
        token_limits=limits,
    )
    commit.prepare()
    if proposal is not None:
        proposal.functional(session=None)
    target.functional(session=None)
    verify.functional(session=None)
    commit.functional(session=None)

    # Row 0: Mistral 5 default (temp=1.0, top_p=1.0, top_k=-1, min_p=0.005); Row 1: greedy (temp=0.0).
    state.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.005, 1.0, 0.0, 0.0], device=device))
    state.top_k[0] = -1
    state.parameters[1].copy_(torch.tensor([0.0, 1.0, 0.005, 1.0, 0.0, 0.0], device=device))
    state.top_k[1] = -1

    gates = proposal.prepare_proposal_step_gates(limits, valid=q_valid, tokens=drafts) if proposal is not None else None
    for step in range(width - 1):
        assert proposal is not None
        proposal.run_step(
            step,
            draft_step_logits[:, step : step + 1, :].expand(batch, width - 1, -1),
            drafts,
            seeds=seeds,
            offsets=offsets,
            tokens=drafts,
            probabilities=q_buf,
            valid=q_valid,
            norm_stats=q_ns,
            token_limits=limits,
            step_gates=gates,
        )

    p_out, pv_out, _ = target.run(target_logits, drafts, norm_stats=p_ns, token_limits=limits, raw_lse=raw_lse)
    acc = verify.run(q_buf, drafts, p_out, q_valid, pv_out, token_limits=limits, draft_norm_stats=q_ns, target_norm_stats=p_ns)
    candidates = torch.cat((state.pending_token[:, None], drafts), dim=1)
    committed = commit(target_logits, acceptance=acc, inputs=candidates, raw_lse=raw_lse)
    torch.cuda.synchronize(device)

    assert pv_out.all()
    assert acc.valid.all()
    assert (committed.emitted_count >= 1).all()
    # Raw LSE matches exact FP64 logsumexp on unfiltered FP32 target logits.
    ref_lse = torch.logsumexp(target_logits.double(), dim=-1).float()
    torch.testing.assert_close(raw_lse, ref_lse, rtol=1e-5, atol=1e-5)
    # Row 0 (min_p=0.005) filtered probabilities match exact FP64 min_p filtering.
    r0_scores = target_logits[0].double()
    r0_max = r0_scores.max(dim=-1, keepdim=True).values
    r0_keep = torch.exp(r0_scores - r0_max) >= 0.005
    r0_masked = torch.where(r0_keep, r0_scores, torch.full_like(r0_scores, -float("inf")))
    r0_ref_probs = torch.softmax(r0_masked, dim=-1).float()
    r0_got_probs = torch.exp(p_out[0] - p_ns[0, :, 0:1]) / p_ns[0, :, 1:2]
    torch.testing.assert_close(r0_got_probs, r0_ref_probs, rtol=1e-4, atol=1e-5)
    # Row 1 (greedy temp=0) emits exact argmax token at position 0.
    assert int(acc.token_ids[1, 0].item()) == int(target_logits[1, 0].argmax().item())
    # Published raw logprobs match exact FP64 (raw_logit - raw_lse) for emitted tokens.
    assert completion.logprobs is not None
    for row_idx in range(batch):
        emitted_tok = int(committed.emitted_ids[row_idx, 0].item())
        assert int(completion.logprobs[0, row_idx, 0, 0].item()) == emitted_tok
        got_lp = float(completion.logprobs[0, row_idx, 0, 1:2].view(torch.float32).item())
        ref_lp = float((target_logits[row_idx, 0, emitted_tok].double() - ref_lse[row_idx, 0].double()).item())
        assert abs(got_lp - ref_lp) < 1e-4, f"row {row_idx} logprob mismatch: {got_lp} vs {ref_lp}"


def _mistral5_tp2_sharded_vocab_parity_rank(rank: int, rendezvous: str) -> None:
    from datetime import timedelta

    import torch.distributed as dist
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import RUNNING, DeviceRequestState
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import create_all_gather_runtime
    from hyperflare_recipes.components.speculation import (
        DRAFT_RNG_DOMAIN,
        PreparedSpeculativeCommit,
        SpeculativeRngState,
    )
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.components.vocabulary_sampling import (
        NORM_STATS_WORDS,
        PreparedVocabularyBlockVerification,
        PreparedVocabularySoftmax,
    )
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        _logprob_summary_columns,
        _sampling_summary_columns,
    )
    from tests.components.test_generation_logprobs_cuda import _assert_entry

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        batch, width, vocab = 2, 4, 1024
        local_vocab = vocab // 2
        start = rank * local_vocab
        sampling_rt = create_all_gather_runtime(
            dist.group.WORLD,
            device,
            max_rows=batch * width,
            columns=_sampling_summary_columns(2, width),
        )
        logprob_rt = create_all_gather_runtime(
            dist.group.WORLD,
            device,
            max_rows=batch * width,
            columns=_logprob_summary_columns(2),
        )
        try:
            gen = torch.Generator().manual_seed(20261204)
            full_target = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 2.0).to(device)
            full_draft = (torch.randn((batch, width - 1, vocab), generator=gen, dtype=torch.float32) * 2.0).to(device)
            local_target = full_target[:, :, start : start + local_vocab].contiguous()
            local_draft = full_draft[:, :, start : start + local_vocab].contiguous()

            state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
            state.status.fill_(RUNNING)
            state.generation.fill_(5)
            state.max_new_tokens.fill_(16)
            state.consumed_tokens.fill_(4)
            state.pending_token.copy_(torch.tensor([3, 7], dtype=torch.int64, device=device))
            state.seed.copy_(torch.tensor([101, 202], dtype=torch.int64, device=device))
            # Row 0: Mistral 5 default (temp=1.0, min_p=0.005); Row 1: greedy (temp=0.0).
            state.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.005, 1.0, 0.0, 0.0], device=device))
            state.top_k[0] = -1
            state.parameters[1].copy_(torch.tensor([0.0, 1.0, 0.005, 1.0, 0.0, 0.0], device=device))
            state.top_k[1] = -1

            slots = torch.arange(batch, dtype=torch.int32, device=device)
            epochs = torch.full((batch,), 5, dtype=torch.int64, device=device)
            live = torch.tensor([batch], dtype=torch.int32, device=device)
            limits = torch.full((batch,), width, dtype=torch.int32, device=device)
            rng = SpeculativeRngState.allocate(device, capacity=batch)
            rng.generation.fill_(5)
            completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
            completion.requested.fill_(1)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.ones(1, dtype=torch.int64, device=device)

            drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
            q_buf = torch.zeros((batch, width - 1, local_vocab), dtype=torch.float32, device=device)
            q_valid = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
            q_ns = torch.zeros((batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device)
            p_buf = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
            p_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
            p_ns = torch.empty((batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device)
            raw_lse = torch.empty((batch, width), dtype=torch.float32, device=device)
            seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
            offsets = torch.zeros((batch,), dtype=torch.int64, device=device)

            with RecordedPreparationSession(
                device=device,
                checkpoint="mistral5-tp2-sharded-vocab-parity",
                workload_schema="mistral5-tp2-sharded-v1",
                numerical_policy="fp32",
                coordinator=coordinator,
                autotune_effort="off",
                compile_workers=2,
            ) as session:
                opts = dict(start=start, runtime=sampling_rt, session=session, coordinator=coordinator)
                proposal = PreparedVocabularySoftmax(
                    local_draft[:, :1, :].expand(batch, width - 1, -1),
                    q_buf,
                    q_valid,
                    state,
                    slots,
                    epochs,
                    live,
                    drafts,
                    **opts,
                    name="tp2.prop",
                    seeds=seeds,
                    offsets=offsets,
                    tokens=drafts,
                    norm_stats=q_ns,
                    token_limits=limits,
                )
                target = PreparedVocabularySoftmax(
                    local_target,
                    p_buf,
                    p_valid,
                    state,
                    slots,
                    epochs,
                    live,
                    drafts,
                    **opts,
                    name="tp2.tgt",
                    apply_filters=True,
                    norm_stats=p_ns,
                    raw_lse=raw_lse,
                    logprob_requested=completion.requested,
                    token_limits=limits,
                )
                verify = PreparedVocabularyBlockVerification(
                    q_buf,
                    drafts,
                    p_buf,
                    state,
                    slots,
                    epochs,
                    live,
                    **opts,
                    name="tp2.ver",
                    rng=rng,
                    draft_valid=q_valid,
                    target_valid=p_valid,
                    token_limits=limits,
                    draft_norm_stats=q_ns,
                    target_norm_stats=p_ns,
                )
                logprobs = PreparedVocabularyParallelLogprobs(
                    local_target,
                    completion,
                    slots,
                    epochs,
                    live,
                    frame,
                    vocabulary=vocab,
                    offset=start,
                    runtime=logprob_rt,
                    session=session,
                    coordinator=coordinator,
                    name="tp2.lp",
                    raw_lse=raw_lse,
                )
                candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
                commit = PreparedSpeculativeCommit(
                    state,
                    verify.output,
                    candidates_example,
                    slots,
                    epochs,
                    live,
                    completion,
                    frame,
                    sequence,
                    logprobs=logprobs,
                    rng=rng,
                    token_limits=limits,
                )
                session.tune(show_progress=False)
                proposal.prepare()
                target.prepare()
                verify.prepare()
                commit.prepare()
                proposal.functional(session=session)
                target.functional(session=session)
                verify.functional(session=session)
                commit.functional(session=session)

                gates = proposal.prepare_proposal_step_gates(limits, valid=q_valid, tokens=drafts)
                for step in range(width - 1):
                    proposal.run_step(
                        step,
                        local_draft[:, step : step + 1, :].expand(batch, width - 1, -1),
                        drafts,
                        seeds=seeds,
                        offsets=offsets,
                        tokens=drafts,
                        probabilities=q_buf,
                        valid=q_valid,
                        norm_stats=q_ns,
                        token_limits=limits,
                        step_gates=gates,
                    )
                p_out, pv_out, _ = target.run(
                    local_target, drafts, norm_stats=p_ns, token_limits=limits, raw_lse=raw_lse
                )
                acc = verify.run(
                    q_buf, drafts, p_out, q_valid, pv_out, token_limits=limits, draft_norm_stats=q_ns, target_norm_stats=p_ns
                )
                candidates = torch.cat((state.pending_token[:, None], drafts), dim=1)
                committed = commit(local_target, acceptance=acc, inputs=candidates, raw_lse=raw_lse)
                torch.cuda.synchronize(device)

                assert pv_out.all()
                assert acc.valid.all()
                assert (committed.emitted_count >= 1).all()

                # Both ranks must agree bit-for-bit on emitted tokens, raw_lse, and published logprobs.
                peer_ids = [None, None]
                dist.all_gather_object(peer_ids, committed.emitted_ids.cpu().tolist())
                assert peer_ids[0] == peer_ids[1], f"TP2 emitted token mismatch: {peer_ids}"

                ref_lse = torch.logsumexp(full_target.double(), dim=-1).float()
                torch.testing.assert_close(raw_lse, ref_lse, rtol=1e-5, atol=1e-5)

                # Local shard filtered probabilities match exact FP64 full-vocab min_p=0.005 slice.
                r0_scores = full_target[0].double()
                r0_max = r0_scores.max(dim=-1, keepdim=True).values
                r0_keep = torch.exp(r0_scores - r0_max) >= 0.005
                r0_masked = torch.where(r0_keep, r0_scores, torch.full_like(r0_scores, -float("inf")))
                r0_ref_probs = torch.softmax(r0_masked, dim=-1)[:, start : start + local_vocab].float()
                r0_got_probs = torch.exp(p_out[0] - p_ns[0, :, 0:1]) / p_ns[0, :, 1:2]
                torch.testing.assert_close(r0_got_probs, r0_ref_probs, rtol=1e-4, atol=1e-5)

                # Row 1 (greedy) emits exact global argmax across both vocabulary shards.
                assert int(acc.token_ids[1, 0].item()) == int(full_target[1, 0].argmax().item())

                # Published parallel logprobs match exact FP64 chosen + top-20 scores across both shards.
                assert completion.logprobs is not None
                for row_idx in range(batch):
                    emitted_tok = int(committed.emitted_ids[row_idx, 0].item())
                    _assert_entry(
                        completion.logprobs[0, row_idx, 0],
                        full_target[row_idx, 0],
                        emitted_tok,
                        atol=1e-4,
                    )
        finally:
            logprob_rt.close()
            sampling_rt.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >=2 CUDA devices",
)
def test_tp2_sharded_fp32_vocab_sampling_and_logprobs_parity_cuda(tmp_path) -> None:
    """Verify world=2 sharded apply_filters + deferred norm_stats + raw_lse + ParallelLogprobs parity."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'mistral5_tp2_sharded_vocab_rdzv'}"
    mp.spawn(_mistral5_tp2_sharded_vocab_parity_rank, args=(rendezvous,), nprocs=2, join=True)

@pytest.mark.parametrize("prefill_chunk", [512, 768, 1024, 4096, 16384])
@pytest.mark.parametrize("include_mtp", [False, True])
@pytest.mark.parametrize("language_model_only", [False, True])
def test_collective_runtimes_sizes_oneshot_and_routes_prefill_dma_cpu(
    monkeypatch,
    prefill_chunk: int,
    include_mtp: bool,
    language_model_only: bool,
) -> None:
    """Single-host PCIe shares one DMA ring across >=1024-token prefills and Pixtral vision reductions."""
    from hyperflare_recipes.components.collectives import DMA_PREFILL_TOKENS
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap

    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=prefill_chunk,
        vision=replace(RECIPE.parameters.vision, language_model_only=language_model_only),
        speculation=RECIPE.parameters.speculation if include_mtp else None,
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1))
    slots = cfg.request_capacity
    sample_rows = m5_bootstrap._sample_rows(cfg, slots)
    vocab_gather_rows = m5_bootstrap._vocabulary_gather_rows(cfg, slots, world_size=2)
    model_cfg = SimpleNamespace(
        dim=3072,
        unemb_logits_in_fp32=True,
        moe=SimpleNamespace(expert_latent_dim=768),
    )
    vision_tokens = m5_bootstrap._vision_all_reduce_tokens(cfg, model_cfg)
    assert vision_tokens == (0 if language_model_only else 8067)
    ipc = object()
    group = object()
    cleanup = m5_bootstrap._RankCleanup(torch.device("cpu"))

    oneshot_calls: list[dict[str, object]] = []
    dma_calls: list[dict[str, object]] = []
    gather_calls: list[dict[str, object]] = []
    oneshot_rt = SimpleNamespace(kind="oneshot", world_size=2)
    dma_rt = SimpleNamespace(kind="dma", world_size=2)
    gather_rt = SimpleNamespace(kind="gather", world_size=2)

    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_reduce_runtime",
        lambda _group, _device, **kw: oneshot_calls.append(kw) or oneshot_rt,
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda _group, _device, **kw: dma_calls.append(kw) or dma_rt,
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _group, _device, **kw: gather_calls.append(kw) or gather_rt,
    )

    collective, prefill_collective, vocabulary_collective, vision_collective = m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=2,
        group=group,
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        cleanup=cleanup,
    )

    assert collective is oneshot_rt
    assert vocabulary_collective is gather_rt
    assert vision_collective is (None if language_model_only else dma_rt)
    assert gather_calls == [
        {"max_rows": vocab_gather_rows, "columns": 2 * frontend.VOCABULARY, "ipc": ipc}
    ]
    uses_prefill_dma = prefill_chunk >= DMA_PREFILL_TOKENS
    coalesced_prefill_tokens = m5_bootstrap._coalesced_moe_all_reduce_tokens(
        max(prefill_chunk, sample_rows), model_cfg
    )
    expected_dma_tokens = max(coalesced_prefill_tokens if uses_prefill_dma else 0, vision_tokens)
    if expected_dma_tokens > 0:
        assert dma_calls == [
            {
                "max_tokens": expected_dma_tokens,
                "hidden_size": 3072,
                "ipc": ipc,
                "async_transfer_enabled": False,
            }
        ]
        assert cleanup.collectives == [dma_rt, oneshot_rt, gather_rt]
    else:
        assert dma_calls == []
        assert cleanup.collectives == [oneshot_rt, gather_rt]
    if uses_prefill_dma:
        assert prefill_collective is dma_rt
        if not language_model_only:
            assert vision_collective is prefill_collective
        expected_oneshot_tokens = m5_bootstrap._coalesced_moe_all_reduce_tokens(512, model_cfg)
        assert oneshot_calls == [{"max_tokens": expected_oneshot_tokens, "hidden_size": 3072, "ipc": ipc}]
        for cap in cfg.prefill_capacities:
            routed = m5_bootstrap._prefill_collective_runtime(cap, collective, prefill_collective)
            if cap >= DMA_PREFILL_TOKENS:
                assert routed is dma_rt
            else:
                assert routed is oneshot_rt
                assert m5_bootstrap._coalesced_moe_all_reduce_tokens(cap, model_cfg) <= int(
                    oneshot_calls[0]["max_tokens"]
                )
    else:
        assert prefill_collective is None
        assert oneshot_calls == [
            {"max_tokens": coalesced_prefill_tokens, "hidden_size": 3072, "ipc": ipc}
        ]
        for cap in cfg.prefill_capacities:
            assert m5_bootstrap._prefill_collective_runtime(cap, collective, prefill_collective) is oneshot_rt


def test_collective_runtimes_disables_prefill_dma_under_tiered_offload_cpu(monkeypatch) -> None:
    """When tiered MoE offload is enabled, peer DMA prefill is suppressed and one-shot sizes for full prefill."""
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    base_params = RECIPE.parameters
    offload_params = replace(
        base_params,
        max_concurrency=4,
        prefill_chunk=4096,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True, offload_only=True),
    )
    cfg = m5_bootstrap.PreparationConfig(parameters=offload_params, devices=(0, 1))
    slots = cfg.request_capacity
    sample_rows = m5_bootstrap._sample_rows(cfg, slots)
    model_cfg = SimpleNamespace(
        dim=5632,
        unemb_logits_in_fp32=True,
        moe=SimpleNamespace(expert_latent_dim=1536),
    )
    ipc = object()
    group = object()
    oneshot_rt = SimpleNamespace(close=lambda: None)
    gather_rt = SimpleNamespace(close=lambda: None)
    cleanup = m5_bootstrap._RankCleanup(torch.device("cpu"))
    oneshot_calls: list[dict[str, object]] = []
    dma_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_reduce_runtime",
        lambda _group, _device, **kw: oneshot_calls.append(kw) or oneshot_rt,
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda _group, _device, **kw: dma_calls.append(kw) or None,
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _group, _device, **kw: gather_rt,
    )

    collective, prefill_collective, vocabulary_collective, vision_collective = m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=2,
        group=group,
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        cleanup=cleanup,
    )

    vision_tokens = m5_bootstrap._vision_all_reduce_tokens(cfg, model_cfg)
    coalesced_tokens = m5_bootstrap._coalesced_moe_all_reduce_tokens(max(4096, sample_rows), model_cfg)
    expected_tokens = max(coalesced_tokens, vision_tokens)
    assert collective is oneshot_rt
    assert prefill_collective is None
    assert vocabulary_collective is gather_rt
    assert vision_collective is oneshot_rt
    assert dma_calls == [
        {
            "max_tokens": expected_tokens,
            "hidden_size": 5632,
            "ipc": ipc,
            "async_transfer_enabled": True,
        }
    ]
    assert oneshot_calls == [{"max_tokens": expected_tokens, "hidden_size": 5632, "ipc": ipc}]
    assert cleanup.collectives == [oneshot_rt, gather_rt]


def test_collective_runtimes_tp1_roce_and_partial_failure_cleanup_cpu(monkeypatch) -> None:
    """TP1 allocates no collectives, RoCE shares one runtime, and partial setup failure tracks DMA cleanup."""
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap

    params = replace(RECIPE.parameters, max_concurrency=8, prefill_chunk=4096)
    cfg = PreparationConfig(parameters=params, devices=(0, 1))
    slots = cfg.request_capacity
    sample_rows = m5_bootstrap._sample_rows(cfg, slots)
    vocab_gather_rows = m5_bootstrap._vocabulary_gather_rows(cfg, slots, world_size=2)
    model_cfg = SimpleNamespace(
        dim=3072,
        unemb_logits_in_fp32=True,
        moe=SimpleNamespace(expert_latent_dim=768),
    )

    # TP1 returns no collectives.
    assert m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=1,
        group=None,
        device=torch.device("cpu"),
        coordinator=None,
        core_storage=None,
    ) == (None, None, None, None)

    # Multi-host RoCE shares one runtime; with vision enabled pipe_tokens covers vision12100 (8067 rows).
    roce_calls: list[dict[str, object]] = []
    roce_rt = SimpleNamespace(kind="roce", world_size=2)
    monkeypatch.setattr(
        m5_bootstrap,
        "create_roce_runtime",
        lambda _group, _device, **kw: roce_calls.append(kw) or roce_rt,
    )
    roce_cleanup = m5_bootstrap._RankCleanup(torch.device("cpu"))
    c, p_c, v_c, vis_c = m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=2,
        group=object(),
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=None,
        cleanup=roce_cleanup,
    )
    assert c is roce_rt and p_c is roce_rt and v_c is roce_rt and vis_c is roce_rt
    assert roce_cleanup.collectives == [roce_rt]
    assert len(roce_calls) == 1
    assert roce_calls[0]["max_tokens"] == 640
    assert roce_calls[0]["pipe_tokens"] == 8067

    # With language_model_only=True, RoCE omits the vision collective and sizes pipe_tokens for coalesced MoE (5120 rows).
    lm_only_cfg = PreparationConfig(
        parameters=replace(params, vision=replace(params.vision, language_model_only=True)),
        devices=(0, 1),
    )
    lm_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        m5_bootstrap,
        "create_roce_runtime",
        lambda _group, _device, **kw: lm_calls.append(kw) or roce_rt,
    )
    c_lm, p_lm, v_lm, vis_lm = m5_bootstrap._collective_runtimes(
        lm_only_cfg,
        model_cfg,
        slots=slots,
        world_size=2,
        group=object(),
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=None,
    )
    assert c_lm is roce_rt and p_lm is roce_rt and v_lm is roce_rt and vis_lm is None
    assert lm_calls[0]["pipe_tokens"] == 5120
    assert roce_calls[0]["hidden_size"] == 3072
    assert roce_calls[0]["gather_bytes"] == max(
        m5_bootstrap._vocabulary_gather_rows(cfg, slots, world_size=2)
        * (frontend.VOCABULARY // 2)
        * 4,
        sample_rows * 256 * 4,
    )

    # Partial failure after DMA allocation still registers DMA runtime in _RankCleanup.
    closed: list[str] = []

    class _FakeDmaRuntime:
        def close(self) -> None:
            closed.append("dma")

    dma_rt = _FakeDmaRuntime()
    monkeypatch.setattr(m5_bootstrap, "create_prefill_dma_all_reduce_runtime", lambda *a, **kw: dma_rt)

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated oneshot OOM")

    monkeypatch.setattr(m5_bootstrap, "create_all_reduce_runtime", _boom)
    fail_cleanup = m5_bootstrap._RankCleanup(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="simulated oneshot OOM"):
        m5_bootstrap._collective_runtimes(
            cfg,
            model_cfg,
            slots=slots,
            world_size=2,
            group=object(),
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=None,
            cleanup=fail_cleanup,
        )
    fail_cleanup.close()
    assert closed == ["dma"]


def test_mtp_collectives_routes_prefill_rows_over_prefill_runtime_cpu(monkeypatch) -> None:
    """_MTPCollectives routes >=1024-row reductions to prefill_runtime and smaller rows to runtime."""
    from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap

    recorded_ar: list[tuple[str, tuple[int, ...], object]] = []

    class _FakeAR:
        def __init__(self, src, _dst, *, runtime, name, **_kw) -> None:
            self.runtime = runtime
            self.name = name
            recorded_ar.append((name, tuple(src.shape), runtime))

        def functional(self, **_kw):
            return self

    class _FakeAG:
        def __init__(self, _src, _dst, *, runtime, name, **_kw) -> None:
            self.runtime = runtime
            self.name = name

        def functional(self, **_kw):
            return self

    monkeypatch.setattr(m5_bootstrap, "PreparedAllReduce", _FakeAR)
    monkeypatch.setattr(m5_bootstrap, "PreparedAllGather", _FakeAG)

    oneshot_rt = SimpleNamespace(kind="oneshot", world_size=2)
    dma_rt = SimpleNamespace(kind="dma", world_size=2)
    vocab_rt = SimpleNamespace(kind="vocab", world_size=2)

    m5_bootstrap._MTPCollectives(
        dim_row_counts=(8, 32, 4096),
        latent_row_counts=(8, 32, 4096),
        vocab_row_counts=(8,),
        dim=3072,
        latent_dim=768,
        vocab_size=256,
        local_vocab=128,
        logits_dtype=torch.float32,
        device=torch.device("cpu"),
        runtime=oneshot_rt,
        prefill_runtime=dma_rt,
        vocabulary_runtime=vocab_rt,
        coordinator=None,
        session=SimpleNamespace(),
        name="mistral5.mtp",
    )

    by_name = {name: (shape, rt) for name, shape, rt in recorded_ar}
    assert by_name["mistral5.mtp.ar_dim_8"] == ((8, 3072), oneshot_rt)
    assert by_name["mistral5.mtp.ar_latent_8"] == ((8, 768), oneshot_rt)
    assert by_name["mistral5.mtp.ar_dim_32"] == ((32, 3072), oneshot_rt)
    assert by_name["mistral5.mtp.ar_latent_32"] == ((32, 768), oneshot_rt)
    assert by_name["mistral5.mtp.ar_dim_4096"] == ((4096, 3072), dma_rt)
    assert by_name["mistral5.mtp.ar_latent_4096"] == ((4096, 768), dma_rt)

    # Without a separate prefill runtime, all rows fall back to runtime.
    recorded_ar.clear()
    m5_bootstrap._MTPCollectives(
        dim_row_counts=(8, 32, 512),
        latent_row_counts=(8, 32, 512),
        vocab_row_counts=(8,),
        dim=3072,
        latent_dim=768,
        vocab_size=256,
        local_vocab=128,
        logits_dtype=torch.float32,
        device=torch.device("cpu"),
        runtime=oneshot_rt,
        prefill_runtime=None,
        vocabulary_runtime=vocab_rt,
        coordinator=None,
        session=SimpleNamespace(),
        name="mistral5.mtp",
    )
    assert all(rt is oneshot_rt for _, _, rt in recorded_ar)


def test_dma_prefill_runtime_matches_overlapped_moe_workspace_sm_reservation_cpu(monkeypatch) -> None:
    """Single-host DMA prefill runtime satisfies DecoderWorkspaces cooperative SM reservation floor."""
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderWorkspaces

    monkeypatch.setattr(collectives, "_roce", lambda _rt: False)
    oneshot_rt = SimpleNamespace(world_size=2, kind="oneshot")
    dma_rt = SimpleNamespace(world_size=2, kind="dma")

    workspaces = DecoderWorkspaces.create("cpu", stream_overlap=True, runtime=oneshot_rt)
    assert workspaces.moe is not workspaces.main
    assert workspaces.moe.reserve_sms_floor == 2
    assert collectives._collective_reserve_sms(dma_rt) == 2
    workspaces.moe.require_reserve_sms(collectives._collective_reserve_sms(dma_rt))


def _mistral5_tp2_dma_prefill_parity_rank(rank: int, rendezvous: str) -> None:
    from dataclasses import replace
    from datetime import timedelta
    from types import SimpleNamespace

    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import PreparedAllReduce
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        PreparationConfig,
        _RankCleanup,
        _collective_runtimes,
        _prefill_collective_runtime,
    )
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        prefill_chunk = 4096
        hidden = 3072
        latent = 768
        params = replace(RECIPE.parameters, max_concurrency=4, prefill_chunk=prefill_chunk)
        cfg = PreparationConfig(parameters=params, devices=(0, 1))
        model_cfg = SimpleNamespace(dim=hidden, unemb_logits_in_fp32=True)
        cleanup = _RankCleanup(device)
        storage = CoreStorage(rank=rank, world=2, device=rank)
        try:
            with storage:
                one_shot, prefill_dma, vocab_rt, vision_rt = _collective_runtimes(
                    cfg,
                    model_cfg,
                    slots=cfg.request_capacity,
                    world_size=2,
                    group=dist.group.WORLD,
                    device=device,
                    coordinator=coordinator,
                    core_storage=storage,
                    cleanup=cleanup,
                )
                assert one_shot is not None
                assert prefill_dma is not None
                assert vocab_rt is not None
                assert vision_rt is prefill_dma
                rt_small = _prefill_collective_runtime(512, one_shot, prefill_dma)
                rt_large = _prefill_collective_runtime(prefill_chunk, one_shot, prefill_dma)
                assert rt_small is one_shot
                assert rt_large is prefill_dma
                with RecordedPreparationSession(
                    device=device,
                    checkpoint="mistral5-tp2-dma-prefill-parity",
                    workload_schema="mistral5-tp2-dma-v1",
                    numerical_policy="default",
                    coordinator=coordinator,
                    benchmark_storage=storage,
                    compile_workers=2,
                ) as session:
                    gen = torch.Generator().manual_seed(202612 + rank)
                    cases = [
                        ("oneshot.512x3072", 512, hidden, rt_small),
                        ("dma.4096x3072", prefill_chunk, hidden, rt_large),
                        ("dma.4096x768", prefill_chunk, latent, rt_large),
                        ("dma.vision.12100x2048", 12100, 2048, vision_rt),
                    ]
                    ops = []
                    for name, rows, cols, rt in cases:
                        h = (torch.randint(-512, 513, (rows, cols), generator=gen).float() / 512).to(torch.bfloat16)
                        peers = [torch.empty_like(h) for _ in range(2)]
                        dist.all_gather(peers, h)
                        src = h.to(device)
                        out = torch.empty_like(src)
                        op = PreparedAllReduce(
                            src, out, runtime=rt, session=session, coordinator=coordinator, name=name
                        )
                        exp = torch.stack(peers).float().sum(0).to(torch.bfloat16).to(device)
                        ops.append((name, op, src, out, exp))

                    session.tune(show_progress=False)
                    for _, op, src, _, _ in ops:
                        op(src)
                    torch.cuda.synchronize(device)
                    for name, _, _, out, exp in ops:
                        torch.testing.assert_close(out, exp, atol=2e-2, rtol=2e-2, msg=f"{name} mismatch")
        finally:
            cleanup.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >=2 CUDA devices",
)
def test_tp2_prefill_dma_allreduce_parity_cuda(tmp_path) -> None:
    """Verify Mistral 5 TP2 _collective_runtimes BF16 parity on 4096x{3072,768} DMA and 512x3072 one-shot."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'mistral5_tp2_dma_rdzv'}"
    mp.spawn(_mistral5_tp2_dma_prefill_parity_rank, args=(rendezvous,), nprocs=2, join=True)

def test_mtp_rightsized_lane_capacities_and_buffer_slicing_cpu() -> None:
    """Verify per-graph MTP decode/absorb capacity selection and offset-zero cache-write buffer slicing."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        _MTPCollectives,
        _absorb_capacities,
        _decode_batch_capacities,
    )
    from hyperflare_recipes.recipes.mistral5.mtp import _MTPCacheWriteBuffers, _accepts_out_keyword

    # Default concurrency=8, prefill_chunk=4096: exact decode and absorb ladders cover every graph.
    cfg_default = PreparationConfig(parameters=replace(RECIPE.parameters, max_concurrency=8, prefill_chunk=4096))
    slots_default = cfg_default.request_capacity
    assert _decode_batch_capacities(cfg_default, slots_default) == (1, 2, 4, 6, 8)
    assert _absorb_capacities(cfg_default, slots_default) == (
        1,
        2,
        3,
        4,
        6,
        8,
        12,
        16,
        18,
        24,
        32,
        256,
        512,
        1024,
        2048,
        3072,
        4096,
    )

    # Constrained speculative token capacity: decode omits batches without w > 1, absorb retains w == 1 batches.
    cfg_capped = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=16,
            prefill_chunk=2048,
            speculation=replace(RECIPE.parameters.speculation, token_capacity=8),
        )
    )
    slots_capped = cfg_capped.request_capacity
    assert _decode_batch_capacities(cfg_capped, slots_capped) == (1, 2, 4)
    assert _absorb_capacities(cfg_capped, slots_capped) == (
        1,
        2,
        3,
        4,
        6,
        8,
        16,
        256,
        512,
        1024,
        1536,
        2048,
    )

    # _accepts_out_keyword distinguishes disjoint out= callbacks from 1-arg callbacks without out=.
    assert _accepts_out_keyword(None) is False
    assert _accepts_out_keyword(lambda t: t) is False
    assert _accepts_out_keyword(lambda t, *, out=None: out) is True
    assert _accepts_out_keyword(_MTPCollectives.all_reduce) is True

    # _MTPCacheWriteBuffers.rows preserves offset-zero alignment and aliasing/disjointness.
    res = torch.zeros((32, 16), dtype=torch.bfloat16)
    local_res = torch.zeros((32, 16), dtype=torch.bfloat16)
    bufs_tp2 = _MTPCacheWriteBuffers(
        token_ids=torch.zeros((32,), dtype=torch.int64),
        input_hidden=torch.zeros((32, 16), dtype=torch.bfloat16),
        embedded=torch.zeros((32, 16), dtype=torch.bfloat16),
        fused_in=torch.zeros((32, 16), dtype=torch.bfloat16),
        local_residual=local_res,
        residual=res,
        normed=torch.zeros((32, 16), dtype=torch.bfloat16),
        qkv=torch.zeros((32, 24), dtype=torch.bfloat16),
        kw_idx=torch.zeros((32, 12), dtype=torch.bfloat16),
        slot_mapping=torch.full((32,), -1, dtype=torch.int64),
    )
    sliced = bufs_tp2.rows(4)
    assert sliced.token_ids.shape == (4,)
    assert sliced.token_ids.data_ptr() == bufs_tp2.token_ids.data_ptr()
    assert sliced.local_residual.data_ptr() == local_res.data_ptr()
    assert sliced.residual.data_ptr() == res.data_ptr()
    assert sliced.local_residual.data_ptr() != sliced.residual.data_ptr()
    assert sliced.qkv.is_contiguous() and sliced.qkv.shape == (4, 24)

    bufs_tp1 = replace(bufs_tp2, local_residual=res)
    sliced_tp1 = bufs_tp1.rows(4)
    assert sliced_tp1.local_residual is sliced_tp1.residual

    for bad_count in (0, -1, 33, True):
        with pytest.raises(ValueError):
            bufs_tp2.rows(bad_count)  # type: ignore[arg-type]


def test_mtp_collectives_direct_output_and_lane_dispatch_cpu() -> None:
    """Verify _MTPCollectives writes directly into caller outputs and PreparedMistral5MTP selects right-sized lanes."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import _MTPCollectives
    from hyperflare_recipes.recipes.mistral5.mtp import PreparedMistral5MTP

    ar_calls: list[tuple[int, int, int, int]] = []
    ag_calls: list[tuple[int, int, int]] = []

    def _make_ar(scale: float):
        def _op(src: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
            out = torch.empty_like(src) if dst is None else dst
            out.copy_(src * scale)
            ar_calls.append((int(src.shape[0]), int(src.shape[1]), src.data_ptr(), out.data_ptr()))
            return out

        return _op

    def _make_ag(rows: int, vocab: int):
        def _op(local_logits: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            half = int(local_logits.shape[1])
            dst[:, :half].copy_(local_logits)
            dst[:, half:].copy_(local_logits + 1.0)
            ag_calls.append((rows, local_logits.data_ptr(), dst.data_ptr()))
            return dst

        return _op

    coll = _MTPCollectives.__new__(_MTPCollectives)
    coll._dim = 16
    coll._latent_dim = 8
    coll._dim_ar = {1: _make_ar(2.0), 4: _make_ar(2.0)}
    coll._latent_ar = {1: _make_ar(3.0), 4: _make_ar(3.0)}
    coll._vocab_ag = {1: _make_ag(1, 32), 4: _make_ag(4, 32)}

    # Disjoint out= path writes directly into dst without mutating src or allocating a temporary.
    src_d = torch.ones((1, 16), dtype=torch.bfloat16)
    dst_d = torch.zeros((1, 16), dtype=torch.bfloat16)
    res_d = coll.all_reduce(src_d, out=dst_d)
    assert res_d is dst_d
    assert torch.equal(dst_d, torch.full_like(dst_d, 2.0))
    assert torch.equal(src_d, torch.ones_like(src_d))
    assert ar_calls[-1] == (1, 16, src_d.data_ptr(), dst_d.data_ptr())

    # Single-argument in-place path mutates and returns src.
    src_l = torch.ones((4, 8), dtype=torch.bfloat16)
    res_l = coll.all_reduce(src_l)
    assert res_l is src_l
    assert torch.equal(src_l, torch.full_like(src_l, 3.0))

    # vocab_all_gather dispatches by row count directly into caller out buffer.
    local_1 = torch.full((1, 16), 5.0, dtype=torch.float32)
    full_1 = torch.zeros((1, 32), dtype=torch.float32)
    out_1 = coll.vocab_all_gather(local_1, full_1)
    assert out_1 is full_1
    assert torch.equal(full_1[:, :16], local_1)
    assert torch.equal(full_1[:, 16:], local_1 + 1.0)
    assert ag_calls[-1] == (1, local_1.data_ptr(), full_1.data_ptr())

    # Unprepared shapes fail closed.
    with pytest.raises(KeyError):
        coll.all_reduce(torch.zeros((2, 16), dtype=torch.bfloat16))
    with pytest.raises(KeyError):
        coll.vocab_all_gather(torch.zeros((2, 16), dtype=torch.float32), torch.zeros((2, 32), dtype=torch.float32))

    # Exercise PreparedMistral5MTP lane selection, full_logits_buffer slicing, and prefill_cache_only guard.
    mtp = PreparedMistral5MTP.__new__(PreparedMistral5MTP)
    lane_1 = SimpleNamespace(rows=1)
    lane_4 = SimpleNamespace(rows=4)
    abs_4 = SimpleNamespace(rows=4)
    abs_32 = SimpleNamespace(rows=32)
    prefill_lane = SimpleNamespace(rows=256)
    mtp.max_batch_size = 4
    mtp.max_prefill_tokens = 256
    mtp._decode_capacities = (1, 4)
    mtp._decode_lanes = {1: lane_1, 4: lane_4}
    mtp._absorb_capacities = (4, 32, 256)
    mtp._absorb_lanes = {4: abs_4, 32: abs_32}
    mtp._prefill = prefill_lane
    mtp._full_logits = torch.zeros((4, 32), dtype=torch.float32)

    assert mtp.decode_lane(1) is lane_1
    assert mtp.decode_lane(2) is lane_4
    assert mtp.decode_lane(4) is lane_4
    assert mtp.absorb_lane(1) is abs_4
    assert mtp.absorb_lane(4) is abs_4
    assert mtp.absorb_lane(16) is abs_32
    assert mtp.absorb_lane(256) is prefill_lane
    buf_1 = mtp.full_logits_buffer(1)
    assert buf_1.shape == (1, 32) and buf_1.data_ptr() == mtp._full_logits.data_ptr()

    with pytest.raises(ValueError):
        mtp.decode_lane(5)
    with pytest.raises(ValueError):
        mtp.absorb_lane(257)
    with pytest.raises(RuntimeError):
        mtp.prefill(
            torch.zeros((4,), dtype=torch.int64),
            torch.zeros((4, 16), dtype=torch.bfloat16),
            page_table=torch.zeros((1,), dtype=torch.int32),
            cache_only=False,
        )

@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("fmt", [None, "nvfp4", "mxfp8"])
def test_draft_head_quantization_parameters_and_weight_budget_cpu(
    tmp_path,
    world_size: int,
    fmt: str | None,
) -> None:
    """Opt-in --draft-head-quantization budgets exact NVFP4/MXFP8 bytes and preserves default BF16 behavior."""
    from hyperflare_recipes.recipes import ResolvedModel
    from ignition import planning
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes.mistral5.recipe import (
        _draft_head_bytes,
        _mxfp8_draft_head_bytes,
        _nvfp4_draft_head_bytes,
    )

    assert RECIPE.parameters.draft_quantization.draft_head_quantization is None
    assert RECIPE.parameters.draft_quantization.draft_head_choices == ("nvfp4", "mxfp8")

    # Exact persistent per-rank bytes at TP1/TP2/TP4 for 262,144 x 3,072.
    assert _nvfp4_draft_head_bytes(1) == 262_144 * 1_536 + 262_144 * 192 + 4
    assert _nvfp4_draft_head_bytes(2) == 131_072 * 1_536 + 131_072 * 192 + 4
    assert _nvfp4_draft_head_bytes(4) == 65_536 * 1_536 + 65_536 * 192 + 4
    assert _mxfp8_draft_head_bytes(1) == 262_144 * 3_072 + 2 * (262_144 * 3_072 // 32)
    assert _mxfp8_draft_head_bytes(2) == 131_072 * 3_072 + 2 * (131_072 * 3_072 // 32)
    assert _mxfp8_draft_head_bytes(4) == 65_536 * 3_072 + 2 * (65_536 * 3_072 // 32)

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    flags = [] if fmt is None else ["--draft-head-quantization", fmt]
    args = parse_args(["export", "nemochonk-nano", *flags], recipes=(RECIPE,))
    params = preparation.resolve_parameters(model, args, configuration)
    assert params.draft_quantization.draft_head_quantization == fmt

    devices = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 5000 Blackwell", f"GPU-{i:04d}", 96 << 30, 95 << 30, (12, 0))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=RECIPE.parameters)
    plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params)
    expected_extra = 0 if fmt is None else _draft_head_bytes(fmt, world_size)
    assert plan.weights_bytes - base_plan.weights_bytes == expected_extra
    assert plan.to_dict()["speculation"]["draft_head_quantization"] == fmt

    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=world_size, root=params)
    if fmt is None:
        assert "--draft-head-quantization" not in params.reproduction_args(ctx)
    else:
        assert "--draft-head-quantization" in params.reproduction_args(ctx)
        assert fmt in params.reproduction_args(ctx)

    # Disabling speculation rejects --draft-head-quantization cleanly.
    if fmt is not None:
        no_mtp_args = parse_args(
            ["export", "nemochonk-nano", "--no-mtp", "--draft-head-quantization", fmt],
            recipes=(RECIPE,),
        )
        with pytest.raises(UsageError):
            preparation.resolve_parameters(model, no_mtp_args, configuration)


def test_draft_head_quantization_config_weight_container_and_mtp_helpers_cpu() -> None:
    """PreparationConfig, Mistral5Weights, MTPWeights weight container, and MTP head helpers validate cleanly."""
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.mtp import _lm_head_device, _lm_head_out_features
    from hyperflare_recipes.recipes.mistral5.weights import (
        MTPWeights,
        Mistral5Weights,
        SparseMQAWeights,
        _quantize_draft_head,
    )
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    # PreparationConfig validation.
    params_nvfp4 = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"),
    )
    cfg_ok = PreparationConfig(parameters=params_nvfp4)
    assert cfg_ok.draft_head_quantization == "nvfp4"

    with pytest.raises(ValueError, match="enabled MTP speculation"):
        PreparationConfig(parameters=replace(params_nvfp4, speculation=None))

    params_bad = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="fp16"),
    )
    with pytest.raises(ValueError, match="draft_head_quantization"):
        PreparationConfig(parameters=params_bad)

    # Mistral5Weights.load validation before touching safetensors.
    fake_manifest = SimpleNamespace(config=SimpleNamespace(mtp=None))
    with pytest.raises(ValueError, match="draft_head_quantization"):
        Mistral5Weights.load(fake_manifest, "cpu", draft_head_quantization="int4")
    with pytest.raises(ValueError, match="include_mtp=True"):
        Mistral5Weights.load(fake_manifest, "cpu", include_mtp=False, draft_head_quantization="nvfp4")
    assert _quantize_draft_head(torch.empty((64, 128), dtype=torch.bfloat16), None) is None

    # MTPWeights weight_container exposes draft_head for rebuild manifest declaration.
    dummy_t = torch.zeros((4, 4), dtype=torch.bfloat16)
    dummy_draft_head = torch.ones((64, 128), dtype=torch.uint8)
    mtp_w = MTPWeights(
        norm_e=dummy_t,
        norm_h=dummy_t,
        linear=dummy_t,
        norm=dummy_t,
        attention_norm=dummy_t,
        attention=SparseMQAWeights(qkv_proj=dummy_t, wo=dummy_t, indexer=None, q_size=4, kv_size=4, local_q_heads=1),
        ffn_norm=dummy_t,
        ffn=UngatedMLPWeights(w1=dummy_t, w2=dummy_t),
        draft_head=dummy_draft_head,
    )
    declared = declare_weights({"mtp": mtp_w}, components={"mtp": "mtp"})
    views = list(declared_views(declared))
    assert any(path.endswith("draft_head") and tensor is dummy_draft_head for path, _owner, tensor, _group, _st in views)

    # _lm_head_device and _lm_head_out_features handle BF16 Tensor, NVFP4-shaped, and MXFP8-shaped weights.
    bf16_w = torch.zeros((128, 256), dtype=torch.bfloat16)
    nvfp4_like = SimpleNamespace(values=torch.zeros((128, 128), dtype=torch.uint8), out_features=128)
    mxfp8_like = SimpleNamespace(
        weight=SimpleNamespace(values=torch.zeros((128, 256), dtype=torch.uint8)),
        out_features=128,
    )
    for w in (bf16_w, nvfp4_like, mxfp8_like):
        assert _lm_head_out_features(w) == 128
        assert _lm_head_device(w) == torch.device("cpu")
    with pytest.raises(TypeError):
        _lm_head_out_features(object())
    with pytest.raises(TypeError):
        _lm_head_device(object())

def test_mxfp8_auto_gating_and_mtp_default_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused MXFP8 gating matches the 29-row auto cutoff and honors native_dense_activations."""
    import inspect
    from types import SimpleNamespace

    from hyperflare_recipes.components import sm103_projection
    from hyperflare_recipes.components.dense_epilogues import SWIGLU_QUANT_MIN_AUTO_ROWS
    from hyperflare_recipes.recipes.mistral5.decoder import (
        PreparedMistral5Decoder,
        _should_emit_fused_mxfp8,
    )
    from hyperflare_recipes.recipes.mistral5.mtp import PreparedMistral5MTP

    assert SWIGLU_QUANT_MIN_AUTO_ROWS == 29
    assert inspect.signature(PreparedMistral5Decoder.__init__).parameters["activation_mode"].default == "auto"
    assert inspect.signature(PreparedMistral5MTP.__init__).parameters["activation_mode"].default == "auto"

    auto_session = SimpleNamespace(native_dense_activations=False)
    native_session = SimpleNamespace(native_dense_activations=True)

    # Small batches (M <= 28) keep BF16 A16 GEMV in auto mode unless native_dense_activations or quantized is requested.
    for tokens in (1, 4, 8, 16, 28):
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=None) is False
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=auto_session) is False
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=native_session) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="quantized", session=auto_session) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="a16", session=native_session) is False

    # Larger batches (M >= 29) fuse MXFP8 quantization in auto and quantized modes, never in a16.
    for tokens in (29, 32, 64, 4096):
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=None) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=auto_session) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="auto", session=native_session) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="quantized", session=auto_session) is True
        assert _should_emit_fused_mxfp8(tokens, activation_mode="a16", session=native_session) is False

    with pytest.raises(ValueError, match="activation_mode"):
        _should_emit_fused_mxfp8(32, activation_mode="fp16", session=auto_session)

    # SM103 disables pre-encoded wide-residual MXFP8 fusion regardless of row count or mode.
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: True)
    assert _should_emit_fused_mxfp8(4096, activation_mode="auto", session=native_session, device="cuda:0") is False
    assert _should_emit_fused_mxfp8(4096, activation_mode="quantized", session=auto_session, device="cuda:0") is False

def test_draft_tokens_up_to_7_config_and_planning_cpu() -> None:
    """Mistral 5 accepts draft depths up to 7 (width 8), rejects width > 8, and plans with verification_rows=0."""
    from ignition.components.capacity import request_capacity
    from ignition.parameters import SpeculationParameters

    assert RECIPE.verification_rows == 0
    assert RECIPE.parameters.speculation is not None
    assert RECIPE.parameters.speculation.draft_tokens == 3
    assert RECIPE.parameters.speculation.max_draft_tokens == 7

    params_7 = replace(
        RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(RECIPE.parameters.speculation, draft_tokens=7),
    )
    cfg_7 = PreparationConfig(parameters=params_7, devices=(0,))
    assert cfg_7.mtp is True
    assert cfg_7.max_draft_tokens == 7
    assert cfg_7.speculative_widths == (1, 2, 3, 4, 5, 8)
    assert (8, 8) in cfg_7.speculative_shapes
    assert cfg_7.completion_token_capacity == 8

    # At max_concurrency=16, token_capacity=64 keeps (8, 8) and (16, 4) without exceeding 64 tokens.
    params_7_c16 = replace(params_7, max_concurrency=16)
    cfg_7_c16 = PreparationConfig(parameters=params_7_c16, devices=(0,))
    assert (8, 8) in cfg_7_c16.speculative_shapes
    assert (16, 4) in cfg_7_c16.speculative_shapes
    assert (16, 8) not in cfg_7_c16.speculative_shapes

    # Bypass SpeculationParameters.max_draft_tokens to verify PreparationConfig's own width <= 8 guard.
    params_8 = replace(
        RECIPE.parameters,
        speculation=SpeculationParameters(draft_tokens=8, max_draft_tokens=8, token_capacity=64),
    )
    with pytest.raises(ValueError, match="at most seven draft tokens"):
        PreparationConfig(parameters=params_8, devices=(0,))

    resolved = recipes.resolve("nemochonk-nano")
    for world_size in (1, 2, 4):
        gpus = tuple(
            planning.Gpu(
                index=i,
                name="NVIDIA DGX Spark",
                capability=(12, 1),
                total_bytes=120 << 30,
                free_bytes=118 << 30,
                uuid=f"GPU-00000000-0000-0000-0000-00000000000{i}",
            )
            for i in range(world_size)
        )
        plan = planning.plan(
            resolved.recipe,
            resolved.checkpoint,
            gpus,
            selected=tuple(range(world_size)),
            parameters=params_7,
        )
        assert plan.world_size == world_size
        assert plan.live_rows == 1 + request_capacity(params_7.max_concurrency)
        assert plan.costs.state_row_bytes == RECIPE.ranks[world_size].state_row_bytes

    # Unconditional offline CI check against full NemoChonk-Nano geometry.
    full_cfg = Mistral5Config.from_dict(
        {
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "norm_eps": 1e-6,
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "expert_hidden_dim": 4096,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": True,
                "routed_scale": 3.16,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "norm_strategy": "megatron",
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "norm_eps": 1e-6,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
            "quantization": {
                "qscheme_act": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "qdynamic_act": True,
                "qscheme_weight": "BLOCK",
                "use_ue8m0_for_qscales": True,
                "block_size_out": 1,
                "block_size_in": 32,
                "qformat_act": "fp8_e4m3",
                "quantize_attn_projections": True,
                "quantize_indexer_q_projection": True,
            },
            "converted": {"PackMxfp4RoutedExperts": True},
        }
    )
    for world_size in (1, 2, 4):
        layout_7 = continuation_layout(
            full_cfg,
            TensorParallelShard(0, world_size),
            speculative_tokens=7,
            include_mtp=True,
            mtp_trailing_pages=True,
        )
        assert RECIPE.ranks[world_size].state_row_bytes == layout_7.row_bytes


def test_ranks_state_row_bytes_match_pinned_snapshot_speculative_tokens_7_cpu() -> None:
    """Verify RECIPE.ranks state_row_bytes against the pinned NemoChonk-Nano snapshot (skipped if uncached)."""
    snap = _require_snapshot()
    model_cfg = Mistral5Config.load(snap)
    for world_size in (1, 2, 4):
        layout_7 = continuation_layout(
            model_cfg,
            TensorParallelShard(0, world_size),
            speculative_tokens=7,
            include_mtp=True,
            mtp_trailing_pages=True,
        )
        assert RECIPE.ranks[world_size].state_row_bytes == layout_7.row_bytes


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_gdp_quantization_parameters_and_planning_cpu(tmp_path, world_size: int) -> None:
    """--gdp-quantization mxfp8 parses, validates, reproduces, and adjusts planned weight bytes per TP rank."""
    from hyperflare_recipes.recipes import ResolvedModel
    from ignition import planning
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, SpeculationParameters

    from hyperflare_recipes.parameters import DraftQuantizationParameters
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.mistral5.recipe import (
        GDPQuantizationParameters,
        Mistral5Parameters,
        RECIPE,
        _draft_head_bytes,
        _mxfp8_gdp_weight_savings,
    )

    expected_savings = {1: 1_840_250_880, 2: 920_125_440, 4: 460_062_720}
    assert _mxfp8_gdp_weight_savings(world_size) == expected_savings[world_size]

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])

    args_default = parse_args(["export", "nemochonk-nano"], recipes=(RECIPE,))
    params_default = preparation.resolve_parameters(model, args_default, configuration)
    assert params_default.gdp_quantization.gdp_quantization is None

    args_mx = parse_args(["export", "nemochonk-nano", "--gdp-quantization", "mxfp8"], recipes=(RECIPE,))
    params_mx = preparation.resolve_parameters(model, args_mx, configuration)
    assert params_mx.gdp_quantization.gdp_quantization == "mxfp8"

    assert PreparationConfig(parameters=params_default).gdp_quantization is None
    assert PreparationConfig(parameters=params_mx).gdp_quantization == "mxfp8"

    with pytest.raises(ValueError, match="gdp_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                gdp_quantization=GDPQuantizationParameters(gdp_quantization="nvfp4")
            )
        )

    devices = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 5000 Blackwell", f"GPU-{i:04d}", 96 << 30, 95 << 30, (12, 0))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_default)
    mx_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_mx)
    assert base_plan.weights_bytes - mx_plan.weights_bytes == expected_savings[world_size]

    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=world_size, root=params_mx)
    assert "--gdp-quantization" not in params_default.reproduction_args(ctx)
    assert "--gdp-quantization" in params_mx.reproduction_args(ctx)
    assert "mxfp8" in params_mx.reproduction_args(ctx)

    combined = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=3),
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="mxfp8",
            draft_head_choices=("nvfp4", "mxfp8"),
        ),
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
    )
    base_bytes = 60_000_000_000
    assert (
        combined.adjust_weights_bytes(base_bytes, ctx)
        == base_bytes + _draft_head_bytes("mxfp8", world_size) - expected_savings[world_size]
    )

    from hyperflare_recipes.recipes.mistral5.bootstrap import _preparation_identities

    t_bf, ns_bf, id_bf = _preparation_identities({"dim": 3072}, ["h0"], PreparationConfig(parameters=params_default), world_size)
    t_mx, ns_mx, id_mx = _preparation_identities({"dim": 3072}, ["h0"], PreparationConfig(parameters=params_mx), world_size)
    assert ns_bf == {}
    assert ns_mx == {"gdp_quantization": "mxfp8"}
    assert t_bf != t_mx
    assert id_bf != id_mx


def test_vision_all_reduce_tokens_uses_parsed_vision_hidden_size():
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition.parameters import VisionParameters
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig, _vision_all_reduce_tokens
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    cfg = PreparationConfig()
    cfg_lm_only = PreparationConfig(
        parameters=replace(RECIPE.parameters, vision=VisionParameters(language_model_only=True))
    )
    model_default = SimpleNamespace(dim=3072, vision=SimpleNamespace(hidden_size=2048))
    model_wider = SimpleNamespace(dim=3072, vision=SimpleNamespace(hidden_size=4096))
    model_fallback = SimpleNamespace(dim=3072, vision=None)
    assert _vision_all_reduce_tokens(cfg, model_default) == 8067
    assert _vision_all_reduce_tokens(cfg, model_wider) == 16134
    assert _vision_all_reduce_tokens(cfg, model_fallback) == 8067
    assert _vision_all_reduce_tokens(cfg_lm_only, model_wider) == 0


def test_dsa_indexer_scratch_mxfp8_elision_and_decoder_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DSAIndexerScratch MXFP8 elision, DecoderScratch ffn_mx aliasing, and all flag branches."""
    from types import SimpleNamespace

    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components import sm103_projection

    from hyperflare_recipes.recipes.mistral5.attention import (
        DSAIndexerScratch,
        wq_b_weight_supports_fused_mxfp8,
    )
    from hyperflare_recipes.recipes.mistral5.mlp import w2_weight_supports_fused_mxfp8
    from hyperflare_recipes.recipes.mistral5.wide_residual import weight_supports_fused_mxfp8

    assert wq_b_weight_supports_fused_mxfp8 is weight_supports_fused_mxfp8
    assert w2_weight_supports_fused_mxfp8 is weight_supports_fused_mxfp8
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderScratch,
        decoder_indexer_q_scratch_flags,
    )

    cfg = _tiny_mistral5_config()
    hidden = cfg.dim

    # Reject allocating neither BF16 nor MXFP8 query scratch.
    with pytest.raises(ValueError, match="include_bf16_q or include_mxfp8_q"):
        DSAIndexerScratch.allocate(
            32, hidden, cfg.dsa, "cpu", include_mxfp8_q=False, include_bf16_q=False
        )

    # Standalone MXFP8-only DSAIndexerScratch omits BF16 q_normed and slices q_mx at offset zero.
    idx_mx = DSAIndexerScratch.allocate(
        256, hidden, cfg.dsa, "cpu", include_mxfp8_q=True, include_bf16_q=False
    )
    assert idx_mx.q_normed is None
    assert idx_mx.q_mx is not None
    assert idx_mx.q_mx.values.shape == (256, hidden)
    idx_sub = idx_mx.rows(96)
    assert idx_sub.q_normed is None
    assert idx_sub.q_mx is not None
    v_s, r_s, m_s = mxfp8.dense_rows_storage_shapes(96, hidden)
    assert idx_sub.q_mx.values.shape == v_s
    assert idx_sub.q_mx.scale_rows.shape == r_s
    assert idx_sub.q_mx.scale_mma.shape == m_s
    assert idx_sub.q_mx.values.data_ptr() == idx_mx.q_mx.values.data_ptr()
    assert idx_sub.q_mx.scale_mma.data_ptr() == idx_mx.q_mx.scale_mma.data_ptr()

    # DecoderScratch aliases sparse_mqa.indexer.q_mx onto ffn_mx and elides the 24 MiB BF16 q_normed buffer.
    sc_bf16 = DecoderScratch.allocate(
        4096, cfg, "meta", world_size=1, logit_rows=1, compute_logits=False,
        include_mxfp8_indexer_q=False, include_bf16_indexer_q=True,
    )
    sc_mx = DecoderScratch.allocate(
        4096, cfg, "meta", world_size=1, logit_rows=1, compute_logits=False,
        include_mxfp8_indexer_q=True, include_bf16_indexer_q=False,
    )
    assert sc_bf16.sparse_mqa.indexer is not None and sc_bf16.sparse_mqa.indexer.q_normed is not None
    assert sc_mx.sparse_mqa.indexer is not None and sc_mx.sparse_mqa.indexer.q_normed is None
    assert sc_mx.sparse_mqa.indexer.q_mx is sc_mx.ffn_mx
    saved_bytes = sc_bf16.sparse_mqa.indexer.q_normed.numel() * sc_bf16.sparse_mqa.indexer.q_normed.element_size()
    assert saved_bytes == 4096 * hidden * 2
    prod_bf16 = DSAIndexerScratch.allocate(4096, 3072, cfg.dsa, "meta", include_mxfp8_q=False, include_bf16_q=True)
    prod_mx = DSAIndexerScratch.allocate(4096, 3072, cfg.dsa, "meta", include_mxfp8_q=True, include_bf16_q=False)
    assert prod_bf16.q_normed is not None and prod_mx.q_normed is None
    assert prod_bf16.q_normed.numel() * prod_bf16.q_normed.element_size() == 24 * 1024 * 1024

    sc_mx_sub = sc_mx.rows(96, logit_rows=1)
    assert sc_mx_sub.sparse_mqa.indexer is not None
    assert sc_mx_sub.sparse_mqa.indexer.q_normed is None
    assert sc_mx_sub.sparse_mqa.indexer.q_mx is not None
    assert sc_mx_sub.sparse_mqa.indexer.q_mx.values.shape == (96, hidden)
    assert sc_mx_sub.sparse_mqa.indexer.q_mx.values.untyped_storage().data_ptr() == (
        sc_mx_sub.ffn_mx.values.untyped_storage().data_ptr()
    )

    # BF16 weights and CPU devices disable fused MXFP8 gating without private fallback allocations.
    bf16_w = torch.empty((512, hidden), dtype=torch.bfloat16)
    assert not wq_b_weight_supports_fused_mxfp8(bf16_w, "cpu", hidden)
    assert not wq_b_weight_supports_fused_mxfp8(bf16_w, "cuda", hidden)
    fake_weights = SimpleNamespace(
        config=cfg,
        blocks=(
            SimpleNamespace(
                spec=SimpleNamespace(is_gdp=False),
                mixer=SimpleNamespace(indexer=SimpleNamespace(wq_b=bf16_w)),
            ),
        ),
    )
    assert decoder_indexer_q_scratch_flags(
        fake_weights, 64, 4096, activation_mode="auto", session=None, device="cpu"
    ) == (False, True)
    assert decoder_indexer_q_scratch_flags(
        fake_weights, 64, 4096, activation_mode="auto", session=None, device="cuda"
    ) == (False, True)

    # Stubbed MXFP8LinearWeight exercises all six decoder_indexer_q_scratch_flags branches on CPU.
    mx_w = MXFP8LinearWeight(weight=None, in_features=hidden, padded_in_features=hidden, out_features=512)
    assert not wq_b_weight_supports_fused_mxfp8(mx_w, "cpu", hidden)
    assert wq_b_weight_supports_fused_mxfp8(mx_w, "cuda", hidden)
    assert not wq_b_weight_supports_fused_mxfp8(mx_w, "cuda", hidden + 128)

    def _mqa_block(wq_b):
        return SimpleNamespace(
            spec=SimpleNamespace(is_gdp=False),
            mixer=SimpleNamespace(indexer=SimpleNamespace(wq_b=wq_b)),
        )

    all_mx_weights = SimpleNamespace(config=cfg, blocks=(_mqa_block(mx_w), _mqa_block(mx_w)))
    mixed_weights = SimpleNamespace(config=cfg, blocks=(_mqa_block(mx_w), _mqa_block(bf16_w)))

    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: False)
    # 1. shared_prefill_scratch (min=64, max=4096) -> fused MXFP8 only, elide BF16 q_normed.
    assert decoder_indexer_q_scratch_flags(
        all_mx_weights, 64, 4096, activation_mode="auto", session=None, device="cuda"
    ) == (True, False)
    # 2. shared_verify_scratch (min=4, max=64) -> spans A16 (< 29) and fused MXFP8 (>= 29).
    assert decoder_indexer_q_scratch_flags(
        all_mx_weights, 4, 64, activation_mode="auto", session=None, device="cuda"
    ) == (True, True)
    # 3. small-batch decode (min=1, max=16) -> A16 only, BF16 q_normed retained.
    assert decoder_indexer_q_scratch_flags(
        all_mx_weights, 1, 16, activation_mode="auto", session=None, device="cuda"
    ) == (False, True)
    # 4. native_dense_activations=True -> quantized at all batch sizes, elide BF16 q_normed.
    native_session = SimpleNamespace(native_dense_activations=True)
    assert decoder_indexer_q_scratch_flags(
        all_mx_weights, 1, 16, activation_mode="auto", session=native_session, device="cuda"
    ) == (True, False)
    # 5. mixed BF16/MXFP8 blocks -> keep both q_mx and BF16 q_normed.
    assert decoder_indexer_q_scratch_flags(
        mixed_weights, 64, 4096, activation_mode="auto", session=None, device="cuda"
    ) == (True, True)
    # 6. SM103 -> disable fused MXFP8 emission and retain BF16 q_normed.
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: True)
    assert decoder_indexer_q_scratch_flags(
        all_mx_weights, 64, 4096, activation_mode="auto", session=None, device="cuda"
    ) == (False, True)
