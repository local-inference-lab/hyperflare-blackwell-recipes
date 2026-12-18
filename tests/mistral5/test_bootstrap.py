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
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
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
    world_size: int = 1,
    max_concurrency: int = 4,
    prefill_chunk: int = 2048,
):
    model_cfg = Mistral5Config.load(snapshot)
    shard = TensorParallelShard(0, world_size)
    params = replace(
        RECIPE.parameters,
        max_concurrency=max_concurrency,
        prefill_chunk=prefill_chunk,
        vision=replace(RECIPE.parameters.vision, language_model_only=not include_vision),
        speculation=RECIPE.parameters.speculation if include_mtp else None,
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

    for enabled in serving_modes(cfg.mtp, cfg.mtp_only):
        suffix = "-no-mtp" if cfg.mtp and not enabled else ""
        for cap in cfg.prefill_capacities:
            p_fields = list(base_prefill)
            if enabled:
                p_fields.append("draft_page_tables")
            if include_vision:
                p_fields.extend(("vision_token_indices", "vision_feature_slot"))
            signatures[f"prefill{cap}{suffix}"] = GraphSignature(
                "prefill", 1, cap, tuple(p_fields), speculation_enabled=enabled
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
    assert plan.world_size == world_size
    assert plan.costs.page_bytes == 411_904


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
    """Verify sample_rows >= slots, compact MTP absorb sizing, and 0-stride MTP prefill indexer table."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import _max_absorb_tokens, _sample_rows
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
    assert _max_absorb_tokens(cfg, slots) == 8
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


@pytest.mark.parametrize("max_draft_tokens", [1, 2, 3])
def test_conv_state_for_batch_matches_max_draft_tokens_cpu(monkeypatch, max_draft_tokens: int) -> None:
    """_SpeculativeContext.conv_state_for_batch binds _tail_prog for all supported draft depths (1, 2, 3)."""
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
    """PreparedSelectedAttention.CONTRACT uses semantic_version 3 with return_lse and matches b12x QSA."""
    import inspect

    from b12x.attention.qsa import compile_sparse_paged_gqa, launch_sparse_paged_gqa

    from hyperflare_recipes.components import selected_attention

    assert selected_attention.CONTRACT.semantic_version == 3
    assert "return_lse" in selected_attention.CONTRACT.query_fields
    assert "return_lse" in inspect.signature(compile_sparse_paged_gqa).parameters
    assert "output_lse" in inspect.signature(launch_sparse_paged_gqa).parameters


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


def test_preparation_config_and_recipe_dcp_planning_cpu() -> None:
    """PreparationConfig page_tokens, alignment, and RECIPE planning reflect TP1/TP2/TP4 DCP."""
    from hyperflare_recipes.parameters import ContextParallelParameters
    from hyperflare_recipes.recipes.mistral5.recipe import Mistral5Parameters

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
        parameters=Mistral5Parameters(context_parallel=ContextParallelParameters(enabled=False)),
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
