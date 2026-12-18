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
        return batch

    meta_dec = Mistral5Metadata.allocate(2, 2, blocks, device)
    batch_dec = _cpu_batch("decode", meta_dec)
    draft_tables = torch.full_like(inputs.page_tables, -1)
    draft_tables[0, 0] = 2

    round_op = _PreparedSpeculativeRound.__new__(_PreparedSpeculativeRound)
    round_op.ctx = SimpleNamespace(requests=requests, inputs=inputs, draft_tables=draft_tables)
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
    """PreparedSelectedAttention.CONTRACT uses semantic_version 2 after adding block scale query fields."""
    from hyperflare_recipes.components import selected_attention

    assert selected_attention.CONTRACT.semantic_version == 2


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

    from hyperflare_recipes.recipes.mistral5.mlp import _clamped_relu2_mxfp8_kernel, clamped_relu2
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
    block_cols = 1024 if width % 1024 == 0 else (512 if width % 512 == 0 else 128)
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
        scales = torch.pow(2.0, mx.scale_rows[:n_rows].to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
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
