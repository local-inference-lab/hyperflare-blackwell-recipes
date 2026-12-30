# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU planning/contract tests and SM120 CUDA kernel/MTP parity tests for Mistral 5 LocalSpark."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
import triton

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.parameters import ContextParallelParameters, TieredMoeOffloadParameters
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    _TIERED_MTP_OVERLAY_SALT_MARKER,
    PreparationConfig,
    _PreparedSpeculativeRound,
    _absorb_capacities,
    _configure_tiered_moe,
    _decode_batch_capacities,
    _one_shot_all_reduce_tokens,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5 import contract
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.localspark import (
    DONOR_INDEXER_BLOCK_IDX,
    DONOR_KV_BLOCK_IDX,
    DONOR_TOPK,
    LOCALSPARK_HEAD_DIM,
    LOCALSPARK_NUM_HEADS,
    LOCALSPARK_RANK,
    MAX_LOCAL_DRAFT_DEPTH,
    GlobalKVTapWeights,
    LocalMTPPool,
    PreparedMistral5GlobalKVTap,
    _gather_donor_selected_positions_kernel,
    _local_window_mqa_bf16_kernel,
    _map_donor_phys_slots_kernel,
    _save_donor_selected_positions_kernel,
    validate_donor_blocks,
)
from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.pool import (
    PAGE_TOKENS,
    Mistral5StatePool,
    SparseMQACacheView,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    LocalSparkParameters,
    Mistral5Parameters,
    __all__ as RECIPE_ALL,
    _OVERLAY_METADATA_CACHE,
    _overlay_has_global_kv_tap,
    _overlay_has_mtp_experts,
    _overlay_sha256,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    DSAIndexerWeights,
    LatentMoEWeights,
    Mistral5WeightLoader,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    inspect_mistral5_checkpoint,
)
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from ignition import planning
from ignition.cli import parse_args
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from ignition.preparation import provenance, rebuild_manifest
from ignition.preparation.execution import GraphSignature

GIB = 1 << 30
_CANONICAL_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _canonical_mistral5_config_dict(
    *,
    pattern: str = _CANONICAL_PATTERN,
    sharing: str | None = None,
    fp8_kv_cache: bool = True,
    topk: int = DONOR_TOPK,
    dim: int = 3072,
    head_dim: int = 256,
    n_heads: int = 16,
    n_kv_heads: int = 1,
    vocab_size: int = 262144,
    num_experts: int = 512,
    num_experts_per_tok: int = 10,
    expert_hidden_dim: int = 4096,
    expert_latent_dim: int = 768,
) -> dict:
    resolved_sharing = (
        ",".join("full" if sym == "*" else "off" for sym in pattern)
        if sharing is None
        else sharing
    )
    return {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": dim * 4,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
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
            "topk": topk,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": resolved_sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": fp8_kv_cache,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": expert_hidden_dim,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent_dim,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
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
                "topk": topk,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
    }


def _write_overlay(
    path: Path,
    *,
    dim: int = 3072,
    include_gkv: bool = True,
    seed: int = 0,
    extra: dict[str, torch.Tensor] | None = None,
) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "mtp_norm.weight": torch.randn((dim,), generator=gen, dtype=torch.bfloat16),
    }
    if include_gkv:
        q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
        tensors.update(
            {
                "mtp_layers.0.global_kv_tap.in_norm.weight": torch.ones((dim,), dtype=torch.float32),
                "mtp_layers.0.global_kv_tap.q_down.weight": torch.randn((LOCALSPARK_RANK, dim), generator=gen, dtype=torch.bfloat16) * 0.02,
                "mtp_layers.0.global_kv_tap.q_norm.weight": torch.ones((LOCALSPARK_RANK,), dtype=torch.float32),
                "mtp_layers.0.global_kv_tap.q_up.weight": torch.randn((q_dim, LOCALSPARK_RANK), generator=gen, dtype=torch.bfloat16) * 0.02,
                "mtp_layers.0.global_kv_tap.attn_sink": torch.randn((LOCALSPARK_NUM_HEADS,), generator=gen, dtype=torch.float32) * 0.1,
                "mtp_layers.0.global_kv_tap.o_down.weight": torch.randn((LOCALSPARK_RANK, q_dim), generator=gen, dtype=torch.bfloat16) * 0.02,
                "mtp_layers.0.global_kv_tap.o_up.weight": torch.randn((dim, LOCALSPARK_RANK), generator=gen, dtype=torch.bfloat16) * 0.02,
            }
        )
    if extra:
        tensors.update(extra)
    save_file(tensors, str(path))
    return path


def _gpu(index: int, free_gib: int = 95) -> planning.Gpu:
    return planning.Gpu(
        index,
        "NVIDIA RTX PRO 6000 Blackwell",
        f"GPU-{index:04d}",
        96 * GIB,
        free_gib * GIB,
        (12, 0),
    )


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


# ---------------------------------------------------------------------------
# Layer 1: CPU CLI, validation, manifest, planning, and bootstrap contracts
# ---------------------------------------------------------------------------


def test_localspark_cli_parsing_validation_manifest_and_without_speculation_cpu(tmp_path: Path) -> None:
    """Verify LocalSparkParameters export, typing, CLI resolution, validation, SHA-256 manifest, and without_speculation."""
    assert "LocalSparkParameters" in RECIPE_ALL

    secret_dir = tmp_path / "secret-host-path"
    secret_dir.mkdir()
    overlay_path = _write_overlay(secret_dir / "ov_gkv.safetensors", include_gkv=True, seed=11)
    expected_sha = hashlib.sha256(overlay_path.read_bytes()).hexdigest()

    args = parse_args(
        [
            "export",
            "nemochonk-nano",
            "--no-context-parallel",
            "--mtp-overlay",
            str(overlay_path),
            "--mtp-local-window",
            "256",
        ],
        recipes=recipes(),
    )
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], command="export")
    resolved = RECIPE.parameters.resolve(args, None, "nemochonk-nano", ctx)
    assert isinstance(resolved, Mistral5Parameters)
    assert resolved.localspark.mtp_overlay == str(overlay_path)
    assert resolved.localspark.mtp_local_window == 256
    assert type(resolved.localspark.mtp_local_window) is int
    assert resolved.context_parallel.enabled is False
    resolved.validate(replace(ctx, root=resolved))

    manifest = dict((k, (s, v)) for k, s, v in resolved.manifest_parameters(ctx))
    assert "mtp_overlay" not in manifest
    assert manifest["mistral5.mtp_overlay_sha256"] == (ParameterScope.DRAFT_WEIGHT, expected_sha)
    assert manifest["mtp_local_window"] == (ParameterScope.DRAFT_WEIGHT, 256)

    repro = resolved.reproduction_args(replace(ctx, defaults=RECIPE.parameters))
    assert "--mtp-overlay" in repro
    ov_flag_idx = repro.index("--mtp-overlay")
    assert repro[ov_flag_idx + 1] == overlay_path.name
    assert "secret-host-path" not in " ".join(repro)
    assert "--mtp-local-window" in repro and "256" in repro
    status = resolved.status_parts(ctx)
    assert "MTP overlay (ov_gkv.safetensors)" in status
    assert "MTP local W=256" in status

    # rebuild_manifest.from_plan must never leak parent host directories in reproduction_args or parameters.
    gpus = (_gpu(0, 95), _gpu(1, 95))
    plan = planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, selected=(0, 1), parameters=resolved)
    manifest_doc = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True)
    repro_doc = manifest_doc["reproduction_args"]
    assert "--mtp-overlay" in repro_doc
    assert repro_doc[repro_doc.index("--mtp-overlay") + 1] == overlay_path.name
    assert "secret-host-path" not in json.dumps(manifest_doc)

    # Pure stdlib safetensors header parsing handles corrupt/empty files without importing torch/safetensors.
    empty_file = tmp_path / "empty.safetensors"
    empty_file.write_bytes(b"")
    corrupt_file = tmp_path / "corrupt.safetensors"
    corrupt_file.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00not-json-header!")
    assert _overlay_has_global_kv_tap(empty_file) is False
    assert _overlay_has_global_kv_tap(corrupt_file) is False
    assert _overlay_has_global_kv_tap(tmp_path / "missing.safetensors") is False
    assert _overlay_has_global_kv_tap(overlay_path) is True

    probe = (
        "import sys; from dataclasses import replace; from ignition import planning; "
        "from hyperflare_recipes.parameters import ContextParallelParameters; "
        "from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, LocalSparkParameters; "
        "gpus = (planning.Gpu(0, 'RTX', 'G0', 96<<30, 95<<30, (12,0)), "
        "planning.Gpu(1, 'RTX', 'G1', 96<<30, 95<<30, (12,0))); "
        f"p = replace(RECIPE.parameters, context_parallel=ContextParallelParameters(enabled=False), "
        f"localspark=LocalSparkParameters(mtp_overlay={str(overlay_path)!r}, mtp_local_window=256)); "
        "plan = planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, selected=(0, 1), parameters=p); "
        "assert plan.costs.page_bytes == 337_920; "
        "leaked = [m for m in ('torch', 'safetensors') if m in sys.modules]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", f"import site; site.main(); {probe}"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    # Only enforce the clean-import check when no sitecustomize pre-imports torch.
    if "leaked modules:" in proc.stderr:
        site_check = subprocess.run(
            [sys.executable, "-c", "import sys; print('torch' in sys.modules)"],
            capture_output=True,
            text=True,
            check=True,
        )
        if site_check.stdout.strip() == "False":
            raise AssertionError(proc.stderr)
    elif proc.returncode != 0:
        raise AssertionError(f"stdlib planning subprocess failed: {proc.stderr}")

    # without_speculation() must clear both LocalSpark fields cleanly and pass validation.
    plain = resolved.without_speculation()
    assert plain.speculation is None
    assert plain.localspark.mtp_overlay is None
    assert plain.localspark.mtp_local_window is None
    plain.validate(replace(ctx, root=plain))
    plain_manifest = {k for k, _, _ in plain.manifest_parameters(ctx)}
    assert "mistral5.mtp_overlay_sha256" not in plain_manifest
    assert "mtp_local_window" not in plain_manifest

    # Manifest and reproduction_args omit LocalSpark flags when speculation is disabled even if set directly.
    disabled_direct = replace(
        RECIPE.parameters,
        speculation=None,
        localspark=LocalSparkParameters(mtp_overlay=str(overlay_path), mtp_local_window=256),
    )
    assert disabled_direct.localspark.manifest_parameters(replace(ctx, root=disabled_direct)) == []
    assert disabled_direct.localspark.reproduction_args(replace(ctx, root=disabled_direct)) == []
    with pytest.raises(UsageError, match="--mtp-overlay requires enabled speculation"):
        disabled_direct.validate(ctx)

    # CLI rejects --no-mtp paired with --mtp-overlay or --mtp-local-window.
    for extra_flag in (["--mtp-overlay", str(overlay_path)], ["--mtp-local-window", "256"]):
        bad_args = parse_args(["export", "nemochonk-nano", "--no-mtp", *extra_flag], recipes=recipes())
        with pytest.raises(UsageError, match="--no-mtp disables speculation"):
            RECIPE.parameters.resolve(bad_args, None, "nemochonk-nano", ctx)

    # --mtp-draft-tokens 0 rejects LocalSpark flags in validate().
    zero_draft_spec = replace(RECIPE.parameters.speculation, draft_tokens=0, mtp_only=False)
    for bad_ls in (
        LocalSparkParameters(mtp_overlay=str(overlay_path)),
        LocalSparkParameters(mtp_local_window=256),
    ):
        p0 = replace(RECIPE.parameters, speculation=zero_draft_spec, localspark=bad_ls)
        with pytest.raises(UsageError, match="requires enabled speculation with positive draft depth"):
            p0.validate(ctx)

    # Missing overlay file and window < 16 fail validation.
    missing_p = replace(
        RECIPE.parameters,
        localspark=LocalSparkParameters(mtp_overlay=str(tmp_path / "does_not_exist.safetensors")),
    )
    with pytest.raises(UsageError, match="does not exist"):
        missing_p.validate(ctx)

    small_w_p = replace(RECIPE.parameters, localspark=LocalSparkParameters(mtp_local_window=15))
    with pytest.raises(UsageError, match="16"):
        small_w_p.validate(ctx)

    # GlobalKVTap fails closed on TP > 1 with DCP enabled and on Flash checkpoints.
    gkv_dcp_p = replace(RECIPE.parameters, localspark=LocalSparkParameters(mtp_overlay=str(overlay_path)))
    with pytest.raises(UsageError, match="--no-context-parallel"):
        gkv_dcp_p.validate(replace(ctx, world_size=2, root=gkv_dcp_p))
    with pytest.raises(ValueError, match="--no-context-parallel"):
        PreparationConfig(parameters=gkv_dcp_p, devices=(0, 1))

    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    gkv_flash_p = replace(
        RECIPE.parameters,
        context_parallel=ContextParallelParameters(enabled=False),
        localspark=LocalSparkParameters(mtp_overlay=str(overlay_path)),
    )
    with pytest.raises(UsageError, match="NemoChonk Nano"):
        gkv_flash_p.validate(replace(ctx, checkpoint=flash_ckpt, world_size=4, root=gkv_flash_p))

    # Control overlay (no GlobalKVTap) and --mtp-local-window alone remain valid with DCP enabled on TP2.
    ov_ctrl = _write_overlay(tmp_path / "ov_ctrl.safetensors", include_gkv=False, seed=12)
    ctrl_dcp_p = replace(
        RECIPE.parameters,
        localspark=LocalSparkParameters(mtp_overlay=str(ov_ctrl), mtp_local_window=256),
    )
    ctrl_dcp_p.validate(replace(ctx, world_size=2, root=ctrl_dcp_p))
    PreparationConfig(parameters=ctrl_dcp_p, devices=(0, 1))


def test_localspark_planning_costs_match_continuation_layout_byte_exact_cpu(tmp_path: Path) -> None:
    """Verify adjust_rank_costs and adjust_weights_bytes match continuation_layout byte-for-byte across TP1/2/4."""
    cfg = Mistral5Config.from_dict(_canonical_mistral5_config_dict())
    ov_gkv = _write_overlay(tmp_path / "gkv.safetensors", include_gkv=True, seed=1)
    ov_ctrl = _write_overlay(tmp_path / "ctrl.safetensors", include_gkv=False, seed=2)

    for ws in (1, 2, 4):
        shard = TensorParallelShard(0, ws)
        ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=ws)
        base_costs = RECIPE.costs(ws, RECIPE.parameters.speculation, RECIPE.checkpoints[0])
        base_weights = RECIPE.weights_bytes(RECIPE.checkpoints[0], ws, RECIPE.parameters)

        # Overlay with GlobalKVTap, paged MTP.
        p_gkv = replace(RECIPE.parameters, localspark=LocalSparkParameters(mtp_overlay=str(ov_gkv)))
        c_gkv = p_gkv.adjust_rank_costs(base_costs, replace(ctx, root=p_gkv))
        lay_gkv = continuation_layout(
            cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True, include_donor_indices=True
        )
        assert c_gkv.state_row_bytes == lay_gkv.row_bytes
        assert c_gkv.page_bytes == page_bytes(cfg, shard, include_mtp=True) == 411_904
        assert RECIPE.weights_bytes(RECIPE.checkpoints[0], ws, p_gkv) == base_weights + 7_353_408

        # Control overlay (zero global_kv_tap keys) adds zero donor state and zero GlobalKVTap weight bytes.
        p_ctrl = replace(RECIPE.parameters, localspark=LocalSparkParameters(mtp_overlay=str(ov_ctrl)))
        c_ctrl = p_ctrl.adjust_rank_costs(base_costs, replace(ctx, root=p_ctrl))
        lay_base = continuation_layout(
            cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True, include_donor_indices=False
        )
        assert c_ctrl.state_row_bytes == lay_base.row_bytes
        assert RECIPE.weights_bytes(RECIPE.checkpoints[0], ws, p_ctrl) == base_weights

        # Local window across W in (16, 64, 256, 512, 768) with and without GlobalKVTap.
        for window in (16, 64, 256, 512, 768):
            p_loc_gkv = replace(
                RECIPE.parameters,
                localspark=LocalSparkParameters(mtp_overlay=str(ov_gkv), mtp_local_window=window),
            )
            c_loc_gkv = p_loc_gkv.adjust_rank_costs(base_costs, replace(ctx, root=p_loc_gkv))
            lay_loc_gkv = continuation_layout(
                cfg,
                shard,
                speculative_tokens=7,
                include_mtp=True,
                mtp_trailing_pages=False,
                include_donor_indices=True,
                mtp_local_window=window,
            )
            assert c_loc_gkv.state_row_bytes == lay_loc_gkv.row_bytes
            assert c_loc_gkv.page_bytes == page_bytes(cfg, shard, include_mtp=False) == 337_920
            assert RECIPE.weights_bytes(RECIPE.checkpoints[0], ws, p_loc_gkv) == (
                base_weights + 7_353_408 - 2_494_976
            )

            p_loc_ctrl = replace(
                RECIPE.parameters,
                localspark=LocalSparkParameters(mtp_overlay=str(ov_ctrl), mtp_local_window=window),
            )
            c_loc_ctrl = p_loc_ctrl.adjust_rank_costs(base_costs, replace(ctx, root=p_loc_ctrl))
            lay_loc_ctrl = continuation_layout(
                cfg,
                shard,
                speculative_tokens=7,
                include_mtp=True,
                mtp_trailing_pages=False,
                include_donor_indices=False,
                mtp_local_window=window,
            )
            assert c_loc_ctrl.state_row_bytes == lay_loc_ctrl.row_bytes
            assert c_loc_ctrl.page_bytes == 337_920
            assert RECIPE.weights_bytes(RECIPE.checkpoints[0], ws, p_loc_ctrl) == base_weights - 2_494_976

    # End-to-end planning.plan(): local window W=256 yields strictly more KV pages than paged MTP on 2x 96 GiB.
    gpus = (_gpu(0, 95), _gpu(1, 95))
    nodcp = ContextParallelParameters(enabled=False)
    p_paged_nodcp = replace(RECIPE.parameters, context_parallel=nodcp)
    plan_paged = planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, selected=(0, 1), parameters=p_paged_nodcp)
    p_local = replace(
        RECIPE.parameters,
        context_parallel=nodcp,
        localspark=LocalSparkParameters(mtp_overlay=str(ov_gkv), mtp_local_window=256),
    )
    plan_local = planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, selected=(0, 1), parameters=p_local)
    assert plan_local.costs.page_bytes == 337_920
    assert plan_paged.costs.page_bytes == 411_904
    assert plan_local.pages > plan_paged.pages

    # Flash checkpoint with --mtp-local-window uses Flash plain page size (506,880 B) and Flash indexer savings (13,089,280 B).
    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    flash_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=4)
    flash_base_costs = RECIPE.costs(4, RECIPE.parameters.speculation, flash_ckpt)
    flash_base_weights = RECIPE.weights_bytes(flash_ckpt, 4, RECIPE.parameters)
    p_flash_loc = replace(RECIPE.parameters, localspark=LocalSparkParameters(mtp_local_window=256))
    c_flash_loc = p_flash_loc.adjust_rank_costs(flash_base_costs, replace(flash_ctx, root=p_flash_loc))
    assert c_flash_loc.page_bytes == 506_880
    assert RECIPE.weights_bytes(flash_ckpt, 4, p_flash_loc) == flash_base_weights - 13_089_280

    # pool.continuation_layout rejects mtp_local_window without include_mtp.
    with pytest.raises(ValueError, match="mtp_local_window requires include_mtp=True"):
        continuation_layout(cfg, include_mtp=False, mtp_local_window=256)


def test_localspark_oneshot_allreduce_page_capacity_and_identities_cpu(tmp_path: Path) -> None:
    """Verify W=768 TP>1 one-shot collective sizing, page_capacity, tuning cache reuse, and donor validation."""
    ov_a1 = _write_overlay(tmp_path / "a1.safetensors", include_gkv=True, seed=101)
    ov_a2 = _write_overlay(tmp_path / "a2.safetensors", include_gkv=True, seed=202)
    ov_ctrl = _write_overlay(tmp_path / "ctrl.safetensors", include_gkv=False, seed=303)

    # Windows between 512 and DMA_PREFILL_TOKENS (1024), such as W=768, route W-row MTP absorb over the one-shot channel.
    p_w768 = replace(
        RECIPE.parameters,
        max_concurrency=4,
        prefill_chunk=4096,
        localspark=LocalSparkParameters(mtp_local_window=768),
    )
    cfg_w768 = PreparationConfig(parameters=p_w768, devices=(0, 1))
    assert 768 in _absorb_capacities(cfg_w768, cfg_w768.request_capacity)
    assert _one_shot_all_reduce_tokens(cfg_w768, cfg_w768.request_capacity, uses_prefill_dma=True) >= 768

    # W=256 and W=2048 keep one-shot at 512 when DMA handles >= 1024.
    cfg_w256 = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=4,
            prefill_chunk=4096,
            localspark=LocalSparkParameters(mtp_local_window=256),
        ),
        devices=(0, 1),
    )
    assert _one_shot_all_reduce_tokens(cfg_w256, cfg_w256.request_capacity, uses_prefill_dma=True) == 512
    cfg_w2048 = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=4,
            prefill_chunk=4096,
            localspark=LocalSparkParameters(mtp_local_window=2048),
        ),
        devices=(0, 1),
    )
    assert _one_shot_all_reduce_tokens(cfg_w2048, cfg_w2048.request_capacity, uses_prefill_dma=True) == 512

    # PreparationConfig.page_capacity omits the +1 shifted draft page when mtp_local_window is set.
    cfg_paged = PreparationConfig(parameters=replace(RECIPE.parameters, max_concurrency=4), devices=(0,))
    assert cfg_paged.page_capacity == (cfg_paged.context // cfg_paged.page_tokens + 1) * 4
    assert cfg_w256.page_tokens == 2 * PAGE_TOKENS
    assert cfg_w256.page_capacity == (cfg_w256.context // cfg_w256.page_tokens) * 4

    # Preparation identities: swapping overlays with identical GlobalKVTap topology preserves tuning_identity
    # (warm 40-layer backbone cache reuse) while changing forward_namespace and server identity.
    nodcp = ContextParallelParameters(enabled=False)
    cfg_paged_nodcp = PreparationConfig(
        parameters=replace(RECIPE.parameters, max_concurrency=4, context_parallel=nodcp),
        devices=(0, 1),
    )
    cfg_a1 = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            context_parallel=nodcp,
            localspark=LocalSparkParameters(mtp_overlay=str(ov_a1)),
        ),
        devices=(0, 1),
    )
    cfg_a2 = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            context_parallel=nodcp,
            localspark=LocalSparkParameters(mtp_overlay=str(ov_a2)),
        ),
        devices=(0, 1),
    )
    cfg_ctrl = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            context_parallel=nodcp,
            localspark=LocalSparkParameters(mtp_overlay=str(ov_ctrl)),
        ),
        devices=(0, 1),
    )
    cfg_w256_nodcp = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=4,
            prefill_chunk=4096,
            context_parallel=nodcp,
            localspark=LocalSparkParameters(mtp_local_window=256),
        ),
        devices=(0, 1),
    )
    t_base, ns_base, id_base = _preparation_identities({"dim": 3072}, ["h0"], cfg_paged_nodcp, 2)
    t_a1, ns_a1, id_a1 = _preparation_identities({"dim": 3072}, ["h0"], cfg_a1, 2)
    t_a2, ns_a2, id_a2 = _preparation_identities({"dim": 3072}, ["h0"], cfg_a2, 2)
    t_ctrl, ns_ctrl, id_ctrl = _preparation_identities({"dim": 3072}, ["h0"], cfg_ctrl, 2)
    t_w256, ns_w256, id_w256 = _preparation_identities({"dim": 3072}, ["h0"], cfg_w256_nodcp, 2)

    assert "mtp_overlay_sha256" not in ns_base and "has_global_kv_tap" not in ns_base
    assert t_a1 == t_a2
    assert id_a1 != id_a2
    assert ns_a1["mtp_overlay_sha256"] != ns_a2["mtp_overlay_sha256"]
    assert ns_a1["has_global_kv_tap"] is True
    assert t_a1 != t_ctrl
    assert t_a1 != t_base
    assert t_ctrl == t_base and id_ctrl != id_base
    assert t_w256 != t_base and ns_w256["mtp_local_window"] == 256 and id_w256 != id_base

    # Speculative width-1 shape invariant: max_active=16 with draft_tokens=7 and token_capacity=16
    # yields speculative shape (16, 1) while max(decode_batch_capacities) == 8 < 16.
    cfg_b16 = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=16,
            speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=16),
        ),
        devices=(0,),
    )
    assert (16, 1) in cfg_b16.speculative_shapes
    assert max(_decode_batch_capacities(cfg_b16, cfg_b16.request_capacity)) == 8


def test_validate_donor_blocks_and_local_mtp_pool_validation_cpu() -> None:
    """Verify validate_donor_blocks and LocalMTPPool.__post_init__ reject invalid topologies and buffers."""
    cfg_ok = Mistral5Config.from_dict(_canonical_mistral5_config_dict())
    validate_donor_blocks(cfg_ok)

    # Block 22 not sparse_mqa (replace block 22 '*' with 'M' and adjust sharing).
    b22_pos = cfg_ok.blocks[DONOR_KV_BLOCK_IDX].mixer_sublayer_idx
    bad_pat = list(_CANONICAL_PATTERN)
    bad_pat[b22_pos] = "M"
    with pytest.raises(ValueError, match="donor KV block 22"):
        validate_donor_blocks(Mistral5Config.from_dict(_canonical_mistral5_config_dict(pattern="".join(bad_pat))))

    # Block 36 without indexer (dsa.sharing="shared" on sublayer 64).
    b36_pos = cfg_ok.blocks[DONOR_INDEXER_BLOCK_IDX].mixer_sublayer_idx
    sharing_list = ["full" if sym == "*" else "off" for sym in _CANONICAL_PATTERN]
    sharing_list[b36_pos] = "shared"
    with pytest.raises(ValueError, match="has_indexer=True"):
        validate_donor_blocks(
            Mistral5Config.from_dict(_canonical_mistral5_config_dict(sharing=",".join(sharing_list)))
        )

    # Trailing sparse_mqa block after Block 36 breaks shared selected_positions invariant.
    extra_pat = _CANONICAL_PATTERN[:-2] + "*-"
    with pytest.raises(ValueError, match="final sparse_mqa block"):
        validate_donor_blocks(Mistral5Config.from_dict(_canonical_mistral5_config_dict(pattern=extra_pat)))

    # Non-FP8 KV cache, wrong topk, or sequential (non-shortcut) MTP.
    with pytest.raises(ValueError, match="fp8_kv_cache=True"):
        validate_donor_blocks(Mistral5Config.from_dict(_canonical_mistral5_config_dict(fp8_kv_cache=False)))
    with pytest.raises(ValueError, match=f"dsa.topk={DONOR_TOPK}"):
        validate_donor_blocks(Mistral5Config.from_dict(_canonical_mistral5_config_dict(topk=1024)))
    seq_dict = _canonical_mistral5_config_dict()
    seq_dict["mtp"]["shortcut_moe"] = False
    with pytest.raises(ValueError, match="shortcut_moe=True"):
        validate_donor_blocks(Mistral5Config.from_dict(seq_dict))

    # LocalMTPPool validation checks.
    k = torch.zeros((4, 32, LOCALSPARK_HEAD_DIM), dtype=torch.bfloat16)
    v = torch.zeros((4, 32, LOCALSPARK_HEAD_DIM), dtype=torch.bfloat16)
    pool = LocalMTPPool(k, v, window_size=32)
    assert pool.num_slots == 4 and pool.head_dim == LOCALSPARK_HEAD_DIM

    with pytest.raises(ValueError, match="positive integer"):
        LocalMTPPool(k, v, window_size=0)
    with pytest.raises(ValueError, match="window dimension"):
        LocalMTPPool(k, v, window_size=16)
    with pytest.raises(ValueError, match="bfloat16"):
        LocalMTPPool(k.float(), v.float(), window_size=32)
    with pytest.raises(ValueError, match="matching K/V strides"):
        big = torch.zeros((4, 64, LOCALSPARK_HEAD_DIM), dtype=torch.bfloat16)
        LocalMTPPool(k, big[:, :32, :], window_size=32)
    with pytest.raises(ValueError, match="head_dim=256"):
        bad_d = torch.zeros((4, 32, 128), dtype=torch.bfloat16)
        LocalMTPPool(bad_d, bad_d.clone(), window_size=32)


def test_localspark_contract_codec_layout_and_pool_snapshot_restore_cpu() -> None:
    """Verify contract.prepare(draft_lag=1) codec_layout without draft_page_tables and pool snapshot/restore."""
    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*E",
            dim=512,
            head_dim=256,
            n_heads=16,
            vocab_size=256,
            num_experts=4,
            num_experts_per_tok=2,
            expert_hidden_dim=128,
            expert_latent_dim=64,
        )
    )
    shard = TensorParallelShard(0, 1)
    window = 32
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=8,
        device="cpu",
        shard=shard,
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=False,
        include_donor_indices=True,
        mtp_local_window=window,
    )
    assert pool.include_mtp_pages is False
    assert pool.has_local_mtp is True
    assert pool.include_donor_indices is True
    assert pool.mtp_local_window == window
    assert not any(name.startswith("mtp.") for name in pool.pages)

    slots = 4
    blocks = 8
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(64, dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "sampling_grammar_mask": torch.full((slots, 8), -1, dtype=torch.int32),
        "state_pool": pool.backing,
        "memory_capacity": pool.memory_capacity,
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
    }
    for name, plane in pool.pages.items():
        buffers[f"cache.{name}"] = plane

    signatures = {
        "prefill64": GraphSignature(
            "prefill",
            1,
            64,
            (
                "request_state_rows",
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "page_tables",
                "sample_enabled",
                "sampling_grammar_mask",
            ),
            speculation_enabled=True,
        ),
        "speculative4x4": GraphSignature(
            "speculative",
            4,
            4,
            (
                "request_state_rows",
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "page_tables",
                "sample_enabled",
                "sampling_grammar_mask",
            ),
            speculation_enabled=True,
        ),
    }
    model_contract = contract.prepare(
        signatures,
        buffers,
        pool,
        draft_lag=1,
        include_vision=False,
        page_tokens=PAGE_TOKENS,
    )
    assert model_contract["cache"]["page_tables"] == [{"buffer": "page_tables", "page_offset": 0}]
    graphs_by_name = {g["graph"]: g for g in model_contract["graphs"]}
    assert graphs_by_name["speculative4x4"]["draft_cursor"]["lag_tokens"] == 1
    assert graphs_by_name["prefill64"]["draft_cursor"] is None

    codec_fields = model_contract["cache"]["codec_layout"]["fields"]
    state_by_offset = {f["offset"]: f for f in codec_fields if f["buffer"] == "state_pool"}
    for reg_name, exp_enc in (
        ("local_mtp_k", int(contract.c.CodecEncoding.BFLOAT16)),
        ("local_mtp_v", int(contract.c.CodecEncoding.BFLOAT16)),
        ("donor_selected_positions", int(contract.c.CodecEncoding.BYTES)),
    ):
        reg = pool.layout.region(reg_name)
        assert state_by_offset[reg.offset]["length"] == reg.nbytes
        assert state_by_offset[reg.offset]["encoding"] == exp_enc
    assert not any(f["buffer"].startswith("cache.mtp.") for f in codec_fields)

    # Snapshot and restore preserve local_mtp_k/v and donor_selected_positions atomically without draft_page_tables.
    lk, lv = pool.local_mtp_kv()
    donor_pos = pool.donor_selected_positions
    gen = torch.Generator(device="cpu").manual_seed(77)
    ref_k = torch.randn((window, LOCALSPARK_HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    ref_v = torch.randn((window, LOCALSPARK_HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    ref_donor = torch.randint(-1, 512, (DONOR_TOPK,), generator=gen, dtype=torch.int32)
    lk[1].copy_(ref_k)
    lv[1].copy_(ref_v)
    donor_pos[1].copy_(ref_donor)

    pt = torch.zeros((1, blocks), dtype=torch.int32)
    pt[0, 0] = 3
    pool.snapshot_slots([1], [2], page_tables=pt, consumed_tokens=[17], draft_page_tables=None)
    assert torch.equal(lk[2], ref_k)
    assert torch.equal(lv[2], ref_v)
    assert torch.equal(donor_pos[2], ref_donor)

    lk[1].fill_(0.0)
    lv[1].fill_(0.0)
    donor_pos[1].fill_(-1)
    pool.restore_slots([2], [1], page_tables=pt, consumed_tokens=[17], draft_page_tables=None)
    assert torch.equal(lk[1], ref_k)
    assert torch.equal(lv[1], ref_v)
    assert torch.equal(donor_pos[1], ref_donor)


def test_overlay_stat_cache_hit_and_invalidation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unified overlay stat cache reads headers once, lazily hashes SHA-256, and invalidates on change."""
    import hyperflare_recipes.recipes.mistral5.recipe as recipe_mod

    _OVERLAY_METADATA_CACHE.clear()

    ov_path = _write_overlay(tmp_path / "cached_ov.safetensors", dim=64, include_gkv=False, seed=3)
    expected_sha_1 = hashlib.sha256(ov_path.read_bytes()).hexdigest()

    header_calls = 0
    real_read_header = recipe_mod._read_safetensors_header

    def _counting_read_header(*args, **kwargs):
        nonlocal header_calls
        header_calls += 1
        return real_read_header(*args, **kwargs)

    digest_calls = 0
    real_file_digest = hashlib.file_digest

    def _counting_file_digest(*args, **kwargs):
        nonlocal digest_calls
        digest_calls += 1
        return real_file_digest(*args, **kwargs)

    monkeypatch.setattr(recipe_mod, "_read_safetensors_header", _counting_read_header)
    monkeypatch.setattr(hashlib, "file_digest", _counting_file_digest)

    # First header probe reads the safetensors header once for both GlobalKVTap and MTP-expert flags.
    assert _overlay_has_global_kv_tap(ov_path) is False
    assert _overlay_has_mtp_experts(ov_path) is False
    assert header_calls == 1
    assert digest_calls == 0

    assert _overlay_sha256(ov_path) == expected_sha_1
    assert header_calls == 1
    assert digest_calls == 1

    # Second calls on unchanged file hit the single stat cache without re-reading or re-hashing.
    assert _overlay_has_global_kv_tap(ov_path) is False
    assert _overlay_has_mtp_experts(ov_path) is False
    assert _overlay_sha256(ov_path) == expected_sha_1
    assert header_calls == 1
    assert digest_calls == 1

    # Overwriting the file with GlobalKVTap and routed MTP expert keys invalidates the stat cache entry.
    _write_overlay(
        ov_path,
        dim=64,
        include_gkv=True,
        seed=4,
        extra={"mtp_layers.0.experts.0.w1.weight": torch.zeros((4, 4), dtype=torch.uint8)},
    )
    st = ov_path.stat()
    os.utime(ov_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    expected_sha_2 = hashlib.sha256(ov_path.read_bytes()).hexdigest()
    assert expected_sha_2 != expected_sha_1

    assert _overlay_has_global_kv_tap(ov_path) is True
    assert _overlay_has_mtp_experts(ov_path) is True
    assert header_calls == 2
    assert _overlay_sha256(ov_path) == expected_sha_2
    assert digest_calls == 2

    # Repeated calls after update hit the updated cache entry.
    assert _overlay_has_global_kv_tap(ov_path) is True
    assert _overlay_has_mtp_experts(ov_path) is True
    assert _overlay_sha256(ov_path) == expected_sha_2
    assert header_calls == 2
    assert digest_calls == 2

    # Missing or corrupt files return False without raising.
    empty_file = tmp_path / "empty_experts.safetensors"
    empty_file.write_bytes(b"")
    assert _overlay_has_mtp_experts(empty_file) is False
    assert _overlay_has_mtp_experts(tmp_path / "missing_experts.safetensors") is False


def test_tiered_moe_offload_mtp_overlay_extent_isolation_and_explicit_dir_guards_cpu(
    tmp_path: Path,
) -> None:
    """Verify tiered MoE checkpoint_key isolation for MTP expert overlays and fail-closed explicit extents_dir guards."""
    dim = 64
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    cfg_dict = _canonical_mistral5_config_dict(
        pattern="M*E",
        dim=dim,
        head_dim=256,
        n_heads=16,
        vocab_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=64,
    )
    (snap_dir / "params.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(
        {
            "tok_embeddings.weight": torch.randn((256, dim), dtype=torch.bfloat16),
            "mtp_norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
        },
        str(snap_dir / "consolidated.safetensors"),
    )
    manifest = inspect_mistral5_checkpoint(snap_dir)

    ov_dense_gkv = _write_overlay(tmp_path / "ov_dense_gkv.safetensors", dim=dim, include_gkv=True, seed=31)
    ov_experts_a = _write_overlay(
        tmp_path / "ov_experts_a.safetensors",
        dim=dim,
        include_gkv=False,
        seed=32,
        extra={
            "mtp_layers.0.experts.0.w1.weight": torch.full((128, 32), 1, dtype=torch.uint8),
            "mtp_layers.0.experts.0.w1.weight_scale": torch.full((128, 2), 127, dtype=torch.uint8),
        },
    )
    ov_experts_b = _write_overlay(
        tmp_path / "ov_experts_b.safetensors",
        dim=dim,
        include_gkv=False,
        seed=33,
        extra={
            "mtp_layers.0.experts.0.w1.weight": torch.full((128, 32), 2, dtype=torch.uint8),
            "mtp_layers.0.experts.0.w1.weight_scale": torch.full((128, 2), 127, dtype=torch.uint8),
        },
    )
    assert _overlay_has_mtp_experts(ov_dense_gkv) is False
    assert _overlay_has_mtp_experts(ov_experts_a) is True
    assert _overlay_has_mtp_experts(ov_experts_b) is True

    kernel_cache = tmp_path / "kernel_cache"

    def _cfg(
        *,
        overlay: Path | None,
        extents_dir: Path | None = None,
        world_size: int = 1,
    ) -> PreparationConfig:
        offload = TieredMoeOffloadParameters(
            enabled=True,
            predictor_mode="none",
            extents_dir=None if extents_dir is None else str(extents_dir),
        )
        params = replace(
            RECIPE.parameters,
            context_parallel=ContextParallelParameters(enabled=False),
            tiered_moe_offload=offload,
            localspark=LocalSparkParameters(mtp_overlay=None if overlay is None else str(overlay)),
        )
        return PreparationConfig(
            parameters=params,
            devices=tuple(range(world_size)),
            kernel_cache=kernel_cache,
        )

    shard1 = TensorParallelShard(0, 1)
    t_base = _configure_tiered_moe(_cfg(overlay=None), manifest, shard=shard1, group=None, is_low_vram_discrete=False)
    t_dense = _configure_tiered_moe(
        _cfg(overlay=ov_dense_gkv), manifest, shard=shard1, group=None, is_low_vram_discrete=False
    )
    t_exp_a = _configure_tiered_moe(
        _cfg(overlay=ov_experts_a), manifest, shard=shard1, group=None, is_low_vram_discrete=False
    )
    t_exp_b = _configure_tiered_moe(
        _cfg(overlay=ov_experts_b), manifest, shard=shard1, group=None, is_low_vram_discrete=False
    )
    try:
        assert t_base.config is not None and t_dense.config is not None
        assert t_exp_a.config is not None and t_exp_b.config is not None
        # Dense/GlobalKVTap-only overlay reuses the base checkpoint_key and default extents_dir.
        assert t_dense.config.checkpoint_key == t_base.config.checkpoint_key
        assert t_dense.config.extents_dir == t_base.config.extents_dir
        assert not (t_base.config.extents_dir / _TIERED_MTP_OVERLAY_SALT_MARKER).exists()
        # Overlays containing mtp_layers.0.experts.* get isolated checkpoint_key and default extents_dir.
        assert t_exp_a.config.checkpoint_key != t_base.config.checkpoint_key
        assert t_exp_a.config.extents_dir != t_base.config.extents_dir
        assert t_exp_b.config.checkpoint_key != t_base.config.checkpoint_key
        assert t_exp_b.config.checkpoint_key != t_exp_a.config.checkpoint_key
        assert t_exp_b.config.extents_dir != t_exp_a.config.extents_dir
    finally:
        for att in (t_base, t_dense, t_exp_a, t_exp_b):
            att.close()

    # Scenario (a): existing base explicit --offload-extents-dir allows dense-only reuse but rejects expert overlay.
    base_ext_dir = tmp_path / "explicit_base"
    t_eb = _configure_tiered_moe(
        _cfg(overlay=None, extents_dir=base_ext_dir), manifest, shard=shard1, group=None, is_low_vram_discrete=False
    )
    t_eb.close()
    (base_ext_dir / "extents_manifest.json").write_text("{}", encoding="utf-8")
    (base_ext_dir / "seg_000.bin").write_bytes(b"\x00" * 16)

    t_eb_dense = _configure_tiered_moe(
        _cfg(overlay=ov_dense_gkv, extents_dir=base_ext_dir),
        manifest,
        shard=shard1,
        group=None,
        is_low_vram_discrete=False,
    )
    t_eb_dense.close()

    with pytest.raises(ValueError, match="--offload-extents-dir"):
        _configure_tiered_moe(
            _cfg(overlay=ov_experts_a, extents_dir=base_ext_dir),
            manifest,
            shard=shard1,
            group=None,
            is_low_vram_discrete=False,
        )

    # Scenario (b): existing expert-overlaid explicit --offload-extents-dir allows same overlay,
    # and rejects a different expert overlay, a dense-only overlay, or no overlay.
    ov_ext_dir = tmp_path / "explicit_ov_a"
    t_ea = _configure_tiered_moe(
        _cfg(overlay=ov_experts_a, extents_dir=ov_ext_dir),
        manifest,
        shard=shard1,
        group=None,
        is_low_vram_discrete=False,
    )
    t_ea.close()
    assert (ov_ext_dir / _TIERED_MTP_OVERLAY_SALT_MARKER).is_file()
    (ov_ext_dir / "extents_manifest.json").write_text("{}", encoding="utf-8")
    (ov_ext_dir / "seg_000.bin").write_bytes(b"\x00" * 16)

    # Same expert overlay reuses cleanly.
    t_ea_reuse = _configure_tiered_moe(
        _cfg(overlay=ov_experts_a, extents_dir=ov_ext_dir),
        manifest,
        shard=shard1,
        group=None,
        is_low_vram_discrete=False,
    )
    t_ea_reuse.close()

    # Different expert overlay, dense-only overlay, and base export all fail closed.
    for mismatched in (ov_experts_b, ov_dense_gkv, None):
        with pytest.raises(ValueError, match="--offload-extents-dir"):
            _configure_tiered_moe(
                _cfg(overlay=mismatched, extents_dir=ov_ext_dir),
                manifest,
                shard=shard1,
                group=None,
                is_low_vram_discrete=False,
            )

    # Aborted pre-ingest directory (marker present with zero extent files) resets cleanly.
    aborted_dir = tmp_path / "explicit_aborted"
    t_ab = _configure_tiered_moe(
        _cfg(overlay=ov_experts_a, extents_dir=aborted_dir),
        manifest,
        shard=shard1,
        group=None,
        is_low_vram_discrete=False,
    )
    t_ab.close()
    t_ab_retry = _configure_tiered_moe(
        _cfg(overlay=ov_experts_b, extents_dir=aborted_dir),
        manifest,
        shard=shard1,
        group=None,
        is_low_vram_discrete=False,
    )
    t_ab_retry.close()

    # Multi-rank explicit --offload-extents-dir enforces the guard on the per-rank tp{W}_rank{r} directory.
    tp2_dir = tmp_path / "explicit_tp2"
    shard_tp2_r0 = TensorParallelShard(0, 2)
    t_tp2 = _configure_tiered_moe(
        _cfg(overlay=None, extents_dir=tp2_dir, world_size=2),
        manifest,
        shard=shard_tp2_r0,
        group=None,
        is_low_vram_discrete=False,
    )
    assert t_tp2.config is not None
    rank0_dir = t_tp2.config.extents_dir
    assert rank0_dir == tp2_dir / "tp2_rank0"
    t_tp2.close()
    (rank0_dir / "extents_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="--offload-extents-dir"):
        _configure_tiered_moe(
            _cfg(overlay=ov_experts_a, extents_dir=tp2_dir, world_size=2),
            manifest,
            shard=shard_tp2_r0,
            group=None,
            is_low_vram_discrete=False,
        )


def test_global_kv_tap_prepare_round_slots_shape_validation_cpu() -> None:
    """Verify static shape validation for PreparedMistral5GlobalKVTap.prepare_round_slots without host syncs."""
    rows, max_pages, k_sel = 4, 8, DONOR_TOPK
    ok_sel = torch.full((rows, k_sel), -1, dtype=torch.int32)
    ok_pt = torch.full((rows, max_pages), -1, dtype=torch.int32)
    ok_clens = torch.zeros((rows,), dtype=torch.int32)

    PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
        ok_sel, ok_pt, ok_clens, rows=rows, max_pages=max_pages, k_sel=k_sel
    )
    # Extra rows in target_page_tables and committed_lens are permitted (kernel indexes 0..rows-1).
    PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
        ok_sel,
        torch.full((rows + 2, max_pages), -1, dtype=torch.int32),
        torch.zeros((rows + 2,), dtype=torch.int32),
        rows=rows,
        max_pages=max_pages,
        k_sel=k_sel,
    )

    with pytest.raises(ValueError, match="max_pages"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, torch.full((rows, max_pages - 1), -1, dtype=torch.int32), ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="max_pages"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, torch.full((rows, max_pages + 1), -1, dtype=torch.int32), ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="row count"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, torch.full((rows - 1, max_pages), -1, dtype=torch.int32), ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="2D"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, torch.full((rows * max_pages,), -1, dtype=torch.int32), ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="donor_selected_positions"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            torch.full((rows, k_sel // 2), -1, dtype=torch.int32), ok_pt, ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="donor_selected_positions"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            torch.full((rows - 1, k_sel), -1, dtype=torch.int32), ok_pt, ok_clens,
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="committed_lens"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, ok_pt, torch.zeros((rows - 1,), dtype=torch.int32),
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="committed_lens"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel, ok_pt, torch.zeros((rows, 1), dtype=torch.int32),
            rows=rows, max_pages=max_pages, k_sel=k_sel,
        )
    # Non-unit inner-dimension strides violate _map_donor_phys_slots_kernel indexing.
    with pytest.raises(ValueError, match="stride"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            torch.full((rows, k_sel * 2), -1, dtype=torch.int32)[:, ::2],
            ok_pt,
            ok_clens,
            rows=rows,
            max_pages=max_pages,
            k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="stride"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel,
            torch.full((max_pages, rows), -1, dtype=torch.int32).t(),
            ok_clens,
            rows=rows,
            max_pages=max_pages,
            k_sel=k_sel,
        )
    with pytest.raises(ValueError, match="stride"):
        PreparedMistral5GlobalKVTap._validate_round_slot_inputs(
            ok_sel,
            ok_pt,
            torch.zeros((rows * 2,), dtype=torch.int32)[::2],
            rows=rows,
            max_pages=max_pages,
            k_sel=k_sel,
        )


def test_decoder_scratch_dedicated_selected_positions_disjoint_from_overlay_slab_cpu() -> None:
    """Verify dedicated_selected_positions isolates selected_positions from DecoderScratch.overlay_slab."""
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch

    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*EM-",
            dim=256,
            head_dim=256,
            n_heads=16,
            vocab_size=256,
            num_experts=4,
            num_experts_per_tok=2,
            expert_hidden_dim=128,
            expert_latent_dim=64,
            topk=DONOR_TOPK,
        )
    )
    cfg = replace(
        cfg,
        gdp=replace(cfg.gdp, n_qk_heads=4, n_v_heads=4, qk_head_dim=128, v_head_dim=64),
    )

    # Default allocation preserves overlay_slab reuse for non-GlobalKVTap runs.
    default_scratch = DecoderScratch.allocate(
        8, cfg, "cpu", world_size=1, compute_logits=False, allocate_mxfp8=False
    )
    assert default_scratch.overlay_slab is not None
    assert default_scratch.sparse_mqa.indexer is not None
    d_slab_start = default_scratch.overlay_slab.data_ptr()
    d_slab_end = d_slab_start + default_scratch.overlay_slab.nbytes
    d_sel = default_scratch.sparse_mqa.indexer.selected_positions
    d_sel_start = d_sel.data_ptr()
    d_sel_end = d_sel_start + d_sel.numel() * d_sel.element_size()
    assert d_slab_start <= d_sel_start < d_sel_end <= d_slab_end

    # Opt-in dedicated_selected_positions isolates selected_positions across TP1/TP2 and prefix views.
    for world_size in (1, 2):
        for tokens in (1, 8, 64, 256):
            scratch = DecoderScratch.allocate(
                tokens,
                cfg,
                "cpu",
                world_size=world_size,
                compute_logits=False,
                allocate_mxfp8=False,
                dedicated_selected_positions=True,
            )
            assert scratch.overlay_slab is not None
            idx_sc = scratch.sparse_mqa.indexer
            assert idx_sc is not None
            slab_start = scratch.overlay_slab.data_ptr()
            slab_end = slab_start + scratch.overlay_slab.nbytes

            # Non-persisted indexer buffers stay inside overlay_slab (256B aligned).
            for name, buf in (
                ("q_normed", idx_sc.q_normed),
                ("q_raw", idx_sc.q_raw),
                ("kw_raw", idx_sc.kw_raw),
                ("q_fp8", idx_sc.q_fp8),
                ("query_weights", idx_sc.query_weights),
            ):
                s = buf.data_ptr()
                e = s + buf.numel() * buf.element_size()
                assert slab_start <= s < e <= slab_end, f"indexer.{name} not inside overlay_slab"
                assert (s - slab_start) % 256 == 0, f"indexer.{name} not 256B aligned"

            sel = idx_sc.selected_positions
            sel_start = sel.data_ptr()
            sel_end = sel_start + sel.numel() * sel.element_size()
            assert sel_end <= slab_start or sel_start >= slab_end, (
                "selected_positions must not alias DecoderScratch.overlay_slab when dedicated_selected_positions=True"
            )

            sentinel = torch.arange(sel.numel(), dtype=torch.int32).view_as(sel)
            sel.copy_(sentinel)
            # Poison every byte of overlay_slab (simulating trailing GDP / dense-FFN writes).
            scratch.overlay_slab.fill_(0xFF)
            assert torch.equal(sel, sentinel)

            if tokens >= 8:
                sliced = scratch.rows(4)
                assert sliced.sparse_mqa.indexer is not None
                assert torch.equal(sliced.sparse_mqa.indexer.selected_positions, sentinel[:4])


def test_weight_loader_overlay_validation_copy_and_passthrough_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify strict overlay key whitelist, non-floating GKV rejection, CPU-cast overlay _copy, and passthrough."""
    from contextlib import ExitStack

    dim = 64
    snap_dir = tmp_path / "cpu_snap"
    snap_dir.mkdir()
    cfg_dict = _canonical_mistral5_config_dict(
        pattern="M*E",
        dim=dim,
        head_dim=256,
        n_heads=16,
        vocab_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=64,
    )
    (snap_dir / "params.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    base_tensors = {
        "tok_embeddings.weight": torch.randn((256, dim), dtype=torch.bfloat16),
        "mtp_norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
        "mtp_linear.weight": torch.randn((dim, 2 * dim), dtype=torch.bfloat16),
        "mtp_linear.qscale_weight": torch.ones((dim, (2 * dim) // 32), dtype=torch.float32),
        "mtp_layers.0.attention.indexer.wq_b.weight": torch.randn((512, dim), dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(snap_dir / "consolidated.safetensors"))
    manifest = inspect_mistral5_checkpoint(snap_dir)

    class _FakeCpuSession:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, ...], torch.dtype, str]] = []
            self.payload_bytes = 0

        def __call__(self, destination: torch.Tensor, source: torch.Tensor) -> bool:
            self.calls.append((tuple(source.shape), source.dtype, source.device.type))
            if source.device.type != "meta":
                destination.copy_(source.to(dtype=destination.dtype))
            else:
                destination.zero_()
            return True

        def flush(self) -> None:
            return None

    sessions: list[_FakeCpuSession] = []

    _st_dtypes = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F16": torch.float16,
        "U8": torch.uint8,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }

    def _cpu_enter(self):
        if self._stack is not None:
            raise RuntimeError("weight loader context is already open")
        self.device = torch.device("cpu")
        self._stack = ExitStack()
        fake = _FakeCpuSession()
        sessions.append(fake)
        self._session = fake
        selected = self._selected_names()
        self._sources = {
            name: torch.empty(
                self.manifest.tensors[name].shape,
                dtype=_st_dtypes[self.manifest.tensors[name].dtype],
                device="meta",
            )
            for name in selected
        }
        return self

    def _cpu_exit(self, *exc):
        if self._stack is not None:
            self._stack.close()
        self._stack = None
        self._session = None
        self._sources = {}
        return False

    monkeypatch.setattr(DirectWeightLoader, "__enter__", _cpu_enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", _cpu_exit)

    # 1. Misspelled mtp_* key and misspelled global_kv_tap key are rejected in __enter__.
    for fname, bad_key in (
        ("typo_mtp.safetensors", "mtp_layers.0.attention.wq.weigh"),
        ("typo_gkv.safetensors", "mtp_layers.0.global_kv_tap.attn_sinks"),
        ("wrong_layer_gkv.safetensors", "mtp_layers.1.global_kv_tap.in_norm.weight"),
    ):
        ov_bad = tmp_path / fname
        save_file({bad_key: torch.ones((dim,), dtype=torch.bfloat16)}, str(ov_bad))
        with pytest.raises(ValueError, match="unrecognized MTP keys"):
            with Mistral5WeightLoader(manifest, "cpu", prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_bad):
                pass

    # 2. Full-MTP overlay including checkpoint indexer weights loads cleanly and skips materializing
    #    indexer tensors when load_mtp_indexer=False, while updating progress byte accounting.
    ov_with_idx = tmp_path / "full_mtp_with_indexer.safetensors"
    save_file(
        {
            "mtp_norm.weight": torch.full((dim,), 2.0, dtype=torch.bfloat16),
            "mtp_layers.0.attention.indexer.wq_b.weight": torch.zeros((512, dim), dtype=torch.bfloat16),
        },
        str(ov_with_idx),
    )

    class _FakeDisplay:
        def __init__(self) -> None:
            self.updates: list[int] = []

        def update(self, selected_bytes: int) -> None:
            self.updates.append(int(selected_bytes))

    with Mistral5WeightLoader(
        manifest,
        "cpu",
        prefixes=("tok_embeddings.", "mtp_"),
        mtp_overlay=ov_with_idx,
        load_mtp_indexer=False,
    ) as loader:
        assert "mtp_norm.weight" in loader._overlay_keys
        assert "mtp_layers.0.attention.indexer.wq_b.weight" not in loader._overlay_keys
        display = _FakeDisplay()
        loader._display = display
        loaded_norm = loader.load_tensor("mtp_norm.weight", temporary=True)
        assert torch.equal(loaded_norm, torch.full((dim,), 2.0, dtype=torch.bfloat16))
        assert sessions[-1].calls == []  # handled by overlay _copy, not DirectWeightSession
        expected_norm_bytes = loaded_norm.numel() * loaded_norm.element_size()
        assert display.updates == [expected_norm_bytes]
        sessions[-1].payload_bytes = 4096
        _ = loader.load_tensor("tok_embeddings.weight", temporary=True)
        assert display.updates[-1] == 4096 + expected_norm_bytes

    # 3. Non-floating-point GlobalKVTap tensor (int32 and bool) rejected in load_global_kv_tap.
    for bad_dtype, bad_val in ((torch.int32, 1), (torch.bool, True)):
        ov_bad_dtype = _write_overlay(
            tmp_path / f"gkv_bad_{bad_dtype}.safetensors".replace("torch.", ""),
            dim=dim,
            include_gkv=True,
            extra={"mtp_layers.0.global_kv_tap.attn_sink": torch.full((LOCALSPARK_NUM_HEADS,), bad_val, dtype=bad_dtype)},
        )
        with Mistral5WeightLoader(
            manifest, "cpu", prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_bad_dtype
        ) as loader:
            with pytest.raises(ValueError, match="expected floating-point tensor"):
                loader.load_global_kv_tap(temporary=True)

    # 4. Unexpected extra key under mtp_layers.0.global_kv_tap.* rejected directly by load_global_kv_tap.
    ov_gkv = _write_overlay(tmp_path / "gkv_valid.safetensors", dim=dim, include_gkv=True, seed=21)
    with Mistral5WeightLoader(manifest, "cpu", prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_gkv) as loader:
        loader._sources["mtp_layers.0.global_kv_tap.extra_weight"] = torch.zeros((dim,), dtype=torch.float32)
        with pytest.raises(ValueError, match="Unexpected GlobalKVTap keys"):
            loader.load_global_kv_tap(temporary=True)

    # 5. Overlay _copy handles matching dtype, CPU cast on mismatched dtype, and sliced views without
    #    calling super()._copy, while non-overlay tensors pass straight through to super()._copy.
    ov_mixed = _write_overlay(
        tmp_path / "gkv_mixed_dtype.safetensors",
        dim=dim,
        include_gkv=True,
        seed=22,
        extra={
            # Store in_norm as BF16 to exercise CPU cast -> FP32 in load_global_kv_tap / _copy.
            "mtp_layers.0.global_kv_tap.in_norm.weight": torch.full((dim,), 1.5, dtype=torch.bfloat16),
            "mtp_linear.weight": torch.full((dim, 2 * dim), 3.0, dtype=torch.bfloat16),
            "mtp_linear.qscale_weight": torch.ones((dim, (2 * dim) // 32), dtype=torch.float32),
        },
    )
    with Mistral5WeightLoader(manifest, "cpu", prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_mixed) as loader:
        sess = sessions[-1]
        # Non-overlay base tensor delegates to super()._copy (_FakeCpuSession).
        emb = loader.load_tensor("tok_embeddings.weight", temporary=True)
        assert len(sess.calls) == 1 and sess.calls[0][2] == "meta"
        assert provenance.lookup(emb) is not None

        # Non-overlay CPU tensor (not registered in _overlay_storage_ptrs) also passes through to super()._copy.
        external_cpu = torch.full((4,), 7.0, dtype=torch.float32)
        external_dst = torch.empty((4,), dtype=torch.float32)
        loader._copy(external_dst, external_cpu)
        assert len(sess.calls) == 2 and sess.calls[1][2] == "cpu"
        assert torch.equal(external_dst, external_cpu)

        # Overlay sliced view copies directly via overlay branch without calling super()._copy.
        sliced_dst = torch.empty((8, 16), dtype=torch.bfloat16)
        loader._copy(sliced_dst, loader._sources["mtp_linear.weight"][:8, :16])
        assert len(sess.calls) == 2
        assert torch.equal(sliced_dst, torch.full((8, 16), 3.0, dtype=torch.bfloat16))

        # load_global_kv_tap loads via load_tensor directly, casting BF16 in_norm -> FP32 on CPU and omitting provenance.
        gkv_w = loader.load_global_kv_tap(temporary=True)
        assert len(sess.calls) == 2
        assert gkv_w is not None
        assert gkv_w.in_norm.dtype == torch.float32 and torch.equal(gkv_w.in_norm, torch.full((dim,), 1.5))
        assert gkv_w.q_down.dtype == torch.bfloat16
        assert gkv_w.attn_sink.dtype == torch.float32
        assert provenance.lookup(gkv_w.in_norm) is None
        assert provenance.lookup(gkv_w.o_up) is None

    # 6. With no overlay loaded (_overlay_keys empty), _copy unconditionally passes through to super()._copy.
    with Mistral5WeightLoader(manifest, "cpu", prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=None) as loader:
        sess = sessions[-1]
        plain_cpu = torch.full((4,), 5.0, dtype=torch.float32)
        plain_dst = torch.empty((4,), dtype=torch.float32)
        loader._copy(plain_dst, plain_cpu)
        assert len(sess.calls) == 1 and sess.calls[0][2] == "cpu"
        assert torch.equal(plain_dst, plain_cpu)


# ---------------------------------------------------------------------------
# Layer 2: SM120 CUDA kernel, GlobalKVTap, weight overlay, and MTP tests
# ---------------------------------------------------------------------------


def _ref_local_window_mqa(
    q: torch.Tensor,          # [B, H, 256] bf16
    local_k: torch.Tensor,    # [S, W, 256] bf16
    local_v: torch.Tensor,    # [S, W, 256] bf16
    draft_k: torch.Tensor,    # [B, D, 256] bf16 (0..step_idx populated)
    draft_v: torch.Tensor,    # [B, D, 256] bf16
    state_rows: torch.Tensor, # [B] int64
    committed: torch.Tensor,  # [B] int32
    positions: torch.Tensor,  # [B] int64
    step_idx: int,
    window_size: int,
) -> torch.Tensor:
    bsz, n_heads, head_dim = q.shape
    scale = head_dim**-0.5
    out = torch.zeros_like(q)
    for b in range(bsz):
        if int(positions[b].item()) < 0:
            continue
        sr = int(state_rows[b].item())
        n_c = min(max(int(committed[b].item()), 0), window_size) if sr > 0 else 0
        ks = []
        vs = []
        if n_c > 0:
            ks.append(local_k[sr, :n_c].float())
            vs.append(local_v[sr, :n_c].float())
        ks.append(draft_k[b, : step_idx + 1].float())
        vs.append(draft_v[b, : step_idx + 1].float())
        k_all = torch.cat(ks, dim=0)  # [N, 256]
        v_all = torch.cat(vs, dim=0)
        scores = torch.matmul(q[b].float(), k_all.T) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.matmul(probs, v_all).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("h_local", [4, 8, 16])
@torch.no_grad()
def test_local_window_mqa_bf16_kernel_race_free_parity_cuda(h_local: int) -> None:
    """Verify race-free register-folded self-attention parity across committed in (0, 1, 16, 256, 320), step 0..6, H=4/8/16."""
    device = _require_cuda()
    torch.manual_seed(42 + h_local)

    window_size = 256
    committed_cases = [0, 1, 16, 256, 320, 0]  # Last row is inactive (pos < 0)
    bsz = len(committed_cases)
    state_rows = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device)
    committed = torch.tensor(committed_cases, dtype=torch.int32, device=device)
    positions = torch.tensor([0, 1, 16, 256, 320, -1], dtype=torch.int64, device=device)

    local_k = torch.randn((8, window_size, 256), dtype=torch.bfloat16, device=device) * 0.5
    local_v = torch.randn((8, window_size, 256), dtype=torch.bfloat16, device=device) * 0.5
    draft_k = torch.empty((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)
    draft_v = torch.empty((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)
    ref_draft_k = torch.zeros((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)
    ref_draft_v = torch.zeros((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)

    q_size = h_local * 256
    out = torch.empty((bsz, h_local, 256), dtype=torch.bfloat16, device=device)
    block_h = max(16, triton.next_power_of_2(h_local))

    for step_idx in range(7):
        # Poison step_idx and all future slots with NaN to prove this CTA NEVER reads step_idx back from draft_k/v.
        draft_k[:, step_idx:].fill_(float("nan"))
        draft_v[:, step_idx:].fill_(float("nan"))

        qkv = torch.randn((bsz, q_size + 512), dtype=torch.bfloat16, device=device) * 0.5
        cur_k = qkv[:, q_size : q_size + 256]
        cur_v = qkv[:, q_size + 256 : q_size + 512]
        ref_draft_k[:, step_idx].copy_(cur_k)
        ref_draft_v[:, step_idx].copy_(cur_v)

        _local_window_mqa_bf16_kernel[(bsz,)](
            qkv,
            local_k,
            local_v,
            draft_k,
            draft_v,
            state_rows,
            committed,
            positions,
            out,
            qkv.stride(0),
            local_k.stride(0),
            local_k.stride(1),
            step_idx,
            Q_SIZE=q_size,
            SOFTMAX_SCALE=256**-0.5,
            H_LOCAL=h_local,
            BLOCK_H=block_h,
            WINDOW_SIZE=window_size,
            MAX_DEPTH=MAX_LOCAL_DRAFT_DEPTH,
            BLOCK_K=32,
            num_warps=4,
            num_stages=3,
        )

        # Verify output is finite and matches exact FP32 reference (including committed == 0 1-token prompt!).
        assert torch.isfinite(out).all(), f"Non-finite output at h_local={h_local} step={step_idx}"
        ref = _ref_local_window_mqa(
            qkv[:, :q_size].view(bsz, h_local, 256),
            local_k,
            local_v,
            ref_draft_k,
            ref_draft_v,
            state_rows,
            committed,
            positions,
            step_idx,
            window_size,
        )
        # Active rows match tightly; inactive row is exact zeros.
        assert torch.equal(out[-1], torch.zeros_like(out[-1]))
        diff = (out[:-1].float() - ref[:-1].float()).abs().max().item()
        cos = F.cosine_similarity(out[:-1].float().flatten(), ref[:-1].float().flatten(), dim=0).item()
        assert diff < 2e-2, f"max diff {diff} at h_local={h_local} step={step_idx}"
        assert cos > 0.9995, f"cosine {cos} at h_local={h_local} step={step_idx}"

        # Verify active rows persisted cur_k/cur_v to draft_k/draft_v[:, step_idx] for subsequent steps.
        assert torch.equal(draft_k[:-1, step_idx], cur_k[:-1])
        assert torch.equal(draft_v[:-1, step_idx], cur_v[:-1])


@torch.no_grad()
def test_donor_save_gather_map_and_negative_src_row_guard_cuda() -> None:
    """Verify _save_donor_selected_positions_kernel guards src_row < 0, inactive rows, and null dst_row."""
    device = _require_cuda()
    src_sel = torch.arange(2 * DONOR_TOPK, dtype=torch.int32, device=device).view(2, DONOR_TOPK) % 512
    dst_pool = torch.full((4, DONOR_TOPK), -7, dtype=torch.int32, device=device)
    src_rows = torch.tensor([1, -1, 0, 0], dtype=torch.int64, device=device)
    dst_rows = torch.tensor([1, 2, 0, 3], dtype=torch.int64, device=device)
    active = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=device)

    _save_donor_selected_positions_kernel[(4, DONOR_TOPK // 256)](
        src_sel,
        src_rows,
        dst_pool,
        dst_rows,
        active,
        src_sel.stride(0),
        dst_pool.stride(0),
        TOPK=DONOR_TOPK,
        BLOCK_K=256,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(dst_pool[1], src_sel[1])
    assert torch.all(dst_pool[2] == -7)  # src_row == -1 guarded
    assert torch.all(dst_pool[0] == -7)  # dst_row == 0 guarded
    assert torch.all(dst_pool[3] == -7)  # active == 0 guarded

    gathered = torch.full((2, DONOR_TOPK), -9, dtype=torch.int32, device=device)
    _gather_donor_selected_positions_kernel[(2, DONOR_TOPK // 256)](
        dst_pool,
        torch.tensor([1, 0], dtype=torch.int64, device=device),
        gathered,
        dst_pool.stride(0),
        gathered.stride(0),
        TOPK=DONOR_TOPK,
        BLOCK_K=256,
        num_warps=4,
    )
    assert torch.equal(gathered[0], src_sel[1])
    assert torch.all(gathered[1] == -1)

    # Map logical positions to physical slots with committed_len boundary and invalid pages.
    sel = torch.full((2, DONOR_TOPK), -1, dtype=torch.int32, device=device)
    sel[0, 0] = 5
    sel[0, 1] = 66  # page 1, offset 2
    sel[0, 2] = 130  # >= committed=120 -> masked out
    pt = torch.full((2, 4), -1, dtype=torch.int32, device=device)
    pt[0, 0] = 3
    pt[0, 1] = 7
    clens = torch.tensor([120, 0], dtype=torch.int32, device=device)
    phys = torch.zeros((2, DONOR_TOPK), dtype=torch.int32, device=device)
    k_limit = torch.zeros((2,), dtype=torch.int32, device=device)

    _map_donor_phys_slots_kernel[(2,)](
        sel,
        pt,
        clens,
        phys,
        k_limit,
        sel.stride(0),
        pt.stride(0),
        16,
        MAX_PAGES=4,
        K_SEL=DONOR_TOPK,
        PAGE_SIZE=PAGE_TOKENS,
        BLOCK_K=256,
        num_warps=4,
    )
    assert int(phys[0, 0].item()) == 3 * PAGE_TOKENS + 5
    assert int(phys[0, 1].item()) == 7 * PAGE_TOKENS + 2
    assert int(phys[0, 2].item()) == -1
    assert int(k_limit[0].item()) == 2
    assert int(k_limit[1].item()) == 0


@torch.no_grad()
def test_global_kv_tap_parity_graph_capture_and_scratch_poison_cuda() -> None:
    """Verify PreparedMistral5GlobalKVTap FP32 reference parity, rebind_donor_kv, CUDA graph capture, and scratch poisoning."""
    from b12x.attention.qsa import write_fp8_block128_kv
    from b12x.preparation import PreparationSession

    device = _require_cuda()
    torch.manual_seed(77)

    dim = 3072
    rows = 4
    num_pages = 8
    max_pages = 8
    prefix_len = 300

    def _make_donor_kv(seed: int):
        g = torch.Generator(device=device).manual_seed(seed)
        kc = torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device)
        vc = torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device)
        ks = torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device)
        vs = torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device)
        rk = torch.randn((prefix_len, 1, 256), generator=g, dtype=torch.bfloat16, device=device) * 0.8
        rv = torch.randn((prefix_len, 1, 256), generator=g, dtype=torch.bfloat16, device=device) * 0.8
        slots = torch.arange(prefix_len, dtype=torch.int64, device=device)
        write_fp8_block128_kv(rk, rv, kc, vc, ks, vs, slots)
        return SparseMQACacheView(kc, vc, ks, vs, None, True)

    donor_kv = _make_donor_kv(10)
    q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
    weights = GlobalKVTapWeights(
        in_norm=torch.ones((dim,), dtype=torch.float32, device=device),
        q_down=torch.randn((LOCALSPARK_RANK, dim), dtype=torch.bfloat16, device=device) * 0.03,
        q_norm=torch.ones((LOCALSPARK_RANK,), dtype=torch.float32, device=device),
        q_up=torch.randn((q_dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.03,
        attn_sink=torch.randn((LOCALSPARK_NUM_HEADS,), dtype=torch.float32, device=device) * 0.2,
        o_down=torch.randn((LOCALSPARK_RANK, q_dim), dtype=torch.bfloat16, device=device) * 0.03,
        o_up=torch.randn((dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.03,
    )

    session = PreparationSession(device=device, autotune=False)
    try:
        gkv = PreparedMistral5GlobalKVTap(
            rows=rows,
            max_pages=max_pages,
            weights=weights,
            donor_kv=donor_kv,
            norm_eps=1e-5,
            session=session,
            name="test.gkv",
        )

        donor_sel = torch.full((rows, DONOR_TOPK), -1, dtype=torch.int32, device=device)
        donor_sel[0, :prefix_len] = torch.arange(prefix_len, dtype=torch.int32, device=device)
        donor_sel[1, :32] = torch.arange(32, dtype=torch.int32, device=device)
        # row 2: zero valid donor slots (sink-only); row 3: inactive (pos < 0)
        pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
        clens = torch.tensor([prefix_len, 32, 0, prefix_len], dtype=torch.int32, device=device)
        positions = torch.tensor([prefix_len, 32, 0, -1], dtype=torch.int64, device=device)

        res_orig = torch.randn((rows, dim), dtype=torch.bfloat16, device=device) * 0.5
        attn_w = torch.ones((dim,), dtype=torch.bfloat16, device=device) * 1.1
        short_w = torch.ones((dim,), dtype=torch.bfloat16, device=device) * 0.9

        res = res_orig.clone()
        normed = torch.empty_like(res)
        shortcut = torch.empty_like(res)

        gkv.prepare_round_slots(donor_sel, pt, clens)
        gkv.run_and_dual_norm(res, positions, attn_w, short_w, normed, shortcut)

        # Verify standalone prepare_round_slots rejects mismatched shapes before kernel launch.
        with pytest.raises(ValueError, match="max_pages"):
            gkv.prepare_round_slots(donor_sel, pt[:, :-1].contiguous(), clens)
        with pytest.raises(ValueError, match="row count"):
            gkv.prepare_round_slots(donor_sel, pt[:-1].contiguous(), clens)
        with pytest.raises(ValueError, match="donor_selected_positions"):
            gkv.prepare_round_slots(donor_sel[:, :-1].contiguous(), pt, clens)
        with pytest.raises(ValueError, match="committed_lens"):
            gkv.prepare_round_slots(donor_sel, pt, clens[:-1].contiguous())

        # Reference FP32 computation from exact dequantized FP8 donor KV.
        def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)
            return (xf * inv * w.float()).to(torch.bfloat16)

        xn = _rms(res_orig, weights.in_norm)
        q_low = F.linear(xn.float(), weights.q_down.float()).to(torch.bfloat16)
        q = F.linear(_rms(q_low, weights.q_norm).float(), weights.q_up.float()).view(rows, 16, 256)

        flat_k = donor_kv.key_cache.view(-1, 256).float()
        flat_v = donor_kv.value_cache.view(-1, 256).float()
        flat_ks = donor_kv.key_scales.view(-1, 2)
        flat_vs = donor_kv.value_scales.view(-1, 2)
        k_deq = torch.cat([flat_k[:, :128] * flat_ks[:, 0:1], flat_k[:, 128:] * flat_ks[:, 1:2]], dim=-1)
        v_deq = torch.cat([flat_v[:, :128] * flat_vs[:, 0:1], flat_v[:, 128:] * flat_vs[:, 1:2]], dim=-1)

        attn_ref = torch.zeros((rows, 16, 256), dtype=torch.float32, device=device)
        for b in range(rows):
            if int(positions[b].item()) < 0:
                continue
            n_k = int(clens[b].item())
            if n_k == 0:
                continue
            slots = donor_sel[b, :n_k].long()
            scores = torch.matmul(q[b], k_deq[slots].T) * (256**-0.5)
            sink_col = weights.attn_sink.unsqueeze(-1)
            probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[:, :n_k]
            attn_ref[b] = torch.matmul(probs, v_deq[slots])
        delta_ref = F.linear(
            F.linear(attn_ref.to(torch.bfloat16).view(rows, q_dim).float(), weights.o_down.float()).to(torch.bfloat16).float(),
            weights.o_up.float(),
        )
        res_ref = res_orig.clone()
        for b in range(rows):
            if int(positions[b].item()) >= 0:
                res_ref[b] = (res_orig[b].float() + delta_ref[b]).to(torch.bfloat16)
        normed_ref = _rms(res_ref, attn_w)
        shortcut_ref = _rms(res_ref, short_w)

        assert torch.equal(res[3], res_orig[3])  # inactive row unchanged
        assert F.cosine_similarity(res[:3].float().flatten(), res_ref[:3].float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(normed.float().flatten(), normed_ref.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(shortcut.float().flatten(), shortcut_ref.float().flatten(), dim=0).item() > 0.999

        # CUDA graph capture + disposable scratch poisoning replay.
        res_cap = res_orig.clone()
        normed_cap = torch.empty_like(res_cap)
        shortcut_cap = torch.empty_like(res_cap)

        graph = torch.cuda.CUDAGraph()
        # Warmup on capture stream.
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            gkv.prepare_round_slots(donor_sel, pt, clens)
            gkv.run_and_dual_norm(res_cap, positions, attn_w, short_w, normed_cap, shortcut_cap)
        torch.cuda.current_stream(device).wait_stream(s)

        res_cap.copy_(res_orig)
        with torch.cuda.graph(graph, stream=s):
            gkv.prepare_round_slots(donor_sel, pt, clens)
            gkv.run_and_dual_norm(res_cap, positions, attn_w, short_w, normed_cap, shortcut_cap)

        # Poison every disposable scratch buffer before replay.
        for buf in gkv.disposable_tensors():
            if buf.is_floating_point():
                buf.fill_(float("nan"))
            else:
                buf.fill_(-12345)
        res_cap.copy_(res_orig)
        normed_cap.fill_(float("nan"))
        shortcut_cap.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(res_cap).all()
        assert torch.equal(res_cap, res)
        assert torch.equal(normed_cap, normed)
        assert torch.equal(shortcut_cap, shortcut)

        # rebind_donor_kv swaps donor KV cleanly and rejects non-FP8 view.
        donor_kv2 = _make_donor_kv(20)
        gkv.rebind_donor_kv(donor_kv2)
        assert gkv.donor_kv is donor_kv2
        bad_view = SparseMQACacheView(
            torch.zeros((2, PAGE_TOKENS, 1, 256), dtype=torch.bfloat16, device=device),
            torch.zeros((2, PAGE_TOKENS, 1, 256), dtype=torch.bfloat16, device=device),
            None,
            None,
            None,
            False,
        )
        with pytest.raises(ValueError, match="FP8 block-128"):
            gkv.rebind_donor_kv(bad_view)

        # Reject non-contiguous donor KV views and non-contiguous GlobalKVTap weights.
        padded_k = torch.zeros((num_pages, PAGE_TOKENS, 2, 256), dtype=torch.float8_e4m3fn, device=device)
        non_contig_k = padded_k[:, :, :1, :]
        assert not non_contig_k.is_contiguous()
        non_contig_view = SparseMQACacheView(
            key_cache=non_contig_k,
            value_cache=donor_kv.value_cache,
            key_scales=donor_kv.key_scales,
            value_scales=donor_kv.value_scales,
            index_k_cache=None,
            fp8_kv_cache=True,
        )
        with pytest.raises(ValueError, match="must be contiguous"):
            gkv.rebind_donor_kv(non_contig_view)

        non_contig_w = replace(weights, q_down=weights.q_down.t().contiguous().t())
        assert not non_contig_w.q_down.is_contiguous()
        with pytest.raises(ValueError, match="must be contiguous"):
            PreparedMistral5GlobalKVTap(
                rows=rows,
                max_pages=max_pages,
                weights=non_contig_w,
                donor_kv=donor_kv,
                norm_eps=1e-5,
                session=session,
                name="test_gkv_non_contig",
            )
    finally:
        session.close()


@torch.no_grad()
def test_weight_loader_overlay_validation_and_provenance_isolation_cuda(tmp_path: Path) -> None:
    """Verify Mistral5WeightLoader overlay safety (mtp_ prefix, paired qscale, shape, partial/bad GKV, no provenance)."""
    device = _require_cuda()
    dim = 128
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    cfg_dict = _canonical_mistral5_config_dict(
        pattern="M*E",
        dim=dim,
        head_dim=256,
        n_heads=16,
        vocab_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=64,
    )
    (snap_dir / "params.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    base_tensors = {
        "tok_embeddings.weight": torch.randn((256, dim), dtype=torch.bfloat16),
        "mtp_norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
        "mtp_linear.weight": torch.randn((dim, 2 * dim), dtype=torch.bfloat16),
        "mtp_linear.qscale_weight": torch.ones((dim, (2 * dim) // 32), dtype=torch.float32),
        "mtp_layers.0.feed_forward.experts.w1.weight": torch.zeros((4, 128, 32), dtype=torch.uint8),
        "mtp_layers.0.feed_forward.experts.w1.weight_scale": torch.full((4, 128, 2), 127, dtype=torch.uint8),
    }
    save_file(base_tensors, str(snap_dir / "consolidated.safetensors"))
    manifest = inspect_mistral5_checkpoint(snap_dir)

    # 1. Non-mtp_ key rejected cleanly without leaking open session.
    ov_non_mtp = tmp_path / "bad_prefix.safetensors"
    save_file({"layers.0.attention_norm.weight": torch.ones((dim,), dtype=torch.bfloat16)}, str(ov_non_mtp))
    with pytest.raises(ValueError, match="non-MTP keys"):
        with Mistral5WeightLoader(
            manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_non_mtp
        ):
            pass

    # 2. Bidirectional unpaired .qscale_weight and .weight_scale checks reject stale/mismatched pairs.
    unpaired_cases = [
        (
            "stale_qscale.safetensors",
            {"mtp_linear.weight": torch.randn((dim, 2 * dim), dtype=torch.bfloat16)},
            "qscale_weight",
        ),
        (
            "orphan_qscale.safetensors",
            {"mtp_linear.qscale_weight": torch.ones((dim, (2 * dim) // 32), dtype=torch.float32)},
            "mtp_linear.weight",
        ),
        (
            "stale_weight_scale.safetensors",
            {"mtp_layers.0.feed_forward.experts.w1.weight": torch.zeros((4, 128, 32), dtype=torch.uint8)},
            "weight_scale",
        ),
        (
            "orphan_weight_scale.safetensors",
            {"mtp_layers.0.feed_forward.experts.w1.weight_scale": torch.full((4, 128, 2), 127, dtype=torch.uint8)},
            "mtp_layers.0.feed_forward.experts.w1.weight",
        ),
    ]
    for fname, tensors, pattern in unpaired_cases:
        ov_path = tmp_path / fname
        save_file(tensors, str(ov_path))
        with pytest.raises(ValueError, match=pattern):
            with Mistral5WeightLoader(
                manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_path
            ):
                pass

    # 3. Shape mismatch and dtype mismatch on overridden base tensors are rejected.
    ov_bad_shape = tmp_path / "bad_shape.safetensors"
    save_file({"mtp_norm.weight": torch.ones((dim // 2,), dtype=torch.bfloat16)}, str(ov_bad_shape))
    with pytest.raises(ValueError, match="expected checkpoint shape"):
        with Mistral5WeightLoader(
            manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_bad_shape
        ):
            pass

    ov_bad_dtype = tmp_path / "bad_dtype.safetensors"
    save_file({"mtp_norm.weight": torch.ones((dim,), dtype=torch.float32)}, str(ov_bad_dtype))
    with pytest.raises(ValueError, match="expected checkpoint dtype"):
        with Mistral5WeightLoader(
            manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_bad_dtype
        ):
            pass

    # 4. Partial GlobalKVTap keys raise ValueError.
    ov_partial_gkv = tmp_path / "partial_gkv.safetensors"
    save_file({"mtp_layers.0.global_kv_tap.in_norm.weight": torch.ones((dim,), dtype=torch.float32)}, str(ov_partial_gkv))
    with Mistral5WeightLoader(
        manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_partial_gkv
    ) as loader:
        with pytest.raises(ValueError, match="Incomplete GlobalKVTap"):
            loader.load_global_kv_tap(temporary=True)

    # 5. Wrong GlobalKVTap tensor shape raises ValueError.
    ov_bad_gkv_shape = _write_overlay(
        tmp_path / "bad_gkv_shape.safetensors",
        dim=dim,
        include_gkv=True,
        extra={"mtp_layers.0.global_kv_tap.attn_sink": torch.zeros((8,), dtype=torch.float32)},
    )
    with Mistral5WeightLoader(
        manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_bad_gkv_shape
    ) as loader:
        with pytest.raises(ValueError, match="expected shape"):
            loader.load_global_kv_tap(temporary=True)

    # 6. Valid control overlay (zero GKV keys): global_kv_tap is None, overlaid tensor has NO provenance,
    #    and non-overlaid base checkpoint tensor retains valid provenance.
    ov_ctrl = _write_overlay(tmp_path / "ctrl.safetensors", dim=dim, include_gkv=False, seed=7)
    with Mistral5WeightLoader(
        manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_ctrl
    ) as loader:
        emb = loader.load_embeddings(temporary=True)
        mtp_norm = loader.load_tensor("mtp_norm.weight", temporary=True)
        gkv_none = loader.load_global_kv_tap(temporary=True)
        assert gkv_none is None
        assert provenance.lookup(emb) is not None
        assert provenance.lookup(mtp_norm) is None

    # 7. Valid GlobalKVTap overlay loads all 7 tensors cleanly with provenance omitted.
    ov_gkv = _write_overlay(tmp_path / "gkv.safetensors", dim=dim, include_gkv=True, seed=9)
    with Mistral5WeightLoader(
        manifest, device, prefixes=("tok_embeddings.", "mtp_"), mtp_overlay=ov_gkv
    ) as loader:
        gkv_w = loader.load_global_kv_tap(temporary=True)
        assert gkv_w is not None
        assert tuple(gkv_w.in_norm.shape) == (dim,) and gkv_w.in_norm.dtype == torch.float32
        assert tuple(gkv_w.q_up.shape) == (LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM, LOCALSPARK_RANK)
        assert provenance.lookup(gkv_w.in_norm) is None
        assert provenance.lookup(gkv_w.o_up) is None


def _make_synthetic_mtp_weights(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    include_indexer: bool,
    include_gkv: bool,
) -> MTPWeights:
    dim = cfg.dim
    q_size = cfg.n_heads * cfg.head_dim
    kv_size = cfg.n_kv_heads * cfg.head_dim
    moe = cfg.moe
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    dsa = cfg.mtp.dsa

    indexer = (
        DSAIndexerWeights(
            q_input_norm_weight=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            q_input_norm_bias=torch.zeros((dim,), dtype=torch.bfloat16, device=device),
            wq_b=torch.randn((dsa.n_heads * dsa.head_dim, dim), dtype=torch.bfloat16, device=device) * 0.02,
            wk_weights_proj=torch.randn((dsa.head_dim + dsa.n_heads, dim), dtype=torch.bfloat16, device=device) * 0.02,
            k_norm_weight=torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device),
            k_norm_bias=torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device),
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )
        if include_indexer
        else None
    )
    attn = SparseMQAWeights(
        qkv_proj=torch.randn((q_size + 2 * kv_size, dim), dtype=torch.bfloat16, device=device) * 0.02,
        wo=torch.randn((dim, q_size), dtype=torch.bfloat16, device=device) * 0.02,
        indexer=indexer,
        q_size=q_size,
        kv_size=kv_size,
        local_q_heads=cfg.n_heads,
    )
    experts = RoutedMXFP4Weights(
        w1_weight=torch.zeros((moe.num_experts, moe.expert_hidden_dim, moe.expert_latent_dim // 2), dtype=torch.uint8, device=device),
        w1_scale=torch.full((moe.num_experts, moe.expert_hidden_dim, moe.expert_latent_dim // 32), 127, dtype=torch.uint8, device=device),
        w2_weight=torch.zeros((moe.num_experts, moe.expert_latent_dim, moe.expert_hidden_dim // 2), dtype=torch.uint8, device=device),
        w2_scale=torch.full((moe.num_experts, moe.expert_latent_dim, moe.expert_hidden_dim // 32), 127, dtype=torch.uint8, device=device),
    )
    ffn = LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        gate=torch.randn((moe.num_experts, dim), dtype=torch.bfloat16, device=device) * 0.02,
        router_biases=torch.zeros((moe.num_experts,), dtype=torch.float32, device=device),
        routed_expert_down_proj=torch.randn((moe.expert_latent_dim, dim), dtype=torch.bfloat16, device=device) * 0.02,
        routed_expert_norm=torch.ones((moe.expert_latent_dim,), dtype=torch.bfloat16, device=device),
        routed_expert_up_proj=torch.randn((dim, moe.expert_latent_dim), dtype=torch.bfloat16, device=device) * 0.02,
        experts=experts,
        shared_experts=UngatedMLPWeights(
            w1=torch.randn((moe.shared_intermediate_dim, dim), dtype=torch.bfloat16, device=device) * 0.02,
            w2=torch.randn((dim, moe.shared_intermediate_dim), dtype=torch.bfloat16, device=device) * 0.02,
        ),
    )
    q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
    gkv = (
        GlobalKVTapWeights(
            in_norm=torch.ones((dim,), dtype=torch.float32, device=device),
            q_down=torch.randn((LOCALSPARK_RANK, dim), dtype=torch.bfloat16, device=device) * 0.02,
            q_norm=torch.ones((LOCALSPARK_RANK,), dtype=torch.float32, device=device),
            q_up=torch.randn((q_dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.02,
            attn_sink=torch.zeros((LOCALSPARK_NUM_HEADS,), dtype=torch.float32, device=device),
            o_down=torch.randn((LOCALSPARK_RANK, q_dim), dtype=torch.bfloat16, device=device) * 0.02,
            o_up=torch.randn((dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.02,
        )
        if include_gkv
        else None
    )
    return MTPWeights(
        norm_e=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        norm_h=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        linear=torch.randn((dim, 2 * dim), dtype=torch.bfloat16, device=device) * 0.02,
        norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        attention=attn,
        ffn_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        ffn=ffn,
        draft_head=None,
        global_kv_tap=gkv,
    )


@torch.no_grad()
def test_prepared_mtp_local_and_gkv_api_bounds_rollback_and_graph_cuda() -> None:
    """Verify PreparedMistral5MTP prefill donor_kv binding, paged-only guards, pool/donor rebinding, depth bounds, rollback, and CUDA graph replay."""
    device = _require_cuda()
    torch.manual_seed(99)

    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*E",
            dim=512,
            head_dim=256,
            n_heads=16,
            vocab_size=512,
            num_experts=8,
            num_experts_per_tok=2,
            expert_hidden_dim=256,
            expert_latent_dim=256,
        )
    )
    tok_emb = torch.randn((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16, device=device) * 0.05
    lm_head = torch.randn((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16, device=device) * 0.05

    def _make_donor_view():
        return SparseMQACacheView(
            key_cache=torch.zeros((4, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            value_cache=torch.zeros((4, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            key_scales=torch.ones((4, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            value_scales=torch.ones((4, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            index_k_cache=None,
            fp8_kv_cache=True,
        )

    donor_kv = _make_donor_view()

    # 1. Paged MTP with GlobalKVTap and prefill_cache_only=False must forward donor_kv to prefill lane!
    paged_pool = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim)
    paged_weights = _make_synthetic_mtp_weights(cfg, device, include_indexer=True, include_gkv=True)
    with PreparedMistral5MTP(
        cfg,
        paged_weights,
        tok_emb,
        lm_head,
        paged_pool,
        donor_kv=donor_kv,
        max_batch_size=2,
        max_prefill_tokens=16,
        max_pages_per_seq=4,
        prefill_cache_only=False,
    ) as paged_mtp:
        assert paged_mtp._prefill.global_kv_tap is not None
        assert paged_mtp._prefill.global_kv_tap.donor_kv is donor_kv
        donor_kv2 = _make_donor_view()
        paged_mtp.rebind_donor_kv(donor_kv2)
        assert paged_mtp._prefill.global_kv_tap.donor_kv is donor_kv2
        assert paged_mtp.decode_lane(2).global_kv_tap.donor_kv is donor_kv2

    # 2. LocalMTPPool with GlobalKVTap: bounds, paged-only guards, rebind validation, rollback safety, CUDA graph.
    window = 32
    state_pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=4,
        device=device,
        speculative_tokens=7,
        include_mtp=True,
        mtp_trailing_pages=False,
        include_donor_indices=True,
        mtp_local_window=window,
    )
    lk, lv = state_pool.local_mtp_kv()
    local_pool = LocalMTPPool(lk, lv, window_size=window)
    local_weights = _make_synthetic_mtp_weights(cfg, device, include_indexer=False, include_gkv=True)

    # Reject default_depth > MAX_LOCAL_DRAFT_DEPTH.
    with pytest.raises(ValueError, match="MAX_LOCAL_DRAFT_DEPTH"):
        PreparedMistral5MTP(
            cfg,
            local_weights,
            tok_emb,
            lm_head,
            local_pool,
            donor_kv=donor_kv,
            max_batch_size=2,
            max_prefill_tokens=32,
            max_pages_per_seq=4,
            default_depth=MAX_LOCAL_DRAFT_DEPTH + 1,
            prefill_cache_only=True,
        )

    with PreparedMistral5MTP(
        cfg,
        local_weights,
        tok_emb,
        lm_head,
        local_pool,
        donor_kv=donor_kv,
        max_batch_size=2,
        max_prefill_tokens=32,
        max_pages_per_seq=4,
        default_depth=7,
        prefill_cache_only=True,
    ) as local_mtp:
        # Paged-only methods raise RuntimeError.
        dummy_tok = torch.zeros((2,), dtype=torch.int64, device=device)
        dummy_h = torch.zeros((2, cfg.dim), dtype=torch.bfloat16, device=device)
        dummy_pt = torch.zeros((2, 4), dtype=torch.int32, device=device)
        with pytest.raises(RuntimeError, match="paged MTPPool"):
            local_mtp.prefill(dummy_tok, dummy_h, page_table=dummy_pt[0])
        with pytest.raises(RuntimeError, match="paged MTPPool"):
            local_mtp.absorb(dummy_tok, dummy_h, page_table=dummy_pt[0])
        with pytest.raises(RuntimeError, match="paged MTPPool"):
            local_mtp.step(dummy_tok, dummy_h, None)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="paged MTPPool"):
            local_mtp.rollout(dummy_tok, dummy_h, positions=dummy_tok, page_table=dummy_pt)

        # rebind_pool validates pool type and window_size.
        with pytest.raises(TypeError, match="LocalMTPPool"):
            local_mtp.rebind_pool(paged_pool)
        wrong_w_pool = LocalMTPPool(
            torch.zeros((4, 16, 256), dtype=torch.bfloat16, device=device),
            torch.zeros((4, 16, 256), dtype=torch.bfloat16, device=device),
            window_size=16,
        )
        with pytest.raises(ValueError, match="window_size"):
            local_mtp.rebind_pool(wrong_w_pool)
        same_w_pool = LocalMTPPool(lk.clone(), lv.clone(), window_size=window)
        local_mtp.rebind_pool(same_w_pool)
        local_mtp.rebind_pool(local_pool)

        # local_step_idx bounds check.
        d = local_mtp.decode_lane(2)
        with pytest.raises(ValueError, match="local_step_idx"):
            d.run_full(local_step_idx=-1)
        with pytest.raises(ValueError, match="local_step_idx"):
            d.run_full(local_step_idx=MAX_LOCAL_DRAFT_DEPTH)

        # Absorb batch (seq 0: 16 tokens; seq 1: 0 tokens -> 1-token prompt with committed == 0).
        abs_toks = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.int64, device=device)
        abs_hid = torch.randn((2, 16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.5
        start_pos = torch.tensor([0, 0], dtype=torch.int64, device=device)
        counts = torch.tensor([16, 0], dtype=torch.int32, device=device)
        srows = torch.tensor([1, 2], dtype=torch.int64, device=device)
        local_mtp.absorb_batch(abs_toks, abs_hid, start_positions=start_pos, counts=counts, state_rows=srows)

        lk_snap = local_pool.local_k.clone()
        lv_snap = local_pool.local_v.clone()

        # Run 7 draft steps (rollback-safe: committed local_k/local_v MUST remain untouched!).
        assert d.global_kv_tap is not None
        assert d.local_decode_state_rows is not None and d.local_decode_committed_lens is not None
        assert d.local_decode_positions is not None
        d.global_kv_tap.prepare_round_slots(
            torch.full((2, DONOR_TOPK), -1, dtype=torch.int32, device=device),
            dummy_pt,
            torch.tensor([17, 1], dtype=torch.int32, device=device),
        )
        d.local_decode_state_rows.copy_(srows)
        d.local_decode_committed_lens.copy_(torch.tensor([16, 0], dtype=torch.int32, device=device))

        step_tok = torch.tensor([5, 7], dtype=torch.int64, device=device)
        step_hid = torch.randn((2, cfg.dim), dtype=torch.bfloat16, device=device) * 0.5
        for step_idx in range(7):
            d.token_ids.copy_(step_tok)
            d.input_hidden.copy_(step_hid)
            d.local_decode_positions.copy_(torch.tensor([16 + step_idx, step_idx], dtype=torch.int64, device=device))
            d.run_full(compute_logits=True, local_step_idx=step_idx)
            assert torch.isfinite(d.output_hidden).all()
            assert d.logits is not None and torch.isfinite(d.logits).all()
            step_hid = d.output_hidden.clone()

        # Exact rollback safety: committed ring buffer never mutated during speculative drafting!
        assert torch.equal(local_pool.local_k, lk_snap)
        assert torch.equal(local_pool.local_v, lv_snap)

        # Capture a local-window draft step into a CUDA graph and replay after disposable scratch poisoning.
        g_stream = torch.cuda.Stream(device=device)
        g_stream.wait_stream(torch.cuda.current_stream(device))
        ref_hid = torch.randn((2, cfg.dim), dtype=torch.bfloat16, device=device) * 0.5
        ref_pos = torch.tensor([16, 0], dtype=torch.int64, device=device)

        d.token_ids.copy_(step_tok)
        d.input_hidden.copy_(ref_hid)
        d.local_decode_positions.copy_(ref_pos)
        d.run_full(compute_logits=True, local_step_idx=0)
        eager_out = d.output_hidden.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(g_stream):
            d.token_ids.copy_(step_tok)
            d.input_hidden.copy_(ref_hid)
            d.local_decode_positions.copy_(ref_pos)
            d.run_full(compute_logits=True, local_step_idx=0)
        torch.cuda.current_stream(device).wait_stream(g_stream)

        donor_sel_in = torch.full((2, DONOR_TOPK), -1, dtype=torch.int32, device=device)
        donor_clens_in = torch.tensor([17, 1], dtype=torch.int32, device=device)
        committed_in = torch.tensor([16, 0], dtype=torch.int32, device=device)
        with torch.cuda.graph(graph, stream=g_stream):
            d.global_kv_tap.prepare_round_slots(donor_sel_in, dummy_pt, donor_clens_in)
            d.local_decode_state_rows.copy_(srows)
            d.local_decode_committed_lens.copy_(committed_in)
            d.token_ids.copy_(step_tok)
            d.input_hidden.copy_(ref_hid)
            d.local_decode_positions.copy_(ref_pos)
            d.run_full(compute_logits=True, local_step_idx=0)

        for buf in local_mtp.disposable_tensors():
            if buf.is_floating_point():
                buf.fill_(float("nan"))
            else:
                buf.fill_(-1)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(d.output_hidden, eager_out)


def _make_synthetic_decoder_weights(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    mtp_weights: MTPWeights,
):
    from hyperflare_recipes.recipes.mistral5.mtp import _ensure_clamped_relu2_experts
    from hyperflare_recipes.recipes.mistral5.weights import (
        BlockWeights,
        GDPWeights,
        Mistral5Weights,
        WideResidualWeights,
    )

    dim = cfg.dim
    num_res = cfg.wide_residual.num_residuals
    gdp = cfg.gdp

    def _wr() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.zeros((num_res,), dtype=torch.float32, device=device),
            write_logit=torch.zeros((num_res,), dtype=torch.float32, device=device),
            retention_logit=torch.zeros((num_res,), dtype=torch.float32, device=device),
        )

    blocks = []
    for spec in cfg.blocks:
        if spec.is_gdp:
            mixer = GDPWeights(
                wqkv_gate=torch.randn((gdp.q_dim + gdp.k_dim + gdp.v_dim + gdp.output_dim, dim), dtype=torch.bfloat16, device=device) * 0.02,
                w_decay_beta=torch.randn((gdp.n_v_heads * (1 + gdp.num_householder), dim), dtype=torch.bfloat16, device=device) * 0.02,
                wo=torch.randn((dim, gdp.output_dim), dtype=torch.bfloat16, device=device) * 0.02,
                conv1d=torch.randn((gdp.conv_dim, gdp.conv_kernel_size), dtype=torch.bfloat16, device=device) * 0.02,
                A_log=torch.zeros((gdp.n_v_heads,), dtype=torch.float32, device=device),
                dt_bias=torch.zeros((gdp.n_v_heads,), dtype=torch.float32, device=device),
                o_norm=torch.ones((gdp.output_dim,), dtype=torch.bfloat16, device=device),
                q_dim=gdp.q_dim,
                k_dim=gdp.k_dim,
                v_dim=gdp.v_dim,
                output_dim=gdp.output_dim,
                local_heads=gdp.n_v_heads,
            )
        else:
            mixer = mtp_weights.attention

        if spec.is_moe:
            ffn = LatentMoEWeights(
                shortcut_read_logit=torch.zeros((num_res,), dtype=torch.float32, device=device),
                shortcut_norm=mtp_weights.ffn.shortcut_norm,
                gate=mtp_weights.ffn.gate,
                router_biases=mtp_weights.ffn.router_biases,
                routed_expert_down_proj=mtp_weights.ffn.routed_expert_down_proj,
                routed_expert_norm=mtp_weights.ffn.routed_expert_norm,
                routed_expert_up_proj=mtp_weights.ffn.routed_expert_up_proj,
                experts=_ensure_clamped_relu2_experts(mtp_weights.ffn.experts, cfg),
                shared_experts=mtp_weights.ffn.shared_experts,
            )
            ffn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
            ffn_conn = _wr()
        elif spec.is_dense_ffn:
            ffn = UngatedMLPWeights(
                w1=torch.randn((cfg.hidden_dim, dim), dtype=torch.bfloat16, device=device) * 0.02,
                w2=torch.randn((dim, cfg.hidden_dim), dtype=torch.bfloat16, device=device) * 0.02,
            )
            ffn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
            ffn_conn = _wr()
        else:
            ffn = None
            ffn_norm = None
            ffn_conn = None
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                attention_connection=_wr(),
                mixer=mixer,
                ffn_norm=ffn_norm,
                ffn_connection=ffn_conn,
                ffn=ffn,
            )
        )
    return Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.randn((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device) * 0.02,
        readout_logit=torch.zeros((num_res,), dtype=torch.float32, device=device),
        norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        lm_head=torch.randn((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device) * 0.02,
        blocks=tuple(blocks),
        mtp=mtp_weights,
        allocated_bytes=0,
    )


@torch.no_grad()
def test_speculative_width1_round_skips_decode_lane_lookup_when_batch_exceeds_decode_caps_cuda() -> None:
    """Verify _PreparedSpeculativeRound(batch=4, width=1) skips decode_lane lookup when decode_caps=(1, 2)."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        BatchInputs,
        _SpeculativeContext,
    )
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderWorkspaces
    from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
    from ignition.components.sampling import DeviceRequestState

    device = _require_cuda()
    torch.manual_seed(123)

    # Synthetic 2-block Mistral 5 config with dsa.topk=DONOR_TOPK matching _save_donor_selected_positions_kernel.
    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*E",
            dim=512,
            head_dim=256,
            n_heads=16,
            vocab_size=512,
            num_experts=8,
            num_experts_per_tok=2,
            expert_hidden_dim=256,
            expert_latent_dim=256,
            topk=DONOR_TOPK,
        )
    )
    # Use a small GDP head count while preserving b12x GDP key/value head dims (128/64).
    cfg = replace(
        cfg,
        gdp=replace(cfg.gdp, n_qk_heads=4, n_v_heads=4, qk_head_dim=128, v_head_dim=64),
    )

    for include_donor in (False, True):
        mtp_w = _make_synthetic_mtp_weights(cfg, device, include_indexer=True, include_gkv=False)
        weights = _make_synthetic_decoder_weights(cfg, device, mtp_weights=mtp_w)
        pool = Mistral5StatePool.for_model(
            cfg,
            slots=8,
            pages=16,
            device=device,
            speculative_tokens=7,
            include_mtp=True,
            mtp_trailing_pages=True,
            include_donor_indices=include_donor,
            mtp_local_window=None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=4)
        inputs = BatchInputs.allocate(64, 4, device, capacity=4)
        completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + 8), device=device)
        frame = torch.zeros((1,), dtype=torch.int32, device=device)
        sequence = torch.zeros((1,), dtype=torch.int64, device=device)

        session = PreparationSession(device=device, autotune=False)
        round_op = None
        try:
            workspaces = DecoderWorkspaces.create(device, stream_overlap=False, runtime=None)
            ctx = _SpeculativeContext(
                weights,
                pool,
                requests,
                inputs,
                workspaces=workspaces,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                runtime=None,
                prefill_runtime=None,
                vocabulary_runtime=None,
                coordinator=None,
                max_prefill_tokens=16,
                decode_batch_capacities=(1, 2),
                absorb_capacities=(4, 16),
                max_verify_tokens=4,
                min_verify_tokens=1,
                max_draft_tokens=7,
                stream_overlap=False,
                max_conv_batch=4,
                mtp_local_window=None,
            )
            # Production __init__: batch=4 > max(decode_caps)=2 must succeed without calling decode_lane(4)!
            round_op = _PreparedSpeculativeRound(ctx, batch=4, width=1, name=f"speculative4x1_{int(include_donor)}")

            assert (round_op._save_donor_prog is not None) == include_donor
            assert round_op._gather_donor_prog is None
            assert round_op.donor_sel_buf is None

            # Production __call__: run width-1 round with all rows inactive (live_rows=0) to prove decode_lane(4) is never called!
            inputs.live_rows.zero_()
            round_op()
            torch.cuda.synchronize(device)
        finally:
            if round_op is not None:
                round_op.close()
            session.close()


@torch.no_grad()
def test_decoder_trailing_gdp_and_dense_ffn_preserves_donor_selected_positions_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify trailing GDP + dense-FFN blocks after the final sparse_mqa block never overwrite donor selected_positions."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.recipes.mistral5.attention import PreparedSparseMQA
    from hyperflare_recipes.recipes.mistral5.bootstrap import _decoder_scratch_tensors
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderScratch,
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from ignition.preparation.triton import launch_triton, prepare_triton

    device = _require_cuda()
    torch.manual_seed(321)

    # Pattern mirrors NemoChonk Nano's tail (*E followed by ME and M- trailing GDP + dense-FFN blocks).
    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*EMEM-",
            dim=512,
            head_dim=256,
            n_heads=16,
            vocab_size=512,
            num_experts=8,
            num_experts_per_tok=2,
            expert_hidden_dim=256,
            expert_latent_dim=256,
            topk=DONOR_TOPK,
        )
    )
    cfg = replace(
        cfg,
        hidden_dim=1024,
        gdp=replace(cfg.gdp, n_qk_heads=4, n_v_heads=4, qk_head_dim=128, v_head_dim=64),
    )
    sparse_indices = [b.block_idx for b in cfg.blocks if b.is_sparse_mqa]
    assert sparse_indices == [1]
    assert cfg.blocks[2].is_gdp and cfg.blocks[2].is_moe
    assert cfg.blocks[3].is_gdp and cfg.blocks[3].is_dense_ffn

    mtp_w = _make_synthetic_mtp_weights(cfg, device, include_indexer=True, include_gkv=False)
    weights = _make_synthetic_decoder_weights(cfg, device, mtp_weights=mtp_w)
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=16,
        device=device,
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=False,
        include_donor_indices=True,
        mtp_local_window=32,
    )

    session = PreparationSession(device=device, autotune=False)
    prefill_decoder = None
    decode_decoder = None
    try:
        workspaces = DecoderWorkspaces.create(device, stream_overlap=False, runtime=None)

        # Negative control: aliased overlay_slab scratch (including .rows() slices) is rejected when include_donor_indices=True.
        aliased_scratch = DecoderScratch.allocate(
            16, cfg, device, world_size=1, logit_rows=1, compute_logits=True, dedicated_selected_positions=False
        )
        for bad_cap, bad_scratch in ((16, aliased_scratch), (8, aliased_scratch.rows(8))):
            bad_meta = Mistral5Metadata.allocate(bad_cap, 1, 8, device, shared_page_table=True, logit_rows=1)
            with pytest.raises(ValueError, match="dedicated_selected_positions=True"):
                PreparedMistral5Decoder(
                    weights,
                    pool,
                    bad_meta,
                    mode="prefill",
                    session=session,
                    workspace=workspaces.main,
                    scratch=bad_scratch,
                    name=f"bad_aliased_prefill_{bad_cap}",
                    stream_overlap=False,
                )

        # 1. Prefill path with shared_prefill_scratch allocated with dedicated_selected_positions=True.
        prefill_cap = 16
        shared_prefill_scratch = DecoderScratch.allocate(
            prefill_cap,
            cfg,
            device,
            world_size=1,
            logit_rows=1,
            compute_logits=True,
            dedicated_selected_positions=pool.include_donor_indices,
        )
        assert shared_prefill_scratch.sparse_mqa.indexer is not None
        collected_ids = {id(t) for t in _decoder_scratch_tensors(shared_prefill_scratch)}
        assert id(shared_prefill_scratch.sparse_mqa.indexer.selected_positions) in collected_ids

        prefill_meta = Mistral5Metadata.allocate(
            prefill_cap, 1, 8, device, shared_page_table=True, logit_rows=1
        )
        prefill_decoder = PreparedMistral5Decoder(
            weights,
            pool,
            prefill_meta,
            mode="prefill",
            session=session,
            workspace=workspaces.main,
            scratch=shared_prefill_scratch.rows(prefill_cap),
            name="trailing_gdp_prefill",
            stream_overlap=False,
        )

        # 2. Decode path with scratch=None (internal DecoderScratch.allocate driven by pool.include_donor_indices=True).
        decode_meta = Mistral5Metadata.allocate(1, 1, 8, device, logit_rows=1)
        decode_decoder = PreparedMistral5Decoder(
            weights,
            pool,
            decode_meta,
            mode="decode",
            session=session,
            workspace=workspaces.main,
            name="trailing_gdp_decode",
            stream_overlap=False,
        )

        # Hook PreparedSparseMQA.__call__ to snapshot Block 1 (*E) selected_positions and overlay_slab
        # immediately before trailing Blocks 2 (ME) and 3 (M-) execute.
        captures: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        orig_mqa_call = PreparedSparseMQA.__call__
        tracked_mixers = {
            id(prefill_decoder.blocks[1].mixer): prefill_decoder,
            id(decode_decoder.blocks[1].mixer): decode_decoder,
        }

        def _recording_mqa_call(self, x, *args, **kwargs):
            out = orig_mqa_call(self, x, *args, **kwargs)
            dec = tracked_mixers.get(id(self))
            if dec is not None:
                assert dec.scratch.sparse_mqa.indexer is not None
                assert dec.scratch.overlay_slab is not None
                captures[id(self)] = (
                    dec.scratch.sparse_mqa.indexer.selected_positions.clone(),
                    dec.scratch.overlay_slab.clone(),
                )
            return out

        monkeypatch.setattr(PreparedSparseMQA, "__call__", _recording_mqa_call)

        prompt_len = 12
        prompt_tokens = torch.arange(1, prompt_len + 1, dtype=torch.int32, device=device)
        prefill_meta.populate_single_sequence(prompt_tokens, start_pos=0, state_slot=1, page_ids=[0, 1])
        prefill_meta.logit_row_indices[0] = prompt_len - 1
        embed_out = prefill_decoder.embedding()
        prefill_decoder.forward_embeddings(embed_out)
        torch.cuda.synchronize(device)

        expected_prefill_sel, prefill_slab_after_b1 = captures[id(prefill_decoder.blocks[1].mixer)]
        # Confirm trailing Blocks 2 (ME) and 3 (M-) genuinely overwrote overlay_slab bytes.
        assert prefill_decoder.scratch.overlay_slab is not None
        assert not torch.equal(prefill_decoder.scratch.overlay_slab, prefill_slab_after_b1)
        # Confirm dedicated selected_positions stayed bit-exact across Blocks 2 and 3.
        assert prefill_decoder.scratch.sparse_mqa.indexer is not None
        sel_after_prefill = prefill_decoder.scratch.sparse_mqa.indexer.selected_positions
        assert torch.equal(sel_after_prefill, expected_prefill_sel)
        # Confirm non-trivial valid top-K indices were produced for the last prompt row.
        last_row_indices = sel_after_prefill[prompt_len - 1]
        assert int((last_row_indices >= 0).sum().item()) == prompt_len

        # Persist through _save_donor_selected_positions_kernel into pool.donor_selected_positions and verify exact match.
        active = torch.ones((1,), dtype=torch.int32, device=device)
        save_grid = (1, DONOR_TOPK // 256, 1)
        save_opts = dict(TOPK=DONOR_TOPK, BLOCK_K=256, num_warps=4)
        save_prog = prepare_triton(
            _save_donor_selected_positions_kernel,
            (
                sel_after_prefill,
                prefill_meta.logit_row_indices,
                pool.donor_selected_positions,
                prefill_meta.gdp.final_state_indices,
                active,
                sel_after_prefill.stride(0),
                pool.donor_selected_positions.stride(0),
            ),
            save_grid,
            **save_opts,
        ).compiled
        pool.donor_selected_positions[1].fill_(-7)
        launch_triton(
            _save_donor_selected_positions_kernel,
            save_prog,
            (
                sel_after_prefill,
                prefill_meta.logit_row_indices,
                pool.donor_selected_positions,
                prefill_meta.gdp.final_state_indices,
                active,
                sel_after_prefill.stride(0),
                pool.donor_selected_positions.stride(0),
            ),
            save_grid,
            **save_opts,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(pool.donor_selected_positions[1], expected_prefill_sel[prompt_len - 1])

        decode_meta.populate_single_sequence([42], start_pos=prompt_len, state_slot=1, page_ids=[0, 1], fresh=False)
        decode_meta.logit_row_indices[0] = 0
        dec_embed = decode_decoder.embedding()
        decode_decoder.forward_embeddings(dec_embed)
        torch.cuda.synchronize(device)

        expected_dec_sel, dec_slab_after_b1 = captures[id(decode_decoder.blocks[1].mixer)]
        assert decode_decoder.scratch.overlay_slab is not None
        assert not torch.equal(decode_decoder.scratch.overlay_slab, dec_slab_after_b1)
        assert decode_decoder.scratch.sparse_mqa.indexer is not None
        sel_after_decode = decode_decoder.scratch.sparse_mqa.indexer.selected_positions
        assert torch.equal(sel_after_decode, expected_dec_sel)
        assert int((sel_after_decode[0] >= 0).sum().item()) == prompt_len + 1

        pool.donor_selected_positions[1].fill_(-9)
        launch_triton(
            _save_donor_selected_positions_kernel,
            save_prog,
            (
                sel_after_decode,
                decode_meta.logit_row_indices,
                pool.donor_selected_positions,
                decode_meta.gdp.final_state_indices,
                active,
                sel_after_decode.stride(0),
                pool.donor_selected_positions.stride(0),
            ),
            save_grid,
            **save_opts,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(pool.donor_selected_positions[1], expected_dec_sel[0])
    finally:
        if decode_decoder is not None:
            decode_decoder.close()
        if prefill_decoder is not None:
            prefill_decoder.close()
        session.close()


def test_select_gkv_splits_sm_aware_bounds_and_monotonicity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SM-aware Split-K selection preserves SM120 defaults and scales monotonically on <96-SM devices."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.mistral5.localspark import (
        _resolve_gkv_active_sms,
        _select_gkv_splits,
    )

    # Large-SM devices (>=96 SMs) and unspecified SM counts retain exact SM120 defaults.
    for sms in (None, 96, 128, 170):
        for rows in (1, 2, 4, 8, 16):
            assert _select_gkv_splits(rows, active_sms=sms) == 32
        for rows in (17, 32, 64, 128):
            assert _select_gkv_splits(rows, active_sms=sms) == 16

    # 40-48 SM SM121 parts and Green Context partitions (<96 SMs) scale monotonically.
    for sms in (40, 44, 48):
        assert _select_gkv_splits(1, active_sms=sms) == 32
        assert _select_gkv_splits(2, active_sms=sms) == 32
        assert _select_gkv_splits(4, active_sms=sms) == 16
        assert _select_gkv_splits(8, active_sms=sms) == 8
        assert _select_gkv_splits(16, active_sms=sms) == 4
        assert _select_gkv_splits(32, active_sms=sms) == 4
        assert _select_gkv_splits(64, active_sms=sms) == 4

    for sms in (1, 8, 16, 24, 33, 40, 44, 48, 64, 95):
        prev = 32
        for rows in (1, 2, 3, 4, 8, 12, 16, 24, 32, 64):
            splits = _select_gkv_splits(rows, active_sms=sms)
            assert 4 <= splits <= 32
            assert DONOR_TOPK % splits == 0
            assert splits & (splits - 1) == 0
            assert splits <= prev
            if splits < 32:
                assert rows * splits >= sms
            prev = splits

    for rows in (1, 4, 8, 16, 32):
        prev = 1
        for sms in (1, 8, 16, 32, 40, 44, 48, 64, 95, 96, 170):
            splits = _select_gkv_splits(rows, active_sms=sms)
            assert splits >= prev
            prev = splits

    # Validation rejects non-positive and boolean arguments.
    for bad in (0, -1, True, False):
        with pytest.raises(ValueError, match="rows"):
            _select_gkv_splits(bad)
        with pytest.raises(ValueError, match="active_sms"):
            _select_gkv_splits(4, active_sms=bad)

    # Session device_identity fallback on CPU devices.
    cpu = torch.device("cpu")
    assert _resolve_gkv_active_sms(cpu, None) is None
    assert _resolve_gkv_active_sms(cpu, SimpleNamespace(device_identity=SimpleNamespace(sm_count=44))) == 44
    assert _resolve_gkv_active_sms(cpu, SimpleNamespace(device_identity=SimpleNamespace(sm_count=0))) is None
    assert _resolve_gkv_active_sms(cpu, SimpleNamespace(device_identity=SimpleNamespace(sm_count=True))) is None
    from hyperflare_recipes.recipes.mistral5 import localspark as localspark_mod

    monkeypatch.setattr(localspark_mod, "get_active_sm_count", lambda _dev: 40)
    assert _resolve_gkv_active_sms(torch.device("cuda", 0), None) == 40


def test_global_kv_tap_sm_aware_splits_parity_and_cudagraph_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PreparedMistral5GlobalKVTap uses active SM count for splits with FP32 parity and zero-alloc CUDAGraph replay."""
    from b12x.attention.qsa import write_fp8_block128_kv
    from hyperflare_recipes.recipes.mistral5 import localspark as localspark_mod
    from b12x.preparation import PreparationSession

    device = _require_cuda()
    torch.manual_seed(177)

    dim = 3072
    rows = 16
    num_pages = 32
    max_pages = 32
    prefix_len = 2048
    q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM

    kc = torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device)
    ks = torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device)
    vs = torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device)
    rk = torch.randn((prefix_len, 1, 256), dtype=torch.bfloat16, device=device) * 0.8
    rv = torch.randn((prefix_len, 1, 256), dtype=torch.bfloat16, device=device) * 0.8
    write_fp8_block128_kv(rk, rv, kc, vc, ks, vs, torch.arange(prefix_len, dtype=torch.int64, device=device))
    donor_kv = SparseMQACacheView(kc, vc, ks, vs, None, True)

    weights = GlobalKVTapWeights(
        in_norm=torch.ones((dim,), dtype=torch.float32, device=device),
        q_down=torch.randn((LOCALSPARK_RANK, dim), dtype=torch.bfloat16, device=device) * 0.03,
        q_norm=torch.ones((LOCALSPARK_RANK,), dtype=torch.float32, device=device),
        q_up=torch.randn((q_dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.03,
        attn_sink=torch.randn((LOCALSPARK_NUM_HEADS,), dtype=torch.float32, device=device) * 0.2,
        o_down=torch.randn((LOCALSPARK_RANK, q_dim), dtype=torch.bfloat16, device=device) * 0.03,
        o_up=torch.randn((dim, LOCALSPARK_RANK), dtype=torch.bfloat16, device=device) * 0.03,
    )

    # Simulate a 40-SM RTX Spark / Green Context partition; rows=16 must choose splits=4 (4*16=64 >= 40).
    monkeypatch.setattr(localspark_mod, "get_active_sm_count", lambda _dev: 40)
    session = PreparationSession(device=device, autotune=False)
    graph = torch.cuda.CUDAGraph()
    try:
        gkv = PreparedMistral5GlobalKVTap(
            rows=rows,
            max_pages=max_pages,
            weights=weights,
            donor_kv=donor_kv,
            norm_eps=1e-5,
            session=session,
            name="test.gkv.sm40",
        )
        assert gkv.splits == 4
        assert tuple(gkv.partial_o.shape) == (rows, 4, LOCALSPARK_NUM_HEADS, LOCALSPARK_HEAD_DIM)

        donor_sel = torch.full((rows, DONOR_TOPK), -1, dtype=torch.int32, device=device)
        # Exercise every split boundary at splits=4 (chunk_k=512): <512, 512..1024, 1024..1536, 1536..2048, and full 2048.
        row_sel_counts = (128, 384, 512, 640, 768, 1024, 1152, 1280, 1536, 1664, 1792, 1920, 2000, 2048)
        for r, n_sel in enumerate(row_sel_counts):
            donor_sel[r, :n_sel] = torch.arange(n_sel, dtype=torch.int32, device=device)
        # row rows-2: sink-only; row rows-1: inactive (pos < 0)
        pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
        clens = torch.full((rows,), prefix_len, dtype=torch.int32, device=device)
        clens[rows - 2] = 0
        positions = torch.full((rows,), prefix_len, dtype=torch.int64, device=device)
        positions[rows - 2] = 0
        positions[rows - 1] = -1

        res_orig = torch.randn((rows, dim), dtype=torch.bfloat16, device=device) * 0.5
        attn_w = torch.ones((dim,), dtype=torch.bfloat16, device=device) * 1.1
        short_w = torch.ones((dim,), dtype=torch.bfloat16, device=device) * 0.9

        res_eager = res_orig.clone()
        normed_eager = torch.empty_like(res_orig)
        shortcut_eager = torch.empty_like(res_orig)
        gkv.prepare_round_slots(donor_sel, pt, clens)
        gkv.run_and_dual_norm(res_eager, positions, attn_w, short_w, normed_eager, shortcut_eager)
        torch.cuda.synchronize(device)

        # Inactive row residual stays bit-identical.
        assert torch.equal(res_eager[rows - 1], res_orig[rows - 1])

        # Compare against FP32 reference on the same dequantized FP8 donor KV.
        def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)
            return (xf * inv * w.float()).to(torch.bfloat16)

        xn = _rms(res_orig, weights.in_norm)
        q_low = F.linear(xn.float(), weights.q_down.float()).to(torch.bfloat16)
        q = F.linear(_rms(q_low, weights.q_norm).float(), weights.q_up.float()).view(rows, 16, 256)
        flat_k = donor_kv.key_cache.view(-1, 256).float()
        flat_v = donor_kv.value_cache.view(-1, 256).float()
        flat_ks = donor_kv.key_scales.view(-1, 2)
        flat_vs = donor_kv.value_scales.view(-1, 2)
        k_deq = torch.cat([flat_k[:, :128] * flat_ks[:, 0:1], flat_k[:, 128:] * flat_ks[:, 1:2]], dim=-1)
        v_deq = torch.cat([flat_v[:, :128] * flat_vs[:, 0:1], flat_v[:, 128:] * flat_vs[:, 1:2]], dim=-1)

        attn_ref = torch.zeros((rows, 16, 256), dtype=torch.float32, device=device)
        for b in range(rows):
            if int(positions[b].item()) < 0:
                continue
            valid = donor_sel[b][donor_sel[b] >= 0].long()
            if valid.numel() == 0:
                continue
            kb, vb = k_deq[valid], v_deq[valid]
            logits = torch.matmul(q[b].float(), kb.t()) * (256**-0.5)
            logits_ext = torch.cat([logits, weights.attn_sink.float().unsqueeze(1)], dim=1)
            probs = torch.softmax(logits_ext, dim=-1)[:, :-1]
            attn_ref[b] = torch.matmul(probs, vb)
        o_low_ref = F.linear(attn_ref.view(rows, q_dim), weights.o_down.float()).to(torch.bfloat16)
        delta_ref = F.linear(o_low_ref.float(), weights.o_up.float()).to(torch.bfloat16)
        active_mask = (positions >= 0).unsqueeze(1)
        res_ref = torch.where(active_mask, (res_orig.float() + delta_ref.float()).to(torch.bfloat16), res_orig)
        torch.testing.assert_close(res_eager, res_ref, atol=4e-2, rtol=4e-2)

        # Verify CUDA graph replay parity and zero allocations during replay.
        res_g = res_orig.clone()
        normed_g = torch.empty_like(res_orig)
        shortcut_g = torch.empty_like(res_orig)
        with torch.cuda.graph(graph):
            gkv.run_and_dual_norm(res_g, positions, attn_w, short_w, normed_g, shortcut_g)
        res_g.copy_(res_orig)
        normed_g.zero_()
        shortcut_g.zero_()
        gkv.partial_o.fill_(float("nan"))
        gkv.partial_m.fill_(float("nan"))
        gkv.partial_l.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(res_g, res_eager)
        assert torch.equal(normed_g, normed_eager)
        assert torch.equal(shortcut_g, shortcut_eager)
    finally:
        graph.reset()
        session.close()
