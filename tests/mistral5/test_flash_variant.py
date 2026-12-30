# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract/planning tests and SM120 synthetic parity tests for Mistral 5 Flash (422B-A24B)."""

from __future__ import annotations

from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve as resolve_recipe
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.pool import (
    PAGE_TOKENS,
    Mistral5StatePool,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
from hyperflare_recipes.recipes.mistral5.vision import PixtralVisionSpec
from hyperflare_recipes.recipes.mistral5.vision_state import PATCH_CAPACITIES
from hyperflare_recipes.recipes.mistral5.weights import planned_shard_shapes
from ignition import planning
from ignition.components.capacity import serving_modes
from ignition.components.completion import VECTOR_TOKENS_FIELD
from ignition.preparation.execution import GraphSignature, PreparedExecution
from ignition.preparation.runtime_core_pb2 import TEMPLATE_TOKEN_SEGMENTS

_FLASH_REPO = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
_FLASH_REVISION = "418b84aa0a1f4c912fe220f544f515a44b259389"
_FLASH_SERVED_NAME = "NemoChonk-Flash-422B-A24B-Preview"
_FLASH_STORED_BYTES = 258_257_436_246
_FLASH_BACKBONE_BYTES = 248_341_492_822
_FLASH_MTP_BYTES = 6_521_661_952
_FLASH_VISION_BYTES = 3_394_281_472
_FLASH_VISION_SLOT_BYTES = 16_384 * 5_632 * 2
_FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)
_FLASH_DSA_SHARING = ",".join("full" if sym == "*" else "off" for sym in _FLASH_PATTERN)
_FLASH_INDEX_ENV = os.environ.get("FLARE_MISTRAL5_FLASH_INDEX")
_FLASH_INDEX_CANDIDATE: Path | None = Path(_FLASH_INDEX_ENV) if _FLASH_INDEX_ENV else None
_DEFAULT_FLASH_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview"
    / f"snapshots/{_FLASH_REVISION}"
)


def _flash_snapshot_path() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_FLASH_SNAPSHOT", str(_DEFAULT_FLASH_SNAPSHOT)))
    if not (path / "params.json").is_file() or not (path / "consolidated.safetensors.index.json").is_file():
        pytest.skip(f"Cached NemoChonk Flash snapshot not present at {path}")
    return path

_DTYPE_BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F16": 2, "I32": 4, "I64": 8}

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


def _flash_params_dict() -> dict[str, Any]:
    """Exact params.json schema for NemoChonk-Flash-422B-A24B-Preview@418b84aa."""
    return {
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": _FLASH_PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": _FLASH_DSA_SHARING,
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
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.1,
                "retention": {"init": 2.0, "max_forget": 0.1},
            }
        },
        "converted": {
            "PackMxfp4RoutedExperts": True,
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "dsa": {
                "topk": 2048,
                "n_heads": 8,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
    }


def _spec_bytes(specs: dict[str, tuple[str, tuple[int, ...]]]) -> int:
    return sum(math.prod(shape) * _DTYPE_BYTES[dtype] for dtype, shape in specs.values())


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _make_mxfp4_weights(
    num_experts: int,
    latent: int,
    inter: int,
    device: torch.device,
    *,
    seed: int,
    scale_exp: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic packed OCP MXFP4 routed expert weights with finite UE8M0 scales."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, inter, latent // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, latent, inter // 2), dtype=torch.uint8, device=device, generator=gen)
    s1 = torch.full((num_experts, inter, latent // 32), scale_exp, dtype=torch.uint8, device=device)
    s2 = torch.full((num_experts, latent, inter // 32), scale_exp, dtype=torch.uint8, device=device)
    return w1, s1, w2, s2


def _prepare_b12x_mxfp4_experts(
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
):
    from b12x.moe import fused_moe as b12x_moe
    from hyperflare_recipes.components.weights import prepare_experts_weights

    num_experts, inter, half_lat = (int(d) for d in w1.shape)
    latent = half_lat * 2
    plan = b12x_moe.plan_weights(
        source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=b12x_moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        ),
        geometry=b12x_moe.MoEGeometry(num_experts=num_experts, hidden_size=latent, intermediate_size=inter),
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=w1.device)
    packed = b12x_moe.PackedWeights(
        w13=w1.clone(),
        w2=w2.clone(),
        w13_block_scales=s1.clone(),
        w2_block_scales=s2.clone(),
        w13_global_scales=ones,
        w2_global_scales=ones,
    )
    return prepare_experts_weights(plan=plan, weights=packed)


def _gpu(index: int, total_gib: int, free_gib: int) -> planning.Gpu:
    return planning.Gpu(
        index=index,
        name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        capability=(12, 0),
        total_bytes=total_gib << 30,
        free_bytes=free_gib << 30,
        uuid=f"GPU-00000000-0000-0000-0000-0000000000{index:02d}",
    )


# ---------------------------------------------------------------------------
# 1. Pure-CPU config, inventory, planning, and native contract validation
# ---------------------------------------------------------------------------


def test_flash_params_config_blocks_and_tp_shards_cpu() -> None:
    """Verify Flash params.json decoding, 52-block topology, TP4/TP8 costs, and byte totals."""
    raw = _flash_params_dict()
    cfg = Mistral5Config.from_dict(raw)

    assert cfg.dim == 5632
    assert cfg.n_layers == 92
    assert cfg.num_blocks == 52
    assert cfg.num_gdp_blocks == 40
    assert cfg.num_sparse_mqa_blocks == 12
    assert cfg.num_moe_blocks == 36
    assert cfg.num_dense_ffn_blocks == 4
    assert sum(not b.has_ffn for b in cfg.blocks) == 12

    assert cfg.gdp.n_qk_heads == 40
    assert cfg.gdp.n_v_heads == 40
    assert cfg.gdp.decay_lower_bound == -20.0
    assert cfg.dsa.n_heads == 8
    assert cfg.dsa.weights_scale == pytest.approx((128**-0.5) * (8**-0.5))
    assert cfg.moe.router_bias_space == "logit"
    assert cfg.moe.expert_latent_dim == 1536
    assert cfg.moe.expert_hidden_dim == 7168
    assert cfg.quantization is None
    assert cfg.pack_mxfp4_routed_experts is True
    assert cfg.mtp is not None
    assert cfg.mtp.shortcut_moe is False
    assert cfg.mtp.dsa is not None and cfg.mtp.dsa.n_heads == 8 and cfg.mtp.dsa.fp8_kv_cache is False

    # Explicit shortcut_moe=True (Nano) remains preserved.
    raw_shortcut = dict(raw, mtp=dict(raw["mtp"], shortcut_moe=True))
    assert Mistral5Config.from_dict(raw_shortcut).mtp.shortcut_moe is True

    # Vision adapter projects to dim=5632.
    vision_spec = PixtralVisionSpec.from_config(cfg)
    assert vision_spec.text_hidden_size == 5632

    # Tensor inventory and exact byte counts.
    backbone_specs = cfg.expected_backbone_tensors()
    mtp_specs = cfg.expected_mtp_tensors()
    vision_specs = cfg.expected_vision_tensors()
    all_specs = cfg.expected_checkpoint_tensors(include_mtp=True, include_vision=True)
    assert len(all_specs) == 77_432
    assert not any(k.endswith(".qscale_weight") for k in all_specs)
    assert "mtp_layers.0.shortcut_moe_pre_norm.weight" not in all_specs
    assert vision_specs["vision_language_adapter.w_in.weight"] == ("BF16", (5632, 2048))
    assert vision_specs["vision_language_adapter.w_out.weight"] == ("BF16", (5632, 5632))

    assert _spec_bytes(backbone_specs) == _FLASH_BACKBONE_BYTES
    assert _spec_bytes(mtp_specs) == _FLASH_MTP_BYTES
    assert _spec_bytes(vision_specs) == _FLASH_VISION_BYTES
    assert _spec_bytes(all_specs) == _FLASH_STORED_BYTES

    # TP1/TP2/TP4/TP8 shard validation and exact continuation/page cost parity with recipe.py.
    for world_size in (1, 2, 4, 8):
        shard = TensorParallelShard(0, world_size)
        cfg.validate_shard(shard)
        shapes = planned_shard_shapes(cfg, shard)
        assert shapes["sparse_mqa.wo"] == (5632, (32 // world_size) * 256)
        assert shapes["gdp.A_log"] == (40 // world_size,)
        assert shapes["moe.experts.w1_weight"] == (512, cfg.local_expert_intermediate_for_block(None, shard), 1536 // 2)
        assert shapes["dense_ffn.w1"] == (22528 // world_size, 5632)

    resolved = resolve_recipe("nemochonk-flash")
    for world_size in (1, 2, 4, 8):
        shard = TensorParallelShard(0, world_size)
        spec_layout = continuation_layout(cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True)
        plain_layout = continuation_layout(
            cfg, shard, speculative_tokens=0, include_mtp=False, mtp_trailing_pages=False
        )
        spec_page = page_bytes(cfg, shard, include_mtp=True)
        plain_page = page_bytes(cfg, shard, include_mtp=False)

        assert resolved.checkpoint.ranks is not None and resolved.checkpoint.plain_ranks is not None
        assert resolved.checkpoint.ranks[world_size].state_row_bytes == spec_layout.row_bytes
        assert resolved.checkpoint.ranks[world_size].page_bytes == spec_page
        assert resolved.checkpoint.plain_ranks[world_size].state_row_bytes == plain_layout.row_bytes
        assert resolved.checkpoint.plain_ranks[world_size].page_bytes == plain_page


def test_flash_index_inventory_matches_100_percent() -> None:
    """Verify Flash expected_checkpoint_tensors matches all 77,432 keys of the real HF index when present."""
    index_path = _FLASH_INDEX_CANDIDATE or (_DEFAULT_FLASH_SNAPSHOT / "consolidated.safetensors.index.json")
    if not index_path.is_file():
        pytest.skip(f"Flash safetensors index not present at {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    cfg = Mistral5Config.from_dict(_flash_params_dict())
    expected = set(cfg.expected_checkpoint_tensors(include_mtp=True, include_vision=True))
    actual = set(index["weight_map"].keys())
    assert expected == actual, (
        f"missing={len(expected - actual)} ({sorted(expected - actual)[:5]}), "
        f"extra={len(actual - expected)} ({sorted(actual - expected)[:5]})"
    )
    assert index["metadata"]["total_size"] == _FLASH_STORED_BYTES


@pytest.mark.parametrize("alias", ["nemochonk-flash", "mistral5-flash", _FLASH_REPO, f"{_FLASH_REPO}@{_FLASH_REVISION}"])
def test_flash_recipe_resolution_aliases_cpu(alias: str) -> None:
    """Verify both Flash aliases and the pinned repository resolve cleanly alongside Nano."""
    resolved = resolve_recipe(alias)
    assert resolved.recipe is RECIPE
    assert resolved.recipe.name == "mistral5"
    assert resolved.checkpoint.repository == _FLASH_REPO
    assert resolved.checkpoint.revision == _FLASH_REVISION
    assert resolved.recipe.served_name(resolved.checkpoint) == _FLASH_SERVED_NAME
    assert resolved.checkpoint.stored_bytes == _FLASH_STORED_BYTES
    assert resolved.checkpoint.device_bytes == _FLASH_BACKBONE_BYTES + _FLASH_MTP_BYTES
    assert resolved.checkpoint.draft_bytes == _FLASH_MTP_BYTES
    assert resolved.recipe.checkpoint_tensor_parallel(resolved.checkpoint) == (1, 2, 4, 8)

    nano = resolve_recipe("nemochonk-nano")
    assert nano.recipe is RECIPE
    assert nano.recipe.served_name(nano.checkpoint) == "NemoChonk-Nano-95B-A7B-Preview"
    assert nano.recipe.checkpoint_tensor_parallel(nano.checkpoint) == (1, 2, 4)


def test_flash_filter_world_sizes_gates_tp1_tp2_to_offload_or_sm103_cpu() -> None:
    """Flash resident planning restricts non-SM103 topologies to TP4/TP8 while offload and SM103 allow TP1/TP2."""
    from ignition.parameters import ParameterContext

    flash = resolve_recipe("nemochonk-flash").checkpoint
    nano = resolve_recipe("nemochonk-nano").checkpoint
    params = RECIPE.parameters
    raw_flash = RECIPE.checkpoint_tensor_parallel(flash)
    raw_nano = RECIPE.checkpoint_tensor_parallel(nano)

    default_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash, root=params, defaults=params)
    assert params.filter_world_sizes(raw_flash, default_ctx) == (4, 8)

    sm120_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=flash, root=params, defaults=params, gpus=(_gpu(0, 96, 95),)
    )
    assert params.filter_world_sizes(raw_flash, sm120_ctx) == (4, 8)

    sm103_gpu = replace(_gpu(0, 288, 287), capability=(10, 3))
    sm103_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=flash, root=params, defaults=params, gpus=(sm103_gpu,)
    )
    assert params.filter_world_sizes(raw_flash, sm103_ctx) == (1, 2, 4, 8)

    offload_params = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True))
    offload_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=flash, root=offload_params, defaults=params, gpus=(_gpu(0, 72, 71),)
    )
    assert offload_params.filter_world_sizes(raw_flash, offload_ctx) == (1, 2, 4, 8)

    nano_ctx = ParameterContext(recipe=RECIPE, checkpoint=nano, root=params, defaults=params)
    assert params.filter_world_sizes(raw_nano, nano_ctx) == (1, 2, 4)


def test_flash_weight_budget_adjustments_and_scratch_rows_cpu() -> None:
    """Verify Flash checkpoint-specific draft-head/GDP weight adjustments, TP8 rejection, and DecoderScratch.rows."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters

    from hyperflare_recipes.parameters import DraftQuantizationParameters
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch
    from hyperflare_recipes.recipes.mistral5.recipe import (
        GDPQuantizationParameters,
        Mistral5Parameters,
        _FLASH_GDP_LAYERS,
        _FLASH_GDP_OUT_COLS,
        _FLASH_GDP_QKV_GATE_ROWS,
        _FLASH_HIDDEN_SIZE,
        _draft_head_bytes,
        _mxfp8_gdp_weight_savings,
    )

    flash_ckpt = resolve_recipe("nemochonk-flash").checkpoint
    base_bytes = 250_000_000_000
    for world_size in (4, 8):
        for fmt in ("nvfp4", "mxfp8"):
            draft_params = Mistral5Parameters(
                speculation=SpeculationParameters(draft_tokens=3),
                draft_quantization=DraftQuantizationParameters(
                    draft_head_quantization=fmt,
                    draft_head_choices=("nvfp4", "mxfp8"),
                ),
            )
            draft_ctx = ParameterContext(
                recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, root=draft_params
            )
            draft_params.validate(draft_ctx)
            expected_draft = _draft_head_bytes(fmt, world_size, hidden_size=_FLASH_HIDDEN_SIZE)
            assert draft_params.adjust_weights_bytes(base_bytes, draft_ctx) == base_bytes + expected_draft
            assert expected_draft > _draft_head_bytes(fmt, world_size)

    # TP4 has 128-aligned GDP dimensions (o_cols=640) and accepts --gdp-quantization mxfp8.
    tp4_gdp_params = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=3),
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="mxfp8",
            draft_head_choices=("nvfp4", "mxfp8"),
        ),
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
    )
    tp4_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=4, root=tp4_gdp_params)
    tp4_gdp_params.validate(tp4_ctx)
    expected_tp4_gdp = _mxfp8_gdp_weight_savings(
        4,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    )
    expected_tp4_draft = _draft_head_bytes("mxfp8", 4, hidden_size=_FLASH_HIDDEN_SIZE)
    assert tp4_gdp_params.adjust_weights_bytes(base_bytes, tp4_ctx) == base_bytes + expected_tp4_draft - expected_tp4_gdp
    assert expected_tp4_gdp > _mxfp8_gdp_weight_savings(4)

    # TP8 has non-128-aligned GDP wo_cols=320: validate() rejects with UsageError and planning probes do not crash.
    tp8_gdp_params = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=3),
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
    )
    tp8_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=8, root=tp8_gdp_params)
    assert tp8_gdp_params.adjust_weights_bytes(base_bytes, tp8_ctx) == base_bytes
    with pytest.raises(UsageError, match="128-aligned"):
        tp8_gdp_params.validate(tp8_ctx)

    raw = _flash_params_dict()
    raw["n_layers"] = 2
    raw["hybrid_layer_pattern"] = "M-"
    raw["dsa"]["sharing"] = "off,off"
    raw["dim"] = 256
    raw["n_heads"] = 4
    raw["hidden_dim"] = 256
    raw["gdp"]["n_qk_heads"] = 4
    raw["gdp"]["n_v_heads"] = 4
    raw["moe"]["expert_latent_dim"] = 128
    raw["moe"]["expert_hidden_dim"] = 256
    raw["moe"]["shared_expert_intermediate_size"] = 256
    raw["vocab_size"] = 512
    tiny_cfg = Mistral5Config.from_dict(raw)
    scratch = DecoderScratch.allocate(8, tiny_cfg, "cpu", world_size=1, compute_logits=False, allocate_mxfp8=False)
    assert scratch.mixer_mx is None and scratch.ffn_mx is None
    sliced = scratch.rows(4)
    assert sliced.mixer_mx is None and sliced.ffn_mx is None
    assert sliced.embed_out.shape == (4, 256)


@pytest.mark.parametrize(
    ("world_size", "gpu_gib", "use_mtp", "use_vision"),
    [
        (4, 96, True, True),
        (4, 96, False, True),
        (4, 96, True, False),
        (8, 96, True, True),
        (8, 48, True, True),
        (8, 48, False, False),
    ],
)
def test_flash_memory_planning_tp4_and_tp8_cpu(
    world_size: int,
    gpu_gib: int,
    use_mtp: bool,
    use_vision: bool,
) -> None:
    """Verify Ignition memory planning for Flash at TP4 and TP8 across MTP and vision settings."""
    resolved = resolve_recipe("nemochonk-flash")
    gpus = tuple(_gpu(i, gpu_gib, gpu_gib - 1) for i in range(world_size))
    params = replace(
        resolved.recipe.parameters,
        max_concurrency=4,
        prefill_chunk=2048,
        speculation=resolved.recipe.parameters.speculation if use_mtp else None,
        vision=resolved.recipe.parameters.vision if use_vision else None,
    )
    plan = planning.plan(
        resolved.recipe,
        resolved.checkpoint,
        gpus,
        selected=tuple(range(world_size)),
        parameters=params,
    )
    assert plan.fits
    assert plan.world_size == world_size
    assert plan.costs.page_bytes == (580_864 if use_mtp else 506_880)
    assert plan.costs.vision_bytes == 122_724_352 + 3_271_557_120 // world_size
    assert plan.costs.vision_slot_bytes == _FLASH_VISION_SLOT_BYTES
    assert plan.pages >= plan.minimum_pages

    # PreparationConfig accepts TP8 device tuples cleanly.
    prep_cfg = PreparationConfig(devices=tuple(range(world_size)))
    assert len(prep_cfg.devices) == world_size


@pytest.mark.parametrize(
    ("world_size", "include_vision", "include_mtp"),
    [(4, True, True), (4, False, False), (8, True, True), (8, False, True)],
)
def test_flash_native_contract_validation_cpu(
    world_size: int,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    """Validate Helios ModelContract on Flash's 52-block / 12-attention / 40-GDP geometry."""
    import flare_heliopause

    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    if validate_contract is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    model_cfg = Mistral5Config.from_dict(_flash_params_dict())
    shard = TensorParallelShard(0, world_size)
    params = replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=256,
        speculation=RECIPE.parameters.speculation if include_mtp else None,
        vision=replace(RECIPE.parameters.vision, language_model_only=not include_vision),
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(world_size)), pages=8)
    slots = cfg.request_capacity
    blocks = cfg.context // PAGE_TOKENS
    pool = Mistral5StatePool.for_model(
        model_cfg,
        slots + 3,
        cfg.preparation_pages,
        "cpu",
        shard=shard,
        speculative_tokens=cfg.max_draft_tokens,
        include_mtp=include_mtp,
        mtp_trailing_pages=include_mtp,
    )
    mask_words = (frontend.VOCABULARY + 31) // 32
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros(slots, dtype=torch.int64),
        "row_slot_ids": torch.zeros(slots, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int32),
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
        draft_lag=1 if include_mtp else None,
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
    validate_contract(manifest, json.dumps(model_contract))

    codec_fields = model_contract["cache"]["codec_layout"]["fields"]
    index_fields = [f for f in codec_fields if f["buffer"].endswith(".index_k")]
    assert len(index_fields) == (13 if include_mtp else 12)
    assert all(f["encoding"] == int(contract.c.CodecEncoding.INDEX_132) for f in index_fields)
    assert TEMPLATE_TOKEN_SEGMENTS >= 0


# ---------------------------------------------------------------------------
# 2. SM120 synthetic GPU parity tests at exact Flash geometry
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("local_heads", [40, 10, 5])
@torch.no_grad()
def test_flash_gdp_parity_cuda(local_heads: int) -> None:
    """Verify PreparedGDP at Flash TP1/TP4/TP8 head counts with decay_lower_bound=-20.0."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.config import GDPConfig
    from hyperflare_recipes.recipes.mistral5.gdp import (
        GDPMetadata,
        GDPRecords,
        GDPScratch,
        PreparedGDP,
    )
    from hyperflare_recipes.recipes.mistral5.pool import GDPState
    from hyperflare_recipes.recipes.mistral5.reference import gdp_layer_ref
    from hyperflare_recipes.recipes.mistral5.weights import GDPWeights

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        dim = 5632
        gdp_cfg = GDPConfig(
            n_qk_heads=local_heads,
            n_v_heads=local_heads,
            qk_head_dim=128,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="mamba2",
            decay_activation="softplus",
            decay_lower_bound=-20.0,
            num_householder=3,
        )
        gen = torch.Generator(device=device)
        gen.manual_seed(100 + local_heads)
        scale = 0.02

        wq = torch.randn((gdp_cfg.q_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        wk = torch.randn((gdp_cfg.k_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        wv = torch.randn((gdp_cfg.v_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        wo_gate = torch.randn((gdp_cfg.output_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        w_decay = torch.randn((gdp_cfg.decay_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        w_beta = torch.randn((gdp_cfg.beta_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        wo = torch.randn((dim, gdp_cfg.output_dim), dtype=torch.bfloat16, device=device, generator=gen) * scale
        q_conv = torch.randn((gdp_cfg.q_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        k_conv = torch.randn((gdp_cfg.k_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        v_conv = torch.randn((gdp_cfg.v_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        # Push head 0 strongly negative so decay hits the -20.0 lower clamp.
        a_log = torch.randn((local_heads,), dtype=torch.float32, device=device, generator=gen) * 0.3
        dt_bias = torch.randn((local_heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
        a_log[0] = 3.5
        dt_bias[0] = 5.0
        o_norm = torch.ones((gdp_cfg.output_dim,), dtype=torch.bfloat16, device=device)

        weights = GDPWeights(
            wqkv_gate=torch.cat((wq, wk, wv, wo_gate), dim=0).contiguous(),
            w_decay_beta=torch.cat((w_decay, w_beta), dim=0).contiguous(),
            wo=wo.contiguous(),
            conv1d=torch.cat((q_conv, k_conv, v_conv), dim=0).contiguous(),
            A_log=a_log.contiguous(),
            dt_bias=dt_bias.contiguous(),
            o_norm=o_norm.contiguous(),
            q_dim=gdp_cfg.q_dim,
            k_dim=gdp_cfg.k_dim,
            v_dim=gdp_cfg.v_dim,
            output_dim=gdp_cfg.output_dim,
            local_heads=local_heads,
        )
        raw_ref = {
            "wq.weight": wq,
            "wk.weight": wk,
            "wv.weight": wv,
            "wo_gate.weight": wo_gate,
            "w_decay.weight": w_decay,
            "w_beta.weight": w_beta,
            "wo.weight": wo,
            "q_conv1d.weight": q_conv,
            "k_conv1d.weight": k_conv,
            "v_conv1d.weight": v_conv,
            "decay.A_log": a_log,
            "decay.dt_bias": dt_bias,
            "o_norm.weight": o_norm,
        }

        conv_state = torch.zeros((4, gdp_cfg.conv_dim, 6), dtype=torch.bfloat16, device=device)
        rec_state = torch.zeros((4, local_heads, 64, 128), dtype=torch.float32, device=device)
        state = GDPState(conv_state=conv_state, recurrent_state=rec_state)

        t_pre = 24
        x_pre = torch.randn((t_pre, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        x_dec = torch.randn((4, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

        ref_pre, ref_conv, ref_ssm = gdp_layer_ref(x_pre, raw_ref, gdp_cfg)
        ref_dec, _, ref_dec_ssm = gdp_layer_ref(x_dec, raw_ref, gdp_cfg, conv_state=ref_conv, ssm_state=ref_ssm)
        ref_v2, _, ref_v2_ssm = gdp_layer_ref(x_dec[:2], raw_ref, gdp_cfg, conv_state=ref_conv, ssm_state=ref_ssm)

        arena = ScratchArena(device)
        meta_pre = GDPMetadata.allocate(1, device)
        meta_dec = GDPMetadata.allocate(1, device)
        meta_ver = GDPMetadata.allocate(1, device)
        scratch_pre = GDPScratch.allocate(t_pre, dim, gdp_cfg, device)
        scratch_dec = GDPScratch.allocate(1, dim, gdp_cfg, device)
        scratch_ver = GDPScratch.allocate(4, dim, gdp_cfg, device)
        ver_records = GDPRecords.allocate(1, local_heads, 4, device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            gdp_pre = PreparedGDP(
                weights, gdp_cfg, torch.zeros_like(x_pre), scratch_pre, state, meta_pre,
                mode="prefill", session=session, name="flash.gdp.pre", workspace=arena,
            )
            gdp_dec = PreparedGDP(
                weights, gdp_cfg, torch.zeros((1, dim), dtype=torch.bfloat16, device=device),
                scratch_dec, state, meta_dec,
                mode="decode", session=session, name="flash.gdp.dec", workspace=arena,
            )
            gdp_ver = PreparedGDP(
                weights, gdp_cfg, torch.zeros_like(x_dec), scratch_ver, state, meta_ver,
                mode="verify", session=session, name="flash.gdp.ver", max_width=4,
                records=ver_records, workspace=arena,
            )
            session.freeze()
            arena.finalize()
            arena.freeze()

            meta_pre.query_start_loc.copy_(torch.tensor([0, t_pre], dtype=torch.int32, device=device))
            meta_pre.state_slot_ids[0] = 1
            meta_pre.state_is_fresh[0] = True
            meta_pre.initial_state_indices[0] = 0
            meta_pre.final_state_indices[0] = 1
            meta_pre.num_seqs[0] = 1
            meta_pre.num_tokens[0] = t_pre
            out_pre = gdp_pre(x_pre).clone()

            assert _cosine(out_pre, ref_pre) > 0.9999
            assert _cosine(rec_state[1], ref_ssm) > 0.9999
            # Copy slot 1 -> slot 2 for verify + commit check.
            conv_state[2].copy_(conv_state[1])
            rec_state[2].copy_(rec_state[1])

            meta_dec.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            meta_dec.state_slot_ids[0] = 1
            meta_dec.state_is_fresh[0] = False
            meta_dec.num_accepted_tokens[0] = 1
            meta_dec.initial_state_indices[0] = 1
            meta_dec.final_state_indices[0] = 1
            meta_dec.num_seqs[0] = 1
            meta_dec.num_tokens[0] = 1
            dec_outs = [gdp_dec(x_dec[step : step + 1].contiguous()).clone() for step in range(4)]
            dec_stacked = torch.cat(dec_outs, dim=0)
            assert _cosine(dec_stacked, ref_dec) > 0.9999
            assert _cosine(rec_state[1], ref_dec_ssm) > 0.9999

            meta_ver.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32, device=device))
            meta_ver.state_slot_ids[0] = 2
            meta_ver.state_is_fresh[0] = False
            meta_ver.num_accepted_tokens[0] = 1
            meta_ver.initial_state_indices[0] = 2
            meta_ver.final_state_indices[0] = 2
            meta_ver.num_seqs[0] = 1
            meta_ver.num_tokens[0] = 4
            ver_out = gdp_ver(x_dec).clone()
            assert _cosine(ver_out, dec_stacked) > 0.99995
            gdp_ver.commit(
                source_state_indices=torch.tensor([2], dtype=torch.int64, device=device),
                accepted_lens=torch.tensor([2], dtype=torch.int32, device=device),
                num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
            )
            assert _cosine(rec_state[2], ref_v2_ssm) > 0.9999
            assert _cosine(ver_out[:2], ref_v2) > 0.9999
    finally:
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_sparse_mqa_and_dsa_indexer_parity_cuda() -> None:
    """Verify Flash TP4 Sparse MQA + 8-head DSA indexer with BF16 linears at short and L>2048 contexts."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.attention import (
        PreparedSparseMQA,
        SparseMQAMetadata,
        SparseMQAScratch,
    )
    from hyperflare_recipes.recipes.mistral5.pool import SparseMQACacheView
    from hyperflare_recipes.recipes.mistral5.reference import dsa_indexer_ref, sparse_mqa_layer_ref
    from hyperflare_recipes.recipes.mistral5.weights import DSAIndexerWeights, SparseMQAWeights

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        # Rank-local Flash TP4 Sparse MQA geometry (8 Q heads, 1 KV head, 8 DSA heads, BF16 linears).
        raw = _flash_params_dict()
        raw["n_heads"] = 8
        cfg = Mistral5Config.from_dict(raw)
        dim = cfg.dim
        q_size = cfg.n_heads * cfg.head_dim
        kv_size = cfg.n_kv_heads * cfg.head_dim
        dsa = cfg.dsa

        gen = torch.Generator(device=device)
        gen.manual_seed(202)
        s = 0.02
        wq = torch.randn((q_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wk = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wv = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wo = torch.randn((dim, q_size), dtype=torch.bfloat16, device=device, generator=gen) * s
        q_norm_w = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        q_norm_b = torch.zeros((dim,), dtype=torch.bfloat16, device=device)
        k_norm_w = torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device)
        k_norm_b = torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device)
        wq_b = torch.randn((dsa.n_heads * dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wk_idx = torch.randn((dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        w_proj = torch.randn((dsa.n_heads, dim), dtype=torch.bfloat16, device=device, generator=gen) * s

        weights = SparseMQAWeights(
            qkv_proj=torch.cat((wq, wk, wv), dim=0).contiguous(),
            wo=wo.contiguous(),
            indexer=DSAIndexerWeights(
                q_input_norm_weight=q_norm_w,
                q_input_norm_bias=q_norm_b,
                wq_b=wq_b.contiguous(),
                wk_weights_proj=torch.cat((wk_idx, w_proj), dim=0).contiguous(),
                k_norm_weight=k_norm_w,
                k_norm_bias=k_norm_b,
                head_dim=dsa.head_dim,
                n_heads=dsa.n_heads,
            ),
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=cfg.n_heads,
        )
        raw_attn = {
            "wq.weight": wq,
            "wk.weight": wk,
            "wv.weight": wv,
            "wo.weight": wo,
            "indexer.q_input_norm.weight": q_norm_w,
            "indexer.q_input_norm.bias": q_norm_b,
            "indexer.wq_b.weight": wq_b,
            "indexer.wk.weight": wk_idx,
            "indexer.weights_proj.weight": w_proj,
            "indexer.k_norm.weight": k_norm_w,
            "indexer.k_norm.bias": k_norm_b,
        }

        num_pages = 40
        cache = SparseMQACacheView(
            key_cache=torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            value_cache=torch.zeros((num_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            key_scales=torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            value_scales=torch.zeros((num_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            index_k_cache=torch.zeros((num_pages, PAGE_TOKENS * 132), dtype=torch.uint8, device=device),
            fp8_kv_cache=True,
        )
        chunk = 128
        meta_pre = SparseMQAMetadata.allocate(chunk, 1, num_pages, device, shared_page_table=True)
        meta_dec = SparseMQAMetadata.allocate(1, 1, num_pages, device, shared_page_table=False)
        scratch_pre = SparseMQAScratch.allocate(chunk, cfg, device, has_indexer=True)
        scratch_dec = SparseMQAScratch.allocate(1, cfg, device, has_indexer=True)
        arena = ScratchArena(device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            mqa_pre = PreparedSparseMQA(
                weights, cfg, torch.zeros((chunk, dim), dtype=torch.bfloat16, device=device),
                scratch_pre, cache, meta_pre, mode="prefill", session=session,
                name="flash.mqa.pre", workspace=arena,
            )
            mqa_dec = PreparedSparseMQA(
                weights, cfg, torch.zeros((1, dim), dtype=torch.bfloat16, device=device),
                scratch_dec, cache, meta_dec, mode="decode", session=session,
                name="flash.mqa.dec", workspace=arena,
            )
            session.freeze()
            arena.finalize()
            arena.freeze()

            # (a) Short-context prefill (T=64) parity.
            x_short = torch.randn((64, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            x_pad = torch.zeros((chunk, dim), dtype=torch.bfloat16, device=device)
            x_pad[:64].copy_(x_short)
            meta_pre.clear()
            pages = torch.arange(num_pages, dtype=torch.int32, device=device)
            meta_pre.page_table[0].copy_(pages)
            pos = torch.arange(64, dtype=torch.int64, device=device)
            meta_pre.positions[:64].copy_(pos)
            meta_pre.slots[:64].copy_(pos)
            meta_pre.cache_lengths[:64].copy_((pos + 1).to(torch.int32))
            out_short = mqa_pre(x_pad)[:64].clone()
            ref_short, _ = sparse_mqa_layer_ref(x_short, raw_attn, cfg, has_indexer=True, quantize_activation=False)
            assert _cosine(out_short, ref_short) > 0.999

            # (b) Long-context L=2304 (> topk=2048): chunked prefill + 1-token decode parity.
            cache.key_cache.zero_()
            cache.value_cache.zero_()
            cache.key_scales.zero_()
            cache.value_scales.zero_()
            cache.index_k_cache.zero_()

            seq_len = 2304
            x_long = torch.randn((seq_len, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
            for start in range(0, seq_len - 1, chunk):
                stop = min(start + chunk, seq_len - 1)
                n = stop - start
                x_chunk = torch.zeros((chunk, dim), dtype=torch.bfloat16, device=device)
                x_chunk[:n].copy_(x_long[start:stop])
                meta_pre.clear()
                meta_pre.page_table[0].copy_(pages)
                cpos = torch.arange(start, stop, dtype=torch.int64, device=device)
                meta_pre.positions[:n].copy_(cpos)
                meta_pre.slots[:n].copy_(cpos)
                meta_pre.cache_lengths[:n].copy_((cpos + 1).to(torch.int32))
                mqa_pre(x_chunk)

            meta_dec.clear()
            meta_dec.page_table[0].copy_(pages)
            meta_dec.token_page_table[0].copy_(pages)
            meta_dec.positions[0] = seq_len - 1
            meta_dec.slots[0] = seq_len - 1
            meta_dec.cache_lengths[0] = seq_len
            out_dec = mqa_dec(x_long[-1:].contiguous()).clone()
            sel_gpu = mqa_dec.last_selected_positions[0].clone()
            assert int((sel_gpu >= 0).sum().item()) == dsa.topk

            # Reference topk overlap and attention output parity for final token at L=2304.
            raw_idx = {k.removeprefix("indexer."): v for k, v in raw_attn.items() if k.startswith("indexer.")}
            ref_topk_all, _ = dsa_indexer_ref(x_long, raw_idx, dsa, quantize_activation=False)
            ref_sel_set = set(ref_topk_all[-1].tolist())
            gpu_sel_set = set(sel_gpu.tolist())
            overlap = len(ref_sel_set & gpu_sel_set) / dsa.topk
            assert overlap > 0.98, f"Flash 8-head DSA top-2048 overlap at L=2304 was {overlap:.4f}"

            ref_long, _ = sparse_mqa_layer_ref(x_long, raw_attn, cfg, has_indexer=True, quantize_activation=False)
            assert _cosine(out_dec, ref_long[-1:]) > 0.998
    finally:
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_latent_moe_logit_bias_parity_cuda() -> None:
    """Verify Flash TP4 Latent MoE with logit-space router bias, BF16 shared expert, and padding mask."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.moe import (
        LatentMoEScratch,
        PreparedLatentMoE,
        _PreparedLogitBiasRouter,
    )
    from hyperflare_recipes.recipes.mistral5.reference import latent_moe_ref, sigmoid_bias_routing_ref
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights
    from hyperflare_recipes.components.moe import RouterScratch

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        # Rank-local Flash TP4 MoE geometry (dim=5632, d_lat=1536, local I=1792, E=512, logit bias).
        raw = _flash_params_dict()
        raw["moe"]["expert_hidden_dim"] = 1792
        cfg = Mistral5Config.from_dict(raw)
        moe = cfg.moe
        dim = cfg.dim
        lat = moe.expert_latent_dim
        inter = moe.expert_hidden_dim

        # (a) Targeted unit check: logit-space bias genuinely diverges from score-space bias and matches ref.
        gen = torch.Generator(device=device)
        gen.manual_seed(303)
        logits = torch.randn((8, moe.num_experts), dtype=torch.float32, device=device, generator=gen) * 3.0
        bias = torch.randn((moe.num_experts,), dtype=torch.float32, device=device, generator=gen) * 1.5
        ref_w_logit, ref_id_logit = sigmoid_bias_routing_ref(
            logits, bias, topk=moe.num_experts_per_tok, routed_scale=moe.routed_scale, bias_space="logit"
        )
        _, ref_id_score = sigmoid_bias_routing_ref(
            logits, bias, topk=moe.num_experts_per_tok, routed_scale=moe.routed_scale, bias_space="score"
        )
        assert not torch.equal(ref_id_logit, ref_id_score), "test fixture must separate logit vs score routing"

        r_scratch = RouterScratch.allocate(8, device, experts=moe.num_experts, top_k=moe.num_experts_per_tok)
        valid_toks = torch.tensor([5], dtype=torch.int32, device=device)
        router = _PreparedLogitBiasRouter(
            logits, r_scratch, routed_scaling_factor=moe.routed_scale, correction_bias=bias, num_valid_tokens=valid_toks
        )
        router(logits)
        assert torch.equal(r_scratch.ids[:5], ref_id_logit[:5])
        torch.testing.assert_close(r_scratch.weights[:5], ref_w_logit[:5], atol=1e-5, rtol=1e-5)
        assert torch.all(r_scratch.ids[5:] == -1)
        assert torch.all(r_scratch.weights[5:] == 0.0)
        assert torch.all(r_scratch.selected_logits[5:] == 0.0)

        # Functional mode with dynamic num_valid_tokens override.
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            router.functional(session=session)
            routes_fn = router(logits, num_valid_tokens=torch.tensor([3], dtype=torch.int32, device=device))
            assert routes_fn is not None
            assert torch.equal(routes_fn.ids[:3], ref_id_logit[:3])
            torch.testing.assert_close(routes_fn.weights[:3], ref_w_logit[:3], atol=1e-5, rtol=1e-5)
            assert torch.all(routes_fn.ids[3:] == -1)
            assert torch.all(routes_fn.weights[3:] == 0.0)

        # (b) Full Flash TP4 PreparedLatentMoE parity (MXFP4 routed + BF16 shared) vs latent_moe_ref.
        tokens = 8
        gate_w = torch.randn((moe.num_experts, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        down_w = torch.randn((lat, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        lat_norm = torch.ones((lat,), dtype=torch.bfloat16, device=device)
        up_w = torch.randn((dim, lat), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        shared_w1 = torch.randn((inter, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        shared_w2 = torch.randn((dim, inter), dtype=torch.bfloat16, device=device, generator=gen) * 0.02

        w1_u8, s1_u8, w2_u8, s2_u8 = _make_mxfp4_weights(moe.num_experts, lat, inter, device, seed=304)
        prepared_experts = _prepare_b12x_mxfp4_experts(w1_u8, s1_u8, w2_u8, s2_u8, clamp_scale=16.0)
        moe_weights = LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=None,
            gate=gate_w,
            router_biases=bias,
            routed_expert_down_proj=down_w,
            routed_expert_norm=lat_norm,
            routed_expert_up_proj=up_w,
            experts=prepared_experts,
            shared_experts=UngatedMLPWeights(w1=shared_w1, w2=shared_w2),
        )
        raw_moe: dict[str, torch.Tensor] = {
            "gate.weight": gate_w,
            "router_biases": bias,
            "routed_expert_down_proj.weight": down_w,
            "routed_expert_norm.weight": lat_norm,
            "routed_expert_up_proj.weight": up_w,
            "shared_experts.w1.weight": shared_w1,
            "shared_experts.w2.weight": shared_w2,
        }
        for e in range(moe.num_experts):
            raw_moe[f"experts.{e}.w1.weight"] = w1_u8[e]
            raw_moe[f"experts.{e}.w1.weight_scale"] = s1_u8[e]
            raw_moe[f"experts.{e}.w2.weight"] = w2_u8[e]
            raw_moe[f"experts.{e}.w2.weight_scale"] = s2_u8[e]

        x_sc = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        x_ffn = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        scratch = LatentMoEScratch.allocate(tokens, dim, moe, device)
        arena = ScratchArena(device)
        all_valid = torch.tensor([tokens], dtype=torch.int32, device=device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            layer = PreparedLatentMoE(
                moe_weights, moe, torch.zeros_like(x_sc), torch.zeros_like(x_ffn), scratch,
                session=session, name="flash.moe", routed_workspace=arena,
                clamp_scale=16.0, norm_eps=cfg.norm_eps, num_valid_tokens=all_valid,
            )
            session.freeze()
            arena.finalize()
            arena.freeze()

            routed_out, shared_out = layer(x_sc, x_ffn)
            ref_routed, ref_shared = latent_moe_ref(
                x_ffn, x_sc, raw_moe, moe, clamp_scale=16.0, norm_eps=cfg.norm_eps, quantize_activation=True
            )
            assert _cosine(routed_out, ref_routed) > 0.99
            assert _cosine(shared_out, ref_shared) > 0.9999
    finally:
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_ungated_mlp_bf16_parity_cuda() -> None:
    """Verify Flash TP4 BF16 PreparedUngatedMLP (dim=5632, I=5632, clamped_relu2(16.0))."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.mlp import PreparedUngatedMLP, UngatedMLPScratch
    from hyperflare_recipes.recipes.mistral5.reference import dense_ffn_ref

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        dim, inter, tokens = 5632, 5632, 16
        gen = torch.Generator(device=device)
        gen.manual_seed(404)
        x = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        w1 = torch.randn((inter, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        w2 = torch.randn((dim, inter), dtype=torch.bfloat16, device=device, generator=gen) * 0.02

        scratch = UngatedMLPScratch.allocate(tokens, dim, inter, device)
        arena = ScratchArena(device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            mlp = PreparedUngatedMLP(
                torch.zeros_like(x), w1, w2,
                scratch.projected, scratch.intermediate, scratch.output,
                session=session, name="flash.dense_ffn", workspace=arena, clamp_scale=16.0,
            )
            session.freeze()
            arena.finalize()
            arena.freeze()

            out = mlp(x).clone()
            ref = dense_ffn_ref(x, w1, None, w2, None, clamp_scale=16.0, quantize_activation=False)
            assert _cosine(out, ref) > 0.9999
    finally:
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_decoder_bf16_skips_mxfp8_scratch_and_matches_ref_cuda() -> None:
    """Verify PreparedMistral5Decoder skips MXFP8 scratch on BF16 Flash blocks and matches fused_block_ref."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.reference import fused_block_ref
    from hyperflare_recipes.recipes.mistral5.weights import (
        BlockWeights,
        GDPWeights,
        Mistral5Weights,
        WideResidualWeights,
    )

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        # 1-block Flash TP4 GDP + BF16 dense FFN decoder.
        raw = _flash_params_dict()
        raw["n_layers"] = 2
        raw["hybrid_layer_pattern"] = "M-"
        raw["dsa"]["sharing"] = "off,off"
        raw["n_heads"] = 8
        raw["hidden_dim"] = 5632
        raw["gdp"]["n_qk_heads"] = 10
        raw["gdp"]["n_v_heads"] = 10
        raw["moe"]["expert_hidden_dim"] = 1792
        cfg = Mistral5Config.from_dict(raw)
        dim = cfg.dim
        gdp = cfg.gdp

        gen = torch.Generator(device=device)
        gen.manual_seed(505)
        s = 0.02

        def _wr():
            return WideResidualWeights(
                read_logit=torch.randn((3,), dtype=torch.float32, device=device, generator=gen) * 0.2,
                write_logit=torch.randn((3,), dtype=torch.float32, device=device, generator=gen) * 0.2,
                retention_logit=torch.full((3,), 2.0, dtype=torch.float32, device=device),
            )

        attn_conn = _wr()
        ffn_conn = _wr()
        attn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        ffn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)

        wq = torch.randn((gdp.q_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wk = torch.randn((gdp.k_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wv = torch.randn((gdp.v_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wo_gate = torch.randn((gdp.output_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        w_decay = torch.randn((gdp.decay_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        w_beta = torch.randn((gdp.beta_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wo = torch.randn((dim, gdp.output_dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        q_conv = torch.randn((gdp.q_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        k_conv = torch.randn((gdp.k_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        v_conv = torch.randn((gdp.v_dim, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        a_log = torch.zeros((gdp.n_v_heads,), dtype=torch.float32, device=device)
        dt_bias = torch.zeros((gdp.n_v_heads,), dtype=torch.float32, device=device)
        o_norm = torch.ones((gdp.output_dim,), dtype=torch.bfloat16, device=device)
        w1 = torch.randn((cfg.hidden_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        w2 = torch.randn((dim, cfg.hidden_dim), dtype=torch.bfloat16, device=device, generator=gen) * s

        block_w = BlockWeights(
            spec=cfg.blocks[0],
            attention_norm=attn_norm,
            attention_connection=attn_conn,
            mixer=GDPWeights(
                wqkv_gate=torch.cat((wq, wk, wv, wo_gate), dim=0).contiguous(),
                w_decay_beta=torch.cat((w_decay, w_beta), dim=0).contiguous(),
                wo=wo.contiguous(),
                conv1d=torch.cat((q_conv, k_conv, v_conv), dim=0).contiguous(),
                A_log=a_log,
                dt_bias=dt_bias,
                o_norm=o_norm,
                q_dim=gdp.q_dim,
                k_dim=gdp.k_dim,
                v_dim=gdp.v_dim,
                output_dim=gdp.output_dim,
                local_heads=gdp.n_v_heads,
            ),
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=UngatedMLPWeights(w1=w1, w2=w2),
        )
        model_w = Mistral5Weights(
            config=cfg,
            shard=TensorParallelShard(0, 1),
            embedding=torch.zeros((16, dim), dtype=torch.bfloat16, device=device),
            readout_logit=torch.zeros((3,), dtype=torch.float32, device=device),
            norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            lm_head=torch.zeros((16, dim), dtype=torch.bfloat16, device=device),
            blocks=(block_w,),
            mtp=None,
            allocated_bytes=0,
        )
        pool = Mistral5StatePool.for_model(cfg, slots=2, pages=2, device=device, include_mtp=False)
        meta = Mistral5Metadata.allocate(8, 1, 2, device, shared_page_table=True)
        ws = DecoderWorkspaces.create(device, stream_overlap=False)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            dec = PreparedMistral5Decoder(
                model_w, pool, meta, mode="prefill", session=session,
                workspace=ws.main, moe_workspace=ws.moe, stream_overlap=False,
                compute_logits=False, name="flash.dec.bf16",
            )
            session.freeze()
            ws.finalize()
            ws.freeze()

            assert dec.scratch.mixer_mx is None
            assert dec.scratch.ffn_mx is None

            emb = torch.randn((8, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
            meta.populate_single_sequence(list(range(8)), start_pos=0, state_slot=1)
            dec.forward_embeddings(emb)

            raw_mixer = {
                "attention_norm.weight": attn_norm,
                "attention_connection.reader.read_logit": attn_conn.read_logit,
                "attention_connection.writer.write_logit": attn_conn.write_logit,
                "attention_connection.writer.discount.retention_logit": attn_conn.retention_logit,
                "attention.wq.weight": wq,
                "attention.wk.weight": wk,
                "attention.wv.weight": wv,
                "attention.wo_gate.weight": wo_gate,
                "attention.w_decay.weight": w_decay,
                "attention.w_beta.weight": w_beta,
                "attention.wo.weight": wo,
                "attention.q_conv1d.weight": q_conv,
                "attention.k_conv1d.weight": k_conv,
                "attention.v_conv1d.weight": v_conv,
                "attention.decay.A_log": a_log,
                "attention.decay.dt_bias": dt_bias,
                "attention.o_norm.weight": o_norm,
            }
            raw_ffn = {
                "ffn_norm.weight": ffn_norm,
                "ffn_connection.reader.read_logit": ffn_conn.read_logit,
                "ffn_connection.writer.write_logit": ffn_conn.write_logit,
                "ffn_connection.writer.discount.retention_logit": ffn_conn.retention_logit,
                "ffn.ffn.w1.weight": w1,
                "ffn.ffn.w2.weight": w2,
            }
            streams_ref = emb.unsqueeze(1).expand(-1, 3, -1).contiguous()
            streams_ref, _ = fused_block_ref(
                streams_ref, block_w.spec, raw_mixer, raw_ffn, cfg, quantize_activation=False
            )
            assert _cosine(dec.scratch.streams, streams_ref) > 0.9999
    finally:
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_sequential_mtp_parity_and_cuda_graph_cuda() -> None:
    """Verify Flash TP4 sequential MTP (shortcut_moe=False, logit bias, 8 DSA heads, BF16 linears)."""
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.reference import mtp_layer_ref
    from hyperflare_recipes.recipes.mistral5.weights import (
        DSAIndexerWeights,
        LatentMoEWeights,
        MTPWeights,
        SparseMQAWeights,
    )

    device = _require_cuda()
    torch.cuda.set_device(device)
    mtp = None
    try:
        # Exact Flash TP4 sequential MTP geometry with compact vocab (4096) for fast synthetic lm_head.
        raw = _flash_params_dict()
        raw["vocab_size"] = 4096
        raw["n_heads"] = 8
        raw["moe"]["expert_hidden_dim"] = 1792
        cfg = Mistral5Config.from_dict(raw)
        assert cfg.mtp is not None and cfg.mtp.shortcut_moe is False
        assert cfg.moe.router_bias_space == "logit"

        dim = cfg.dim
        q_size = cfg.n_heads * cfg.head_dim
        kv_size = cfg.n_kv_heads * cfg.head_dim
        dsa = cfg.mtp.dsa
        assert dsa is not None and dsa.n_heads == 8
        moe = cfg.moe
        lat = moe.expert_latent_dim
        inter = moe.expert_hidden_dim

        gen = torch.Generator(device=device)
        gen.manual_seed(606)
        s = 0.02

        tok_emb = torch.randn((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        lm_head = torch.randn((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        norm_e = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        norm_h = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        mtp_linear = torch.randn((dim, 2 * dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        mtp_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        attn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        ffn_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)

        wq = torch.randn((q_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wk = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wv = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wo = torch.randn((dim, q_size), dtype=torch.bfloat16, device=device, generator=gen) * s
        q_in_w = torch.ones((dim,), dtype=torch.bfloat16, device=device)
        q_in_b = torch.zeros((dim,), dtype=torch.bfloat16, device=device)
        k_n_w = torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device)
        k_n_b = torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device)
        wq_b = torch.randn((dsa.n_heads * dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        wk_idx = torch.randn((dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        w_proj = torch.randn((dsa.n_heads, dim), dtype=torch.bfloat16, device=device, generator=gen) * s

        gate_w = torch.randn((moe.num_experts, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        router_biases = torch.randn((moe.num_experts,), dtype=torch.float32, device=device, generator=gen) * 1.2
        down_w = torch.randn((lat, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        lat_norm = torch.ones((lat,), dtype=torch.bfloat16, device=device)
        up_w = torch.randn((dim, lat), dtype=torch.bfloat16, device=device, generator=gen) * s
        sh_w1 = torch.randn((inter, dim), dtype=torch.bfloat16, device=device, generator=gen) * s
        sh_w2 = torch.randn((dim, inter), dtype=torch.bfloat16, device=device, generator=gen) * s
        w1_u8, s1_u8, w2_u8, s2_u8 = _make_mxfp4_weights(moe.num_experts, lat, inter, device, seed=607)
        prepared_experts = _prepare_b12x_mxfp4_experts(w1_u8, s1_u8, w2_u8, s2_u8, clamp_scale=16.0)

        mtp_weights = MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=mtp_linear,
            norm=mtp_norm,
            attention_norm=attn_norm,
            attention=SparseMQAWeights(
                qkv_proj=torch.cat((wq, wk, wv), dim=0).contiguous(),
                wo=wo.contiguous(),
                indexer=DSAIndexerWeights(
                    q_input_norm_weight=q_in_w,
                    q_input_norm_bias=q_in_b,
                    wq_b=wq_b.contiguous(),
                    wk_weights_proj=torch.cat((wk_idx, w_proj), dim=0).contiguous(),
                    k_norm_weight=k_n_w,
                    k_norm_bias=k_n_b,
                    head_dim=dsa.head_dim,
                    n_heads=dsa.n_heads,
                ),
                q_size=q_size,
                kv_size=kv_size,
                local_q_heads=cfg.n_heads,
            ),
            ffn_norm=ffn_norm,
            ffn=LatentMoEWeights(
                shortcut_read_logit=None,
                shortcut_norm=None,
                gate=gate_w,
                router_biases=router_biases,
                routed_expert_down_proj=down_w,
                routed_expert_norm=lat_norm,
                routed_expert_up_proj=up_w,
                experts=prepared_experts,
                shared_experts=UngatedMLPWeights(w1=sh_w1, w2=sh_w2),
            ),
        )
        raw_mtp: dict[str, torch.Tensor] = {
            "mtp_norm_e.weight": norm_e,
            "mtp_norm_h.weight": norm_h,
            "mtp_linear.weight": mtp_linear,
            "mtp_norm.weight": mtp_norm,
            "mtp_layers.0.attention_norm.weight": attn_norm,
            "mtp_layers.0.attention.wq.weight": wq,
            "mtp_layers.0.attention.wk.weight": wk,
            "mtp_layers.0.attention.wv.weight": wv,
            "mtp_layers.0.attention.wo.weight": wo,
            "mtp_layers.0.attention.indexer.q_input_norm.weight": q_in_w,
            "mtp_layers.0.attention.indexer.q_input_norm.bias": q_in_b,
            "mtp_layers.0.attention.indexer.wq_b.weight": wq_b,
            "mtp_layers.0.attention.indexer.wk.weight": wk_idx,
            "mtp_layers.0.attention.indexer.weights_proj.weight": w_proj,
            "mtp_layers.0.attention.indexer.k_norm.weight": k_n_w,
            "mtp_layers.0.attention.indexer.k_norm.bias": k_n_b,
            "mtp_layers.0.ffn_norm.weight": ffn_norm,
            "mtp_layers.0.gate.weight": gate_w,
            "mtp_layers.0.router_biases": router_biases,
            "mtp_layers.0.routed_expert_down_proj.weight": down_w,
            "mtp_layers.0.routed_expert_norm.weight": lat_norm,
            "mtp_layers.0.routed_expert_up_proj.weight": up_w,
            "mtp_layers.0.shared_experts.w1.weight": sh_w1,
            "mtp_layers.0.shared_experts.w2.weight": sh_w2,
        }
        for e in range(moe.num_experts):
            raw_mtp[f"mtp_layers.0.experts.{e}.w1.weight"] = w1_u8[e]
            raw_mtp[f"mtp_layers.0.experts.{e}.w1.weight_scale"] = s1_u8[e]
            raw_mtp[f"mtp_layers.0.experts.{e}.w2.weight"] = w2_u8[e]
            raw_mtp[f"mtp_layers.0.experts.{e}.w2.weight_scale"] = s2_u8[e]

        pool = MTPPool.allocate(num_pages=16, device=device, head_dim=cfg.head_dim)
        mtp = PreparedMistral5MTP(
            cfg, mtp_weights, tok_emb, lm_head, pool,
            max_batch_size=2, max_prefill_tokens=64, max_pages_per_seq=8, default_depth=3,
        )
        # Sequential MTP aliases shortcut_in to normed instead of allocating an unused buffer.
        assert mtp._decode.shortcut_in is mtp._decode.normed
        assert mtp._prefill.shortcut_in is mtp._prefill.normed

        # (a) Prefill parity against reference.py:mtp_layer_ref (shortcut_moe=False).
        prompt_len = 16
        tok_ids = torch.randint(10, 4000, (prompt_len,), dtype=torch.int64, device=device, generator=gen)
        target_h = torch.randn((prompt_len, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        page_table = torch.arange(8, dtype=torch.int32, device=device)

        hidden_pre, _logits_pre = mtp.prefill(tok_ids, target_h, page_table=page_table)
        ref_pre, _ = mtp_layer_ref(tok_emb[tok_ids], target_h, raw_mtp, cfg, quantize_activation=True)
        assert _cosine(hidden_pre, ref_pre) > 0.995

        # (b) absorb_batch + depth-3 rollout eager vs CUDA graph capture with zero dynamic allocations.
        acc_toks = torch.randint(10, 4000, (2, 2), dtype=torch.int64, device=device, generator=gen)
        acc_h = torch.randn((2, 2, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        pt_batch = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1], [4, 5, 6, 7, -1, -1, -1, -1]], dtype=torch.int32, device=device)
        mtp.absorb_batch(
            acc_toks,
            acc_h,
            start_positions=torch.tensor([prompt_len, 0], dtype=torch.int64, device=device),
            counts=torch.tensor([2, 2], dtype=torch.int32, device=device),
            page_tables=pt_batch,
        )

        # Snapshot pool before eager rollout, then restore for graph-captured replay.
        k_snap = pool.key_cache.clone()
        v_snap = pool.value_cache.clone()
        i_snap = pool.index_k_cache.clone()

        r_toks = torch.randint(10, 4000, (2,), dtype=torch.int64, device=device, generator=gen)
        r_hidden = torch.randn((2, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        r_pos = torch.tensor([prompt_len + 2, 2], dtype=torch.int64, device=device)
        eager_out = mtp.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=3)
        eager_drafts = eager_out.draft_tokens.clone()
        eager_h = eager_out.hidden_states.clone()
        assert eager_drafts.shape == (2, 3)
        assert eager_h.shape == (2, 3, dim)
        assert torch.isfinite(eager_h).all()

        # Restore cache and capture depth-3 rollout inside a CUDA graph.
        pool.key_cache.copy_(k_snap)
        pool.value_cache.copy_(v_snap)
        pool.index_k_cache.copy_(i_snap)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            mtp.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=3)
        torch.cuda.current_stream(device).wait_stream(stream)

        pool.key_cache.copy_(k_snap)
        pool.value_cache.copy_(v_snap)
        pool.index_k_cache.copy_(i_snap)
        torch.cuda.synchronize(device)
        mem_before_capture = torch.cuda.memory_allocated(device)
        with torch.cuda.graph(graph, stream=stream):
            graph_out = mtp.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=3)
        torch.cuda.synchronize(device)

        pool.key_cache.copy_(k_snap)
        pool.value_cache.copy_(v_snap)
        pool.index_k_cache.copy_(i_snap)
        mem_before_replay = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        mem_after_replay = torch.cuda.memory_allocated(device)

        assert mem_after_replay == mem_before_replay, (
            f"MTP rollout CUDA graph replay allocated {mem_after_replay - mem_before_replay} bytes"
        )
        assert mem_before_replay == mem_before_capture
        assert torch.equal(graph_out.draft_tokens, eager_drafts)
        # b12x W4A8 MoE accumulates top-10 experts via BF16 atomicAdd; match within hardware atomicAdd noise.
        assert _cosine(graph_out.hidden_states[:, 0], eager_h[:, 0]) > 0.9998
        assert _cosine(graph_out.hidden_states, eager_h) > 0.998
    finally:
        if mtp is not None:
            mtp.close()
        _cleanup_cuda()


@CUDA
@torch.no_grad()
def test_flash_pixtral_vision_adapter_5632_parity_cuda() -> None:
    """Verify PreparedPixtralVisionEncoder at Flash output width 5632 vs ReferencePixtralVisionModel."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.recipes.mistral5.vision import (
        PixtralVisionWeights,
        PreparedPixtralVisionEncoder,
        ReferencePixtralVisionModel,
        VisionMetadata,
        VisionScratch,
        build_pixtral_rotary_cache,
        pack_pixtral_image_patches,
    )

    device = _require_cuda()
    torch.cuda.set_device(device)
    try:
        # Use Flash's exact dim=5632 adapter width with 2 transformer layers for fast synthetic parity.
        cfg = Mistral5Config.from_dict(_flash_params_dict())
        spec = replace(PixtralVisionSpec.from_config(cfg), num_hidden_layers=2)
        assert spec.text_hidden_size == 5632

        gen = torch.Generator(device=device)
        gen.manual_seed(707)
        h = spec.hidden_size
        inter = spec.intermediate_size
        out_h = spec.text_hidden_size
        s = 0.02

        raw: dict[str, torch.Tensor] = {
            "vision_encoder.patch_conv.weight": (
                torch.randn((h, 3, 14, 14), dtype=torch.bfloat16, device=device, generator=gen) * s
            ),
            "vision_encoder.ln_pre.weight": torch.ones((h,), dtype=torch.bfloat16, device=device),
            "pre_mm_projector_norm.weight": torch.ones((h,), dtype=torch.bfloat16, device=device),
            "patch_merger.merging_layer.weight": (
                torch.randn((h, 4 * h), dtype=torch.bfloat16, device=device, generator=gen) * s
            ),
            "vision_language_adapter.w_in.weight": (
                torch.randn((out_h, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            ),
            "vision_language_adapter.w_out.weight": (
                torch.randn((out_h, out_h), dtype=torch.bfloat16, device=device, generator=gen) * s
            ),
        }
        for idx in range(spec.num_hidden_layers):
            p = f"vision_encoder.transformer.layers.{idx}"
            raw[f"{p}.attention_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16, device=device)
            raw[f"{p}.attention.wq.weight"] = torch.randn((h, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            raw[f"{p}.attention.wk.weight"] = torch.randn((h, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            raw[f"{p}.attention.wv.weight"] = torch.randn((h, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            raw[f"{p}.attention.wo.weight"] = torch.randn((h, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            raw[f"{p}.ffn_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16, device=device)
            raw[f"{p}.feed_forward.w1.weight"] = (
                torch.randn((inter, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            )
            raw[f"{p}.feed_forward.w3.weight"] = (
                torch.randn((inter, h), dtype=torch.bfloat16, device=device, generator=gen) * s
            )
            raw[f"{p}.feed_forward.w2.weight"] = (
                torch.randn((h, inter), dtype=torch.bfloat16, device=device, generator=gen) * s
            )

        weights = PixtralVisionWeights.from_reader(raw.__getitem__, device, spec=spec)
        assert weights.adapter_w_in.shape == (5632, 2048)
        assert weights.adapter_w_out.shape == (5632, 5632)

        rotary = build_pixtral_rotary_cache(spec, device)
        capacity = 64
        scratch = VisionScratch.allocate(capacity, device, spec=spec)
        metadata = VisionMetadata.allocate(capacity, 1, device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            encoder = PreparedPixtralVisionEncoder(
                weights, scratch, metadata, session=session, name="flash.vision", rotary_cache=rotary
            )
            session.freeze()

            image = torch.randn((3, 112, 112), dtype=torch.float32, device=device, generator=gen).clamp(-2.0, 2.0)
            patches, pos = pack_pixtral_image_patches(image)
            assert patches.shape == (64, 588)
            metadata.position_ids.copy_(pos)
            metadata.cu_seqlens.copy_(torch.tensor([0, 64], dtype=torch.int32, device=device))
            metadata.num_patches.fill_(64)

            actual = encoder(patches.to(torch.bfloat16), metadata).clone()
            ref_model = ReferencePixtralVisionModel(spec, raw, device)
            expected = ref_model.forward([image], use_eager_attention=True)

            assert actual.shape == (16, 5632)
            assert expected.shape == (16, 5632)
            assert _cosine(actual, expected) > 0.999
    finally:
        _cleanup_cuda()


# ---------------------------------------------------------------------------
# 3. Real NemoChonk Flash snapshot inventory and representative-layer parity
# ---------------------------------------------------------------------------


def test_flash_real_snapshot_inventory_and_frontend_cpu() -> None:
    """Validate all 77,432 real safetensors headers and Tekken/vision frontend when Flash snapshot is cached."""
    from hyperflare_recipes.recipes.mistral5.weights import (
        inspect_mistral5_checkpoint,
        validate_checkpoint_inventory,
    )

    snap = _flash_snapshot_path()
    manifest = inspect_mistral5_checkpoint(snap)
    counts = validate_checkpoint_inventory(manifest, include_mtp=True, include_vision=True)
    assert counts == {"total": 77_432, "backbone": 75_084, "mtp": 2_072, "vision": 276}
    assert manifest.config.dim == 5632
    assert manifest.config.quantization is None
    assert manifest.config.pack_mxfp4_routed_experts is True
    assert manifest.config.moe.router_bias_space == "logit"
    assert manifest.config.gdp.decay_lower_bound == -20.0
    assert manifest.config.mtp is not None and manifest.config.mtp.shortcut_moe is False

    mm_settings = frontend.prepare(snap, language_model_only=False)
    assert mm_settings["eos_token_ids"] == [2]
    assert mm_settings["template_encoding"] == int(TEMPLATE_TOKEN_SEGMENTS)
    assert mm_settings["image"]["max_side_patch_merge"]["max_image_size"] == 1540
    assets = frontend.runtime_assets(snap)
    assert set(assets.keys()) == {"tokenizer", "chat_template"}
    assert len(assets["tokenizer"]["sha256"]) == 64


@CUDA
@torch.no_grad()
def test_flash_real_weights_representative_layers_cuda() -> None:
    """Verify real NemoChonk Flash weights on Block 0 (GDP+BF16 FFN), Block 3 (Sparse MQA+MoE), MTP, and Vision."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.attention import (
        PreparedSparseMQA,
        SparseMQAMetadata,
        SparseMQAScratch,
    )
    from hyperflare_recipes.recipes.mistral5.gdp import GDPMetadata, GDPScratch, PreparedGDP
    from hyperflare_recipes.recipes.mistral5.mlp import PreparedUngatedMLP, UngatedMLPScratch
    from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch, PreparedLatentMoE
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.pool import GDPState, SparseMQACacheView
    from hyperflare_recipes.recipes.mistral5.reference import (
        dense_ffn_ref,
        gdp_layer_ref,
        latent_moe_ref,
        load_raw_checkpoint_prefix,
        mtp_layer_ref,
        sparse_mqa_layer_ref,
    )
    from hyperflare_recipes.recipes.mistral5.vision import (
        PreparedPixtralVisionEncoder,
        ReferencePixtralVisionModel,
        VisionMetadata,
        VisionScratch,
        build_pixtral_rotary_cache,
        load_vision_weights,
        pack_pixtral_image_patches,
    )
    from hyperflare_recipes.recipes.mistral5.weights import (
        Mistral5WeightLoader,
        inspect_mistral5_checkpoint,
    )

    snap = _flash_snapshot_path()
    device = _require_cuda()
    torch.cuda.set_device(device)
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    dim = cfg.dim
    gen = torch.Generator(device=device)
    gen.manual_seed(202605)

    # (a) Real Block 0: 40-head GDP (decay_lower_bound=-20.0) + BF16 22528 dense FFN.
    try:
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            prefixes=("layers.0.", "layers.1."),
            include_mtp=False,
            include_vision=False,
        ) as loader:
            block0 = loader.load_block(0, temporary=True)
        assert isinstance(block0.ffn.w1, torch.Tensor) and block0.ffn.w1.dtype == torch.bfloat16
        assert isinstance(block0.ffn.w2, torch.Tensor) and block0.ffn.w2.dtype == torch.bfloat16

        raw_l0 = load_raw_checkpoint_prefix(snap, "layers.0.attention.", device=device, strip_prefix=True)
        raw_l1 = load_raw_checkpoint_prefix(snap, "layers.1.ffn.ffn.", device=device, strip_prefix=True)

        t0 = 16
        x0 = torch.randn((t0, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
        conv_state = torch.zeros((2, cfg.gdp.conv_dim, 6), dtype=torch.bfloat16, device=device)
        rec_state = torch.zeros((2, cfg.gdp.n_v_heads, 64, 128), dtype=torch.float32, device=device)
        gdp_meta = GDPMetadata.allocate(1, device)
        gdp_scratch = GDPScratch.allocate(t0, dim, cfg.gdp, device)
        ffn_scratch = UngatedMLPScratch.allocate(t0, dim, cfg.hidden_dim, device)
        arena0 = ScratchArena(device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            gdp_op = PreparedGDP(
                block0.mixer, cfg.gdp, torch.zeros_like(x0), gdp_scratch,
                GDPState(conv_state=conv_state, recurrent_state=rec_state), gdp_meta,
                mode="prefill", session=session, name="flash.real.b0.gdp", workspace=arena0,
            )
            ffn_op = PreparedUngatedMLP(
                torch.zeros_like(x0), block0.ffn.w1, block0.ffn.w2,
                ffn_scratch.projected, ffn_scratch.intermediate, ffn_scratch.output,
                session=session, name="flash.real.b0.ffn", workspace=arena0,
                clamp_scale=cfg.squared_relu_tanh_clamp_scale,
            )
            session.freeze()
            arena0.finalize()
            arena0.freeze()

            gdp_meta.query_start_loc.copy_(torch.tensor([0, t0], dtype=torch.int32, device=device))
            gdp_meta.state_slot_ids[0] = 1
            gdp_meta.state_is_fresh[0] = True
            gdp_meta.initial_state_indices[0] = 0
            gdp_meta.final_state_indices[0] = 1
            gdp_meta.num_seqs[0] = 1
            gdp_meta.num_tokens[0] = t0
            out_gdp = gdp_op(x0).clone()
            out_ffn = ffn_op(x0).clone()

        ref_gdp, _, ref_ssm = gdp_layer_ref(x0, raw_l0, cfg.gdp, norm_eps=cfg.norm_eps)
        ref_ffn = dense_ffn_ref(
            x0, raw_l1["w1.weight"], None, raw_l1["w2.weight"], None,
            clamp_scale=cfg.squared_relu_tanh_clamp_scale, quantize_activation=False,
        )
        cos_gdp = _cosine(out_gdp, ref_gdp)
        cos_ssm = _cosine(rec_state[1], ref_ssm)
        cos_ffn = _cosine(out_ffn, ref_ffn)
        print(f"\n[Real Flash Block 0] gdp_cos={cos_gdp:.6f}, ssm_cos={cos_ssm:.6f}, dense_ffn_cos={cos_ffn:.6f}")
        assert cos_gdp > 0.9995
        assert cos_ssm > 0.9995
        assert cos_ffn > 0.9995
        del block0, raw_l0, raw_l1, conv_state, rec_state, gdp_op, ffn_op, arena0
    finally:
        _cleanup_cuda()

    # (b) Real Block 3 (*E): 32-head Sparse MQA + 8-head DSA (BF16 linears) + 512-expert logit-bias Latent MoE.
    try:
        assert cfg.blocks[3].is_sparse_mqa and cfg.blocks[3].is_moe and cfg.blocks[3].mixer_sublayer_idx == 5
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            prefixes=("layers.5.",),
            include_mtp=False,
            include_vision=False,
        ) as loader:
            block3 = loader.load_block(3, prepare_b12x=True, temporary=True)
        assert isinstance(block3.mixer.qkv_proj, torch.Tensor) and block3.mixer.qkv_proj.dtype == torch.bfloat16
        assert isinstance(block3.mixer.wo, torch.Tensor) and block3.mixer.wo.dtype == torch.bfloat16
        assert isinstance(block3.ffn.shared_experts.w1, torch.Tensor)

        raw_l5 = load_raw_checkpoint_prefix(snap, "layers.5.", device=device, strip_prefix=True)
        raw_l5_attn = {k.removeprefix("attention."): v for k, v in raw_l5.items() if k.startswith("attention.")}

        t3 = 8
        x3 = torch.randn((t3, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
        x3_sc = torch.randn((t3, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
        cache3 = SparseMQACacheView(
            key_cache=torch.zeros((2, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            value_cache=torch.zeros((2, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            key_scales=torch.zeros((2, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            value_scales=torch.zeros((2, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            index_k_cache=torch.zeros((2, PAGE_TOKENS * 132), dtype=torch.uint8, device=device),
            fp8_kv_cache=True,
        )
        mqa_meta = SparseMQAMetadata.allocate(t3, 1, 2, device, shared_page_table=True)
        mqa_scratch = SparseMQAScratch.allocate(t3, cfg, device, has_indexer=True)
        moe_scratch = LatentMoEScratch.allocate(t3, dim, cfg.moe, device)
        arena3 = ScratchArena(device)
        valid3 = torch.tensor([t3], dtype=torch.int32, device=device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            mqa_op = PreparedSparseMQA(
                block3.mixer, cfg, torch.zeros_like(x3), mqa_scratch, cache3, mqa_meta,
                mode="prefill", session=session, name="flash.real.b3.mqa", workspace=arena3,
            )
            moe_op = PreparedLatentMoE(
                block3.ffn, cfg.moe, torch.zeros_like(x3_sc), torch.zeros_like(x3), moe_scratch,
                session=session, name="flash.real.b3.moe", routed_workspace=arena3,
                clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps,
                num_valid_tokens=valid3,
            )
            session.freeze()
            arena3.finalize()
            arena3.freeze()

            mqa_meta.clear()
            mqa_meta.page_table[0].copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            pos3 = torch.arange(t3, dtype=torch.int64, device=device)
            mqa_meta.positions.copy_(pos3)
            mqa_meta.slots.copy_(pos3)
            mqa_meta.cache_lengths.copy_((pos3 + 1).to(torch.int32))
            out_mqa = mqa_op(x3).clone()
            out_routed, out_shared = moe_op(x3_sc, x3)
            out_routed = out_routed.clone()
            out_shared = out_shared.clone()

        ref_mqa, _ = sparse_mqa_layer_ref(x3, raw_l5_attn, cfg, has_indexer=True, quantize_activation=False)
        ref_routed, ref_shared = latent_moe_ref(
            x3, x3_sc, raw_l5, cfg.moe,
            clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps, quantize_activation=True,
        )
        cos_mqa = _cosine(out_mqa, ref_mqa)
        cos_routed = _cosine(out_routed, ref_routed)
        cos_shared = _cosine(out_shared, ref_shared)
        print(
            f"[Real Flash Block 3] mqa_cos={cos_mqa:.6f}, "
            f"moe_routed_cos={cos_routed:.6f}, moe_shared_cos={cos_shared:.6f}"
        )
        assert cos_mqa > 0.998
        assert cos_routed > 0.995
        assert cos_shared > 0.9995
        del block3, raw_l5, raw_l5_attn, cache3, mqa_op, moe_op, arena3
    finally:
        _cleanup_cuda()

    # (c) Real Sequential MTP (shortcut_moe=False, logit bias, 8-head DSA, BF16 linears + MXFP4 routed experts).
    mtp = None
    try:
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            prefixes=("tok_embeddings.", "output.", "mtp_"),
            include_mtp=True,
            include_vision=False,
        ) as loader:
            tok_emb = loader.load_embeddings(temporary=True)
            lm_head = loader.load_lm_head(temporary=True)
            mtp_w = loader.load_mtp(0, prepare_b12x=True, temporary=True)
        assert mtp_w.ffn.shortcut_norm is None
        assert isinstance(mtp_w.linear, torch.Tensor) and mtp_w.linear.dtype == torch.bfloat16

        raw_mtp = load_raw_checkpoint_prefix(snap, "mtp_", device=device, strip_prefix=False)
        pool = MTPPool.allocate(num_pages=8, device=device, head_dim=cfg.head_dim)
        mtp = PreparedMistral5MTP(
            cfg, mtp_w, tok_emb, lm_head, pool,
            max_batch_size=2, max_prefill_tokens=32, max_pages_per_seq=4, default_depth=3,
        )
        tok_ids = torch.tensor(
            [1, 150, 4096, 8192, 12345, 54321, 777, 2048, 99999, 42, 31415, 27182, 1024, 65535, 1337, 8080],
            dtype=torch.int64,
            device=device,
        )
        emb = tok_emb[tok_ids].float()
        noise = torch.randn(emb.shape, generator=gen, device=device, dtype=torch.float32) * 0.5
        target_h = emb + noise
        target_h = (target_h * torch.rsqrt(target_h.square().mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        pt = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)

        pre_h, pre_logits = mtp.prefill(
            tok_ids, target_h, page_table=pt, start_position=0, cache_only=False, compute_logits=True
        )
        assert pre_h is not None and pre_logits is not None
        ref_h, _ = mtp_layer_ref(tok_emb[tok_ids], target_h, raw_mtp, cfg, quantize_activation=True)
        ref_logits = F.linear(ref_h.float(), lm_head.float())
        cos_mtp = _cosine(pre_h, ref_h)
        cos_mtp_logits = _cosine(pre_logits, ref_logits)
        top1_agree = float((pre_logits.argmax(dim=-1) == ref_logits.argmax(dim=-1)).float().mean().item())
        print(
            f"[Real Flash Sequential MTP] hidden_cos={cos_mtp:.6f}, "
            f"logit_cos={cos_mtp_logits:.6f}, top1={top1_agree:.3f}"
        )
        assert cos_mtp > 0.999
        assert cos_mtp_logits > 0.999
        assert top1_agree >= 0.93

        roll_out = mtp.rollout(
            tok_ids[-1:].contiguous(),
            pre_h[-1:].contiguous(),
            positions=torch.tensor([len(tok_ids)], dtype=torch.int64, device=device),
            page_table=pt.unsqueeze(0),
            depth=3,
        )
        assert roll_out.draft_tokens.shape == (1, 3)
        assert torch.isfinite(roll_out.hidden_states).all()
        mtp.close()
        mtp = None
        del tok_emb, lm_head, mtp_w, raw_mtp, pool
    finally:
        if mtp is not None:
            mtp.close()
        _cleanup_cuda()

    # (d) Real 30-layer Pixtral Vision tower + 5632-wide adapter.
    try:
        v_spec = PixtralVisionSpec.from_config(cfg)
        v_weights = load_vision_weights(snap, device, spec=v_spec)
        assert v_weights.allocated_bytes == _FLASH_VISION_BYTES
        assert v_weights.adapter_w_in.shape == (5632, 2048)
        assert v_weights.adapter_w_out.shape == (5632, 5632)

        rotary = build_pixtral_rotary_cache(v_spec, device)
        v_scratch = VisionScratch.allocate(64, device, spec=v_spec)
        v_meta = VisionMetadata.allocate(64, 1, device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            v_enc = PreparedPixtralVisionEncoder(
                v_weights, v_scratch, v_meta, session=session, name="flash.real.vision", rotary_cache=rotary
            )
            session.freeze()

            image = torch.randn((3, 112, 112), dtype=torch.float32, device=device, generator=gen).clamp(-2.0, 2.0)
            patches, pos = pack_pixtral_image_patches(image)
            v_meta.position_ids.copy_(pos)
            v_meta.cu_seqlens.copy_(torch.tensor([0, 64], dtype=torch.int32, device=device))
            v_meta.num_patches.fill_(64)
            actual_v = v_enc(patches.to(torch.bfloat16), v_meta).clone()

        ref_v_model = ReferencePixtralVisionModel.from_checkpoint(snap, device, spec=v_spec)
        expected_v = ref_v_model.forward([image], use_eager_attention=True)
        cos_v = _cosine(actual_v, expected_v)
        print(f"[Real Flash Pixtral Vision (30L -> 5632)] cos={cos_v:.6f}")
        assert actual_v.shape == (16, 5632)
        assert cos_v > 0.999
    finally:
        _cleanup_cuda()
