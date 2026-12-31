# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving range, and memory costs of the Mistral 5 recipe."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
from pathlib import Path
import stat
import struct
from types import MappingProxyType
from typing import Any, ClassVar

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    ContextParallelParameters,
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    PackedPrefillParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
    mxfp8_packed_bytes,
)

# Tensor-parallel-sharded 30-layer Pixtral vision tower bytes across all ranks (shared by Nano and Flash).
_VISION_SHARDED_BYTES = 3_271_557_120
# NemoChonk Nano (95B-A7B): 32 GDP + 8 Sparse MQA/DSA blocks, dim=3072.
# Replicated Pixtral vision front-end, norms, patch merger, and 3,072-dim adapter bytes per rank.
_NANO_VISION_REPLICATED_BYTES = 67_674_112
# Per-request vision feature arena slot: 16,384 merged features * 3,072 hidden * BF16.
_NANO_VISION_SLOT_BYTES = 16_384 * 3_072 * 2
# Fixed per-rank overhead beyond resident weights, continuation rows, and KV pages (scratch, graphs, CUDA context).
_NANO_GRAPH_BYTES = 4 << 30
# Logical 64-token page bytes: 8 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_NANO_PLAIN_PAGE_BYTES = 337_920
_NANO_SPECULATIVE_PAGE_BYTES = 411_904
_VOCAB_SIZE = 262_144
_NANO_HIDDEN_SIZE = 3_072
_FLASH_HIDDEN_SIZE = 5_632
_LOW_VRAM_HOST_OFFLOAD_MAX_BYTES = 36 << 30
_NANO_EMBEDDING_BYTES = _VOCAB_SIZE * _NANO_HIDDEN_SIZE * 2
_FLASH_EMBEDDING_BYTES = _VOCAB_SIZE * _FLASH_HIDDEN_SIZE * 2
# Replicated per-rank bytes for the 7-tensor GlobalKVTap cross-attention bridge on Nano.
_GLOBAL_KV_TAP_BYTES = 7_353_408
# Replicated per-rank bytes of the MTP DSA lightning indexer omitted when --mtp-local-window is active.
_NANO_MTP_DSA_INDEXER_BYTES = 2_494_976
_FLASH_MTP_DSA_INDEXER_BYTES = 13_089_280
# Per-continuation-row bytes for 2,048 int32 donor top-K logical positions (256-byte aligned).
_DONOR_INDICES_ROW_BYTES = 8_192
# Per-continuation-row bytes of the two trailing shifted 64-token MTP KV + index pages replaced by --mtp-local-window.
_MTP_TRAILING_PAGES_ROW_BYTES = 147_968
_LOCAL_MTP_HEAD_DIM = 256

_NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_NANO_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_NANO_SERVED_NAME = "NemoChonk-Nano-95B-A7B-Preview"
_NANO_STORED_BYTES = 63_283_851_710
# Sharded text backbone + MTP bytes; per-rank Pixtral vision weights (replicated front-end/adapter plus TP-sharded 30-layer tower) are tracked via RankCosts.vision_bytes.
_NANO_DEVICE_BYTES = 59_944_620_478
# Conservative 29% lossless CSF savings across 29 * 512 MXFP4 routed-expert block scales (2,919,235,584 B raw).
_NANO_CSF_DEVICE_BYTES = _NANO_DEVICE_BYTES - 846_578_319
_NANO_DRAFT_BYTES = 1_878_470_656
_DFLASH2_WEIGHT_BYTES = 1_119_685_920
_DFLASH2_GRAPH_EXTRA_BYTES = 512 << 20
_DFLASH2_DRAFT_KV_TP1_BYTES = 5 * 2 * 2048 * 2 * 128
_DFLASH2_DRAFT_KV_TPN_BYTES = 5 * 2 * 2048 * 1 * 128
# 28 backbone MoE layers + 1 cold MTP MoE layer x 512 MXFP4 experts (d_lat=768, d_ff=4096).
_NANO_BACKBONE_OFFLOADED_EXPERT_BYTES = 47_915_728_896
_NANO_MTP_OFFLOADED_EXPERT_BYTES = 1_711_276_032
_NANO_OFFLOADED_EXPERT_BYTES = _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES + _NANO_MTP_OFFLOADED_EXPERT_BYTES

# NemoChonk Flash (422B-A24B): 40 GDP + 12 Sparse MQA/DSA blocks, dim=5632.
# Replicated Pixtral vision front-end, norms, patch merger, and 5,632-dim adapter bytes per rank.
_FLASH_VISION_REPLICATED_BYTES = 122_724_352
# Per-request vision feature arena slot: 16,384 merged features * 5,632 hidden * BF16.
_FLASH_VISION_SLOT_BYTES = 16_384 * 5_632 * 2
# Fixed per-rank overhead beyond sharded device_bytes // world_size, continuation rows, and KV pages:
# ~4 GiB for graphs, scratch, and CUDA context plus ~3.3-3.8 GiB for replicated text weights on TP4/TP8.
_FLASH_GRAPH_BYTES = 8 << 30
# Logical 64-token page bytes: 12 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_FLASH_PLAIN_PAGE_BYTES = 506_880
_FLASH_SPECULATIVE_PAGE_BYTES = 580_864

_FLASH_REPO = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
_FLASH_REVISION = "418b84aa0a1f4c912fe220f544f515a44b259389"
_FLASH_SERVED_NAME = "NemoChonk-Flash-422B-A24B-Preview"
_FLASH_STORED_BYTES = 258_257_436_246
# Text backbone + MTP bytes; per-rank Pixtral vision weights (replicated front-end/adapter plus TP-sharded 30-layer tower) are tracked via RankCosts.vision_bytes.
_FLASH_DEVICE_BYTES = 254_863_154_774
# Conservative 29% lossless CSF savings across 37 * 512 MXFP4 routed-expert block scales (13,035,896,832 B raw).
_FLASH_CSF_DEVICE_BYTES = _FLASH_DEVICE_BYTES - 3_780_410_081
_FLASH_DRAFT_BYTES = 6_521_661_952
# 36 backbone MoE layers + 1 cold MTP MoE layer x 512 MXFP4 experts (d_lat=1536, d_ff=7168).
_FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES = 215_620_780_032
_FLASH_MTP_OFFLOADED_EXPERT_BYTES = 5_989_466_112
_FLASH_OFFLOADED_EXPERT_BYTES = _FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES + _FLASH_MTP_OFFLOADED_EXPERT_BYTES

_FLASH_PRUNED_REPO = "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
_FLASH_PRUNED_REVISION = "ad015955e04c32b54ed38f74f515667fb73bdd0e"
_FLASH_PRUNED_SERVED_NAME = "NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
# Exact sum of all 49 consolidated safetensors shards from index metadata.
_FLASH_PRUNED_STORED_BYTES = 209_923_079_766
# Exact unpadded text backbone + MTP packed byte estimate (baseline Flash minus pruned expert bytes
# and pre-quantized FP8+scale linear savings; vision tracked separately via RankCosts.vision_bytes).
# Per-rank 256-row padding overhead for heterogeneous pruned widths is added in adjust_weights_bytes().
_FLASH_PRUNED_DEVICE_BYTES = 205_684_575_830
# Per-layer pruned expert intermediate widths (512 experts, latent=1536, 835,584 B/row/layer).
_FLASH_PRUNED_EXPERT_WIDTHS = (
    2560, 5248, 6144, 1920, 5760, 1792, 4224, 2304,
    3712, 3328, 3072, 4224, 6656, 6656, 6272, 7040,
)
_FLASH_PRUNED_BYTES_PER_ROW = 835_584


def _flash_pruned_padding_bytes(world_size: int) -> int:
    """Return per-rank 256-row padded_partition overhead across the 16 pruned MoE layers."""
    if world_size <= 0:
        return 0
    extra_rows = sum(math.ceil(w / (world_size * 256)) * 256 - w // world_size for w in _FLASH_PRUNED_EXPERT_WIDTHS)
    return extra_rows * _FLASH_PRUNED_BYTES_PER_ROW


def _is_flash_checkpoint(checkpoint: Checkpoint | None) -> bool:
    if checkpoint is None:
        return False
    if checkpoint.repository in (_FLASH_REPO, _FLASH_PRUNED_REPO) or checkpoint.served_model_name == _FLASH_SERVED_NAME:
        return True
    if int(getattr(checkpoint, "device_bytes", 0)) >= 150_000_000_000:
        return True
    repo = getattr(checkpoint, "repository", None)
    if isinstance(repo, str):
        params_path = Path(repo) / "params.json"
        if params_path.is_file():
            try:
                raw = json.loads(params_path.read_text(encoding="utf-8"))
                return int(raw.get("dim", 0)) >= _FLASH_HIDDEN_SIZE
            except (OSError, ValueError, TypeError):
                return False
    return False


def _is_prequantized_mxfp8_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return checkpoint is not None and checkpoint.repository == _FLASH_PRUNED_REPO


def _is_low_vram_discrete_gpus(gpus: Sequence[Any]) -> bool:
    return bool(gpus) and all(
        not bool(getattr(gpu, "integrated", False))
        and int(getattr(gpu, "total_bytes", 0)) <= _LOW_VRAM_HOST_OFFLOAD_MAX_BYTES
        for gpu in gpus
    )


def tiered_model_tag(*, dim: int | None = None, checkpoint: Checkpoint | None = None) -> str:
    """Return the canonical tiered-MoE extent/predictor model tag for Nano vs Flash."""
    is_flash = (dim >= _FLASH_HIDDEN_SIZE) if dim is not None else _is_flash_checkpoint(checkpoint)
    return "mistral5-flash" if is_flash else "mistral5"


def _nvfp4_draft_head_bytes(world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:
    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""
    local_rows = _VOCAB_SIZE // world_size
    scale_rows = -(-local_rows // 128) * 128
    scale_cols = -(-(hidden_size // 16) // 4) * 4
    return local_rows * (hidden_size // 2) + scale_rows * scale_cols + 4


def _mxfp8_draft_head_bytes(world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:
    """Per-rank persistent MXFP8 draft head bytes (E4M3 values plus row-major and MMA-swizzled UE8M0 scales)."""
    local_rows = _VOCAB_SIZE // world_size
    return mxfp8_packed_bytes(local_rows, hidden_size)


def _draft_head_bytes(fmt: str, world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:
    if fmt == "nvfp4":
        return _nvfp4_draft_head_bytes(world_size, hidden_size=hidden_size)
    if fmt == "mxfp8":
        return _mxfp8_draft_head_bytes(world_size, hidden_size=hidden_size)
    raise ValueError(f"unsupported Mistral 5 draft head quantization format: {fmt!r}")


def _nano_vision_bytes(world_size: int) -> int:
    """Per-rank persistent Pixtral vision weights for Nano: replicated front-end/adapter plus TP-sharded 30-layer tower."""
    return _NANO_VISION_REPLICATED_BYTES + _VISION_SHARDED_BYTES // world_size


def _flash_vision_bytes(world_size: int) -> int:
    """Per-rank persistent Pixtral vision weights for Flash: replicated front-end/adapter plus TP-sharded 30-layer tower."""
    return _FLASH_VISION_REPLICATED_BYTES + _VISION_SHARDED_BYTES // world_size


def _nano_rank_costs(world_size: int, state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_NANO_GRAPH_BYTES,
        vision_bytes=_nano_vision_bytes(world_size),
        vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
        page_tokens=64 * world_size if world_size > 1 else None,
    )


def _flash_rank_costs(world_size: int, state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_FLASH_GRAPH_BYTES,
        vision_bytes=_flash_vision_bytes(world_size),
        vision_slot_bytes=_FLASH_VISION_SLOT_BYTES,
        # Non-None marks DCP enablement for planning.fit; effective page_tokens is computed via
        # adjust_page_tokens(recipe.page_tokens, context) = 64 * effective_size(world_size) (256 at TP8 default DCP=4).
        page_tokens=64 * (4 if world_size > 4 else world_size) if world_size > 1 else None,
    )


# Reserve continuation memory for the supported eight-token verification capacity (max_draft_tokens=7).
_NANO_RANKS = MappingProxyType(
    {
        1: _nano_rank_costs(1, 36_471_552, _NANO_SPECULATIVE_PAGE_BYTES),
        2: _nano_rank_costs(2, 18_481_920, _NANO_SPECULATIVE_PAGE_BYTES),
        4: _nano_rank_costs(4, 9_487_104, _NANO_SPECULATIVE_PAGE_BYTES),
    }
)
_NANO_PLAIN_RANKS = MappingProxyType(
    {
        1: _nano_rank_costs(1, 28_754_176, _NANO_PLAIN_PAGE_BYTES),
        2: _nano_rank_costs(2, 14_549_248, _NANO_PLAIN_PAGE_BYTES),
        4: _nano_rank_costs(4, 7_446_784, _NANO_PLAIN_PAGE_BYTES),
    }
)

_FLASH_RANKS = MappingProxyType(
    {
        1: _flash_rank_costs(1, 75_623_168, _FLASH_SPECULATIVE_PAGE_BYTES),
        2: _flash_rank_costs(2, 38_144_768, _FLASH_SPECULATIVE_PAGE_BYTES),
        4: _flash_rank_costs(4, 19_405_568, _FLASH_SPECULATIVE_PAGE_BYTES),
        8: _flash_rank_costs(8, 10_035_968, _FLASH_SPECULATIVE_PAGE_BYTES),
    }
)
_FLASH_PLAIN_RANKS = MappingProxyType(
    {
        1: _flash_rank_costs(1, 59_705_600, _FLASH_PLAIN_PAGE_BYTES),
        2: _flash_rank_costs(2, 30_112_000, _FLASH_PLAIN_PAGE_BYTES),
        4: _flash_rank_costs(4, 15_315_200, _FLASH_PLAIN_PAGE_BYTES),
        8: _flash_rank_costs(8, 7_921_920, _FLASH_PLAIN_PAGE_BYTES),
    }
)


def _nano_checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_NANO_REPO,
        revision=_NANO_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_NANO_STORED_BYTES,
        device_bytes=_NANO_DEVICE_BYTES,
        scale_compressed_device_bytes=MappingProxyType({"csf": _NANO_CSF_DEVICE_BYTES}),
        draft_bytes=_NANO_DRAFT_BYTES,
        ranks=_NANO_RANKS,
        plain_ranks=_NANO_PLAIN_RANKS,
        served_model_name=_NANO_SERVED_NAME,
    )


def _flash_checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_FLASH_REPO,
        revision=_FLASH_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_FLASH_STORED_BYTES,
        device_bytes=_FLASH_DEVICE_BYTES,
        scale_compressed_device_bytes=MappingProxyType({"csf": _FLASH_CSF_DEVICE_BYTES}),
        draft_bytes=_FLASH_DRAFT_BYTES,
        ranks=_FLASH_RANKS,
        plain_ranks=_FLASH_PLAIN_RANKS,
        served_model_name=_FLASH_SERVED_NAME,
    )


def _flash_pruned_checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_FLASH_PRUNED_REPO,
        revision=_FLASH_PRUNED_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_FLASH_PRUNED_STORED_BYTES,
        device_bytes=_FLASH_PRUNED_DEVICE_BYTES,
        # Conservative upper bound (MTP non-routed linears are MXFP8 on the pruned checkpoint).
        draft_bytes=_FLASH_DRAFT_BYTES,
        ranks=_FLASH_RANKS,
        plain_ranks=_FLASH_PLAIN_RANKS,
        served_model_name=_FLASH_PRUNED_SERVED_NAME,
    )


_NANO_GDP_LAYERS = 32
_NANO_GDP_QKV_GATE_ROWS = 18_432
_NANO_GDP_OUT_COLS = 1_536
_NANO_MOE_LAYERS = 28
_NANO_EXPERT_LATENT_DIM = 768

_FLASH_GDP_LAYERS = 40
_FLASH_GDP_QKV_GATE_ROWS = 30_720
_FLASH_GDP_OUT_COLS = 2_560
_FLASH_MQA_LAYERS = 12
_FLASH_DENSE_FFN_LAYERS = 4
_FLASH_MOE_LAYERS = 36
_FLASH_DENSE_INTERMEDIATE_DIM = 22_528
_FLASH_SHARED_INTERMEDIATE_DIM = 7_168
_FLASH_EXPERT_LATENT_DIM = 1_536
_FLASH_MQA_Q_DIM = 32 * 256
_FLASH_MQA_KV_DIM = 256
_FLASH_DSA_Q_DIM = 8 * 128


def _gdp_mxfp8_dimensions(checkpoint: Checkpoint | None) -> tuple[int, int, int, int]:
    if _is_flash_checkpoint(checkpoint):
        return (_FLASH_HIDDEN_SIZE, _FLASH_GDP_LAYERS, _FLASH_GDP_QKV_GATE_ROWS, _FLASH_GDP_OUT_COLS)
    return (_NANO_HIDDEN_SIZE, _NANO_GDP_LAYERS, _NANO_GDP_QKV_GATE_ROWS, _NANO_GDP_OUT_COLS)


def _gdp_mxfp8_supported(world_size: int, checkpoint: Checkpoint | None) -> bool:
    hidden_size, _, qkv_gate_rows, out_cols = _gdp_mxfp8_dimensions(checkpoint)
    if world_size <= 0 or qkv_gate_rows % world_size != 0 or out_cols % world_size != 0:
        return False
    qkv_rows = qkv_gate_rows // world_size
    o_cols = out_cols // world_size
    return hidden_size % 128 == 0 and qkv_rows % 128 == 0 and o_cols % 128 == 0


def _dense_mxfp8_matrix_shapes(
    world_size: int,
    checkpoint: Checkpoint | None,
    *,
    include_mtp: bool = True,
    include_mtp_indexer: bool = True,
) -> tuple[tuple[int, int, int], ...]:
    """Return ``(count, rows, cols)`` per-rank shapes of checkpoint-BF16 non-GDP dense matrices."""
    if _is_flash_checkpoint(checkpoint):
        hidden = _FLASH_HIDDEN_SIZE
        dense_inter = _FLASH_DENSE_INTERMEDIATE_DIM // world_size
        shared_inter = _FLASH_SHARED_INTERMEDIATE_DIM // world_size
        q_local = _FLASH_MQA_Q_DIM // world_size
        qkv_rows = q_local + 2 * _FLASH_MQA_KV_DIM
        shapes: list[tuple[int, int, int]] = [
            (_FLASH_DENSE_FFN_LAYERS, dense_inter, hidden),
            (_FLASH_DENSE_FFN_LAYERS, hidden, dense_inter),
            (_FLASH_MOE_LAYERS, shared_inter, hidden),
            (_FLASH_MOE_LAYERS, hidden, shared_inter),
            (_FLASH_MOE_LAYERS, _FLASH_EXPERT_LATENT_DIM, hidden),
            (_FLASH_MOE_LAYERS, hidden, _FLASH_EXPERT_LATENT_DIM),
            (_FLASH_MQA_LAYERS, qkv_rows, hidden),
            (_FLASH_MQA_LAYERS, hidden, q_local),
            (_FLASH_MQA_LAYERS, _FLASH_DSA_Q_DIM, hidden),
        ]
        if include_mtp:
            shapes.extend(
                [
                    (1, hidden, (2 * hidden) // world_size),
                    (1, qkv_rows, hidden),
                    (1, hidden, q_local),
                    (1, _FLASH_EXPERT_LATENT_DIM, hidden),
                    (1, hidden, _FLASH_EXPERT_LATENT_DIM),
                    (1, shared_inter, hidden),
                    (1, hidden, shared_inter),
                ]
            )
            if include_mtp_indexer:
                shapes.append((1, _FLASH_DSA_Q_DIM, hidden))
        return tuple(shapes)

    # Nano ships with .qscale_weight on dense FFNs, shared experts, Sparse MQA, DSA wq_b,
    # and mtp_linear; only routed_expert_down_proj and routed_expert_up_proj are BF16.
    moe_layers = _NANO_MOE_LAYERS + (1 if include_mtp else 0)
    return (
        (moe_layers, _NANO_EXPERT_LATENT_DIM, _NANO_HIDDEN_SIZE),
        (moe_layers, _NANO_HIDDEN_SIZE, _NANO_EXPERT_LATENT_DIM),
    )


def _dense_mxfp8_supported(world_size: int, checkpoint: Checkpoint | None) -> bool:
    if world_size not in (1, 2, 4, 8):
        return False
    if _is_flash_checkpoint(checkpoint):
        if any(
            dim % world_size != 0
            for dim in (
                _FLASH_DENSE_INTERMEDIATE_DIM,
                _FLASH_SHARED_INTERMEDIATE_DIM,
                _FLASH_MQA_Q_DIM,
                2 * _FLASH_HIDDEN_SIZE,
            )
        ):
            return False
    shapes = _dense_mxfp8_matrix_shapes(world_size, checkpoint, include_mtp=True, include_mtp_indexer=True)
    return all(rows > 0 and cols > 0 and rows % 128 == 0 and cols % 128 == 0 for _, rows, cols in shapes)


def _mxfp8_dense_weight_savings(
    world_size: int,
    checkpoint: Checkpoint | None,
    *,
    include_mtp: bool = True,
    include_mtp_indexer: bool = True,
) -> int:
    """Per-rank device bytes saved when quantizing checkpoint-BF16 non-GDP dense projections to MXFP8."""
    return sum(
        count * (rows * cols * 2 - mxfp8_packed_bytes(rows, cols))
        for count, rows, cols in _dense_mxfp8_matrix_shapes(
            world_size,
            checkpoint,
            include_mtp=include_mtp,
            include_mtp_indexer=include_mtp_indexer,
        )
    )


def _mxfp8_gdp_weight_savings(
    world_size: int,
    *,
    hidden_size: int = _NANO_HIDDEN_SIZE,
    gdp_layers: int = _NANO_GDP_LAYERS,
    qkv_gate_rows: int = _NANO_GDP_QKV_GATE_ROWS,
    out_cols: int = _NANO_GDP_OUT_COLS,
) -> int:
    """Per-rank device bytes saved when quantizing all GDP wqkv_gate and wo projections to MXFP8."""
    qkv_rows = qkv_gate_rows // world_size
    o_cols = out_cols // world_size
    qkv_bf16 = qkv_rows * hidden_size * 2
    qkv_mx = mxfp8_packed_bytes(qkv_rows, hidden_size, retain_scale_rows=False)
    wo_bf16 = hidden_size * o_cols * 2
    wo_mx = mxfp8_packed_bytes(hidden_size, o_cols, retain_scale_rows=False)
    return gdp_layers * ((qkv_bf16 - qkv_mx) + (wo_bf16 - wo_mx))


def _bf12_lm_head_weight_savings(
    world_size: int,
    *,
    hidden_size: int = _NANO_HIDDEN_SIZE,
) -> int:
    """Conservative per-rank device bytes saved by lossless BF12 + CSR lm_head packing."""
    local_rows = _VOCAB_SIZE // world_size
    bf16_bytes = local_rows * hidden_size * 2
    # 12-bit dense payload (1.5 B/weight) plus int32 row_ptr and 4 MiB per-rank CSR headroom
    # (cross-rank all_reduce(MAX) pads every rank to the maximum rank nnz).
    bf12_bytes = (local_rows * hidden_size * 3) // 2 + (local_rows + 1) * 4 + (4 << 20)
    return max(0, bf16_bytes - bf12_bytes)


@dataclass(frozen=True)
class GDPQuantizationParameters(ParameterGroup):
    """Optional MXFP8 quantization for Mistral 5 Gated DeltaProduct linear projections."""

    default_group: ClassVar[str | None] = "advanced options"

    gdp_quantization: str | None = param(
        None,
        flag="--gdp-quantization",
        choices=("mxfp8",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="quantize GDP wqkv_gate and wo projections to MXFP8 while keeping w_decay_beta in BF16;"
        " saves ~1.77 GiB / world_size (Nano) or ~6.76 GiB / world_size (Flash) and accelerates decode and prefill",
        status_label=lambda v: f"GDP {v}" if v else None,
    )


@dataclass(frozen=True)
class DenseQuantizationParameters(ParameterGroup):
    """Optional MXFP8 quantization for checkpoint-BF16 non-GDP dense projections."""

    default_group: ClassVar[str | None] = "advanced options"

    dense_quantization: str | None = param(
        None,
        flag="--dense-quantization",
        choices=("mxfp8",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help=(
            "quantize checkpoint-BF16 non-GDP dense projections (dense FFNs, shared experts, "
            "MoE latent down/up, Sparse MQA/DSA wq_b, and MTP dense linears) to MXFP8 while "
            "preserving existing checkpoint .qscale_weight scales and keeping router gates, "
            "wk_weights_proj, norms, and embeddings in native precision"
        ),
        status_label=lambda v: f"dense {v}" if v else None,
    )


def _local_mtp_ring_row_bytes(window: int) -> int:
    """Return 256-byte-aligned continuation-row bytes for local BF16 K and V ring planes."""
    plane_bytes = ((window * _LOCAL_MTP_HEAD_DIM * 2) + 255) // 256 * 256
    return 2 * plane_bytes


@dataclass
class _OverlayMetadata:
    """Stat-cached safetensors overlay header flags and lazy SHA-256 digest."""

    has_global_kv_tap: bool | None = None
    has_mtp_experts: bool | None = None
    sha256: str | None = None


_MAX_SAFETENSORS_HEADER_BYTES = 64 << 20
_OVERLAY_CACHE_MAX_ENTRIES = 64
_OVERLAY_METADATA_CACHE: dict[tuple[str, int, int], _OverlayMetadata] = {}


def _overlay_stat_key(path: str | Path) -> tuple[Path, tuple[str, int, int]] | None:
    resolved = Path(path).expanduser().resolve()
    try:
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return resolved, (str(resolved), st.st_size, st.st_mtime_ns)


def _read_safetensors_header(resolved: Path) -> dict[str, Any] | None:
    try:
        with resolved.open("rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                return None
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                return None
            header = json.loads(raw_header.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error):
        return None
    return header if isinstance(header, dict) else None


def _get_overlay_metadata(cache_key: tuple[str, int, int]) -> _OverlayMetadata:
    cached = _OVERLAY_METADATA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if len(_OVERLAY_METADATA_CACHE) >= _OVERLAY_CACHE_MAX_ENTRIES:
        _OVERLAY_METADATA_CACHE.clear()
    meta = _OverlayMetadata()
    _OVERLAY_METADATA_CACHE[cache_key] = meta
    return meta


def _overlay_header_metadata(path: str | Path | None) -> _OverlayMetadata | None:
    if path is None:
        return None
    stat_info = _overlay_stat_key(path)
    if stat_info is None:
        return None
    resolved, cache_key = stat_info
    cached = _OVERLAY_METADATA_CACHE.get(cache_key)
    if cached is not None and cached.has_global_kv_tap is not None and cached.has_mtp_experts is not None:
        return cached
    header = _read_safetensors_header(resolved)
    if header is None:
        return None
    meta = _get_overlay_metadata(cache_key)
    meta.has_global_kv_tap = any(
        key != "__metadata__" and key.startswith("mtp_layers.0.global_kv_tap.") for key in header
    )
    meta.has_mtp_experts = any(
        key != "__metadata__" and key.startswith("mtp_layers.0.experts.") for key in header
    )
    return meta


def _overlay_has_global_kv_tap(path: str | Path | None) -> bool:
    """Return True when a safetensors MTP overlay header declares GlobalKVTap tensors."""
    meta = _overlay_header_metadata(path)
    return bool(meta is not None and meta.has_global_kv_tap)


def _overlay_has_mtp_experts(path: str | Path | None) -> bool:
    """Return True when a safetensors MTP overlay header overrides routed MTP experts."""
    meta = _overlay_header_metadata(path)
    return bool(meta is not None and meta.has_mtp_experts)


def _overlay_sha256(path: str | Path) -> str:
    """Return streamed SHA-256 hex digest of an MTP overlay safetensors file."""
    stat_info = _overlay_stat_key(path)
    if stat_info is None:
        raise UsageError(f"--mtp-overlay file does not exist: {Path(path).expanduser()}")
    resolved, cache_key = stat_info
    cached = _OVERLAY_METADATA_CACHE.get(cache_key)
    if cached is not None and cached.sha256 is not None:
        return cached.sha256
    try:
        with resolved.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as exc:
        raise UsageError(f"failed to read --mtp-overlay file {resolved}: {exc}") from exc
    meta = _get_overlay_metadata(cache_key)
    meta.sha256 = digest
    return digest


@dataclass(frozen=True)
class LocalSparkParameters(ParameterGroup):
    """Optional MTP weight overlay (with optional GlobalKVTap) and fixed-window local BF16 ring buffer."""

    default_group: ClassVar[str | None] = "advanced options"

    mtp_overlay: str | None = param(
        None,
        flag="--mtp-overlay",
        metavar="PATH",
        value_type=str,
        requires_speculation=True,
        scope=ParameterScope.NONE,
        default_label="checkpoint MTP weights",
        help=(
            "path to a safetensors overlay overriding MTP weights and optionally enabling the "
            "read-only GlobalKVTap cross-attention bridge"
        ),
        status_label=lambda v: f"MTP overlay ({Path(v).name})" if v else None,
    )
    mtp_local_window: int | None = param(
        None,
        flag="--mtp-local-window",
        metavar="W",
        value_type=int,
        min_value=16,
        requires_speculation=True,
        scope=ParameterScope.DRAFT_WEIGHT,
        default_label="full sparse MQA",
        help=(
            "replace paged MTP KV cache and draft DSA indexer with a fixed W-token BF16 local "
            "ring buffer in continuation storage; checkpoint MTP weights were trained with full "
            "sparse context, so long-context acceptance benefits from an adapted --mtp-overlay"
        ),
        status_label=lambda v: f"MTP local W={v}" if v is not None else None,
    )
    draft_model: str | None = param(
        None,
        flag="--draft-model",
        metavar="PATH_OR_REPO",
        value_type=str,
        requires_speculation=True,
        scope=ParameterScope.DRAFT_WEIGHT,
        default_label="pinned DFlash2-v12",
        help=(
            "local directory or Hugging Face repo id of a compatible DFlash2 draft checkpoint "
            "for --speculative-method dflash2 (defaults to andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12)"
        ),
        status_label=lambda v: f"draft {Path(v).name}" if v else None,
    )

    @staticmethod
    def _speculation_active(context: ParameterContext) -> bool:
        spec = None if context.root is None else context.root.speculation
        return spec is not None and spec.draft_tokens > 0

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.mtp_overlay is not None:
            if context.root is not None and not self._speculation_active(context):
                raise UsageError(
                    "--mtp-overlay requires enabled speculation with positive draft depth (--mtp-draft-tokens >= 1)"
                )
            overlay_path = Path(self.mtp_overlay).expanduser()
            if not overlay_path.is_file():
                raise UsageError(f"--mtp-overlay file does not exist: {overlay_path}")
        if self.mtp_local_window is not None:
            if context.root is not None and not self._speculation_active(context):
                raise UsageError(
                    "--mtp-local-window requires enabled speculation with positive draft depth (--mtp-draft-tokens >= 1)"
                )
            if type(self.mtp_local_window) is not int or self.mtp_local_window < 16:
                raise UsageError(f"--mtp-local-window must be an integer >= 16; got {self.mtp_local_window!r}")

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        if context.root is not None and not self._speculation_active(context):
            return []
        entries: list[tuple[str, ParameterScope, Any]] = []
        if self.mtp_overlay is not None:
            digest = _overlay_sha256(self.mtp_overlay)
            entries.append(("mistral5.mtp_overlay_sha256", ParameterScope.DRAFT_WEIGHT, digest))
        if self.mtp_local_window is not None:
            entries.append(("mtp_local_window", ParameterScope.DRAFT_WEIGHT, int(self.mtp_local_window)))
        spec_method = (
            "mtp"
            if (context.root is None or context.root.speculation is None)
            else (getattr(context.root.speculation, "method", None) or "mtp")
        )
        if self.draft_model is not None:
            entries.append(("mistral5.draft_model", ParameterScope.DRAFT_WEIGHT, str(self.draft_model)))
        elif spec_method == "dflash2":
            from .draft_config import REPOSITORY, REVISION

            entries.append(("mistral5.draft_model", ParameterScope.DRAFT_WEIGHT, REPOSITORY))
            entries.append(("mistral5.draft_revision", ParameterScope.DRAFT_WEIGHT, REVISION))
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if context.root is not None and not self._speculation_active(context):
            return []
        args: list[str] = []
        if self.mtp_overlay is not None:
            args.extend(["--mtp-overlay", Path(self.mtp_overlay).name])
        if self.mtp_local_window is not None:
            args.extend(["--mtp-local-window", str(self.mtp_local_window)])
        if self.draft_model is not None:
            raw_draft = str(self.draft_model)
            is_local_path = raw_draft.startswith(("/", ".", "~")) or Path(raw_draft).expanduser().is_dir()
            args.extend(["--draft-model", Path(raw_draft).name if is_local_path else raw_draft])
        return args

    def status_parts(self, context: ParameterContext) -> list[str]:
        if context.root is not None and not self._speculation_active(context):
            return []
        return super().status_parts(context)


@dataclass(frozen=True)
class _Mistral5SpeculationParameters(SpeculationParameters):
    """Adaptive verification width catalog for Mistral 5, adding W=3 and W=5."""

    @property
    def widths(self) -> tuple[int, ...]:
        base = super().widths
        if not self.adaptive or self.packed_verification:
            return base
        max_width = self.draft_tokens + 1
        extra = tuple(w for w in (3, 5) if w < max_width and w not in base)
        return tuple(sorted((*base, *extra))) if extra else base


@dataclass(frozen=True)
class _Mistral5OffloadParameters(TieredMoeOffloadParameters):
    """Checkpoint-aware tiered MoE offload weight budgeting for Mistral 5 Nano and Flash."""

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        has_mtp = context.root is None or (
            context.root.speculation is not None
            and context.root.speculation.draft_tokens > 0
            and (getattr(context.root.speculation, "method", None) or "mtp") == "mtp"
        )
        if _is_flash_checkpoint(context.checkpoint):
            offloaded = _FLASH_OFFLOADED_EXPERT_BYTES if has_mtp else _FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES
        else:
            offloaded = _NANO_OFFLOADED_EXPERT_BYTES if has_mtp else _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES
        return TieredMoeOffloadParameters.adjust_weights_bytes(
            replace(self, offloaded_expert_bytes=offloaded), weights_bytes, context
        )


# Bound MIXED prompt capacities to keep CUDA graph overhead within single-GPU 72 GiB KV budgets
# while preserving the standard anchor (1024 at chunk=4096, 512 at chunk=2048).
_MAX_MIXED_PREFILL_CAPACITY = 1024


@dataclass(frozen=True)
class _Mistral5MixedPrefillParameters(MixedPrefillParameters):
    """Bounded MIXED(batch, width, prefill) catalog policy for Mistral 5."""

    def shapes(
        self,
        concurrency: int,
        chunk: int,
        speculation: SpeculationParameters | None,
    ) -> tuple[tuple[bool, int, int, int], ...]:
        if not self.enabled:
            return ()
        from ignition.components.capacity import (
            batch_capacities,
            prefill_capacities,
            serving_modes,
            speculative_shapes,
        )

        has_mtp = speculation is not None and max(speculation.widths, default=1) > 1
        modes = serving_modes(has_mtp, has_mtp and speculation.mtp_only)
        all_prompts = prefill_capacities(chunk)
        bounded_prompts = tuple(p for p in all_prompts if p <= _MAX_MIXED_PREFILL_CAPACITY)
        prompts = bounded_prompts if bounded_prompts else all_prompts
        raw_anchor = min(all_prompts, key=lambda p: (max(p / all_prompts[0], all_prompts[-1] / p), p))
        anchor = raw_anchor if raw_anchor in prompts else prompts[-1]
        batches = tuple(batch for batch in reversed(batch_capacities(concurrency)) if batch > 1)
        result: list[tuple[bool, int, int, int]] = []
        for enabled in modes:
            widths = speculation.widths if (enabled and speculation is not None) else (1,)
            token_cap = speculation.token_capacity if (enabled and speculation is not None) else None
            valid_bw = set(speculative_shapes(concurrency, widths, token_cap))
            for batch in batches:
                for width in reversed(widths):
                    if (batch, width) not in valid_bw:
                        continue
                    for prompt in reversed(prompts):
                        if width == 1 or prompt == anchor:
                            result.append((enabled, batch, width, prompt))
        return tuple(result)


@dataclass(frozen=True)
class LMHeadQuantizationParameters(ParameterGroup):
    """Optional bit-exact BF12 + CSR packing for Mistral 5 vocabulary projection."""

    default_group: ClassVar[str | None] = "advanced options"

    lm_head_quantization: str | None = param(
        None,
        flag="--lm-head-quantization",
        choices=("bf12",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="losslessly pack lm_head into bit-exact BF12 + CSR storage on SM120/SM121;"
        " saves ~380 MiB / world_size and accelerates bandwidth-bound vocabulary projection",
        status_label=lambda v: f"lm_head {v}" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.lm_head_quantization == "bf12":
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--lm-head-quantization bf12 requires SM120 or SM121 GPUs")


@dataclass(frozen=True)
class _Mistral5ContextParallelParameters(ContextParallelParameters):
    """Mistral 5 grouped-superpage DCP supporting full TP or subgroup DCP (e.g. DCP=2 on TP=4)."""

    allow_disable: bool = True
    size: int | None = param(
        None,
        flag="--dcp-size",
        group="advanced options",
        metavar="N",
        value_type=int,
        choices=(2, 4),
        manifest_key="context_parallel_size",
        dict_key="context_parallel_size",
        scope=ParameterScope.DEPLOYMENT,
        default_label="tensor-parallel size",
        help="decode context-parallel ranks per group (e.g. 2 for PIX subgroups or 4 for full TP4)",
    )

    def effective_size(self, world_size: int | None) -> int:
        if self.size is not None:
            return self.size
        if world_size is None:
            return 1
        return 4 if world_size > 4 else world_size

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled and self.size is not None:
            raise UsageError("--dcp-size cannot be combined with --no-context-parallel")
        if self.enabled and self.size is not None and context.world_size is not None:
            if context.world_size == 1:
                raise UsageError("--dcp-size requires tensor-parallel world size > 1")
            if self.size not in (2, 4) or context.world_size % self.size != 0:
                raise UsageError(
                    f"Mistral 5 supports --dcp-size in (2, 4) dividing TP={context.world_size}, got {self.size}"
                )

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled and self.allow_disable:
            return ["--no-context-parallel"]
        if self.enabled and self.size is not None and context.world_size is not None and self.size != context.world_size:
            return ["--dcp-size", str(self.size)]
        return []


@dataclass(frozen=True)
class Mistral5Parameters(RecipeParameters):
    """Preparation parameters for Mistral 5."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = _Mistral5ContextParallelParameters()
    mixed_prefill: MixedPrefillParameters = _Mistral5MixedPrefillParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_head_help_extra=(
            "adds ~432 MiB / world_size (NVFP4) or ~816 MiB / world_size (MXFP8) per rank on Nano "
            "(~792 MiB or ~1.46 GiB / world_size on Flash)"
        ),
    )
    gdp_quantization: GDPQuantizationParameters = GDPQuantizationParameters()
    dense_quantization: DenseQuantizationParameters = DenseQuantizationParameters()
    lm_head_quantization: LMHeadQuantizationParameters = LMHeadQuantizationParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    moe_w2_compact: str | None = param(
        None,
        flag="--moe-w2-compact",
        metavar="MODE",
        choices=("auto", "e4m1", "e3m1"),
        group="capacity and compression",
        scope=ParameterScope.TARGET_WEIGHT,
        help=(
            "pack routed MoE experts into unified static-dead-pruned jagged W1 (MXFP4+CSF) + "
            "K-major compact W2_T ('auto': E4M1 on >=10% dead layers / E3M1 on dense layers; "
            "'e4m1': 6-bit bit-exact; 'e3m1': 5-bit) for dynamic ReLU2 sparse decode and prefill"
        ),
        status_label=lambda v: f"compact-sparse MoE ({v})" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help=(
            "path to a Flare Schema-v2 safetensors steering sidecar (rank 1..3 orthonormal directions,"
            " scalar or vector strength in [0, 2], optional post_o_proj read_basis; pre_o_proj is not"
            " implemented) applied to Mistral 5 block residual writers (mixer, dense FFN, MoE routed/shared"
            " updates) and scaled per request by core_parameters.steering_scale in [0, 1]"
        ),
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _Mistral5OffloadParameters(
        # Resolved dynamically per checkpoint in _Mistral5OffloadParameters.adjust_weights_bytes.
        offloaded_expert_bytes=0,
        default_multi_gpu_predictor="none",
        default_draft_tokens=3,
        default_speculative_token_capacity=8,
    )
    localspark: LocalSparkParameters = LocalSparkParameters()

    def __post_init__(self) -> None:
        if type(self.speculation) is SpeculationParameters:
            object.__setattr__(
                self,
                "speculation",
                _Mistral5SpeculationParameters(
                    **{f.name: getattr(self.speculation, f.name) for f in fields(SpeculationParameters)}
                ),
            )
        if type(self.mixed_prefill) is MixedPrefillParameters:
            object.__setattr__(
                self,
                "mixed_prefill",
                _Mistral5MixedPrefillParameters(enabled=self.mixed_prefill.enabled),
            )
        if type(self.context_parallel) is ContextParallelParameters:
            object.__setattr__(
                self,
                "context_parallel",
                _Mistral5ContextParallelParameters(
                    enabled=self.context_parallel.enabled,
                    size=self.context_parallel.size,
                ),
            )
        if self.steering_sidecar is not None and (
            not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip()
        ):
            raise ValueError("steering_sidecar must be None or a non-empty path string")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if _is_prequantized_mxfp8_checkpoint(context.checkpoint):
            sizes = tuple(size for size in sizes if _gdp_mxfp8_supported(size, context.checkpoint))
        if _is_flash_checkpoint(context.checkpoint) and not self.tiered_moe_offload.enabled:
            is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
            if not is_sm103:
                sizes = tuple(size for size in sizes if size not in (1, 2))
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
        if (
            (self.gdp_quantization.gdp_quantization == "mxfp8" or _is_prequantized_mxfp8_checkpoint(context.checkpoint))
            and context.world_size is not None
        ):
            if not _gdp_mxfp8_supported(context.world_size, context.checkpoint):
                hidden_size, _, qkv_gate_rows, out_cols = _gdp_mxfp8_dimensions(context.checkpoint)
                qkv_rows = qkv_gate_rows // context.world_size
                o_cols = out_cols // context.world_size
                reason = (
                    "--gdp-quantization mxfp8"
                    if self.gdp_quantization.gdp_quantization == "mxfp8"
                    else "pre-quantized MXFP8 GDP checkpoint"
                )
                raise UsageError(
                    f"{reason} requires 128-aligned per-rank GDP dimensions "
                    f"(hidden={hidden_size}, wqkv_gate_rows={qkv_rows}, wo_cols={o_cols} at TP{context.world_size})"
                )
        if self.dense_quantization.dense_quantization == "mxfp8" and context.world_size is not None:
            if not _dense_mxfp8_supported(context.world_size, context.checkpoint):
                raise UsageError(
                    "--dense-quantization mxfp8 requires 128-aligned per-rank dense projection dimensions "
                    f"at TP{context.world_size}"
                )
        if self.expert_scale_compression.encoding is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--expert-scale-compression requires SM120/121 GPUs")
            if self.tiered_moe_offload.enabled or self.tiered_moe_offload.extents_dir is not None:
                raise UsageError(
                    "--expert-scale-compression csf is not supported with --enable-offload / --offload-extents-dir"
                )
        if self.moe_w2_compact is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--moe-w2-compact requires SM120/121 GPUs")
            if self.tiered_moe_offload.enabled or self.tiered_moe_offload.extents_dir is not None:
                raise UsageError(
                    "--moe-w2-compact is not supported with --enable-offload / --offload-extents-dir"
                )
        if self.tiered_moe_offload.enabled or self.tiered_moe_offload.extents_dir is not None:
            if _is_prequantized_mxfp8_checkpoint(context.checkpoint):
                raise UsageError(
                    "--enable-offload / --offload-extents-dir is not supported for pruned heterogeneous-width "
                    "Mistral 5 Flash checkpoints until tiered MoE supports per-layer expert widths"
                )
        if self.tiered_moe_offload.enabled:
            if self.expert_scale_compression.encoding is not None:
                raise UsageError(
                    "--expert-scale-compression cannot be combined with tiered MoE offload"
                )
            if self.moe_w2_compact is not None:
                raise UsageError(
                    "--moe-w2-compact cannot be combined with tiered MoE offload"
                )
            if self.tiered_moe_offload.predictor_weights is not None:
                raise UsageError(
                    "--offload-predictor-weights is not supported for Mistral 5 "
                    "(Shortcut MoE uses exact pre-mixer demand fetch)"
                )
            resolved_mode = self.tiered_moe_offload.resolved_predictor_mode(world_size=context.world_size)
            if resolved_mode != "none":
                raise UsageError(
                    f"--offload-predictor {resolved_mode!r} is not supported for Mistral 5; "
                    "use 'auto' or 'none' (Shortcut MoE uses exact pre-mixer demand fetch)"
                )
        if (
            self.localspark.mtp_overlay is not None
            and _overlay_has_global_kv_tap(self.localspark.mtp_overlay)
        ):
            if _is_flash_checkpoint(context.checkpoint):
                raise UsageError(
                    "--mtp-overlay with GlobalKVTap is only supported on NemoChonk Nano "
                    "(40-block shortcut-MoE donor topology)"
                )
            if (
                context.world_size is not None
                and context.world_size > 1
                and self.context_parallel.enabled
            ):
                raise UsageError(
                    "--mtp-overlay with GlobalKVTap requires replicated KV caches; "
                    "pass --no-context-parallel on TP > 1"
                )
        if self.packed_prefill.enabled and self.localspark.mtp_local_window is not None:
            raise UsageError("--packed-prefill is not supported with --mtp-local-window")
        if self.mixed_prefill.enabled:
            if self.localspark.mtp_local_window is not None:
                raise UsageError("--mixed-prefill cannot accompany --mtp-local-window")
            if (
                self.localspark.mtp_overlay is not None
                and _overlay_has_global_kv_tap(self.localspark.mtp_overlay)
            ):
                raise UsageError("--mixed-prefill cannot accompany --mtp-overlay with GlobalKVTap")
        spec_method = "mtp" if self.speculation is None else (getattr(self.speculation, "method", None) or "mtp")
        if self.localspark.draft_model is not None and spec_method != "dflash2":
            raise UsageError("--draft-model requires --speculative-method dflash2")
        if spec_method == "dflash2":
            if _is_flash_checkpoint(context.checkpoint):
                raise UsageError(
                    "--speculative-method dflash2 is currently supported only on NemoChonk Nano"
                )
            if self.localspark.mtp_overlay is not None:
                raise UsageError("--mtp-overlay cannot accompany --speculative-method dflash2")
            if self.localspark.mtp_local_window is not None:
                raise UsageError("--mtp-local-window cannot accompany --speculative-method dflash2")
            if self.packed_prefill.enabled:
                raise UsageError("--packed-prefill cannot accompany --speculative-method dflash2")

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        if self.steering_sidecar is not None:
            # Weight reuse compares target parameters independently of the forward cache.
            path = Path(self.steering_sidecar).expanduser()
            try:
                with path.open("rb") as sidecar:
                    digest = hashlib.file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {path}: {exc}") from exc
            entries.append(("mistral5.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries

    def uses_low_vram_host_mapped_weights(self, context: ParameterContext) -> bool:
        if not self.tiered_moe_offload.enabled:
            return False
        if not self.tiered_moe_offload.offload_only and getattr(context, "command", None) == "export":
            return False
        return _is_low_vram_discrete_gpus(context.gpus)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        is_flash = _is_flash_checkpoint(context.checkpoint)
        hidden_size = _FLASH_HIDDEN_SIZE if is_flash else _NANO_HIDDEN_SIZE
        spec_active = self.speculation is not None and self.speculation.draft_tokens > 0
        fmt = self.draft_quantization.draft_head_quantization
        if fmt is not None and spec_active and context.world_size is not None:
            weights_bytes += _draft_head_bytes(fmt, context.world_size, hidden_size=hidden_size)
        prequantized_mxfp8 = _is_prequantized_mxfp8_checkpoint(context.checkpoint)
        if prequantized_mxfp8 and context.world_size is not None:
            weights_bytes += _flash_pruned_padding_bytes(context.world_size)
        if (
            self.gdp_quantization.gdp_quantization == "mxfp8"
            and not prequantized_mxfp8
            and context.world_size is not None
            and _gdp_mxfp8_supported(context.world_size, context.checkpoint)
        ):
            gdp_hidden, gdp_layers, qkv_gate_rows, out_cols = _gdp_mxfp8_dimensions(context.checkpoint)
            weights_bytes -= _mxfp8_gdp_weight_savings(
                context.world_size,
                hidden_size=gdp_hidden,
                gdp_layers=gdp_layers,
                qkv_gate_rows=qkv_gate_rows,
                out_cols=out_cols,
            )
        if (
            self.dense_quantization.dense_quantization == "mxfp8"
            and context.world_size is not None
            and _dense_mxfp8_supported(context.world_size, context.checkpoint)
        ):
            spec_method = "mtp" if self.speculation is None else (getattr(self.speculation, "method", None) or "mtp")
            weights_bytes = max(
                0,
                weights_bytes
                - _mxfp8_dense_weight_savings(
                    context.world_size,
                    context.checkpoint,
                    include_mtp=bool(spec_active and spec_method == "mtp"),
                    include_mtp_indexer=(self.localspark.mtp_local_window is None),
                ),
            )
        if self.lm_head_quantization.lm_head_quantization == "bf12" and context.world_size is not None:
            weights_bytes -= _bf12_lm_head_weight_savings(context.world_size, hidden_size=hidden_size)
        if self.moe_w2_compact is not None:
            world = max(1, context.world_size or 1)
            # Compact W2 packing supersedes --expert-scale-compression csf (weights.py sets use_csf=False
            # whenever use_compact=True), so first cancel super()'s CSF reduction if applied so the planned
            # weight budget is identical whether --expert-scale-compression csf was passed or omitted.
            csf_encoding = self.expert_scale_compression.effective_encoding(context)
            if (
                csf_encoding is not None
                and context.recipe is not None
                and context.checkpoint is not None
                and context.world_size is not None
                and csf_encoding in context.checkpoint.scale_compressed_device_bytes
            ):
                compressed_device = context.checkpoint.scale_compressed_device_bytes[csf_encoding]
                native_base = context.recipe.base_weights_bytes(
                    context.checkpoint, context.world_size, self.speculation
                )
                csf_base = context.recipe.base_weights_bytes(
                    context.checkpoint, context.world_size, self.speculation, device_bytes=compressed_device
                )
                weights_bytes += native_base - csf_base
            # Single conservative delta relative to native uncompressed MXFP4 routed experts.
            # Derivation invariant (coupled to b12x.decode._mistral5_compact.W2_COMPACT_AUTO_DEAD_THRESHOLD = 0.10):
            #   - `pack_mistral5_compact_moe` prunes statically dead W2 columns from jagged W1 + W2_T,
            #     encodes W1 scales with 1-bit CSF (~-6.5% vs uncompressed UE8M0), and packs live W2_T
            #     as 6-bit bit-exact E4M1 (24 u32 / 128 cols) or 5-bit lossy E3M1 (20 u32 / 128 cols),
            #     choosing E3M1 in `auto` mode only when dead_frac < 0.10 and every row fits E3M1 range.
            #   - Flash-422B (37 MoE layers, 15.77% mean dead, 13/36 backbone layers >= 0.10 dead):
            #     native routed = 221.61 GB; measured SM120 TP4 auto export = ~203.3 GB (-18.3 GB);
            #     budgeted conservatively (-11.4 GB auto, -13.3 GB e3m1, +4.5 GB e4m1) to leave margin.
            #   - Nano-95B (29 MoE layers, 2.09% mean dead, all layers < 0.10 dead):
            #     native routed = 49.63 GB; measured SM120 TP1 auto export = +2.78 GB vs native;
            #     budgeted conservatively (+2.85 GB auto/e3m1, +8.90 GB e4m1).
            #   Update these constants if W2_COMPACT_AUTO_DEAD_THRESHOLD or W2_T packing width changes.
            if prequantized_mxfp8:
                # Pruned checkpoints already omit dead neurons; only the 5-bit/6-bit W2 delta applies.
                delta_vs_native = 15_000_000_000 if self.moe_w2_compact == "e4m1" else 0
            elif is_flash:
                # Native 37-layer Flash routed = 221.61 GB. Measured auto = ~203.3 GB (-18.3 GB);
                # budget conservatively (-11.4 GB auto, -13.3 GB e3m1, +4.5 GB e4m1) to avoid over-commit.
                delta_vs_native = (
                    -11_400_000_000
                    if self.moe_w2_compact == "auto"
                    else (-13_300_000_000 if self.moe_w2_compact == "e3m1" else 4_500_000_000)
                )
                if not spec_active:
                    delta_vs_native = (delta_vs_native * 36) // 37
            else:
                # Native 29-layer Nano routed = 49.63 GB (2.09% mean dead). Measured auto = +2.78 GB vs native;
                # budget conservatively (+2.85 GB auto/e3m1, +8.90 GB e4m1).
                delta_vs_native = (
                    2_850_000_000 if self.moe_w2_compact in ("auto", "e3m1") else 8_900_000_000
                )
                if not spec_active:
                    delta_vs_native = (delta_vs_native * 28) // 29
            weights_bytes = max(0, weights_bytes + delta_vs_native // world)
        if self.uses_low_vram_host_mapped_weights(context):
            embed_bytes = _FLASH_EMBEDDING_BYTES if is_flash else _NANO_EMBEDDING_BYTES
            world = max(1, context.world_size or 1)
            weights_bytes = max(0, weights_bytes - embed_bytes // world)
        if spec_active:
            if _overlay_has_global_kv_tap(self.localspark.mtp_overlay):
                weights_bytes += _GLOBAL_KV_TAP_BYTES
            if self.localspark.mtp_local_window is not None:
                indexer_bytes = _FLASH_MTP_DSA_INDEXER_BYTES if is_flash else _NANO_MTP_DSA_INDEXER_BYTES
                weights_bytes = max(0, weights_bytes - indexer_bytes)
        return weights_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if self.uses_low_vram_host_mapped_weights(context):
            # 2D+ PixtralVisionWeights (~760 MiB) are host-mapped; ~254 KiB of 1D vision norms remain resident in VRAM.
            costs = replace(costs, vision_bytes=0)
        costs = super().adjust_rank_costs(costs, context)
        spec_active = self.speculation is not None and self.speculation.draft_tokens > 0
        if not spec_active:
            return costs
        state_row_bytes = costs.state_row_bytes
        page_bytes = costs.page_bytes
        if self.localspark.mtp_local_window is not None:
            page_bytes = (
                _FLASH_PLAIN_PAGE_BYTES if _is_flash_checkpoint(context.checkpoint) else _NANO_PLAIN_PAGE_BYTES
            )
            state_row_bytes += (
                -_MTP_TRAILING_PAGES_ROW_BYTES
                + _local_mtp_ring_row_bytes(self.localspark.mtp_local_window)
            )
        if _overlay_has_global_kv_tap(self.localspark.mtp_overlay):
            state_row_bytes += _DONOR_INDICES_ROW_BYTES
        if state_row_bytes == costs.state_row_bytes and page_bytes == costs.page_bytes:
            return costs
        return replace(costs, state_row_bytes=state_row_bytes, page_bytes=page_bytes)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    if plan.world_size not in (1, 2, 4, 8):
        raise ValueError("Mistral 5 preparation requires one, two, four, or eight GPUs")
    if plan.world_size == 1 and ranks is not None:
        raise ValueError("single-rank Mistral 5 preparation does not use a multi-host rendezvous")
    prep_kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        import json
        from pathlib import Path
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        dim: int | None = None
        params_path = Path(snapshot) / "params.json"
        if params_path.is_file():
            raw_cfg = json.loads(params_path.read_text(encoding="utf-8"))
            if "dim" in raw_cfg:
                dim = int(raw_cfg["dim"])
        model_tag = tiered_model_tag(dim=dim, checkpoint=plan.checkpoint)
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    spec_params = plan.parameters.speculation
    spec_active = spec_params is not None and spec_params.draft_tokens > 0
    spec_method = "mtp" if spec_params is None else (getattr(spec_params, "method", None) or "mtp")
    draft_snapshot = None
    draft_is_local = False
    if spec_active and spec_method == "dflash2":
        from .draft_config import resolve_rank0_draft_snapshot

        draft_snapshot, draft_is_local = resolve_rank0_draft_snapshot(
            snapshot,
            draft_model=plan.parameters.localspark.draft_model,
            cache_dir=plan.hub_cache,
        )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        draft_is_local=draft_is_local,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="mistral5",
    served_model_name=_NANO_SERVED_NAME,
    prepare=prepare,
    usage=usage,
    # Sampling defaults verified against the model cards:
    # https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
    # https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview
    # (temperature=1.0, top_p=1.0, min_p=0.005; no author-published parameter ranges).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        _nano_checkpoint("nemochonk-nano"),
        _nano_checkpoint("mistral5"),
        _flash_checkpoint("nemochonk-flash"),
        _flash_checkpoint("mistral5-flash"),
        _flash_pruned_checkpoint("nemochonk-flash-pruned-mxfp4"),
        _flash_pruned_checkpoint("mistral5-flash-pruned-mxfp4"),
    ),
    context=1_048_576,
    page_tokens=64,
    max_images=4,
    image_bytes=_NANO_VISION_SLOT_BYTES,
    verification_rows=0,
    # Reserve continuation memory for the supported eight-token verification capacity (max_draft_tokens=7).
    ranks=MappingProxyType(
        {
            **_NANO_RANKS,
            8: _nano_rank_costs(8, 4_989_696, _NANO_SPECULATIVE_PAGE_BYTES),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            **_NANO_PLAIN_RANKS,
            8: _nano_rank_costs(8, 3_899_648, _NANO_PLAIN_PAGE_BYTES),
        }
    ),
    speculative_methods=MappingProxyType(
        {
            "dflash2": SpeculativeMethod(
                MappingProxyType(
                    {
                        1: replace(
                            _nano_rank_costs(1, 28_754_176 + 7_569_408 + _DFLASH2_DRAFT_KV_TP1_BYTES, _NANO_PLAIN_PAGE_BYTES),
                            graph_bytes=_NANO_GRAPH_BYTES + _DFLASH2_GRAPH_EXTRA_BYTES,
                        ),
                        2: replace(
                            _nano_rank_costs(2, 14_549_248 + 3_784_704 + _DFLASH2_DRAFT_KV_TPN_BYTES, _NANO_PLAIN_PAGE_BYTES),
                            graph_bytes=_NANO_GRAPH_BYTES + _DFLASH2_GRAPH_EXTRA_BYTES,
                        ),
                        4: replace(
                            _nano_rank_costs(4, 7_446_784 + 1_892_352 + _DFLASH2_DRAFT_KV_TPN_BYTES, _NANO_PLAIN_PAGE_BYTES),
                            graph_bytes=_NANO_GRAPH_BYTES + _DFLASH2_GRAPH_EXTRA_BYTES,
                        ),
                        8: replace(
                            _nano_rank_costs(8, 3_899_648 + 942_080 + _DFLASH2_DRAFT_KV_TPN_BYTES, _NANO_PLAIN_PAGE_BYTES),
                            graph_bytes=_NANO_GRAPH_BYTES + _DFLASH2_GRAPH_EXTRA_BYTES,
                        ),
                    }
                ),
                draft_bytes=_DFLASH2_WEIGHT_BYTES,
                label="DFlash2",
                mixed_prefill=False,
            ),
        }
    ),
    parameters=Mistral5Parameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=_Mistral5SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=7,
            token_capacity=64,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(),
    ),
)

__all__ = [
    "DenseQuantizationParameters",
    "GDPQuantizationParameters",
    "LMHeadQuantizationParameters",
    "LocalSparkParameters",
    "Mistral5Parameters",
    "RECIPE",
    "prepare",
    "usage",
]
