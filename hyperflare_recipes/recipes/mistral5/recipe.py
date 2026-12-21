# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving range, and memory costs of the Mistral 5 recipe."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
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
    NativeDenseActivationsParameters,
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

_NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_NANO_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_NANO_SERVED_NAME = "NemoChonk-Nano-95B-A7B-Preview"
_NANO_STORED_BYTES = 63_283_851_710
# Sharded text backbone + MTP bytes; per-rank Pixtral vision weights (replicated front-end/adapter plus TP-sharded 30-layer tower) are tracked via RankCosts.vision_bytes.
_NANO_DEVICE_BYTES = 59_944_620_478
_NANO_DRAFT_BYTES = 1_878_470_656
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
_FLASH_DRAFT_BYTES = 6_521_661_952
# 36 backbone MoE layers + 1 cold MTP MoE layer x 512 MXFP4 experts (d_lat=1536, d_ff=7168).
_FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES = 215_620_780_032
_FLASH_MTP_OFFLOADED_EXPERT_BYTES = 5_989_466_112
_FLASH_OFFLOADED_EXPERT_BYTES = _FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES + _FLASH_MTP_OFFLOADED_EXPERT_BYTES


def _is_flash_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return checkpoint is not None and checkpoint.repository == _FLASH_REPO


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
        page_tokens=64 * world_size if world_size > 1 else None,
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
        draft_bytes=_FLASH_DRAFT_BYTES,
        ranks=_FLASH_RANKS,
        plain_ranks=_FLASH_PLAIN_RANKS,
        served_model_name=_FLASH_SERVED_NAME,
    )


_NANO_GDP_LAYERS = 32
_NANO_GDP_QKV_GATE_ROWS = 18_432
_NANO_GDP_OUT_COLS = 1_536

_FLASH_GDP_LAYERS = 40
_FLASH_GDP_QKV_GATE_ROWS = 30_720
_FLASH_GDP_OUT_COLS = 2_560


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
    qkv_mx = mxfp8_packed_bytes(qkv_rows, hidden_size)
    wo_bf16 = hidden_size * o_cols * 2
    wo_mx = mxfp8_packed_bytes(hidden_size, o_cols)
    return gdp_layers * ((qkv_bf16 - qkv_mx) + (wo_bf16 - wo_mx))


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
        " saves ~1.71 GiB / world_size (Nano) or ~6.55 GiB / world_size (Flash) and accelerates decode and prefill",
        status_label=lambda v: f"GDP {v}" if v else None,
    )


@dataclass(frozen=True)
class _Mistral5OffloadParameters(TieredMoeOffloadParameters):
    """Checkpoint-aware tiered MoE offload weight budgeting for Mistral 5 Nano and Flash."""

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        has_mtp = context.root is None or (
            context.root.speculation is not None and context.root.speculation.draft_tokens > 0
        )
        if _is_flash_checkpoint(context.checkpoint):
            offloaded = _FLASH_OFFLOADED_EXPERT_BYTES if has_mtp else _FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES
        else:
            offloaded = _NANO_OFFLOADED_EXPERT_BYTES if has_mtp else _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES
        return TieredMoeOffloadParameters.adjust_weights_bytes(
            replace(self, offloaded_expert_bytes=offloaded), weights_bytes, context
        )


@dataclass(frozen=True)
class Mistral5Parameters(RecipeParameters):
    """Preparation parameters for Mistral 5."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = ContextParallelParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_head_help_extra=(
            "adds ~432 MiB / world_size (NVFP4) or ~816 MiB / world_size (MXFP8) per rank on Nano "
            "(~792 MiB or ~1.46 GiB / world_size on Flash)"
        ),
    )
    gdp_quantization: GDPQuantizationParameters = GDPQuantizationParameters()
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

    def __post_init__(self) -> None:
        if self.steering_sidecar is not None and (
            not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip()
        ):
            raise ValueError("steering_sidecar must be None or a non-empty path string")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
        if self.gdp_quantization.gdp_quantization == "mxfp8" and context.world_size is not None:
            if not _gdp_mxfp8_supported(context.world_size, context.checkpoint):
                hidden_size, _, qkv_gate_rows, out_cols = _gdp_mxfp8_dimensions(context.checkpoint)
                qkv_rows = qkv_gate_rows // context.world_size
                o_cols = out_cols // context.world_size
                raise UsageError(
                    "--gdp-quantization mxfp8 requires 128-aligned per-rank GDP dimensions "
                    f"(hidden={hidden_size}, wqkv_gate_rows={qkv_rows}, wo_cols={o_cols} at TP{context.world_size})"
                )
        if self.tiered_moe_offload.enabled:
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

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if self.uses_low_vram_host_mapped_weights(context):
            # 2D+ PixtralVisionWeights (~760 MiB) are host-mapped; ~254 KiB of 1D vision norms remain resident in VRAM.
            costs = replace(costs, vision_bytes=0)
        return super().adjust_rank_costs(costs, context)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        is_flash = _is_flash_checkpoint(context.checkpoint)
        hidden_size = _FLASH_HIDDEN_SIZE if is_flash else _NANO_HIDDEN_SIZE
        fmt = self.draft_quantization.draft_head_quantization
        if (
            fmt is not None
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.world_size is not None
        ):
            weights_bytes += _draft_head_bytes(fmt, context.world_size, hidden_size=hidden_size)
        if (
            self.gdp_quantization.gdp_quantization == "mxfp8"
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
        if self.uses_low_vram_host_mapped_weights(context):
            embed_bytes = _FLASH_EMBEDDING_BYTES if is_flash else _NANO_EMBEDDING_BYTES
            world = max(1, context.world_size or 1)
            weights_bytes = max(0, weights_bytes - embed_bytes // world)
        return weights_bytes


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
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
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
    parameters=Mistral5Parameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=7,
            token_capacity=64,
        ),
        vision=VisionParameters(),
    ),
)

__all__ = [
    "Mistral5Parameters",
    "RECIPE",
    "prepare",
    "usage",
]
