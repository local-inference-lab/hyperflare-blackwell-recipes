# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# for measured single-rank replay and checked the CPU policy.

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import cached_property
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition import planning
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation import core_snapshot
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.packed_dense_options import selection as packed_dense_selection
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import DFLY2_ALLOW_PATTERNS, DFLY2_DRAFT_DIRECTORY, DFLY2_REPOSITORY, DFLY2_REVISION, replicated_attention_bytes
from .tp3_policy import (
    DRAFT_EXPERT_LAYER_BYTES,
    DeepSeek41TP3Policy,
    SUPPORTED_DCP_DEGREES,
    dcp_page_tokens,
    is_dcp_roce_topology,
    is_sm121_topology,
    validate_dcp_degree,
    validate_dcp_topology,
)


def draft_expert_savings(count: int, world_size: int) -> tuple[int, int]:
    """Removed MXFP4 values and native E8M0 scales per rank across the three draft layers."""
    elements = (128 - count) * 3 * 3 * 5120 * (2304 // world_size)
    return elements // 2, elements // 32


def int2_draft_bytes(world_size: int, experts: int = 384) -> tuple[int, int]:
    """Packed values and scales, including one FP32 step per local output row."""
    if world_size not in (1, 2):
        raise ValueError("INT2 draft experts require TP1 or TP2")
    elements = experts * 3 * 5120 * (2304 // world_size)
    rows = experts * (2 * (2304 // world_size) + 5120)
    return elements // 4, elements // 64 + rows * 4


def _steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    """Return full SHA-256 hex digest of ``steering_sidecar`` bytes (or missing marker)."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    return f"missing:{resolved}"

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6)


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
    worlds: tuple[int, ...] = _DS41_WORLD_SIZES,
) -> MappingProxyType[int, RankCosts]:
    return MappingProxyType({
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in worlds
    })


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX, EXL3, or pre-encoded MXFP4 CSF metadata."""

    trellismx_sidecar_bytes: int | None = None
    preencoded_mxfp4_csf: bool = False
    exl3_codebook: str | None = None
    exl3_replicated_bytes: int = 0
    exl3_draft_replicated_bytes: int = 0
    exl3_estimate: Any | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


def _is_exl3_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return getattr(checkpoint, "exl3_codebook", None) is not None


def _preencoded_mxfp4_csf(checkpoint: Checkpoint | None) -> bool:
    return bool(getattr(checkpoint, "preencoded_mxfp4_csf", False))


def _resolve_dfly2_checkpoint(snapshot, plan) -> tuple[str, bool]:
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    local = Path(snapshot) / DFLY2_DRAFT_DIRECTORY
    if has_draft_checkpoint_files(local, allow_sharded=True):
        return str(local), True
    from huggingface_hub import snapshot_download

    return (
        str(
            snapshot_download(
                DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
            )
        ),
        False,
    )


@dataclass(frozen=True)
class _TrellisPlacementParameters(TieredMoeOffloadParameters):
    placement_profile: str | None = param(
        None,
        flag="--offload-placement-profile",
        metavar="PATH",
        value_type=str,
        manifest_key="offload_placement_profile",
        dict_key="offload_placement_profile",
        scope=ParameterScope.DEPLOYMENT,
        help="override startup layer shares and expert priorities for TP1 TrellisMX or TP2 cross-layer slabs",
    )
    placement_sha256: str | None = param(
        None, cli=False, value_type=str, in_dict=False,
        manifest_key="offload_placement_sha256", scope=ParameterScope.TARGET_WEIGHT,
    )
    placement_rate_sha256: str | None = param(
        None, cli=False, value_type=str, in_dict=False,
        manifest_key="offload_placement_rate_sha256", scope=ParameterScope.TARGET_WEIGHT,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.placement_profile is not None and self.placement_sha256 is None:
            from hyperflare_recipes.components.offload_placement import PlacementProfile

            try:
                profile = PlacementProfile.read(self.placement_profile)
            except (OSError, ValueError) as exc:
                raise UsageError(f"--offload-placement-profile: {exc}") from exc
            object.__setattr__(self, "placement_sha256", profile.sha256)
            object.__setattr__(self, "placement_rate_sha256", profile.rate_sha256)

    def from_manifest(self, values):
        if "offload_placement_profile" not in values:
            return super().from_manifest(values)
        if not values.get("offload_placement_sha256") or not values.get("offload_placement_rate_sha256"):
            raise UsageError("missing placement digests in preparation manifest")
        return replace(super().from_manifest(values), offload_only=True)

    def _local_offload(self, context: ParameterContext) -> bool:
        return self.enabled and (
            context.world_size in (None, 1) or (context.world_size == 2 and self.cross_layer_slabs)
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.placement_profile is not None and (not self.offload_only or not self._local_offload(context)):
            raise UsageError("--offload-placement-profile requires TP1 or TP2 cross-layer slabs "
                             "with --enable-offload --offload-only")

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.enabled and self.placement_profile is not None:
            args.extend(["--offload-placement-profile", self.placement_profile])
        return args


@dataclass(frozen=True)
class _RefillParameters(_TrellisPlacementParameters):
    idle_refill: bool = param(
        False,
        flag="--offload-idle-refill",
        manifest_key="offload_idle_refill",
        dict_key="offload_idle_refill",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="refill recent expert misses from RAM while the transfer queue has room",
    )
    refill_window_us: int = param(
        2800,
        flag="--offload-refill-window-us",
        manifest_key="offload_refill_window_us",
        dict_key="offload_refill_window_us",
        scope=ParameterScope.DEPLOYMENT,
        min_value=1,
        max_value=10000,
        help="budget queued and refill transfers in microseconds at 54.1 GB/s or 36.3 us/MB with saved victims",
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.idle_refill and not self._local_offload(context):
            raise UsageError("--offload-idle-refill requires single-GPU offload or TP2 cross-layer slabs")
        if not self.idle_refill and self.refill_window_us != 2800:
            raise UsageError("--offload-refill-window-us requires --offload-idle-refill")

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.enabled and self.idle_refill:
            args.append("--offload-idle-refill")
            if self.refill_window_us != 2800:
                args.extend(["--offload-refill-window-us", str(self.refill_window_us)])
        return args

    def unified_export_variants(self, context: ParameterContext, *, kernel_cache, staging_dir=None):
        variants = super().unified_export_variants(context, kernel_cache=kernel_cache, staging_dir=staging_dir)
        if variants is None:
            return None
        resident, offload = variants
        return replace(
            resident,
            group=replace(resident.group, idle_refill=False, refill_window_us=2800, saved_victims=False),
            strip_flags=(*resident.strip_flags, "--offload-idle-refill", "--offload-refill-window-us",
                         "--offload-saved-victims"),
        ), offload


@dataclass(frozen=True)
class _DeepSeek41OffloadParameters(_RefillParameters):
    cross_layer_slabs: bool = param(
        False,
        flag="--offload-cross-layer-slabs",
        manifest_key="offload_cross_layer_slabs",
        dict_key="offload_cross_layer_slabs",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="share slots by expert size class across layers with decayed eviction and full RAM backing",
    )
    saved_victims: bool = param(
        False,
        flag="--offload-saved-victims",
        manifest_key="offload_saved_victims",
        dict_key="offload_saved_victims",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="save four eviction choices per layer and size during early routing for decode demand and idle refill",
    )
    latency_profile: bool = param(
        False,
        flag="--offload-latency-profile",
        manifest_key="offload_latency_profile",
        dict_key="offload_latency_profile",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="on SM120 TP1, admit experts from first demand, split router scoring from issue "
             "and lower the cost of an extra verification row for a single request",
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        size = super().adjust_weights_bytes(weights_bytes, context)
        if self.enabled and self.cross_layer_slabs:
            # Include the optional draft row, passing copies and seven extra history planes.
            size += 40 + 41 * 384 * (56 + 7 * 4) + 8 * 8 * 16
            if self.idle_refill:
                size += (2 + 2 * 1024 + 4) * 8
            if self.saved_victims:
                size += 41 * 8 * 9 * 8
        return size

    def resolved_predictor_mode(self, *, world_size: int | None = None) -> str:
        if self.cross_layer_slabs and self.predictor_mode == "auto":
            return "none"
        return super().resolved_predictor_mode(world_size=world_size)

    def uses_default_knapsack(self, *, world_size: int | None = None) -> bool:
        return not self.cross_layer_slabs and super().uses_default_knapsack(world_size=world_size)

    def from_manifest(self, values):
        group = super().from_manifest(values)
        return replace(group, offload_only=True) if group.cross_layer_slabs else group

    def _preserves_parent_offload_concurrency(self, context: ParameterContext) -> bool:
        return (
            context.root is not None
            and getattr(context.root, "resident_max_concurrency", None) is not None
            and self.offload_max_concurrency is None
        )

    def status_parts(self, context: ParameterContext) -> list[str]:
        if (
            self.enabled
            and self.default_multi_gpu_predictor is None
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            return replace(self, default_multi_gpu_predictor="none").status_parts(context)
        return super().status_parts(context)

    predictor_mode: str = param(
        "auto",
        flag="--offload-predictor",
        metavar="MODE",
        choices=("auto", "learned", "direct", "none", "router"),
        manifest_key="offload_predictor",
        dict_key="offload_predictor",
        scope=ParameterScope.DEPLOYMENT,
        help="auto selects the recipe default; learned uses a checkpoint, direct projects the hidden state, "
             "router uses calibrated target gates on one TrellisMX GPU, and none loads on demand",
    )
    early_router: bool = param(
        False,
        flag="--offload-early-router",
        manifest_key="offload_early_router",
        dict_key="offload_early_router",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="forecast residents at attention and one following-layer copy during expert execution",
    )
    prefetch_policy: str = param(
        "adaptive",
        flag="--offload-prefetch-policy",
        choices=("adaptive", "single-strict"),
        manifest_key="offload_prefetch_policy",
        dict_key="offload_prefetch_policy",
        scope=ParameterScope.DEPLOYMENT,
        help="single-strict limits calibrated prefetch for layers that fit in RAM to one near "
             "expert with union probability at least 0.85 across equally weighted active rows and no distant transfers",
    )
    request_before_shared: bool = param(
        False,
        flag="--offload-request-before-shared",
        manifest_key="offload_request_before_shared",
        dict_key="offload_request_before_shared",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="issue variable-size expert requests before concurrent shared computation in decode and verify",
    )
    defer_predict_join: bool = param(
        False,
        flag="--offload-defer-predict-join",
        manifest_key="offload_defer_predict_join",
        dict_key="offload_defer_predict_join",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="allow expert prefetch to overlap the following layer's attention and routing "
             "during single-GPU decode and verification",
    )
    resident_first: bool = param(
        False,
        flag="--offload-resident-first",
        manifest_key="offload_resident_first",
        dict_key="offload_resident_first",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="run resident TrellisMX experts during decode transfers; may change rounding",
    )
    concurrent_wait: bool = param(
        False,
        flag="--offload-concurrent-wait",
        manifest_key="offload_concurrent_wait",
        dict_key="offload_concurrent_wait",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="wait for transfers and unpack weights alongside the resident TrellisMX projection",
    )
    prefill_workspace: bool = param(
        False,
        flag="--offload-prefill-workspace",
        manifest_key="offload_prefill_workspace",
        dict_key="offload_prefill_workspace",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="use part of the cross-layer expert pool for large TrellisMX prefill graphs",
    )
    derived_scales: bool = param(
        False,
        flag="--offload-derived-scales",
        manifest_key="offload_derived_scales",
        dict_key="offload_derived_scales",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="reconstruct target TrellisMX block scales from weights and lossless row corrections",
    )
    fuse_trellis_experts: bool = param(
        False,
        flag="--fuse-trellis-experts",
        manifest_key="offload_fuse_trellis_experts",
        dict_key="offload_fuse_trellis_experts",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="fuse hybrid TrellisMX weight decoding and projection for up to 16 offload rows",
    )
    single_pass_trellis_experts: bool = param(
        False,
        flag="--single-pass-trellis-experts",
        manifest_key="offload_single_pass_trellis_experts",
        dict_key="offload_single_pass_trellis_experts",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="project up to 64 TrellisMX rows as experts arrive when all routes fit in the demand slots",
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.early_router) is not bool:
            raise TypeError("early_router must be a boolean")
        if self.prefetch_policy not in ("adaptive", "single-strict"):
            raise ValueError(f"unsupported prefetch_policy {self.prefetch_policy!r}")
        for field in (
            "request_before_shared", "defer_predict_join", "resident_first", "concurrent_wait",
            "fuse_trellis_experts", "single_pass_trellis_experts", "cross_layer_slabs",
            "derived_scales", "saved_victims", "prefill_workspace", "latency_profile",
        ):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"{field} must be a boolean")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        local = self._local_offload(context)
        if self.early_router and not (
            local and self.cross_layer_slabs and self.predictor_mode == "router" and self.defer_predict_join
        ):
            raise UsageError(
                "--offload-early-router requires TP1 or TP2 --offload-cross-layer-slabs, "
                "--offload-predictor router and --offload-defer-predict-join"
            )
        if self.prefill_workspace and not (self.cross_layer_slabs and self.derived_scales and self.saved_victims):
            raise UsageError("--offload-prefill-workspace requires cross-layer slabs, derived scales and saved victims")
        if self.derived_scales and not (self.fuse_trellis_experts and self.cross_layer_slabs):
            raise UsageError("--offload-derived-scales requires --fuse-trellis-experts and --offload-cross-layer-slabs")
        if self.saved_victims and not (
            self.cross_layer_slabs and self.decayed_admission and self.idle_refill and getattr(self, "early_router", False)
        ):
            raise UsageError("--offload-saved-victims requires --offload-early-router, --offload-cross-layer-slabs, "
                             "--offload-decayed-admission and --offload-idle-refill")
        if self.latency_profile and (
            not self.saved_victims or not self.single_pass_trellis_experts
            or context.world_size not in (None, 1)
            or (context.gpus and any(gpu.capability != (12, 0) for gpu in context.gpus))
        ):
            raise UsageError("--offload-latency-profile requires SM120 TP1, --offload-saved-victims "
                             "and --single-pass-trellis-experts")
        if self.cross_layer_slabs:
            if (not self.enabled or not self.offload_only or context.world_size not in (None, 1, 2)
                    or context.lcm_shards not in (None, 1, context.world_size)):
                raise UsageError("--offload-cross-layer-slabs requires TP1 or TP2 single-extent --enable-offload --offload-only")
            if self.predictor_mode not in ("auto", "none", "learned", "router"):
                raise UsageError("--offload-cross-layer-slabs excludes direct prediction")
            if self.predictor_mode in ("learned", "router") and self.prefetch_policy != "single-strict":
                raise UsageError("prediction with cross-layer slabs requires --offload-prefetch-policy single-strict")
        if self.request_before_shared and not local:
            raise UsageError("--offload-request-before-shared requires single-GPU offload or TP2 cross-layer slabs")
        if self.resident_first and not local:
            raise UsageError("--offload-resident-first requires single-GPU offload or TP2 cross-layer slabs")
        if self.concurrent_wait and not self.resident_first:
            raise UsageError("--offload-concurrent-wait requires --offload-resident-first")
        if self.fuse_trellis_experts and not local:
            raise UsageError("--fuse-trellis-experts requires single-GPU offload or TP2 cross-layer slabs")
        if self.single_pass_trellis_experts and not (self.fuse_trellis_experts and self.concurrent_wait):
            raise UsageError(
                "--single-pass-trellis-experts requires --fuse-trellis-experts and --offload-concurrent-wait"
            )
        mode = self.resolved_predictor_mode(world_size=context.world_size)
        if mode == "router" and (not local or self.predictor_weights is not None):
            raise UsageError("--offload-predictor router requires TP1 offload or TP2 cross-layer slabs "
                             "without predictor weights")
        calibrated = local and (mode == "router" or (mode == "learned" and context.world_size in (None, 1)))
        if self.prefetch_policy != "adaptive" and not calibrated:
            raise UsageError("--offload-prefetch-policy single-strict requires single-GPU learned offload or router prediction")
        if self.defer_predict_join and not calibrated:
            raise UsageError("--offload-defer-predict-join requires single-GPU learned offload or router prediction")

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.enabled and self.cross_layer_slabs:
            args.append("--offload-cross-layer-slabs")
            if self.saved_victims:
                args.append("--offload-saved-victims")
            if self.latency_profile:
                args.append("--offload-latency-profile")
            if self.derived_scales:
                args.append("--offload-derived-scales")
            if self.prefill_workspace:
                args.append("--offload-prefill-workspace")
        if self.enabled and self.fuse_trellis_experts:
            args.append("--fuse-trellis-experts")
        if self.enabled and self.single_pass_trellis_experts:
            args.append("--single-pass-trellis-experts")
        if self.enabled and self.early_router:
            args.append("--offload-early-router")
        if self.enabled and self.prefetch_policy != "adaptive":
            args.extend(["--offload-prefetch-policy", self.prefetch_policy])
        if self.enabled and self.request_before_shared:
            args.append("--offload-request-before-shared")
        if self.enabled and self.defer_predict_join:
            args.append("--offload-defer-predict-join")
        if self.enabled and self.resident_first:
            args.append("--offload-resident-first")
        if self.enabled and self.concurrent_wait:
            args.append("--offload-concurrent-wait")
        return args

    def unified_export_variants(self, context: ParameterContext, *, kernel_cache, staging_dir=None):
        variants = super().unified_export_variants(context, kernel_cache=kernel_cache, staging_dir=staging_dir)
        if variants is None:
            return None
        resident, offload = variants
        return replace(
            resident,
            group=replace(
                resident.group, request_before_shared=False, prefetch_policy="adaptive",
                resident_first=False, concurrent_wait=False, defer_predict_join=False,
                derived_scales=False, prefill_workspace=False, latency_profile=False,
                fuse_trellis_experts=False, single_pass_trellis_experts=False,
            ),
            strip_flags=(
                *resident.strip_flags, "--offload-request-before-shared", "--offload-prefetch-policy",
                "--offload-router-threshold", "--offload-defer-shared-launch",
                "--offload-derived-scales", "--offload-prefill-workspace", "--offload-latency-profile",
                "--offload-resident-first", "--offload-concurrent-wait", "--offload-defer-predict-join",
                "--fuse-trellis-experts", "--single-pass-trellis-experts", "--offload-window-eviction",
            ),
        ), offload


@dataclass(frozen=True)
class _DeepSeek41ScaleCompressionParameters(ExpertScaleCompressionParameters):
    """Resolve the checkpoint default and restore the scale format of shared expert slabs."""

    def from_manifest(self, values):
        # Native scales serialize as an absent encoding. Applying the CSF
        # recipe default here would change the weights on a rebuild.
        if values.get("offload_cross_layer_slabs") is True and "expert_scale_compression" not in values:
            return replace(self, encoding=None, implicit_default=False)
        return super().from_manifest(values)

    def is_implicit_default(self, context: ParameterContext) -> bool:
        return (
            super().is_implicit_default(context)
            and context.checkpoint is not None
            and not context.checkpoint.scale_compressed_device_bytes
        )


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    offload_miss_slots: int | None = param(
        None,
        flag="--offload-miss-slots",
        group="advanced options",
        value_type=int,
        choices=(64, 72, 96, 128, 192),
        scope=ParameterScope.DEPLOYMENT,
        default_label="128",
        help="reserve temporary slots in each TrellisMX pool; each prompt wave uses half",
        status_label=lambda v: f"{v} expert miss slots" if v is not None else None,
    )
    offload_draft_rcut: int = param(
        0,
        flag="--offload-draft-rcut",
        group="advanced options",
        min_value=0,
        max_value=7,
        scope=ParameterScope.DEPLOYMENT,
        requires_speculation=True,
        default_label="off",
        help="restrict later DSpark rows to experts selected by the first N positions of each active block",
    )
    draft_expert_quantization: str | None = param(
        None,
        flag="--draft-quantization",
        group="advanced options",
        choices=("int2",),
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        help="pack resident DSpark routed experts into two-bit weights with four-bit block scales",
    )
    expert_scale_compression: ExpertScaleCompressionParameters = _DeepSeek41ScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_adaptive_pricing: bool = param(
        False,
        flag="--draft-adaptive-pricing",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.draft_adaptive_pricing",
        requires_speculation=True,
        help="learn verification cost by token and live request count across TP1 DSpark graphs. "
             "Each admission uses fresh speculative draws even when the seed repeats",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    draft_resident_profile: str | None = param(
        None,
        flag="--draft-resident-profile",
        metavar="PATH_OR_JSON",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        help="JSON mapping layers 0, 1 and 2 to K checkpoint IDs each, or 100/64/36 for INT2 without K",
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    fuse_chain_checks: bool = param(
        False,
        flag="--fuse-chain-checks",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        requires_speculation=True,
        default_label="off",
        help="combine draft and target probability checks for single-rank TrellisMX offload",
        status_label=lambda v: "fused chain checks" if v else None,
    )
    fuse_target_sampling: bool = param(
        False,
        flag="--fuse-target-sampling",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        requires_speculation=True,
        default_label="off",
        help="combine full-vocabulary target filtering for single-rank TrellisMX offload",
        status_label=lambda v: "fused target sampling" if v else None,
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    pack_vocabulary_head: bool = param(
        False,
        flag="--pack-vocabulary-head",
        group="advanced options",
        scope=ParameterScope.TARGET_WEIGHT,
        requires_speculation=True,
        default_label="off",
        help="store the BF16 target vocabulary as exact residuals of the NVFP4 draft on "
             "SM12x TrellisMX offload (TP1 or TP2 cross-layer slabs), retaining BF16 on overflow",
        status_label=lambda v: "paired BF16 vocabulary" if v else None,
    )
    offload_wide_decode: bool = param(
        False,
        flag="--offload-wide-decode",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="use the expert pool for 9 to 16 rows; requires single-GPU TrellisMX learned offload",
        status_label=lambda v: "direct expert loads through 16 rows" if v else None,
    )
    offload_wide_prediction: bool = param(
        False,
        flag="--offload-wide-prediction",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="predict expert loads for 9 to 16 rows with wide decode and single-strict prefetch",
        status_label=lambda v: "prediction through 16 rows" if v else None,
    )
    offload_grouped_demand: bool = param(
        False,
        flag="--offload-grouped-demand",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="group repeated routes in TrellisMX demand requests",
        status_label=lambda v: "grouped expert requests" if v else None,
    )
    dense_l2_prefetch_nonblocking: bool = param(
        False,
        flag="--dense-l2-prefetch-nonblocking",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="preload dense weights on a side stream during offload decode and verification",
    )
    dense_l2_prefetch_fused: bool = param(
        False,
        flag="--dense-l2-prefetch-fused",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="publish the preload position from alternating dense and expert prefetch streams",
    )
    batch_embedding_loads: bool = param(
        False,
        flag="--batch-embedding-loads",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="batch mapped BF16 embedding reads for single-rank TrellisMX offload",
        status_label=lambda v: "batched embedding loads" if v else None,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar removing a layer direction from attention and shared-expert outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    draft_block_verification: bool = param(
        False,
        flag="--draft-block-verification",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.draft_block_verification",
        requires_speculation=True,
        help="verify each packed DSpark prefix as a block on one offload rank",
        in_dict=False,
    )
    packed_prefill: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )
    dcp: bool = param(
        False,
        flag="--dcp",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="enable grouped-superpage decode context parallelism (defaults to DCP=TP on single-host PCIe TP=2/3/4;"
             " combine with --dcp-degree 2 on TP=4 for paired 2-GPU DCP subgroups)",
        status_label=None,
    )
    dcp_degree: int | None = param(
        None,
        flag="--dcp-degree",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="explicit grouped-superpage DCP shard degree (1 to disable, or 2, 3, 4;"
             " must divide TP world size, e.g. 2 or 4 on TP=4)",
        status_label=None,
    )
    resident_max_concurrency: int | None = param(
        None,
        flag="--resident-max-concurrency",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="override --max-concurrency (and scale explicit speculative budgets) on non-offload"
             " resident entries in a unified offload+resident export",
        status_label=lambda v: f"resident max concurrency {v}" if v is not None else None,
        in_dict=False,
    )
    pack_dense_weights: str | None = param(
        None,
        flag="--pack-dense-mxfp8",
        metavar="PROJECTIONS",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="off",
        help="pack exact scaled FP8 projections for SM12x TrellisMX offload with TP1 or TP2 cross-layer slabs "
             "(comma-separated: qkv-down,q-up,output-down,output-up,shared-up)",
        status_label=lambda v: f"packed MXFP8 ({v})" if v else None,
    )
    offload_short_attention: bool = param(
        False,
        flag="--offload-short-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="schedule packed attention and shared gate/up projections for 1–16 rows in single-GPU TrellisMX decode",
    )
    offload_cluster_mhc: bool = param(
        False,
        flag="--offload-cluster-mhc",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="use five-block clusters for lagged residual mixing in single-GPU TrellisMX decode",
    )
    draft_int2_tensor_cores: bool = param(
        False,
        flag="--draft-int2-tensor-cores",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="multiply INT2 DSpark experts on the tensor cores for up to eight routes per weight read",
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host RoCE ranks
    # (multi_host=True, including SM121 GB10 hosts) use roce_oneshot collectives, which support
    # TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            sizes.append(3)
        if self.tiered_moe_offload.enabled and not (
            self.speculation is not None and self.speculation.method == "dfly2"
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def __post_init__(self):
        for field in (
            "offload_wide_decode", "offload_wide_prediction", "offload_grouped_demand", "dense_l2_prefetch_nonblocking",
            "dense_l2_prefetch_fused",
        ):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"{field} must be a boolean")
        if type(self.pack_vocabulary_head) is not bool:
            raise TypeError("pack_vocabulary_head must be a boolean")
        if self.offload_miss_slots is not None and type(self.offload_miss_slots) is not int:
            raise TypeError("offload_miss_slots must be an integer")
        for field in ("offload_short_attention", "offload_cluster_mhc", "draft_int2_tensor_cores"):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"{field} must be a boolean")
        if type(self.batch_embedding_loads) is not bool:
            raise TypeError("batch_embedding_loads must be a boolean")
        if type(self.fuse_target_sampling) is not bool:
            raise TypeError("fuse_target_sampling must be a boolean")
        if type(self.fuse_chain_checks) is not bool:
            raise TypeError("fuse_chain_checks must be a boolean")
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.dcp) is not bool:
            raise TypeError("dcp must be a boolean")
        validate_dcp_degree(self.dcp_degree, allow_none=True)
        if self.pack_dense_weights is not None:
            packed_dense_selection(self.pack_dense_weights)
        if self.resident_max_concurrency is not None and (
            isinstance(self.resident_max_concurrency, bool)
            or not isinstance(self.resident_max_concurrency, int)
            or self.resident_max_concurrency < 1
        ):
            raise ValueError("resident_max_concurrency must be a positive integer")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    @property
    def dcp_enabled(self) -> bool:
        if self.dcp_degree is not None:
            return self.dcp_degree > 1
        return bool(self.dcp)

    def effective_dcp_degree(
        self,
        world_size: int | None = None,
        *,
        error_cls: type[Exception] = UsageError,
    ) -> int:
        if self.dcp_degree is not None:
            return int(self.dcp_degree)
        if not self.dcp:
            return 1
        if world_size is None:
            raise error_cls(
                "DeepSeek V4.1 --dcp requires a known TP world size in (2, 3, 4) or an explicit --dcp-degree"
            )
        world = int(world_size)
        if world not in SUPPORTED_DCP_DEGREES:
            raise error_cls(f"DeepSeek V4.1 DCP requires TP in (2, 3, 4), got TP={world}")
        return world

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if self.dcp_enabled:
            if self.dcp_degree is not None or context.world_size in SUPPORTED_DCP_DEGREES:
                parts.append(f"DCP={self.effective_dcp_degree(context.world_size)}")
            else:
                parts.append("DCP")
        return parts

    def adjust_page_tokens(self, page_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_page_tokens(page_tokens, context)
        if not self.dcp_enabled or (self.dcp_degree is None and context.world_size is None):
            return base
        return dcp_page_tokens(self.effective_dcp_degree(context.world_size))

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_context(context_tokens, context)
        if not self.dcp_enabled or (self.dcp_degree is None and context.world_size is None):
            return base
        pt = dcp_page_tokens(self.effective_dcp_degree(context.world_size))
        if base < pt:
            raise UsageError(f"context ({base}) must be at least one DCP superpage ({pt} tokens)")
        return (base // pt) * pt

    @staticmethod
    def _is_single_gpu_probe(gpus: tuple[Any, ...]) -> bool:
        """Return whether ``gpus`` is Ignition auto-selection probing one device (replicated or TP=1)."""
        return bool(gpus) and len({gpu.index for gpu in gpus}) == 1

    def resolve_policy(
        self,
        context: ParameterContext | None = None,
        *,
        world_size: int | None = None,
        trellismx: bool | None = None,
        is_sm121: bool | None = None,
        is_roce: bool | None = None,
    ) -> DeepSeek41TP3Policy:
        """Resolve the typed SM120 / TP=1..4 (MXFP4 & TrellisMX) memory, prefill, and decode policy."""
        default_world = int(self.dcp_degree) if (self.dcp_enabled and self.dcp_degree is not None) else 4
        world = world_size if world_size is not None else (
            context.world_size if context is not None and context.world_size is not None else default_world
        )
        gpus = () if context is None else tuple(context.gpus or ())
        is_sm103 = bool(gpus and all(gpu.capability == (10, 3) for gpu in gpus))
        resolved_sm121 = (
            is_sm121_topology(tuple(gpu.capability for gpu in gpus))
            if is_sm121 is None
            else bool(is_sm121)
        )
        if is_roce is None:
            gpu_hosts = {
                host
                for gpu in gpus
                if (host := getattr(gpu, "host", None)) is not None
            }
            resolved_roce = is_dcp_roce_topology(
                spans_hosts=bool(self.multi_host) or len(gpu_hosts) > 1,
                roce_ring=self.roce_ring,
                roce_chain=self.roce_chain,
            )
        else:
            resolved_roce = bool(is_roce)
        is_trellismx = (
            bool(trellismx)
            if trellismx is not None
            else (
                context is not None
                and not _is_exl3_checkpoint(context.checkpoint)
                and _trellismx_sidecar_bytes(context.checkpoint) is not None
            )
        )
        resident_budget = min((gpu.total_bytes for gpu in gpus), default=None)
        lcm_shards = None if context is None else getattr(context, "lcm_shards", None)
        if lcm_shards is None:
            # Weight estimates and rebuild manifests can omit the export's shard count.
            lcm_shards = core_snapshot.current_lcm_shards()
        multi_tp = bool(lcm_shards is not None and int(lcm_shards) != int(world))
        offload_enabled = bool(self.tiered_moe_offload.enabled)
        shared_extents = bool(not offload_enabled and self.tiered_moe_offload.uses_shared_extents)
        spec = self.speculation
        return DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=self.prefill_chunk,
            row_shard_prefill=self.row_shard_prefill,
            row_shard_attention=self.row_shard_attention,
            packed_prefill=self.packed_prefill,
            dense_l2_prefetch_nonblocking=self.dense_l2_prefetch_nonblocking,
            dense_l2_prefetch_fused=self.dense_l2_prefetch_fused,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            fuse_chain_checks=self.fuse_chain_checks,
            fuse_target_sampling=self.fuse_target_sampling,
            stream_overlap=self.stream_overlap.enabled,
            dspark=spec is not None,
            mtp_only=bool(spec and spec.mtp_only),
            is_dfly2=bool(spec and spec.method == "dfly2"),
            is_sm103=is_sm103,
            is_sm121=resolved_sm121,
            is_roce=resolved_roce,
            tiered_offload=offload_enabled,
            offload_short_attention=self.offload_short_attention,
            offload_cluster_mhc=self.offload_cluster_mhc,
            draft_int2_tensor_cores=self.draft_int2_tensor_cores,
            batch_embedding_loads=self.batch_embedding_loads,
            shared_extents=shared_extents,
            multi_tp=multi_tp,
            trellismx=is_trellismx,
            dcp=self.dcp_enabled,
            dcp_degree=self.dcp_degree,
            speculative_graph_budget=int(spec.graph_budget) if (spec is not None and spec.graph_budget is not None) else 64,
            resident_budget_bytes=resident_budget,
        )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.offload_miss_slots is not None or self.tiered_moe_offload.cross_layer_slabs:
            limit = 2 if self.tiered_moe_offload.cross_layer_slabs else 1
            sizes = tuple(size for size in sizes if size <= limit)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_exl3 = _is_exl3_checkpoint(context.checkpoint)
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        if self.draft_expert_quantization:
            sizes = tuple(size for size in sizes if size in (1, 2))
        if is_exl3:
            # EXL3 MUL1 Hadamard blocks (128 channels) require moe_intermediate_size (2304) % (size * 128) == 0.
            sizes = tuple(size for size in sizes if 2304 % (size * 128) == 0)
            if context.gpus:
                eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
                if not eligible_gpus:
                    raise UsageError(
                        "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                    )
                if len(eligible_gpus) < len(context.gpus):
                    # On mixed SM103 + SM120/SM121 hosts, cap automatic world sizes to the eligible
                    # non-SM103 devices and skip smaller sizes that cannot fit on any eligible subset
                    # so Ignition does not fall back to mixing an SM103 device into a smaller group.
                    sizes = tuple(size for size in sizes if size <= len(eligible_gpus))
                    if context.recipe is not None and context.checkpoint is not None:
                        viable: list[int] = []
                        for size in sizes:
                            fitting_count = 0
                            for gpu in eligible_gpus:
                                try:
                                    if planning.fit(
                                        context.recipe,
                                        context.checkpoint,
                                        (gpu,) * size,
                                        parameters=self,
                                        explicit_flags=context.explicit_flags,
                                    ).fits:
                                        fitting_count += 1
                                        if fitting_count >= size:
                                            viable.append(size)
                                            break
                                except UsageError:
                                    continue
                        if viable:
                            sizes = tuple(viable)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103 and not is_exl3:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx and not is_exl3:
                sizes = tuple(size for size in sizes if size != 2)
        if (self.draft_adaptive_pricing
                or (self.offload_draft_rcut and not self._compact_int2_slabs)):
            sizes = tuple(size for size in sizes if size == 1)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        if self.dcp_enabled:
            req_d = self.dcp_degree
            if req_d is not None:
                sizes = tuple(size for size in sizes if size in (2, 3, 4) and size % req_d == 0)
            else:
                sizes = tuple(size for size in sizes if size in (2, 3, 4))
        if self.draft_block_verification:
            sizes = tuple(size for size in sizes if size == 1)
        return sizes

    @property
    def _compact_int2_slabs(self) -> bool:
        return (self.tiered_moe_offload.cross_layer_slabs and self.draft_expert_quantization == "int2"
                and self.draft_resident_profile is not None)

    @cached_property
    def draft_expert_ids(self) -> tuple[tuple[int, ...], ...] | None:
        path = self.draft_resident_profile
        if path is not None and self.draft_expert_quantization == "int2":
            return self._draft_profile(path, "--draft-resident-profile", (100, 64, 36))
        if path is not None:
            raise UsageError("--draft-resident-profile requires --draft-quantization int2")
        return None

    @cached_property
    def pinned_draft_ids(self) -> tuple[int, ...] | None:
        """Sorted offsets in the shared DSpark directory row, without compacting checkpoint weights."""
        return None

    @staticmethod
    def _draft_profile(path: str, flag: str, counts: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        def unique_layers(pairs):
            layers = dict(pairs)
            if len(layers) != len(pairs):
                raise ValueError("duplicate layer in resident profile")
            return layers

        try:
            source = path if path.lstrip().startswith("{") else Path(path).expanduser().read_text(encoding="utf-8")
            profile = json.loads(source, object_pairs_hook=unique_layers)
        except (OSError, ValueError) as exc:
            raise UsageError(f"cannot read {flag} {path}: {exc}") from exc
        if not isinstance(profile, dict) or profile.keys() != {"0", "1", "2"}:
            raise UsageError(f"{flag} must contain exactly layers 0, 1 and 2")
        for layer, ids in profile.items():
            count = counts[int(layer)]
            if (not isinstance(ids, list) or len(ids) != count
                    or any(type(i) is not int or not 0 <= i < 128 for i in ids) or len(set(ids)) != count):
                raise UsageError(f"DSpark layer {layer} requires {count} distinct expert IDs in [0, 128)")
        # Compact ID order must preserve descending checkpoint ID ties in the router.
        return tuple(tuple(sorted(profile[str(i)])) for i in range(3))

    def offload_staging(self, *, trellismx: bool) -> dict[str, int | bool]:
        """Size the shared bypass ring for both decode and tiled prompt loads."""
        if self.tiered_moe_offload.idle_refill and not trellismx:
            raise UsageError("--offload-idle-refill requires a TrellisMX checkpoint")
        slots = self.offload_miss_slots
        if slots is None:
            slots = 128
        elif not trellismx:
            raise UsageError("--offload-miss-slots requires a TrellisMX checkpoint")
        return {"s_active_decode": slots, "s_active_prefill": slots}

    def offload_decode_tokens(self, *, world_size: int | None, trellismx: bool | None) -> int:
        """Validate expert load options and return the maximum decode row count."""
        offload = self.tiered_moe_offload
        if trellismx is False and offload.fuse_trellis_experts:
            raise UsageError("--fuse-trellis-experts requires a TrellisMX sidecar")
        if trellismx is False and (offload.request_before_shared or offload.resident_first):
            raise UsageError("early requests and resident-first execution require TrellisMX offload")
        local = (None, 1, 2) if offload.cross_layer_slabs else (None, 1)
        if self.dense_l2_prefetch_fused and not self.dense_l2_prefetch_nonblocking:
            raise UsageError("--dense-l2-prefetch-fused requires --dense-l2-prefetch-nonblocking")
        if self.dense_l2_prefetch_nonblocking and (
            not offload.enabled or world_size not in local or self.tensor_parallel not in local
        ):
            raise UsageError("--dense-l2-prefetch-nonblocking requires single-GPU offload or TP2 cross-layer slabs")
        if self.offload_grouped_demand and (
            not offload.enabled or world_size not in local or trellismx is False
        ):
            raise UsageError("--offload-grouped-demand requires single-GPU TrellisMX offload or TP2 cross-layer slabs")
        if offload.predictor_mode == "router":
            if not offload.enabled or world_size not in local or trellismx is False:
                raise UsageError("--offload-predictor router requires TP1 TrellisMX offload or TP2 cross-layer slabs")
            return 16
        if self.offload_wide_prediction and (
            not self.offload_wide_decode or offload.prefetch_policy != "single-strict"
        ):
            raise UsageError(
                "--offload-wide-prediction requires --offload-wide-decode and --offload-prefetch-policy single-strict"
            )
        if not self.offload_wide_decode:
            return 8
        if (
            not offload.enabled
            or offload.resolved_predictor_mode(world_size=world_size) != "learned"
            or world_size not in (None, 1)
            or trellismx is False
        ):
            raise UsageError("--offload-wide-decode requires single-GPU TrellisMX with learned offload")
        return 16

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        # Local TrellisMX sidecars are resolved when loading the snapshot.
        self.offload_decode_tokens(world_size=context.world_size, trellismx=None)
        if self.tiered_moe_offload.cross_layer_slabs and self.tensor_parallel not in (None, 1, 2):
            raise UsageError("--offload-cross-layer-slabs requires TP1 or TP2")
        if self.tiered_moe_offload.latency_profile and (
            not self.draft_adaptive_pricing or self.tensor_parallel not in (None, 1)
        ):
            raise UsageError("--offload-latency-profile requires TP1 and --draft-adaptive-pricing")
        if self.tiered_moe_offload.prefill_workspace and (
            self.multi_host
        ):
            raise UsageError("--offload-prefill-workspace requires a local export")
        if self.tiered_moe_offload.early_router and self.multi_host:
            raise UsageError("--offload-early-router requires both TP2 ranks on one host")
        if self.offload_miss_slots is not None:
            offload = self.tiered_moe_offload
            local = (None, 1, 2) if offload.cross_layer_slabs else (None, 1)
            if (
                not offload.enabled or not offload.offload_only
                or self.tensor_parallel not in local or context.world_size not in local
                or context.lcm_shards not in local
            ):
                raise UsageError("--offload-miss-slots requires single-GPU --enable-offload --offload-only or TP2 tiered slabs")
        if self.offload_draft_rcut:
            spec = self.speculation
            tp2 = self._compact_int2_slabs and self.offload_draft_rcut
            sizes = (None, 1, 2) if tp2 else (None, 1)
            if (spec is None or spec.method not in (None, "dspark") or spec.draft_tokens < 1
                    or self.tensor_parallel not in sizes or context.world_size not in sizes):
                raise UsageError("draft routing and confidence cutoff require single-GPU DSpark with positive depth "
                                 "or --offload-draft-rcut alone with compact INT2 on TP2 cross-layer slabs")
            if self.offload_draft_rcut and not self.tiered_moe_offload.enabled:
                raise UsageError("--offload-draft-rcut requires --enable-offload")
        if self.draft_expert_ids is not None and (
            _is_exl3_checkpoint(context.checkpoint) or any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            raise UsageError("--draft-resident-experts requires MXFP4 DSpark on SM120 or SM121")
        if _is_exl3_checkpoint(context.checkpoint):
            # Reject multi-GPU selections that include any SM103 device. Single-GPU probes from
            # Ignition automatic selection are disqualified via adjust_headroom_bytes so mixed
            # SM120/SM121 + SM103 hosts can still select eligible GPUs; homogeneous or explicit
            # single-GPU SM103 selections are rejected in filter_world_sizes and prepare().
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                )
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for DeepSeek V4.1 EXL3 checkpoints")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir is not supported for DeepSeek V4.1 EXL3 checkpoints")
            exl3_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if exl3_world is not None and 2304 % (exl3_world * 128) != 0:
                raise UsageError(
                    f"DeepSeek V4.1 EXL3 requires world size dividing moe_intermediate_size/128 "
                    f"(got TP={exl3_world}; supported: 1, 2, 3, 6)"
                )
        explicit_flags = getattr(context, "explicit_flags", frozenset()) or frozenset()
        if (
            ("--no-dcp" in explicit_flags or "dcp" in explicit_flags)
            and not self.dcp
            and self.dcp_degree is not None
            and self.dcp_degree > 1
        ):
            raise UsageError("cannot combine --no-dcp with --dcp-degree > 1")
        if ("--dcp" in explicit_flags or "dcp" in explicit_flags) and self.dcp and self.dcp_degree == 1:
            raise UsageError("cannot combine --dcp with --dcp-degree 1")
        if self.dcp_enabled:
            dcp_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            gpu_hosts = {host for gpu in context.gpus if (host := getattr(gpu, "host", None)) is not None}
            validate_dcp_topology(
                dcp=self.dcp_enabled,
                dcp_degree=self.dcp_degree,
                world_size=dcp_world,
                is_dfly2=bool(self.speculation is not None and self.speculation.method == "dfly2"),
                is_sm103=any(gpu.capability == (10, 3) for gpu in context.gpus),
                is_sm121=is_sm121_topology(tuple(gpu.capability for gpu in context.gpus)),
                is_roce=is_dcp_roce_topology(
                    spans_hosts=bool(self.multi_host) or len(gpu_hosts) > 1,
                    roce_ring=self.roce_ring,
                    roce_chain=self.roce_chain,
                ),
                check_b12x=True,
                error_cls=UsageError,
            )
        if self.draft_block_verification:
            spec = self.speculation
            if (spec is None or spec.method not in (None, "dspark") or spec.draft_tokens < 1
                    or not spec.packed_verification or spec.draft_prefix_selection != "gpu"):
                raise UsageError("--draft-block-verification requires positive learned DSpark depth and GPU prefix selection")
            if (not self.tiered_moe_offload.enabled or not self.tiered_moe_offload.offload_only
                    or context.world_size not in (None, 1)):
                raise UsageError("--draft-block-verification requires single-rank --enable-offload --offload-only")
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if self.pack_vocabulary_head:
            spec = self.speculation
            if (spec is None or spec.method not in (None, "dspark") or spec.draft_tokens < 1
                    or self.draft_quantization.draft_head_quantization != "nvfp4"):
                raise UsageError("--pack-vocabulary-head requires DSpark with --draft-head-quantization nvfp4")
            sizes = (None, 1, 2) if self.tiered_moe_offload.cross_layer_slabs else (None, 1)
            if (not self.tiered_moe_offload.enabled or not self.tiered_moe_offload.offload_only
                    or context.world_size not in sizes or self.tensor_parallel not in sizes or self.row_shard_attention):
                raise UsageError("--pack-vocabulary-head requires TP1 or TP2 slabs with --enable-offload --offload-only")
        if self.draft_adaptive_pricing:
            spec = self.speculation
            if (spec is None or spec.method not in (None, "dspark") or spec.draft_tokens < 1
                    or not spec.packed_verification or spec.draft_prefix_selection != "gpu"):
                raise UsageError("--draft-adaptive-pricing requires positive learned DSpark depth and GPU prefix selection")
            if (
                spec.draft_tokens > 7 or not self.vocabulary_parallel_sampling
            ):
                raise UsageError("--draft-adaptive-pricing requires --vocabulary-parallel-sampling, "
                                 "at most seven drafts and no confidence cutoff")
            if (not self.tiered_moe_offload.enabled or not self.tiered_moe_offload.offload_only
                    or context.world_size not in (None, 1) or self.tensor_parallel not in (None, 1)):
                raise UsageError(f"{pricing} requires single-rank --enable-offload --offload-only")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.world_size is not None:
                allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
                if context.world_size not in allowed_vocab:
                    allowed = " or ".join(map(str, allowed_vocab))
                    raise UsageError(
                        f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                    )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --steering-sidecar")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.offload_short_attention or self.offload_cluster_mhc:
            if (
                not self.tiered_moe_offload.enabled
                or self.tensor_parallel not in (None, 1) or context.world_size not in (None, 1)
                or any(gpu.capability != (12, 0) for gpu in context.gpus)
                or (self.speculation is not None and self.speculation.method == "dfly2")
            ):
                raise UsageError(
                    "--offload-short-attention and --offload-cluster-mhc require single-GPU SM120 "
                    "offload without persistent decode or DFly2"
                )
        if self.draft_int2_tensor_cores and (
            self.draft_expert_quantization != "int2" or not self.tiered_moe_offload.enabled
        ):
            raise UsageError("--draft-int2-tensor-cores requires --draft-quantization int2 and --enable-offload")
        if self.offload_cluster_mhc and not self.stream_overlap.enabled:
            raise UsageError("--offload-cluster-mhc requires stream overlap")
        if self.offload_short_attention:
            if not packed_dense_selection(self.pack_dense_weights).intersection((0, 1, 2, 3)):
                raise UsageError("--offload-short-attention requires packed attention weights in --pack-dense-mxfp8")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
                if context.world_size not in allowed_row_shard:
                    supported = ", ".join(map(str, allowed_row_shard))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not (_is_exl3_checkpoint(context.checkpoint) and self._is_single_gpu_probe(context.gpus))
            ):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")
        if self.resident_max_concurrency is not None and self.tiered_moe_offload.offload_max_concurrency is not None:
            raise UsageError("--resident-max-concurrency cannot accompany --offload-max-concurrency")
        if self.draft_expert_quantization is not None:
            spec = self.speculation
            if (self.draft_expert_quantization != "int2" or spec is None or spec.method not in (None, "dspark")
                    or spec.draft_tokens < 1
                    or _is_exl3_checkpoint(context.checkpoint) or _preencoded_mxfp4_csf(context.checkpoint)):
                raise UsageError("--draft-quantization int2 requires resident MXFP4 DSpark experts and positive depth")
            if self.offload_draft_rcut and self.draft_expert_ids is None:
                raise UsageError("INT2 with --offload-draft-rcut requires an explicit --draft-resident-profile")
            if self.draft_expert_ids is not None and (self.draft_resident_profile is None or (
                not self._compact_int2_slabs and (context.world_size not in (None, 1)
                                                  or self.tensor_parallel not in (None, 1))
            )):
                raise UsageError("compact INT2 requires an explicit --draft-resident-profile "
                                 "and TP1 or TP2 cross-layer slabs")
            if (context.world_size not in (None, 1, 2) or self.tensor_parallel not in (None, 1, 2)
                    or any(gpu.capability != (12, 0) for gpu in context.gpus)):
                raise UsageError("--draft-quantization int2 requires SM120 TP1 or TP2")
        if _preencoded_mxfp4_csf(context.checkpoint):
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for pre-encoded MXFP4 CSF checkpoints")
            lcm_shards = getattr(context, "lcm_shards", None)
            if self.tiered_moe_offload.extents_dir is not None and (lcm_shards is None or int(lcm_shards) <= 1):
                raise UsageError("--offload-extents-dir is not supported for pre-encoded MXFP4 CSF checkpoints")

    def _supports_shared_extents_gpus(self, context: ParameterContext) -> bool:
        """True when context GPUs are unspecified or all support SM120/SM121 shared extents."""
        gpus = tuple(getattr(context, "gpus", None) or ())
        return not gpus or self.tiered_moe_offload.supports_gpus(gpus)

    def _uses_canonical_resident_csf(self, context: ParameterContext) -> bool:
        """True when resident canonical LCM shared-extent MXFP4 keeps per-TP CSF scales."""
        lcm_shards = getattr(context, "lcm_shards", None)
        is_resident_budget = (
            not self.tiered_moe_offload.enabled
            or self._is_unified_offload_export(context)
        )
        return (
            is_resident_budget
            and self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
            and lcm_shards is not None
            and int(lcm_shards) > 1
            and self.expert_scale_compression.encoding == "csf"
            and not _is_exl3_checkpoint(getattr(context, "checkpoint", None))
            and _trellismx_sidecar_bytes(getattr(context, "checkpoint", None)) is None
        )

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        decode_options = (
            "offload_wide_decode", "offload_wide_prediction", "offload_grouped_demand",
            "dense_l2_prefetch_nonblocking", "dense_l2_prefetch_fused",
        )
        active = {key: False for key in decode_options if getattr(self, key)}
        for key in ("draft_adaptive_pricing",):
            if getattr(self, key):
                active[key] = False
        if self.offload_draft_rcut:
            active["offload_draft_rcut"] = 0
        for key in (
            "offload_short_attention", "offload_cluster_mhc", "draft_int2_tensor_cores",
        ):
            if getattr(self, key):
                active[key] = False
        if entries is None or (not active and not self.row_shard_prefill and self.resident_max_concurrency is None):
            return entries
        adjusted = []
        for entry in entries:
            child_params = entry.parameters
            strip_flags = list(entry.strip_flags)
            extra_args = list(entry.extra_args)
            if active and not child_params.tiered_moe_offload.enabled:
                child_params = replace(child_params, **active)
                strip_flags.extend("--" + key.replace("_", "-") for key in active)
            if self.resident_max_concurrency is not None:
                strip_flags.append("--resident-max-concurrency")
                child_params = replace(child_params, resident_max_concurrency=None)
            if child_params.tiered_moe_offload.enabled:
                if self.row_shard_prefill:
                    child_params = replace(
                        child_params,
                        row_shard_prefill=False,
                        row_shard_attention=False,
                    )
                    strip_flags.extend(("--row-shard-prefill", "--row-shard-attention"))
            elif self.resident_max_concurrency is not None:
                target_mc = int(self.resident_max_concurrency)
                base_mc = int(child_params.max_concurrency)
                spec = child_params.speculation
                if spec is not None and base_mc > 0 and target_mc != base_mc:
                    new_cap = (
                        max(spec.draft_tokens + 1, (spec.token_capacity * target_mc + base_mc - 1) // base_mc)
                        if spec.token_capacity is not None
                        else None
                    )
                    new_budget = (
                        max(1, (spec.graph_budget * target_mc + base_mc - 1) // base_mc)
                        if spec.graph_budget is not None
                        else None
                    )
                    spec = replace(spec, token_capacity=new_cap, graph_budget=new_budget)
                child_params = replace(child_params, max_concurrency=target_mc, speculation=spec)
                strip_flags.extend((
                    "--max-concurrency",
                    "--speculative-token-capacity",
                    "--speculative-graph-budget",
                ))
                extra_args.extend(("--max-concurrency", str(target_mc)))
                if spec is not None and spec.token_capacity is not None:
                    extra_args.extend(("--speculative-token-capacity", str(spec.token_capacity)))
                if spec is not None and spec.graph_budget is not None:
                    extra_args.extend(("--speculative-graph-budget", str(spec.graph_budget)))
            adjusted.append(replace(
                entry,
                parameters=child_params,
                strip_flags=tuple(dict.fromkeys(strip_flags)),
                extra_args=tuple(extra_args),
            ))
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            _is_exl3_checkpoint(context.checkpoint)
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            # Mark SM103 probes non-fitting during automatic selection on mixed hosts.
            return max(headroom_bytes, max(gpu.free_bytes for gpu in context.gpus) + 1)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning on 96 GiB
            # discrete GPUs, where _TUNING_GROWTH_BYTES (1 GiB) reserves physical headroom; on
            # unified-memory GPUs (>16 GiB), tight integrated preparation zeroes that 1 GiB
            # growth reserve while host_memory retains the 8 GiB OS headroom, checkpoint and
            # sidecar page cache is dropped after load, and plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.uses_shared_extents
            and context.world_size == 3
            and self.expert_scale_compression.encoding == "csf"
            and _trellismx_sidecar_bytes(context.checkpoint) is None
            and self.resolve_policy(context).memory.tight_vram_export
        ):
            # TP=3 all-resident (HOT=384) CSF MXFP4 on 96 GiB SM120 GPUs reserves physical
            # headroom via tight tuning growth + VMM scratch splitting; drop base planning
            # headroom so large chunks (up to PREFILL=18432) preserve >= 2.1M KV tokens.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.gpus
            and all(
                gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (100 << 30)
        ):
            # TP=4 shared-slab MXFP4 on 96 GiB discrete SM120 GPUs keeps ~2.72 GiB free before
            # tuning at concurrency 64; _TUNING_GROWTH_BYTES (1 GiB) reserves base physical
            # headroom while plan.reserve_bytes adds on top, so subtract only the base planning
            # headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        return headroom_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if (
            self.speculation is not None
            and self.speculation.method == "dspark"
            and context.checkpoint is not None
            and context.checkpoint.ranks is not None
            and context.world_size in context.checkpoint.ranks
        ):
            # Explicit --speculative-method dspark names the checkpoint integrated DSpark draft;
            # preserve checkpoint-specific rank costs (such as EXL3/TrellisMX TP1/TP2 graph budgets).
            costs = context.checkpoint.ranks[context.world_size]
        costs = super().adjust_rank_costs(costs, context)
        if context.world_size is None or _is_exl3_checkpoint(context.checkpoint):
            return costs
        policy = self.resolve_policy(context)
        if policy.memory.graph_overhead_bytes is not None:
            costs = replace(costs, graph_bytes=min(costs.graph_bytes, policy.memory.graph_overhead_bytes))
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        shared_extents_active = (
            self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
        )
        native_weight_estimate = (
            shared_extents_active
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        )
        if native_weight_estimate:
            # Single-slab shared and offloaded backbone routed experts bypass CSF scale
            # compression; start from native device bytes so CSF backbone scale savings are not subtracted.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            offload_params = self.tiered_moe_offload
            sidecar_bytes = _trellismx_sidecar_bytes(context.checkpoint)
            if sidecar_bytes is not None:
                offload_params = replace(offload_params, offloaded_expert_bytes=sidecar_bytes)
            weights_bytes = offload_params.adjust_weights_bytes(base, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        exl3_estimate = getattr(context.checkpoint, "exl3_estimate", None)
        if exl3_estimate is not None and context.world_size is not None:
            is_dfly2 = self.speculation is not None and self.speculation.method == "dfly2"
            include_dspark = self.speculation is not None and not is_dfly2
            include_engram_full = (
                context.world_size > 1
                and not self.tiered_moe_offload.enabled
                and self.prefill_chunk >= 512
                and (not self.multi_host or self.row_shard_prefill)
            )
            try:
                weights_bytes = exl3_estimate.rank_weights_bytes(
                    context.world_size,
                    include_dspark=include_dspark,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling and context.world_size > 1,
                    include_engram_full=include_engram_full,
                    draft_head_quantization=(
                        None if not include_dspark else self.draft_quantization.draft_head_quantization
                    ),
                    markov_head_quantization=(
                        None if not include_dspark else self.draft_quantization.markov_head_quantization
                    ),
                    include_confidence_head=bool(
                        include_dspark and self.speculation is not None and self.speculation.draft_tokens > 0
                    ),
                    include_vision=True,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            if is_dfly2:
                dfly2_draft = RECIPE.speculative_methods["dfly2"].draft_bytes
                assert dfly2_draft is not None
                weights_bytes += -(-dfly2_draft // context.world_size)
        policy = self.resolve_policy(context) if context.world_size is not None else None
        if exl3_estimate is None and policy is not None and policy.memory.host_offload_bytes:
            weights_bytes = max(0, weights_bytes - policy.memory.host_offload_bytes)
        if policy is not None and policy.memory.tiered_draft_experts:
            weights_bytes = max(0, weights_bytes - 3 * DRAFT_EXPERT_LAYER_BYTES // context.world_size)
        if self.draft_expert_quantization == "int2" and context.world_size is not None:
            values, scales = draft_expert_savings(0, context.world_size)
            if self.expert_scale_compression.encoding == "csf" and not native_weight_estimate:
                scales = 0
            count = 384 if self.draft_expert_ids is None else sum(map(len, self.draft_expert_ids))
            weights_bytes = max(0, weights_bytes - values - scales + sum(int2_draft_bytes(context.world_size, count)))
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
                zero_rep_attention=bool(policy is not None and policy.memory.zero_rep_attention),
                rep_wob=bool(policy is not None and policy.memory.rep_wob),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if not self.tiered_moe_offload.prefill_workspace:
            entries = [entry for entry in entries if entry[0] != "offload_prefill_workspace"]
        if self.draft_resident_profile is not None:
            # Rebuilds must not depend on the original profile path.
            profile = {str(i): ids for i, ids in enumerate(self.draft_expert_ids)}
            encoded = json.dumps(profile, separators=(",", ":"))
            entries = [(key, scope, encoded if key == "draft_resident_profile" else value)
                       for key, scope, value in entries]
        dcp_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
        entries = [item for item in entries if item[0] not in ("dcp", "dcp_degree")]
        if self.dcp_enabled:
            entries.append(("dcp", ParameterScope.DEPLOYMENT, True))
            if self.dcp_degree is not None or dcp_world in SUPPORTED_DCP_DEGREES:
                entries.append(
                    ("dcp_degree", ParameterScope.DEPLOYMENT, int(self.effective_dcp_degree(dcp_world)))
                )
        else:
            entries.append(("dcp", ParameterScope.DEPLOYMENT, False))
        if not self.draft_block_verification:
            entries = [item for item in entries if item[0] != "speculation.draft_block_verification"]
        steering_sha: str | None = None
        if self.steering_sidecar is not None:
            from hashlib import file_digest

            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            # Weight reuse compares target-weight parameters, not the sidecar path or tuning identity.
            try:
                with sidecar_path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {sidecar_path}: {exc}") from exc
            steering_sha = digest
            entries.append(("deepseek41.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        if not self.tiered_moe_offload.latency_profile:
            entries = [item for item in entries if item[0] != "offload_latency_profile"]
        if not self.draft_adaptive_pricing:
            entries = [item for item in entries if item[0] != "speculation.draft_adaptive_pricing"]
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        policy = self.resolve_policy(context)
        if self.pack_vocabulary_head:
            # A residual and its NVFP4 predictor must be reused as a pair.
            entries.append(("deepseek41.vocabulary_predictor", ParameterScope.TARGET_WEIGHT,
                            "nvfp4-residual-v1:" + policy.draft_weight_layout_fingerprint()))
        else:
            entries = [item for item in entries if item[0] != "pack_vocabulary_head"]
        if policy.has_non_legacy_target_weight_layout(steering_sidecar_sha256=steering_sha):
            entries.append((
                "deepseek41.target_weight_layout_fingerprint",
                ParameterScope.TARGET_WEIGHT,
                policy.target_weight_layout_fingerprint(steering_sidecar_sha256=steering_sha),
            ))
        if policy.has_non_legacy_draft_weight_layout():
            entries.append((
                "deepseek41.draft_weight_layout_fingerprint",
                ParameterScope.DRAFT_WEIGHT,
                policy.draft_weight_layout_fingerprint(),
            ))
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        dcp_world = (
            self.tensor_parallel
            if self.tensor_parallel is not None
            else (None if context is None else context.world_size)
        )
        if self.dcp_enabled:
            result["dcp"] = True
            if self.dcp_degree is not None or dcp_world in SUPPORTED_DCP_DEGREES:
                result["dcp_degree"] = int(self.effective_dcp_degree(dcp_world))
        else:
            result["dcp"] = False
            result["dcp_degree"] = None
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                **({"draft_block_verification": True} if self.draft_block_verification else {}),
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
                **({"draft_adaptive_pricing": True} if self.draft_adaptive_pricing else {}),
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.speculation is not None and plan.speculation.method == "dfly2":
        draft_checkpoint, draft_is_embedded = _resolve_dfly2_checkpoint(snapshot, plan)
    else:
        draft_checkpoint, draft_is_embedded = None, False
    from .exl3 import is_exl3_quantization
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = _is_exl3_checkpoint(plan.checkpoint)
    if not is_exl3:
        cfg_file = Path(snapshot) / "config.json"
        if cfg_file.is_file():
            import json
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3 and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        raise UsageError(
            "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
        )
    tmx_source = None if is_exl3 else resolve_trellismx_source(snapshot, world_size=plan.world_size)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None:
            offload_params = replace(
                offload_params,
                default_predictor_model=model_tag,
                default_multi_gpu_predictor="none",
            )
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            offload_params,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    extra_config = (
        {
            "trellismx_sidecar_sha256": tmx_source.manifest_sha256,
            "trellismx_source": tmx_source,
        }
        if tmx_source is not None
        else ({"is_exl3": True} if is_exl3 else {})
    )
    spans_hosts = ranks is not None and len(set(ranks.hosts)) > 1
    plan_gpus = tuple(getattr(plan, "gpus", ()) or ())
    is_sm121 = (
        is_sm121_topology(tuple(gpu.capability for gpu in plan_gpus))
        if plan_gpus
        else None
    )
    param_ctx = getattr(plan, "parameter_context", None)
    if param_ctx is None and plan_gpus:
        param_ctx = ParameterContext(
            recipe=getattr(plan, "recipe", None),
            checkpoint=getattr(plan, "checkpoint", None),
            root=plan.parameters,
            gpus=plan_gpus,
            world_size=plan.world_size,
        )
    elif param_ctx is not None and not param_ctx.gpus and plan_gpus:
        param_ctx = replace(param_ctx, gpus=plan_gpus)
    policy = plan.parameters.resolve_policy(
        param_ctx,
        world_size=plan.world_size,
        trellismx=(tmx_source is not None),
        is_sm121=is_sm121,
        is_roce=(
            is_dcp_roce_topology(
                spans_hosts=spans_hosts,
                roce_ring=plan.parameters.roce_ring,
                roce_chain=plan.parameters.roce_chain,
            )
            if ranks is not None
            else None
        ),
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        sm103=getattr(plan, "sm103", None),
        is_sm121=is_sm121,
        lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
        policy=policy,
        **extra_config,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    import json

    from .exl3 import estimate_exl3_checkpoint_bytes, is_exl3_quantization

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not is_exl3_quantization(raw.get("quantization_config")):
        return None
    estimate = estimate_exl3_checkpoint_bytes(metadata, raw)
    device_bytes = estimate.device_bytes
    draft_bytes = estimate.draft_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        scale_compressed_device_bytes={},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        exl3_codebook=str(raw["quantization_config"]["codebook"]).strip().lower(),
        exl3_replicated_bytes=estimate.backbone_replicated_bytes,
        exl3_draft_replicated_bytes=estimate.draft_replicated_bytes,
        exl3_estimate=estimate,
    )


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    exl3 = _inspect_exl3_replacement(metadata, replacement)
    if exl3 is not None:
        return exl3
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    if source is None:
        config_path = Path(metadata) / "config.json"
        if config_path.is_file():
            try:
                raw = json.loads(config_path.read_text())
            except Exception:
                raw = None
            quant = raw.get("quantization_config") if isinstance(raw, dict) else None
            if isinstance(quant, dict) and str(quant.get("quant_method", "")).lower() == "mxfp4_csf":
                return DeepSeek41Checkpoint(**base_fields, preencoded_mxfp4_csf=True)
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=replacement.draft_bytes,
        scale_compressed_device_bytes={"csf": device_bytes},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        trellismx_sidecar_bytes=source.total_sidecar_bytes,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_trellismx_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840), draft_bytes=None),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0:
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference and
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
        Checkpoint(
            alias="deepseek-v4.1-flash-1214",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840),
    plain_ranks=_rank_costs_table(2_841_088),
)
