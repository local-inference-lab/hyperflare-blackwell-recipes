# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, ClassVar

from ignition import planning
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    EXPLICIT_FLAGS_ATTR,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import (
    DFLY2_ALLOW_PATTERNS,
    DFLY2_DRAFT_DIRECTORY,
    DFLY2_REPOSITORY,
    DFLY2_REVISION,
    _split_packed_shapes,
    dp_ep_collective_bytes,
    dp_ep_narrow_collective_bytes,
    dp_ep_narrow_weights_bytes,
    dp_ep_replicated_weights_bytes,
    replicated_attention_bytes,
    split_speculative_storage_bytes,
)

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6, 8)


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
) -> MappingProxyType[int, RankCosts]:
    return MappingProxyType({
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in _DS41_WORLD_SIZES
    })


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX sidecar metadata."""

    trellismx_sidecar_bytes: int | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


EP_MAX_LOCAL_TOKENS = 4096
_DP_EP_STATUS_LABEL = "DP-Attn + EP-MoE"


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
class _DeepSeek41OffloadParameters(TieredMoeOffloadParameters):
    def status_parts(self, context: ParameterContext) -> list[str]:
        if (
            self.enabled
            and self.default_multi_gpu_predictor is None
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            return replace(self, default_multi_gpu_predictor="none").status_parts(context)
        return super().status_parts(context)


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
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
    speculative_schedule: str = param(
        "fused",
        flag="--speculative-schedule",
        group="advanced options",
        choices=("fused", "split", "both"),
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="fused",
        help="export schedule for adaptive packed speculative graphs: 'fused' emits combined"
             " packed-speculative graphs, 'split' emits paired packed-proposal and packed-verify"
             " graphs, and 'both' emits fused and split graphs side by side",
        status_label=lambda v: None if v == "fused" else f"speculative schedule ({v})",
        in_dict=False,
    )
    split_speculative_drafts: int = param(
        0,
        flag="--split-speculative-drafts",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="full draft depth",
        help="export split packed speculative graphs with a uniform shallow draft depth N"
             " (logical width N+1); 0 retains the configured full draft depth",
        status_label=lambda v: f"split speculative drafts ({v})" if v else None,
        in_dict=False,
    )
    packed_grammar_mask: bool = param(
        False,
        flag="--packed-grammar-mask",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="off",
        help="publish split proposal draft token IDs to packed_grammar_drafts and require a"
             " per-position packed_grammar_mask buffer on split verification graphs; requires"
             " --speculative-schedule split or both",
        status_label=lambda v: "per-position split grammar mask" if v else None,
        in_dict=False,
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
    dp_ep: bool = param(
        False,
        flag="--dp-ep",
        group="advanced options",
        scope=ParameterScope.NONE,
        help="run DP-Attention (replicated 64-head attention, rank-local KV/DSA/Engram/head)"
             " + EP-MoE (token-deduplicated PCIe All-to-All); set concurrency with --max-concurrency-per-rank",
        status_label=lambda v: _DP_EP_STATUS_LABEL if v else None,
        in_dict=False,
    )
    max_concurrency_per_rank: int | None = param(
        None,
        flag="--max-concurrency-per-rank",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_attr="max_concurrency_limit",
        scope=ParameterScope.NONE,
        help="maximum simultaneously active requests per DP rank under --dp-ep"
             " (total fleet slots = N * world_size; required instead of --max-concurrency with --dp-ep)",
        in_dict=False,
    )
    ep_dispatch_codec: str = param(
        "mxfp8",
        flag="--ep-dispatch-codec",
        group="advanced options",
        choices=("mxfp8", "bf16"),
        scope=ParameterScope.NONE,
        help="PCIe EP All-to-All dispatch wire codec under --dp-ep (mxfp8 matches W4A8_MX, bf16 is lossless)",
        in_dict=False,
    )
    ep_combine_codec: str = param(
        "bf16",
        flag="--ep-combine-codec",
        group="advanced options",
        choices=("bf16", "mxfp8"),
        scope=ParameterScope.NONE,
        help="PCIe EP All-to-All combine wire codec under --dp-ep (bf16 is lossless default, mxfp8 cuts combine wire ~1.94x)",
        in_dict=False,
    )
    ep_expert_layout: str = param(
        "interleaved",
        flag="--ep-expert-layout",
        group="advanced options",
        choices=("interleaved", "contiguous"),
        scope=ParameterScope.NONE,
        help="EP routed expert partitioning across ranks under --dp-ep (interleaved balances hot experts)",
        in_dict=False,
    )
    ep_hetero_recv_tokens: int = param(
        0,
        flag="--ep-hetero-recv-tokens",
        group="advanced options",
        value_type=int,
        min_value=0,
        max_value=32768,
        scope=ParameterScope.NONE,
        help="minimum cross-rank total EP MoE receive token capacity per rank graph under --dp-ep"
             " for heterogeneous waves (summed across all ranks, at most world_size * 4096; 0=off)",
        status_label=lambda v: f"EP hetero-recv>={v}" if v > 0 else None,
        in_dict=False,
    )
    dp_ep_narrow_max_fleet_concurrency: int = param(
        0,
        flag="--dp-ep-narrow-max-fleet-concurrency",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=0,
        max_value=64,
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when > 0.
        requires_speculation=True,
        help="maximum fleet-wide concurrent requests served by embedded TP-Attention + EP-local-MoE"
             " (narrow-*) graphs inside a --dp-ep package (0=off, recommended 32, cap min(64,"
             " per-rank concurrency); fleet demand above N switches to wide DP-EP up to"
             " world_size * per-rank concurrency)",
        status_label=lambda v: f"narrow TP<={v} fleet" if v > 0 else None,
        in_dict=False,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host SM121
    # (GB10, 1 GPU/host over RoCE) uses roce_oneshot collectives, which support TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)
    dp_ep_world_sizes: tuple[int, ...] = (2, 4, 8)
    _DP_EP_CONCURRENCY_ERROR: ClassVar[str] = (
        "--max-concurrency is ambiguous with --dp-ep because each DP rank owns independent"
        " request slots and KV cache; pass --max-concurrency-per-rank N instead"
        " (fleet slots = N * world_size; e.g., on 4 GPUs use 16 for 64 fleet slots"
        " or 64 for 256 fleet slots)"
    )
    _DP_EP_DEPENDENT_OPTIONS: ClassVar[tuple[tuple[str, str, Any], ...]] = (
        ("ep_dispatch_codec", "--ep-dispatch-codec", "mxfp8"),
        ("ep_combine_codec", "--ep-combine-codec", "bf16"),
        ("ep_expert_layout", "--ep-expert-layout", "interleaved"),
        ("ep_hetero_recv_tokens", "--ep-hetero-recv-tokens", 0),
        ("dp_ep_narrow_max_fleet_concurrency", "--dp-ep-narrow-max-fleet-concurrency", 0),
    )

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    @staticmethod
    def _pcie_ep_all_to_all_available() -> bool:
        try:
            from b12x.comm import pcie
            return getattr(pcie, "EpAllToAll", None) is not None
        except Exception:
            return False

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus)) or self._pcie_dcp_supports_tp3():
            sizes.append(3)
        if self.tiered_moe_offload.enabled and not (
            self.speculation is not None and self.speculation.method == "dfly2"
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus)) or self._pcie_dcp_supports_tp3():
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def _split_speculative_drafts_error(self) -> str | None:
        if type(self.split_speculative_drafts) is not int or self.split_speculative_drafts < 0:
            return "--split-speculative-drafts must be a non-negative integer"
        configured = 0 if self.speculation is None else self.speculation.draft_tokens
        if self.split_speculative_drafts > configured:
            return (
                f"--split-speculative-drafts ({self.split_speculative_drafts}) cannot exceed"
                f" configured draft_tokens ({configured})"
            )
        if self.split_speculative_drafts and self.speculative_schedule == "fused":
            return "--split-speculative-drafts requires --speculative-schedule split or both"
        return None

    def __post_init__(self):
        split_drafts_error = self._split_speculative_drafts_error()
        if split_drafts_error is not None:
            raise ValueError(split_drafts_error)
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.dp_ep) is not bool:
            raise TypeError("dp_ep must be a boolean")
        if self.speculative_schedule not in ("fused", "split", "both"):
            raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
        if type(self.packed_grammar_mask) is not bool:
            raise TypeError("packed_grammar_mask must be a boolean")
        if self.speculative_schedule != "fused" and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--speculative-schedule requires positive learned draft depth")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise ValueError("--packed-grammar-mask requires --speculative-schedule split or both")
        if self.max_concurrency_per_rank is not None:
            if (
                type(self.max_concurrency_per_rank) is not int
                or not 1 <= self.max_concurrency_per_rank <= self.max_concurrency_limit
            ):
                raise ValueError(
                    f"max_concurrency_per_rank must be an integer in [1, {self.max_concurrency_limit}]"
                )
            if not self.dp_ep:
                raise ValueError("--max-concurrency-per-rank requires --dp-ep")
            object.__setattr__(self, "max_concurrency", self.max_concurrency_per_rank)
            object.__setattr__(self, "max_concurrency_per_rank", None)
        if self.ep_dispatch_codec not in ("mxfp8", "bf16"):
            raise ValueError("ep_dispatch_codec must be 'mxfp8' or 'bf16'")
        if self.ep_combine_codec not in ("bf16", "mxfp8"):
            raise ValueError("ep_combine_codec must be 'bf16' or 'mxfp8'")
        if self.ep_expert_layout not in ("interleaved", "contiguous"):
            raise ValueError("ep_expert_layout must be 'interleaved' or 'contiguous'")
        if type(self.ep_hetero_recv_tokens) is not int or not 0 <= self.ep_hetero_recv_tokens <= 32768:
            raise ValueError("ep_hetero_recv_tokens must be an integer in [0, 32768]")
        if (
            type(self.dp_ep_narrow_max_fleet_concurrency) is not int
            or not 0 <= self.dp_ep_narrow_max_fleet_concurrency <= 64
        ):
            raise ValueError("dp_ep_narrow_max_fleet_concurrency must be an integer in [0, 64]")
        if not self.dp_ep:
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if getattr(self, dest) != default:
                    raise ValueError(f"{flag} requires --dp-ep")
        if self.dp_ep_narrow_max_fleet_concurrency > 0 and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--dp-ep-narrow-max-fleet-concurrency requires positive learned draft depth")
        if self.dp_ep_narrow_max_fleet_concurrency > self.max_concurrency:
            raise ValueError(
                f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                f" cannot exceed per-rank concurrency ({self.max_concurrency})"
            )
        if self.dp_ep and (self.row_shard_prefill or self.row_shard_attention):
            raise ValueError("--dp-ep cannot be combined with --row-shard-prefill or --row-shard-attention")
        if self.dp_ep and self.vocabulary_parallel_sampling:
            raise ValueError("--dp-ep already uses full rank-local vocabulary without --vocabulary-parallel-sampling")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.dp_ep:
            return tuple(size for size in sizes if size in self.dp_ep_world_sizes)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        sizes = tuple(size for size in sizes if size != 8)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx:
                sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        return sizes

    @staticmethod
    def _option_explicit(args: Any, dest: str, flag: str) -> bool:
        recorded = getattr(args, EXPLICIT_FLAGS_ATTR, None)
        if isinstance(recorded, dict):
            return dest in recorded or flag in recorded.values()
        return getattr(args, dest, None) is not None

    def resolve(
        self,
        args: Any,
        configuration: Any,
        alias: str,
        context: ParameterContext,
    ) -> DeepSeek41Parameters:
        def _resolve_with_usage_errors(resolved_args: Any) -> DeepSeek41Parameters:
            try:
                return super(DeepSeek41Parameters, self).resolve(
                    resolved_args, configuration, alias, context,
                )
            except (ValueError, TypeError) as exc:
                raise UsageError(str(exc)) from exc

        dp_ep = bool(getattr(args, "dp_ep", False)) or self.dp_ep
        per_rank_explicit = self._option_explicit(args, "max_concurrency_per_rank", "--max-concurrency-per-rank")
        max_conc_explicit = self._option_explicit(args, "max_concurrency", "--max-concurrency")
        if not dp_ep:
            if per_rank_explicit:
                raise UsageError("--max-concurrency-per-rank requires --dp-ep")
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if self._option_explicit(args, dest, flag) or getattr(self, dest) != default:
                    raise UsageError(f"{flag} requires --dp-ep")
        if dp_ep:
            if max_conc_explicit:
                raise UsageError(self._DP_EP_CONCURRENCY_ERROR)
            if per_rank_explicit:
                raw_per_rank = getattr(args, "max_concurrency_per_rank", None)
                limit = (
                    context.defaults.max_concurrency_limit
                    if context.defaults is not None
                    else self.max_concurrency_limit
                )
                if type(raw_per_rank) is not int or not 1 <= raw_per_rank <= limit:
                    raise UsageError(f"--max-concurrency-per-rank for {alias} must be 1 through {limit}")
                raw_narrow = getattr(args, "dp_ep_narrow_max_fleet_concurrency", None)
                effective_narrow = (
                    raw_narrow if raw_narrow is not None else self.dp_ep_narrow_max_fleet_concurrency
                )
                if type(effective_narrow) is int and effective_narrow > raw_per_rank:
                    raise UsageError(
                        f"--dp-ep-narrow-max-fleet-concurrency ({effective_narrow})"
                        f" cannot exceed per-rank concurrency ({raw_per_rank})"
                    )
                # Forward into canonical per-rank max_concurrency on a shallow copy so
                # RecipeParameters.resolve() propagates it into composed subgroups without
                # mutating the caller's parsed namespace.
                forwarded = SimpleNamespace(**vars(args))
                forwarded.max_concurrency = raw_per_rank
                forwarded.max_concurrency_per_rank = None
                recorded = getattr(args, EXPLICIT_FLAGS_ATTR, None)
                if isinstance(recorded, dict):
                    forwarded_recorded = {
                        dest: opt for dest, opt in recorded.items() if dest != "max_concurrency_per_rank"
                    }
                    forwarded_recorded["max_concurrency"] = "--max-concurrency"
                    setattr(forwarded, EXPLICIT_FLAGS_ATTR, forwarded_recorded)
                return _resolve_with_usage_errors(forwarded)
            if configuration is not None:
                setting = configuration.max_concurrency(alias, self.max_concurrency)
                if setting.source != "recipe":
                    raise UsageError(
                        f"{setting.source} max_concurrency={setting.value} is ambiguous with --dp-ep;"
                        " pass --max-concurrency-per-rank N explicitly (fleet slots = N * world_size)"
                    )
            raw_narrow = getattr(args, "dp_ep_narrow_max_fleet_concurrency", None)
            effective_narrow = (
                raw_narrow if raw_narrow is not None else self.dp_ep_narrow_max_fleet_concurrency
            )
            if type(effective_narrow) is int and effective_narrow > self.max_concurrency:
                raise UsageError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({effective_narrow})"
                    f" cannot exceed per-rank concurrency ({self.max_concurrency})"
                )
        return _resolve_with_usage_errors(args)

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        if not (self.dp_ep and self.dp_ep_narrow_max_fleet_concurrency > 0):
            return super().capacity_relief_options(attempt, context)
        ctx = replace(context, root=self)
        options: list[str] = []
        for limit in range(self.max_concurrency - 1, 0, -1):
            narrow = min(self.dp_ep_narrow_max_fleet_concurrency, limit)
            candidate = replace(
                self,
                max_concurrency=limit,
                dp_ep_narrow_max_fleet_concurrency=narrow,
            )
            if candidate.vision is not None and candidate.vision.image_concurrency is not None:
                candidate = replace(
                    candidate,
                    vision=replace(candidate.vision, image_concurrency=min(candidate.vision.image_concurrency, limit)),
                )
            if attempt(candidate) is not None:
                suggestion = f"--max-concurrency-per-rank {limit}"
                if narrow < self.dp_ep_narrow_max_fleet_concurrency:
                    suggestion += f" --dp-ep-narrow-max-fleet-concurrency {narrow}"
                options.append(suggestion)
                break
        if attempt(replace(self, dp_ep_narrow_max_fleet_concurrency=0)) is not None:
            options.append("--dp-ep-narrow-max-fleet-concurrency 0")
        if self.vision is not None:
            options.extend(self.vision.capacity_relief_options(attempt, ctx))
        if self.speculation is not None:
            options.extend(self.speculation.capacity_relief_options(attempt, ctx))
        for dc_field, subgroup in self._subgroups():
            if dc_field.name not in ("vision", "speculation"):
                options.extend(subgroup.capacity_relief_options(attempt, ctx))
        return options

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        split_drafts_error = self._split_speculative_drafts_error()
        if split_drafts_error is not None:
            raise UsageError(split_drafts_error)
        if self.dp_ep:
            if "--max-concurrency" in context.explicit_flags:
                raise UsageError(self._DP_EP_CONCURRENCY_ERROR)
            if self.multi_host or self.roce_ring or self.roce_chain:
                raise UsageError(
                    "--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements"
                )
            if self.speculation is not None and self.speculation.method == "dfly2":
                raise UsageError("--dp-ep does not support --speculative-method dfly2")
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload cannot accompany --dp-ep")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir cannot accompany --dp-ep")
            if _trellismx_sidecar_bytes(context.checkpoint) is not None:
                raise UsageError("--dp-ep does not support TrellisMX sidecar checkpoints")
            if context.world_size is not None and context.world_size not in self.dp_ep_world_sizes:
                supported = ", ".join(map(str, self.dp_ep_world_sizes))
                raise UsageError(
                    f"--dp-ep is not supported at world size {context.world_size}; supported sizes: {supported}"
                )
            if (
                context.world_size is not None
                and self.ep_hetero_recv_tokens > context.world_size * EP_MAX_LOCAL_TOKENS
            ):
                max_recv = context.world_size * EP_MAX_LOCAL_TOKENS
                raise UsageError(
                    f"--ep-hetero-recv-tokens ({self.ep_hetero_recv_tokens})"
                    f" exceeds world_size * {EP_MAX_LOCAL_TOKENS} ({max_recv})"
                )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--dp-ep is not qualified on SM103; select SM120 GPUs")
            if not self._pcie_ep_all_to_all_available():
                raise UsageError(
                    "--dp-ep requires b12x.comm.pcie.EpAllToAll support in the installed flashinfer package"
                )
        else:
            if "--max-concurrency-per-rank" in context.explicit_flags:
                raise UsageError("--max-concurrency-per-rank requires --dp-ep")
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if flag in context.explicit_flags or getattr(self, dest) != default:
                    raise UsageError(f"{flag} requires --dp-ep")
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("--dp-ep-narrow-max-fleet-concurrency requires positive learned draft depth")
            if self.dp_ep_narrow_max_fleet_concurrency > self.max_concurrency:
                raise UsageError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                    f" cannot exceed per-rank concurrency ({self.max_concurrency})"
                )
        if self.speculative_schedule != "fused":
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("--speculative-schedule requires positive learned draft depth")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --speculative-schedule")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise UsageError("--packed-grammar-mask requires --speculative-schedule split or both")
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
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.recipe is not None:
                sampling = context.recipe.sampling_defaults
                if (
                    sampling.top_p != 1 or sampling.top_k > 0 or sampling.min_p != 0
                    or {"top_p", "top_k", "min_p"} & sampling.ranges.keys()
                ):
                    raise UsageError(
                        "--vocabulary-parallel-sampling requires a sampling policy without"
                        " top-k, top-p, or min-p filtering"
                    )
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            if context.world_size is not None and context.world_size not in allowed_vocab:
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
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None or not self.row_shard_prefill:
            return entries
        adjusted = []
        for entry in entries:
            if entry.parameters.tiered_moe_offload.enabled:
                child_params = replace(
                    entry.parameters,
                    row_shard_prefill=False,
                    row_shard_attention=False,
                )
                strip_flags = tuple(dict.fromkeys((
                    *entry.strip_flags,
                    "--row-shard-prefill",
                    "--row-shard-attention",
                )))
                adjusted.append(replace(entry, parameters=child_params, strip_flags=strip_flags))
            else:
                adjusted.append(entry)
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning; _TUNING_GROWTH_BYTES
            # (1 GiB) already reserves physical headroom while plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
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

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if (
            self.tiered_moe_offload.uses_shared_extents
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Shared-slab and offloaded backbone routed experts bypass CSF scale compression;
            # start from native device bytes so CSF backbone scale savings are not subtracted.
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
        spec_enabled = self.speculation is not None and self.speculation.draft_tokens > 0
        effective_world = self._effective_world_size(context)
        narrow_vp = (
            effective_world in self.vocabulary_parallel_world_sizes
            and self.draft_quantization.markov_head_quantization != "nvfp4"
        )
        if self.dp_ep and context.world_size is not None and context.world_size > 1:
            replicated = dp_ep_replicated_weights_bytes(
                context.world_size,
                speculation=spec_enabled,
            )
            ep_max_local = self.effective_ep_max_local_tokens(context.world_size)
            draft_max_local = 0
            if spec_enabled:
                from ignition.components.capacity import request_capacity

                draft_max_local = min(
                    max(1, request_capacity(self.max_concurrency) * self.speculation.draft_tokens),
                    EP_MAX_LOCAL_TOKENS,
                )
            ep_buffers = dp_ep_collective_bytes(
                context.world_size,
                max_local_tokens=ep_max_local,
                draft_max_local_tokens=draft_max_local,
                dispatch_codec=self.ep_dispatch_codec,
                combine_codec=self.ep_combine_codec,
            )
            narrow_bytes = 0
            if self.dp_ep_narrow_max_fleet_concurrency > 0:
                narrow_weight_bytes = dp_ep_narrow_weights_bytes(
                    context.world_size,
                    speculation=spec_enabled,
                    draft_head_quantization=self.draft_quantization.draft_head_quantization,
                )
                narrow_coll_bytes = dp_ep_narrow_collective_bytes(
                    context.world_size,
                    max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
                    prefill_chunk=self.prefill_chunk,
                    packed_prefill=self.packed_prefill,
                    speculation=spec_enabled,
                    widths=self.speculation.widths if spec_enabled else (1,),
                    draft_tokens=self.speculation.draft_tokens if spec_enabled else 0,
                    token_capacity=(
                        self.speculation.effective_token_capacity(self.max_concurrency)
                        if spec_enabled else None
                    ),
                    graph_budget=(
                        self.speculation.effective_graph_budget(self.max_concurrency)
                        if spec_enabled else 24
                    ),
                    vocabulary_parallel_sampling=narrow_vp,
                    speculative_schedule=self.speculative_schedule,
                    split_speculative_drafts=self.split_speculative_drafts,
                )
                narrow_bytes = narrow_weight_bytes + narrow_coll_bytes
            weights_bytes += replicated + ep_buffers + narrow_bytes
        elif self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            weights_bytes += replicated
        if spec_enabled and self.speculative_schedule in ("split", "both"):
            weights_bytes += split_speculative_storage_bytes(
                world_size=effective_world,
                max_concurrency=self.max_concurrency,
                widths=self.speculation.widths,
                draft_tokens=self.speculation.draft_tokens,
                split_draft_tokens=self.split_speculative_drafts,
                token_capacity=self.speculation.effective_token_capacity(self.max_concurrency),
                graph_budget=self.speculation.effective_graph_budget(self.max_concurrency),
                speculative_schedule=self.speculative_schedule,
                packed_grammar_mask=self.packed_grammar_mask,
                vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                dp_ep=self.dp_ep,
                dp_ep_narrow_max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
                narrow_vocabulary_parallel_sampling=narrow_vp,
            )
        return weights_bytes

    def _effective_world_size(self, context: ParameterContext | None) -> int | None:
        if context is not None:
            if context.world_size is not None:
                return context.world_size
            if context.gpus:
                return len(context.gpus)
        return self.tensor_parallel

    def effective_ep_max_local_tokens(self, world_size: int | None = None) -> int:
        """Per-rank single-strip local token capacity for DP-EP MoE All-to-All."""
        if not self.dp_ep:
            return 0
        from ignition.components.capacity import packed_speculative_shapes, request_capacity

        from hyperflare_recipes.components.packed_prefill import (
            packed_prefill_max_tokens,
            packed_prefill_shapes,
        )

        req_cap = request_capacity(self.max_concurrency)
        decode_tokens = req_cap
        if self.speculation is not None:
            widths = self.speculation.widths
            if max(widths) > 1:
                spec_shapes = packed_speculative_shapes(
                    self.max_concurrency,
                    max(widths),
                    self.speculation.effective_token_capacity(self.max_concurrency),
                    self.speculation.effective_graph_budget(self.max_concurrency),
                )
                if self.speculative_schedule == "split" and self.split_speculative_drafts > 0:
                    spec_shapes = _split_packed_shapes(spec_shapes, self.split_speculative_drafts)
                decode_tokens = max(decode_tokens, max((tokens for _, tokens in spec_shapes), default=0))
        packed_prefill_max = packed_prefill_max_tokens(
            packed_prefill_shapes(
                enabled=self.packed_prefill,
                max_active=self.max_concurrency,
                request_capacity=req_cap,
                prefill_chunk_size=self.prefill_chunk,
            )
        )
        ep_hetero_local = (
            (self.ep_hetero_recv_tokens + world_size - 1) // world_size
            if self.ep_hetero_recv_tokens > 0 and world_size is not None and world_size > 0
            else 0
        )
        return min(
            max(self.prefill_chunk, decode_tokens, packed_prefill_max, ep_hetero_local),
            EP_MAX_LOCAL_TOKENS,
        )

    def _active_dp_ep_parameters(
        self, context: ParameterContext | None = None,
    ) -> tuple[tuple[str, ParameterScope, Any], ...]:
        if not self.dp_ep:
            return ()
        entries: list[tuple[str, ParameterScope, Any]] = [
            ("dp_ep", ParameterScope.DEPLOYMENT, True),
            ("ep_dispatch_codec", ParameterScope.COMBINE, self.ep_dispatch_codec),
            ("ep_combine_codec", ParameterScope.COMBINE, self.ep_combine_codec),
            ("ep_expert_layout", ParameterScope.TARGET_WEIGHT, self.ep_expert_layout),
            (
                "ep_max_local_tokens",
                ParameterScope.DEPLOYMENT,
                self.effective_ep_max_local_tokens(self._effective_world_size(context)),
            ),
            ("ep_hetero_recv_tokens", ParameterScope.DEPLOYMENT, self.ep_hetero_recv_tokens),
        ]
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            entries.append((
                "dp_ep_narrow_max_fleet_concurrency",
                ParameterScope.DEPLOYMENT,
                self.dp_ep_narrow_max_fleet_concurrency,
            ))
        return tuple(entries)

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        if self.speculative_schedule == "fused":
            entries = [item for item in entries if item[0] != "speculative_schedule"]
        if not self.split_speculative_drafts:
            entries = [item for item in entries if item[0] != "split_speculative_drafts"]
        if not self.packed_grammar_mask:
            entries = [item for item in entries if item[0] != "packed_grammar_mask"]
        entries.extend(self._active_dp_ep_parameters(context))
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if not self.dp_ep:
            return args
        rewritten: list[str] = []
        index = 0
        while index < len(args):
            if args[index] == "--max-concurrency" and index + 1 < len(args):
                rewritten.extend(["--max-concurrency-per-rank", args[index + 1]])
                index += 2
                continue
            rewritten.append(args[index])
            index += 1
        return rewritten

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if not self.dp_ep:
            return parts
        bare_concurrency = f"concurrency {self.max_concurrency}"
        world_size = self._effective_world_size(context)
        if world_size is not None and world_size >= 2:
            concurrency_label = f"concurrency {self.max_concurrency * world_size} fleet ({self.max_concurrency}/rank)"
            topology_label = f"DP{world_size}-EP{world_size} · {world_size} independent KV pools"
        else:
            concurrency_label = f"concurrency {self.max_concurrency}/rank"
            topology_label = _DP_EP_STATUS_LABEL
        rewritten = list(parts)
        if rewritten and rewritten[0] == bare_concurrency:
            rewritten[0] = concurrency_label
        for idx, part in enumerate(rewritten):
            if part == _DP_EP_STATUS_LABEL:
                rewritten[idx] = topology_label
        return rewritten

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        if self.speculative_schedule != "fused":
            result["speculative_schedule"] = self.speculative_schedule
        if self.split_speculative_drafts:
            result["split_speculative_drafts"] = self.split_speculative_drafts
        if self.packed_grammar_mask:
            result["packed_grammar_mask"] = True
        for key, _, value in self._active_dp_ep_parameters(context):
            result[key] = value
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.speculation is not None and plan.speculation.method == "dfly2":
        draft_checkpoint, draft_is_embedded = _resolve_dfly2_checkpoint(snapshot, plan)
    else:
        draft_checkpoint, draft_is_embedded = None, False
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    tmx_source = resolve_trellismx_source(snapshot, world_size=plan.world_size)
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
        else {}
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        sm103=getattr(plan, "sm103", None),
        lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
        **extra_config,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    if source is None:
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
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
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840), draft_bytes=7_932_874_632),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference.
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
            # Estimate half of backbone scale bytes saved; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 298_063_988_040},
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
