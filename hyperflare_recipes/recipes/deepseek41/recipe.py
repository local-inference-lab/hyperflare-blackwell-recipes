# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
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
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import (
    DFLY2_ALLOW_PATTERNS, DFLY2_DRAFT_DIRECTORY, DFLY2_REPOSITORY, DFLY2_REVISION,
    TEXT_GEOMETRY, replicated_attention_bytes, token_embedding_rows,
)
from .tp3_policy import (
    DeepSeek41TP3Policy,
    SUPPORTED_DCP_DEGREES,
    TRELLISMX_DUO_LAYOUTS,
    dcp_page_tokens,
    is_dcp_roce_topology,
    is_sm121_topology,
    validate_dcp_degree,
    validate_dcp_topology,
    validate_trellismx_duo_layout,
)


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
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX, EXL3, BVT, or pre-encoded MXFP4 CSF metadata."""

    trellismx_sidecar_bytes: int | None = None
    preencoded_mxfp4_csf: bool = False
    exl3_codebook: str | None = None
    exl3_replicated_bytes: int = 0
    exl3_draft_replicated_bytes: int = 0
    exl3_estimate: Any | None = None
    bvt_tp_degree: int | None = None
    bvt_supported_world_sizes: tuple[int, ...] | None = None
    bvt_rank_bytes_by_world: tuple[tuple[int, int], ...] | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


def _bvt_tp_degree(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "bvt_tp_degree", None)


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
class _DeepSeek41OffloadParameters(TieredMoeOffloadParameters):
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


@dataclass(frozen=True)
class _DeepSeek41ScaleCompressionParameters(ExpertScaleCompressionParameters):
    """Clear the implicit CSF default only when the checkpoint declares no scale-compressed encoding (EXL3)."""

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
    expert_scale_compression: ExpertScaleCompressionParameters = _DeepSeek41ScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    engram_quantization: str = param(
        "fp8",
        flag="--engram-quantization",
        choices=("fp8", "nvfp4"),
        manifest_key="engram_quantization",
        dict_key="engram_quantization",
        scope=ParameterScope.TARGET_WEIGHT,
        group="advanced options",
        help="Engram embedding table storage format: fp8 (stock FP8_E4M3_E8M0, 188.8 GiB) or"
             " nvfp4 (7-point MSE-optimal block-16 NVFP4_E4M3_GLOBAL, 103.0 GiB, -45.4%)",
        status_label=lambda v: None if v == "fp8" else f"engram {v}",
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
    shard_embed_tokens: bool = param(
        False, flag="--shard-embed-tokens", group="advanced options", scope=ParameterScope.TARGET_WEIGHT,
        help="partition GPU token embeddings by vocabulary row and reduce owner lookups across ranks",
    )
    zero_rep_attention: bool = param(
        False, flag="--zero-rep-attention", group="advanced options", scope=ParameterScope.DEPLOYMENT,
        help="gather encoder attention weights from decode shards on one host; requires --row-shard-attention",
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
        help="path to a safetensors steering sidecar (rank-1 or schema-v2 subspace) steering attention and shared-expert (SM120/SM121) or combined FFN (SM103) outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    engram_presharded: str | None = param(
        None,
        flag="--engram-presharded",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a JSON manifest mapping DeepSeek V4.1 Engram layers and canonical LCM buckets to pre-sharded blob spans (omitting unsharded Engram shards)",
        status_label=lambda v: f"pre-sharded Engram ({Path(v).name})" if v else None,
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
    trellismx_duo_layout: str | None = param(
        None,
        flag="--trellismx-duo-layout",
        choices=TRELLISMX_DUO_LAYOUTS,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="share TrellisMX weights across LCM=2 deployments with 512-row local Engram projection",
        status_label=lambda v: f"TrellisMX DUO layout ({v})" if v is not None else None,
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
        if type(self.shard_embed_tokens) is not bool or type(self.zero_rep_attention) is not bool:
            raise TypeError("shard_embed_tokens and zero_rep_attention must be booleans")
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.dcp) is not bool:
            raise TypeError("dcp must be a boolean")
        if self.engram_quantization not in ("fp8", "nvfp4"):
            raise ValueError(
                f"engram_quantization must be 'fp8' or 'nvfp4', got {self.engram_quantization!r}"
            )
        validate_dcp_degree(self.dcp_degree, allow_none=True)
        if self.resident_max_concurrency is not None and (
            isinstance(self.resident_max_concurrency, bool)
            or not isinstance(self.resident_max_concurrency, int)
            or self.resident_max_concurrency < 1
        ):
            raise ValueError("resident_max_concurrency must be a positive integer")
        if self.trellismx_duo_layout is not None and self.trellismx_duo_layout not in TRELLISMX_DUO_LAYOUTS:
            raise ValueError(
                f"trellismx_duo_layout must be one of {TRELLISMX_DUO_LAYOUTS} or None, got {self.trellismx_duo_layout!r}"
            )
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
                and (
                    _trellismx_sidecar_bytes(context.checkpoint) is not None
                    or _bvt_tp_degree(context.checkpoint) is not None
                )
            )
        )
        if self.trellismx_duo_layout is not None and (
            not is_trellismx or (context is not None and _bvt_tp_degree(context.checkpoint) is not None)
        ):
            raise UsageError("--trellismx-duo-layout requires a TrellisMX checkpoint")
        resident_budget = min((gpu.total_bytes for gpu in gpus), default=None)
        lcm_shards = None if context is None else getattr(context, "lcm_shards", None)
        multi_tp = bool(lcm_shards is not None and int(lcm_shards) != int(world))
        offload_enabled = bool(self.tiered_moe_offload.enabled)
        shared_extents = bool(not offload_enabled and self.tiered_moe_offload.uses_shared_extents)
        spec = self.speculation
        is_discrete_sm120 = not gpus or all(
            gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
            for gpu in gpus
        )
        policy = DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=self.prefill_chunk,
            row_shard_prefill=self.row_shard_prefill,
            row_shard_attention=self.row_shard_attention,
            packed_prefill=self.packed_prefill,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            stream_overlap=self.stream_overlap.enabled,
            dspark=spec is not None,
            mtp_only=bool(spec and spec.mtp_only),
            is_dfly2=bool(spec and spec.method == "dfly2"),
            is_sm103=is_sm103,
            is_sm121=resolved_sm121,
            is_roce=resolved_roce,
            is_discrete_sm120=is_discrete_sm120,
            tiered_offload=offload_enabled,
            shared_extents=shared_extents,
            multi_tp=multi_tp,
            lcm_shards=lcm_shards,
            trellismx=is_trellismx,
            is_exl3=bool(context is not None and _is_exl3_checkpoint(context.checkpoint)),
            dcp=self.dcp_enabled,
            dcp_degree=self.dcp_degree,
            trellismx_duo_layout=self.trellismx_duo_layout,
            speculative_graph_budget=int(spec.graph_budget) if (spec is not None and spec.graph_budget is not None) else 64,
            resident_budget_bytes=resident_budget,
        )
        return self.embedding_placement(policy)

    def embedding_placement(self, policy: DeepSeek41TP3Policy) -> DeepSeek41TP3Policy:
        """An explicit device shard replaces only the automatic host token table."""
        if not self.shard_embed_tokens or not policy.memory.embed_host:
            return policy
        return replace(
            policy,
            memory=replace(policy.memory, embed_host=False, embed_rows=False, shard_host_embed=False),
            decode=replace(policy.decode, overlap_host_embed=False),
        )

    def _filter_mixed_sm103_world_sizes(
        self,
        context: ParameterContext,
        sizes: tuple[int, ...],
        eligible_gpus: tuple[object, ...],
    ) -> tuple[int, ...]:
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
        return sizes

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_exl3 = _is_exl3_checkpoint(context.checkpoint)
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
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
                    sizes = self._filter_mixed_sm103_world_sizes(context, sizes, eligible_gpus)
        bvt_tp = _bvt_tp_degree(context.checkpoint)
        if bvt_tp is not None:
            if self.tiered_moe_offload.enabled or self._is_unified_offload_export(context):
                sizes = tuple(size for size in sizes if size > 0 and int(bvt_tp) % size == 0)
            else:
                bvt_worlds = getattr(context.checkpoint, "bvt_supported_world_sizes", None)
                if bvt_worlds is not None:
                    sizes = tuple(size for size in sizes if size in bvt_worlds)
                else:
                    sizes = tuple(size for size in sizes if size == int(bvt_tp))
            if context.gpus:
                eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
                if not eligible_gpus:
                    raise UsageError(
                        "DeepSeek V4.1 BVT checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                    )
                if len(eligible_gpus) < len(context.gpus):
                    sizes = self._filter_mixed_sm103_world_sizes(context, sizes, eligible_gpus)
        elif not self.tiered_moe_offload.enabled:
            if not is_sm103 and not is_exl3:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx and not is_exl3:
                sizes = tuple(size for size in sizes if size != 2)
        if self.engram_quantization == "nvfp4" and context.gpus:
            eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
            if not eligible_gpus:
                raise UsageError(
                    "--engram-quantization nvfp4 is supported on the SM120/SM121 native DeepSeek V4.1 path "
                    "(not the SM103 reference path)"
                )
            if len(eligible_gpus) < len(context.gpus):
                sizes = self._filter_mixed_sm103_world_sizes(context, sizes, eligible_gpus)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        if self.dcp_enabled:
            req_d = self.dcp_degree
            allow_tp1_offload = self._is_unified_offload_export(context)
            if req_d is not None:
                sizes = tuple(
                    size
                    for size in sizes
                    if (size in (2, 3, 4) and size % req_d == 0) or (allow_tp1_offload and size == 1)
                )
            else:
                sizes = tuple(
                    size
                    for size in sizes
                    if size in (2, 3, 4) or (allow_tp1_offload and size == 1)
                )
        if self.trellismx_duo_layout is not None:
            allow_tp1 = self.tiered_moe_offload.enabled or self._is_unified_offload_export(context)
            allowed_duo = (1, 2) if allow_tp1 else (2,)
            sizes = tuple(size for size in sizes if size in allowed_duo)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.engram_quantization == "nvfp4":
            # Mirror EXL3 mixed-host handling: allow single-GPU automatic selection probes on
            # SM103 to be disqualified in adjust_headroom_bytes so mixed hosts pick eligible
            # SM120/SM121 GPUs, while rejecting explicit/multi-GPU SM103 deployments here and
            # homogeneous SM103 hosts in filter_world_sizes.
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "--engram-quantization nvfp4 is supported on the SM120/SM121 native DeepSeek V4.1 path "
                    "(not the SM103 reference path)"
                )
            import inspect
            from ignition.components.engram import EngramInputs

            params = inspect.signature(EngramInputs.allocate).parameters
            if not {"heads", "packed_fp4", "scale_bytes"}.issubset(params):
                raise UsageError(
                    "--engram-quantization nvfp4 requires ignition EngramInputs.allocate("
                    "..., heads=, packed_fp4=, scale_bytes=)"
                )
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
        if _bvt_tp_degree(context.checkpoint) is not None:
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "DeepSeek V4.1 BVT checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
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
        bvt_tp = _bvt_tp_degree(context.checkpoint)
        if bvt_tp is not None:
            bvt_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if bvt_world is not None:
                if self.tiered_moe_offload.enabled or self._is_unified_offload_export(context):
                    if bvt_world <= 0 or int(bvt_tp) % bvt_world != 0:
                        raise UsageError(
                            f"DeepSeek V4.1 BVT checkpoint (bvt_tp_degree={bvt_tp}) requires TP dividing "
                            f"{bvt_tp} with --enable-offload, got TP={bvt_world}"
                        )
                else:
                    bvt_worlds = getattr(context.checkpoint, "bvt_supported_world_sizes", None)
                    allowed_bvt = bvt_worlds if bvt_worlds is not None else (int(bvt_tp),)
                    if int(bvt_world) not in allowed_bvt:
                        if len(allowed_bvt) == 1:
                            raise UsageError(
                                f"DeepSeek V4.1 BVT checkpoint (bvt_tp_degree={bvt_tp}) requires TP={allowed_bvt[0]} "
                                f"for resident execution (or --enable-offload for TP dividing {bvt_tp}), got TP={bvt_world}"
                            )
                        allowed = ", ".join(map(str, allowed_bvt))
                        raise UsageError(
                            f"DeepSeek V4.1 BVT checkpoint (bvt_tp_degree={bvt_tp}) does not support "
                            f"TP={bvt_world} for resident execution; compatible tensor-parallel sizes: {allowed} "
                            f"(or --enable-offload for TP dividing {bvt_tp})"
                        )
        if self.dcp_enabled:
            dcp_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if not (dcp_world == 1 and self._is_unified_offload_export(context)):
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
        if self.engram_presharded is not None:
            engram_manifest = Path(self.engram_presharded).expanduser()
            if not engram_manifest.is_file():
                raise UsageError(f"--engram-presharded file does not exist: {engram_manifest}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --engram-presharded")
            if _is_exl3_checkpoint(context.checkpoint):
                raise UsageError("DeepSeek V4.1 EXL3 checkpoints do not support --engram-presharded")
            if self.engram_quantization == "nvfp4":
                raise UsageError(
                    "cannot combine --engram-presharded with --engram-quantization nvfp4; "
                    "pre-sharded Engram manifests store FP8 spans"
                )
        if self.zero_rep_attention and (
            not self.row_shard_attention
            or self.multi_host
            or self.roce_ring
            or self.roce_chain
            or not self.stream_overlap.enabled
        ):
            raise UsageError("--zero-rep-attention requires --row-shard-attention with stream overlap on a single host")
        if (
            self.zero_rep_attention
            and context.world_size is not None
            and context.world_size >= 2
        ):
            from hyperflare_recipes.components.prefill_capacity import (
                aligned_prefill_capacities,
                row_shard_prefill_alignment,
            )
            from .attention_gather import has_zero_rep_attention_capacity

            alignment = row_shard_prefill_alignment(
                row_shard_prefill=self.row_shard_prefill,
                world_size=context.world_size,
                stream_overlap=self.stream_overlap.enabled,
                supported_world_sizes=self.row_shard_prefill_world_sizes,
            )
            capacities = aligned_prefill_capacities(self.prefill_chunk, alignment=alignment)
            if not has_zero_rep_attention_capacity(
                capacities, context.world_size, stream_overlap=self.stream_overlap.enabled
            ):
                align = 2 * context.world_size * 128
                raise UsageError(
                    "--zero-rep-attention requires at least one DMA row-sharded prefill capacity "
                    f"(>= 768 and divisible by {align})"
                )
        if self.shard_embed_tokens and any(gpu.capability == (10, 3) for gpu in context.gpus):
            raise UsageError("--shard-embed-tokens requires the SM120 or SM121 tensor-parallel recipe")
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
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not (
                    (
                        _is_exl3_checkpoint(context.checkpoint)
                        or _bvt_tp_degree(context.checkpoint) is not None
                        or self.engram_quantization == "nvfp4"
                    )
                    and self._is_single_gpu_probe(context.gpus)
                )
            ):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")
        if self.resident_max_concurrency is not None and self.tiered_moe_offload.offload_max_concurrency is not None:
            raise UsageError("--resident-max-concurrency cannot accompany --offload-max-concurrency")
        if self.trellismx_duo_layout is not None:
            duo_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            gpus = tuple(context.gpus or ())
            gpu_hosts = {
                host
                for gpu in gpus
                if (host := getattr(gpu, "host", None)) is not None
            }
            is_roce = is_dcp_roce_topology(
                spans_hosts=bool(self.multi_host) or len(gpu_hosts) > 1,
                roce_ring=self.roce_ring,
                roce_chain=self.roce_chain,
            )
            is_discrete_sm120 = (
                not gpus
                or all(
                    gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                    for gpu in gpus
                )
            )
            validate_trellismx_duo_layout(
                trellismx_duo_layout=self.trellismx_duo_layout,
                world_size=duo_world,
                trellismx=(
                    _trellismx_sidecar_bytes(context.checkpoint) is not None
                    and _bvt_tp_degree(context.checkpoint) is None
                ),
                is_exl3=_is_exl3_checkpoint(context.checkpoint),
                is_dfly2=bool(self.speculation is not None and self.speculation.method == "dfly2"),
                is_roce=is_roce,
                is_discrete_sm120=is_discrete_sm120,
                tiered_offload=self.tiered_moe_offload.enabled,
                allow_tp1=self._is_unified_offload_export(context),
                lcm_shards=getattr(context, "lcm_shards", None),
                row_shard_prefill=self.row_shard_prefill,
                row_shard_attention=self.row_shard_attention,
                prefill_chunk_size=self.prefill_chunk,
                error_cls=UsageError,
            )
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
            and _bvt_tp_degree(getattr(context, "checkpoint", None)) is None
        )

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None:
            return entries
        checkpoint = getattr(context, "checkpoint", None)
        bvt_tp = _bvt_tp_degree(checkpoint)
        bvt_worlds = getattr(checkpoint, "bvt_supported_world_sizes", None)
        allowed_bvt = (
            bvt_worlds
            if bvt_worlds is not None
            else ((int(bvt_tp),) if bvt_tp is not None else ())
        )
        drop_non_matching_bvt_resident = bool(
            bvt_tp is not None
            and context.world_size is not None
            and int(context.world_size) not in allowed_bvt
        )
        strip_tp1_dcp = bool(self.dcp_enabled and context.world_size == 1)
        if (
            not self.row_shard_prefill
            and self.resident_max_concurrency is None
            and not drop_non_matching_bvt_resident
            and not strip_tp1_dcp
        ):
            return entries
        adjusted = []
        for entry in entries:
            child_params = entry.parameters
            if drop_non_matching_bvt_resident and not child_params.tiered_moe_offload.enabled:
                continue
            strip_flags = list(entry.strip_flags)
            extra_args = list(entry.extra_args)
            if self.resident_max_concurrency is not None:
                strip_flags.append("--resident-max-concurrency")
                child_params = replace(child_params, resident_max_concurrency=None)
            if child_params.tiered_moe_offload.enabled:
                if self.row_shard_prefill:
                    child_params = replace(
                        child_params,
                        row_shard_prefill=False,
                        row_shard_attention=False,
                        zero_rep_attention=False,
                    )
                    strip_flags.extend(("--row-shard-prefill", "--row-shard-attention"))
                    if self.zero_rep_attention:
                        strip_flags.append("--zero-rep-attention")
                if strip_tp1_dcp:
                    child_params = replace(child_params, dcp=False, dcp_degree=None)
                    strip_flags.extend(("--dcp", "--no-dcp", "--dcp-degree"))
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
            (
                _is_exl3_checkpoint(context.checkpoint)
                or _bvt_tp_degree(context.checkpoint) is not None
                or self.engram_quantization == "nvfp4"
            )
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            # Mark SM103 probes non-fitting during automatic selection on mixed hosts.
            return max(headroom_bytes, max(gpu.free_bytes for gpu in context.gpus) + 1)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and (
                _trellismx_sidecar_bytes(context.checkpoint) is not None
                or _bvt_tp_degree(context.checkpoint) is not None
            )
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning on 96 GiB
            # discrete GPUs, where _TUNING_GROWTH_BYTES (1 GiB) reserves physical headroom; on
            # unified-memory GPUs (>16 GiB), tight integrated preparation zeroes that 1 GiB
            # growth reserve (and caps integrated host headroom at 2 GiB during tuning and
            # forward compilation on >64 GiB TP=2 resident TrellisMX), checkpoint and
            # sidecar page cache is dropped after load, and plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.uses_shared_extents
            and context.world_size == 3
            and self.expert_scale_compression.encoding == "csf"
            and _trellismx_sidecar_bytes(context.checkpoint) is None
            and _bvt_tp_degree(context.checkpoint) is None
            and self.resolve_policy(context).memory.tight_vram_export
        ):
            # TP=3 all-resident (HOT=384) CSF MXFP4 with tight_vram_export (96 GiB SM120
            # PCIe and 128 GiB SM121 RoCE) reserves physical headroom via tight tuning
            # growth + VMM scratch splitting (plus integrated host headroom on SM121);
            # drop base planning headroom so large chunks preserve KV capacity.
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
            return replace(costs, graph_bytes=min(costs.graph_bytes, policy.memory.graph_overhead_bytes))
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        shared_extents_active = (
            self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
        )
        if (
            shared_extents_active
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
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
        bvt_rank_table = getattr(context.checkpoint, "bvt_rank_bytes_by_world", None)
        bvt_total_sidecar = _trellismx_sidecar_bytes(context.checkpoint)
        if (
            bvt_rank_table is not None
            and bvt_total_sidecar is not None
            and context.world_size is not None
            and not self.tiered_moe_offload.enabled
        ):
            ws_rank_bytes = dict(bvt_rank_table).get(int(context.world_size))
            if ws_rank_bytes is not None:
                # Base weight planner divides total sidecar bytes by world_size; add back
                # replicated per-rank bytes (w2_row_scales, offsets, rates, LUTs) when splitting.
                weights_bytes = max(
                    0,
                    weights_bytes - (bvt_total_sidecar // context.world_size) + ws_rank_bytes,
                )
        policy = self.resolve_policy(context) if context.world_size is not None else None
        if exl3_estimate is None and policy is not None:
            offload_credit = policy.memory.planner_host_offload_credit(
                context.world_size,
                per_rank_checkpoint_only=self.trellismx_duo_layout is not None,
            )
            if offload_credit:
                weights_bytes = max(0, weights_bytes - offload_credit)
        if self.shard_embed_tokens and context.world_size is not None:
            # The base checkpoint estimate already divides total bytes by TP; EXL3 counts a full table.
            vocab = TEXT_GEOMETRY["vocab_size"]
            row_bytes = TEXT_GEOMETRY["hidden_size"] * 2
            rows = token_embedding_rows(vocab, context.world_size, context.lcm_shards)
            included = vocab * row_bytes if exl3_estimate is not None else vocab * row_bytes // context.world_size
            weights_bytes += rows * row_bytes - included
        if self.row_shard_attention and context.world_size is not None:
            if self.zero_rep_attention:
                from .attention_gather import weight_gather_slab_bytes

                return weights_bytes + weight_gather_slab_bytes(context.world_size)
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
                zero_rep_attention=bool(policy is not None and policy.memory.zero_rep_attention),
                rep_wob=bool(policy is not None and policy.memory.rep_wob),
                is_exl3=_is_exl3_checkpoint(context.checkpoint),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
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
        # Preserve the manifest of existing replicated exports, including target-weight reuse.
        entries = [item for item in entries if item[0] not in ("shard_embed_tokens", "zero_rep_attention") or item[2]]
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
        if self.engram_presharded is not None:
            from hashlib import file_digest

            engram_manifest = Path(self.engram_presharded).expanduser()
            if not engram_manifest.is_file():
                raise UsageError(f"--engram-presharded file does not exist: {engram_manifest}")
            try:
                with engram_manifest.open("rb") as manifest_file:
                    engram_digest = file_digest(manifest_file, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --engram-presharded file {engram_manifest}: {exc}") from exc
            entries.append(("deepseek41.engram_presharded_sha256", ParameterScope.TARGET_WEIGHT, engram_digest))
        # Omit default fp8 so pre-PR FP8 cores remain compatible with --reuse-weights and combine;
        # non-default nvfp4 is emitted under TARGET_WEIGHT so --reuse-weights never mixes encodings.
        entries = [item for item in entries if item[0] != "engram_quantization"]
        if self.engram_quantization != "fp8":
            entries.append(("engram_quantization", ParameterScope.TARGET_WEIGHT, self.engram_quantization))
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        policy = self.resolve_policy(context)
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
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        return result


def _build_preparation_config(
    plan,
    *,
    prep_kwargs: dict,
    ranks,
    trellismx: bool,
    draft_checkpoint=None,
    draft_is_embedded: bool = False,
    extra_config: dict | None = None,
):
    from .bootstrap import PreparationConfig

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
        trellismx=trellismx,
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
    return PreparationConfig(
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
        **(extra_config or {}),
    )


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import prepare_rank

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
    if plan.parameters.engram_quantization == "nvfp4" and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        raise UsageError(
            "--engram-quantization nvfp4 is supported on the SM120/SM121 native DeepSeek V4.1 path "
            "(not the SM103 reference path)"
        )
    bvt_tp_degree = _bvt_tp_degree(plan.checkpoint)
    bvt_manifest_sha256: str | None = None
    bvt_supported_world_sizes = getattr(plan.checkpoint, "bvt_supported_world_sizes", None)
    if not is_exl3:
        from hyperflare_recipes.components.bvt_moe import detect_bvt_checkpoint
        from .config import TEXT_GEOMETRY

        bvt_src = detect_bvt_checkpoint(
            snapshot,
            expected_layers=range(int(TEXT_GEOMETRY["num_hidden_layers"])),
            world_size=plan.world_size,
            allow_multi_atom=bool(plan.parameters.tiered_moe_offload.enabled),
        )
        if bvt_src is not None:
            bvt_tp_degree = int(bvt_src.tp_degree)
            bvt_manifest_sha256 = bvt_src.manifest_sha256
            bvt_supported_world_sizes = bvt_src.compatible_world_sizes(_DS41_WORLD_SIZES)
    if bvt_tp_degree is not None:
        if any(gpu.capability == (10, 3) for gpu in plan.gpus):
            raise UsageError(
                "DeepSeek V4.1 BVT checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
            )
    tmx_source = (
        None
        if (is_exl3 or bvt_tp_degree is not None)
        else resolve_trellismx_source(snapshot, world_size=plan.world_size)
    )
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None or bvt_tp_degree is not None:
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
    extra_config: dict[str, Any] = {}
    if tmx_source is not None:
        extra_config["trellismx_sidecar_sha256"] = tmx_source.manifest_sha256
        extra_config["trellismx_source"] = tmx_source
    elif is_exl3:
        extra_config["is_exl3"] = True
    if bvt_tp_degree is not None:
        extra_config["bvt_tp_degree"] = int(bvt_tp_degree)
        if bvt_supported_world_sizes is not None:
            extra_config["bvt_supported_world_sizes"] = tuple(bvt_supported_world_sizes)
    if bvt_manifest_sha256 is not None:
        extra_config["bvt_manifest_sha256"] = bvt_manifest_sha256
    config = _build_preparation_config(
        plan,
        prep_kwargs=prep_kwargs,
        ranks=ranks,
        trellismx=(tmx_source is not None or bvt_tp_degree is not None),
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        extra_config=extra_config,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def rebuild(importer, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import rebuild_group
    from .bootstrap import rebuild_rank

    if plan.parameters.tiered_moe_offload.uses_shared_extents:
        raise UsageError(
            "DeepSeek V4.1 prepared-weight rebuild does not support tiered MoE offload or --offload-extents-dir"
        )
    if plan.speculation is not None and plan.speculation.method == "dfly2":
        raise UsageError("DeepSeek V4.1 prepared-weight rebuild does not support DFly2 draft models")
    if plan.parameters.engram_quantization != "fp8":
        raise UsageError("DeepSeek V4.1 prepared-weight rebuild does not support --engram-quantization nvfp4")
    if plan.parameters.engram_presharded is not None:
        raise UsageError("DeepSeek V4.1 prepared-weight rebuild does not support --engram-presharded")
    if plan.parameters.trellismx_duo_layout is not None:
        raise UsageError("DeepSeek V4.1 prepared-weight rebuild does not support --trellismx-duo-layout")
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = _build_preparation_config(
        plan,
        prep_kwargs=prep_kwargs,
        ranks=ranks,
        trellismx=False,
    )
    if plan.world_size == 1:
        return rebuild_rank(importer, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return rebuild_group(importer, config, rebuild_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks)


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

    from hyperflare_recipes.components.bvt_moe import (
        _checkpoint_file,
        _is_pair8k_manifest,
        _parse_positive_tp_degree,
        detect_bvt_checkpoint,
        estimate_bvt_rank_bytes,
    )

    cfg_path = metadata / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = raw_cfg.get("quantization_config")
        if isinstance(qcfg, dict) and qcfg.get("quant_method") == "bvt":
            is_local = Path(replacement.repository).is_absolute()
            bvt_src = None
            supported_bvt_worlds: tuple[int, ...] | None = None
            bvt_rank_bytes_by_world: tuple[tuple[int, int], ...] | None = None
            try:
                manifest_name = str(qcfg.get("bvt_manifest") or "bvt_manifest.json")
                manifest_path = _checkpoint_file(metadata, manifest_name, label="manifest")
                if is_local or manifest_path.is_file():
                    bvt_src = detect_bvt_checkpoint(metadata, verify_files=is_local)
                    assert bvt_src is not None
                    bvt_total_bytes = sum(
                        estimate_bvt_rank_bytes(bvt_src, rank=rk, verify_files=is_local)
                        for rk in bvt_src.ranks
                    )
                    bvt_tp = int(bvt_src.tp_degree)
                    supported_bvt_worlds = bvt_src.compatible_world_sizes(_DS41_WORLD_SIZES)
                    bvt_rank_bytes_by_world = tuple(
                        (
                            ws,
                            estimate_bvt_rank_bytes(
                                bvt_src, rank=0, world_size=ws, verify_files=is_local
                            ),
                        )
                        for ws in supported_bvt_worlds
                    )
                else:
                    # Remote Hugging Face metadata-only inspection before shard/manifest download.
                    codec_contract = str(qcfg.get("codec_contract") or "").strip()
                    fmt = str(qcfg.get("format") or "")
                    codebook = str(qcfg.get("codebook") or "")
                    if not _is_pair8k_manifest(codec_contract, fmt, codebook):
                        raise ValueError(
                            f"Unsupported BVT checkpoint codec_contract={codec_contract!r}, "
                            f"format={fmt!r}, codebook={codebook!r}"
                        )
                    if qcfg.get("tp_degree") is None:
                        raise ValueError(
                            "Remote BVT checkpoint config.json must declare quantization_config.tp_degree"
                        )
                    bvt_tp = _parse_positive_tp_degree(
                        qcfg.get("tp_degree"), source_label=str(cfg_path)
                    )
                    bvt_total_bytes = min(
                        int(replacement.device_bytes),
                        RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
                    )
            except (ValueError, FileNotFoundError) as error:
                raise UsageError(f"{metadata}: {error}") from error
            base_device_bytes = (
                RECIPE.checkpoints[0].device_bytes
                if bvt_src is not None
                else replacement.device_bytes
            )
            non_moe_bytes = max(
                0,
                base_device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
            )
            device_bytes = bvt_total_bytes + non_moe_bytes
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
                trellismx_sidecar_bytes=bvt_total_bytes,
                bvt_tp_degree=bvt_tp,
                bvt_supported_world_sizes=supported_bvt_worlds,
                bvt_rank_bytes_by_world=bvt_rank_bytes_by_world,
            )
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
    rebuild=rebuild,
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
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840),
    plain_ranks=_rank_costs_table(2_841_088),
)
