# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable compositional `ParameterGroup` classes shared across official model recipes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from ignition.errors import UsageError
from ignition.parameters import (
    EXPLICIT_FLAGS_ATTR,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    param,
)


def mxfp8_packed_bytes(rows: int, cols: int, *, retain_scale_rows: bool = True) -> int:
    """Device bytes for one packed MXFP8 linear weight (E4M3 values plus UE8M0 scales)."""
    if rows <= 0 or cols <= 0 or rows % 128 != 0 or cols % 128 != 0:
        raise ValueError("packed MXFP8 linear weights require positive 128-aligned dimensions")
    values = rows * cols
    scale_planes = 2 if retain_scale_rows else 1
    return values + scale_planes * (values // 32)


def mxfp8_linear_bytes(rows: int, cols: int, *, retain_scale_rows: bool = True) -> int:
    """Device bytes for one b12x MXFP8 linear weight, including 128-padded columns and MMA scale layout."""
    if rows <= 0 or cols <= 0 or cols % 32 != 0:
        raise ValueError("MXFP8 linear weights require positive rows and 32-aligned columns")
    padded_cols = (cols + 127) // 128 * 128
    chunks = padded_cols // 32
    values = rows * padded_cols
    scale_rows = rows * chunks if retain_scale_rows else 0
    scale_mma = ((rows + 127) // 128 * 128) * ((chunks + 3) // 4 * 4)
    return values + scale_rows + scale_mma


@dataclass(frozen=True)
class NativeDenseActivationsParameters(ParameterGroup):
    """Quantized activation override for dense projections."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        False,
        flag="--native-dense-activations",
        manifest_key="native_dense_activations",
        dict_key="native_dense_activations",
        scope=ParameterScope.DEPLOYMENT,
        help="use quantized activations instead of auto precision for dense projections:"
             " A8 for FP8 weights and A4 for FP4 weights; explicit recipe precision is retained",
        status_label=lambda v: "native dense activations" if v else None,
    )


@dataclass(frozen=True)
class PackedPrefillParameters(ParameterGroup):
    """Multi-request text-only packed ``terminal_prefill`` graph catalog control."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        manifest_key="packed_prefill",
        dict_key="packed_prefill",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError("packed_prefill must be a boolean")


@dataclass(frozen=True)
class StreamOverlapParameters(ParameterGroup):
    """Auxiliary-stream concurrency for recipes that overlap independent branches."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        True,
        negated_flag="--no-stream-overlap",
        manifest_key="stream_overlap",
        dict_key="stream_overlap",
        scope=ParameterScope.DEPLOYMENT,
        default_label="overlap",
        help="run every concurrent branch serially on the main stream, to diagnose scheduling-dependent faults; slower",
        status_label=lambda v: None if v else "branches serialized",
    )


@dataclass(frozen=True)
class ContextParallelParameters(ParameterGroup):
    """Decode context parallelism sharding each KV page's positions across ranks."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        True,
        negated_flag="--no-context-parallel",
        enabled_attr="allow_disable",
        manifest_key="context_parallel",
        dict_key="context_parallel",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="keep each rank's attention context whole instead of sharding it across tensor-parallel ranks;"
             " fewer cached tokens",
    )
    size: int | None = param(
        None,
        cli=False,
        value_type=int,
        manifest_key="context_parallel_size",
        dict_key="context_parallel_size",
        scope=ParameterScope.DEPLOYMENT,
    )
    allow_disable: bool = True

    def _effective_enabled(self, context: ParameterContext | None) -> bool:
        if not self.enabled:
            return False
        if context is None or context.recipe is None or context.world_size is None:
            return self.enabled
        spec = None if context.root is None else context.root.speculation
        costs = context.recipe.costs(context.world_size, spec, context.checkpoint)
        return costs.page_tokens is not None

    def effective_size(self, world_size: int | None) -> int:
        if self.size is not None:
            return self.size
        return 1 if world_size is None else world_size

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled and not self.allow_disable:
            raise UsageError(f"--no-context-parallel: {context.alias} requires context parallelism")
        if self.size is not None and context.world_size is not None:
            if type(self.size) is not int or not 1 <= self.size <= context.world_size or context.world_size % self.size:
                raise UsageError("context parallel size must divide the selected tensor parallel size")

    def adjust_page_tokens(self, page_tokens: int, context: ParameterContext) -> int:
        if not self._effective_enabled(context) or context.world_size is None:
            return page_tokens
        return page_tokens * self.effective_size(context.world_size)

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        effective = self._effective_enabled(context)
        eff_size = self.effective_size(context.world_size) if effective else 0
        return [
            ("context_parallel", ParameterScope.DEPLOYMENT, effective),
            ("context_parallel_size", ParameterScope.DEPLOYMENT, int(eff_size)),
        ]

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled and self.allow_disable:
            return ["--no-context-parallel"]
        return []

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        effective = self._effective_enabled(context)
        world = None if context is None else context.world_size
        return {
            "context_parallel": effective,
            "context_parallel_size": self.effective_size(world),
        }


@dataclass(frozen=True)
class HybridContextParallelParameters(ContextParallelParameters):
    """Hybrid decode context parallelism supporting sub-world-size DCP groups."""

    allow_disable: bool = False
    size: int | None = param(
        None,
        flag="--dcp-size",
        group="advanced options",
        metavar="N",
        value_type=int,
        choices_attr="supported_sizes",
        manifest_key="context_parallel_size",
        dict_key="context_parallel_size",
        scope=ParameterScope.DEPLOYMENT,
        default_label="tensor-parallel size",
        help="decode context-parallel ranks per group",
    )
    supported_sizes: tuple[int, ...] = (4, 8, 16)
    hybrid_topologies: tuple[tuple[int, int], ...] = ((16, 4), (16, 8))
    # Picklable tuple of ((world_size, dcp_size), (max_bytes, max_pages)) graph-memory credits.
    graph_credits: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
        ((16, 8), (849_346_560, 64)),
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.size is not None and context.world_size is not None:
            if self.size != context.world_size and (context.world_size, self.size) not in self.hybrid_topologies:
                raise UsageError(
                    f"hybrid context parallelism is not supported for {context.alias}"
                    f" at TP{context.world_size} DCP{self.size}"
                )

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        costs = super().adjust_rank_costs(costs, context)
        if context.world_size is None:
            return costs
        credit_spec = dict(self.graph_credits).get((context.world_size, self.size))
        if credit_spec is not None:
            max_bytes, max_pages = credit_spec
            credit = min(max_bytes, max_pages * costs.page_bytes)
            return replace(costs, graph_bytes=costs.graph_bytes - credit)
        return costs

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if self.size is not None and context.world_size is not None and self.size != context.world_size:
            return ["--dcp-size", str(self.size)]
        return []


def _compression_choices(group: ExpertScaleCompressionParameters, context: ParameterContext) -> tuple[str, ...]:
    checkpoint = context.checkpoint
    if checkpoint is not None and checkpoint.scale_compressed_device_bytes:
        return (*checkpoint.scale_compressed_device_bytes.keys(), "native")
    return ("csf", "native")


def _has_scale_compression(group: ExpertScaleCompressionParameters, context: ParameterContext) -> bool:
    if context.checkpoint is not None:
        return bool(context.checkpoint.scale_compressed_device_bytes)
    if context.recipe is not None:
        return any(c.scale_compressed_device_bytes for c in context.recipe.checkpoints)
    return True


def _compression_help_extra(group: ExpertScaleCompressionParameters, context: ParameterContext) -> str | None:
    checkpoint = context.checkpoint
    if checkpoint is None or not checkpoint.scale_compressed_device_bytes:
        return None
    native_total = checkpoint.device_bytes + checkpoint.expansion_bytes
    notes = []
    for encoding, compressed in checkpoint.scale_compressed_device_bytes.items():
        if native_total > 0 and compressed < checkpoint.device_bytes:
            saving = 100 * (checkpoint.device_bytes - compressed) / native_total
            notes.append(f"MODE {encoding}: estimated {saving:.0f}% less resident weight storage; actual savings vary")
        else:
            notes.append(f"MODE: {encoding} (with no MODE selects {encoding}; native disables)")
    return "; ".join(notes) if notes else None


@dataclass(frozen=True)
class ExpertScaleCompressionParameters(ParameterGroup):
    """Optional lossless compression of routed-expert block quantization scales."""

    default_group: ClassVar[str | None] = "capacity and compression"

    encoding: str | None = param(
        None,
        flag="--expert-scale-compression",
        metavar="MODE",
        choices_fn=_compression_choices,
        enabled_fn=_has_scale_compression,
        const="csf",
        native_value="native",
        manifest_key="expert_scale_compression",
        dict_key="expert_scale_compression",
        scope=ParameterScope.TARGET_WEIGHT,
        help="losslessly compress routed-expert quantization scales to reduce GPU weight memory",
        help_extra=_compression_help_extra,
        status_label=lambda v: f"expert scales {v or 'native'}",
    )
    # Non-param capability marker: True only for recipe-level defaults that fall back to
    # native when a checkpoint declares no compressed-scale encoding (e.g. EXL3) or when
    # offload/shared slabs bypass scale compression.
    implicit_default: bool = False

    def is_implicit_default(self, context: ParameterContext) -> bool:
        return self.implicit_default and "--expert-scale-compression" not in context.explicit_flags

    def effective_encoding(self, context: ParameterContext) -> str | None:
        if self.encoding is None:
            return None
        if self.is_implicit_default(context):
            if not _has_scale_compression(self, context):
                return None
            offload = getattr(context.root, "tiered_moe_offload", None)
            if offload is not None and getattr(offload, "uses_shared_extents", False):
                return None
        return self.encoding

    def resolve(self, args: Any, configuration: Any, alias: str,
                context: ParameterContext) -> ExpertScaleCompressionParameters:
        resolved = super().resolve(args, configuration, alias, context)
        if "--expert-scale-compression" in context.explicit_flags:
            # When enabled_fn is False (e.g. EXL3 replacement parsed against a stock alias),
            # super().resolve() skips _resolve_fields; honor the explicit CLI value directly
            # so --expert-scale-compression native resolves to None while explicit csf still
            # reaches validate() and raises UsageError.
            raw = getattr(args, "expert_scale_compression", None)
            if raw == "native":
                return replace(resolved, encoding=None, implicit_default=False)
            if raw is not None:
                return replace(resolved, encoding=raw, implicit_default=False)
            return replace(resolved, implicit_default=False) if resolved.implicit_default else resolved
        if (resolved.encoding is not None and resolved.is_implicit_default(context)
                and not _has_scale_compression(resolved, context)):
            return replace(resolved, encoding=None, implicit_default=False)
        return resolved

    def validate(self, context: ParameterContext) -> None:
        encoding = self.effective_encoding(context)
        if encoding is not None:
            checkpoint = context.checkpoint
            if checkpoint is not None and encoding not in checkpoint.scale_compressed_device_bytes:
                raise UsageError(
                    f"--expert-scale-compression {encoding}: {context.alias} does not prepare this scale encoding"
                )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        encoding = self.effective_encoding(context)
        if encoding is None or context.recipe is None or context.checkpoint is None or context.world_size is None:
            return weights_bytes
        compressed_device = context.checkpoint.scale_compressed_device_bytes[encoding]
        spec = None if context.root is None else context.root.speculation
        return context.recipe.base_weights_bytes(
            context.checkpoint, context.world_size, spec, device_bytes=compressed_device,
        )

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not _has_scale_compression(self, context):
            return []
        defaults_group = self._matching_defaults(context)
        default_encoding = None if defaults_group is None else defaults_group.encoding
        if self.encoding is not None:
            return ["--expert-scale-compression", self.encoding]
        if default_encoding is not None:
            return ["--expert-scale-compression", "native"]
        return []


@dataclass(frozen=True)
class OnlineMXFP8Parameters(ParameterGroup):
    """On-load conversion of eligible BF16 projections to MXFP8 or Q8_0."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        False,
        flag="--online-mxfp8",
        manifest_key="online_mxfp8",
        dict_key="online_mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="store the recipe's eligible BF16 projections as MXFP8 (or another scope-selected format) while loading",
    )
    scope: str | None = param(
        None,
        flag="--online-mxfp8-scope",
        metavar="SCOPE",
        choices_attr="supported_scopes",
        enabled_fn=lambda g, _: len(g.supported_scopes) > 1,
        manifest_key="online_mxfp8_scope",
        dict_key="online_mxfp8_scope",
        scope=ParameterScope.TARGET_WEIGHT,
        help="select the recipe's online conversion group",
    )
    default_scope: str = "all"
    supported_scopes: tuple[str, ...] = ("all",)
    inherit_dflash2_draft_body: bool = True
    inherit_draft_body_methods: tuple[str, ...] | None = None
    inherit_draft_body_scopes: tuple[str, ...] = ("all",)
    requires_speculation: bool = False

    def __post_init__(self):
        if self.default_scope not in self.supported_scopes:
            raise ValueError("online MXFP8 default_scope must belong to supported_scopes")
        if type(self.requires_speculation) is not bool:
            raise TypeError("online MXFP8 requires_speculation must be a boolean")

    @property
    def effective_scope(self) -> str:
        if self.scope is not None:
            return self.scope
        return self.default_scope if self.enabled else "all"

    def add_arguments(self, parser, context: ParameterContext, *, include_multi_host: bool = True) -> None:
        if len(self.supported_scopes) <= 1:
            super().add_arguments(parser, context, include_multi_host=include_multi_host)
            return
        # Show the recipe's effective default scope in --help.
        patched = replace(self, scope=self.default_scope)
        super(OnlineMXFP8Parameters, patched).add_arguments(parser, context, include_multi_host=include_multi_host)

    def explicit_speculation_flags(self, args: Any, context: ParameterContext) -> list[str]:
        given = super().explicit_speculation_flags(args, context)
        if not self.requires_speculation:
            return given
        recorded = getattr(args, EXPLICIT_FLAGS_ATTR, None)
        if isinstance(recorded, dict):
            if "online_mxfp8" in recorded:
                given.append("--online-mxfp8")
            if len(self.supported_scopes) > 1 and "online_mxfp8_scope" in recorded:
                given.append("--online-mxfp8-scope")
        else:
            if bool(getattr(args, "online_mxfp8", False)):
                given.append("--online-mxfp8")
            if len(self.supported_scopes) > 1 and getattr(args, "online_mxfp8_scope", None) is not None:
                given.append("--online-mxfp8-scope")
        return given

    def reset_speculation_fields(self) -> OnlineMXFP8Parameters:
        if not self.requires_speculation:
            return super().reset_speculation_fields()
        return replace(self, enabled=False, scope=None)

    def validate(self, context: ParameterContext) -> None:
        if self.scope is not None:
            if self.scope not in self.supported_scopes:
                raise UsageError(
                    f"online MXFP8 scope: {context.alias} supports {', '.join(self.supported_scopes)}"
                )
            if self.scope != "all" and not self.enabled:
                raise UsageError("online MXFP8 scope requires --online-mxfp8")
        if self.requires_speculation and self.enabled:
            root = context.root
            if root is None or root.speculation is None:
                raise UsageError(f"--online-mxfp8: {context.alias} requires speculation")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if (
            not self.enabled
            or context.recipe is None
            or context.checkpoint is None
            or context.world_size is None
        ):
            return weights_bytes
        quantized_map = getattr(context.checkpoint, "online_quantized_device_bytes", None)
        if not quantized_map:
            return weights_bytes
        quantized_device = quantized_map.get(self.effective_scope)
        if quantized_device is None:
            return weights_bytes
        spec = None if context.root is None else context.root.speculation
        base = context.recipe.base_weights_bytes(context.checkpoint, context.world_size, spec)
        reduced = context.recipe.base_weights_bytes(
            context.checkpoint, context.world_size, spec, device_bytes=quantized_device,
        )
        return weights_bytes - base + reduced

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        eff_scope = self.effective_scope
        entries: list[tuple[str, ParameterScope, Any]] = [
            ("online_mxfp8", ParameterScope.TARGET_WEIGHT, bool(self.enabled)),
            ("online_mxfp8_scope", ParameterScope.TARGET_WEIGHT, eff_scope),
        ]
        root = context.root
        draft_quant = None if root is None else getattr(root, "draft_quantization", None)
        body_methods = (
            self.inherit_draft_body_methods
            if self.inherit_draft_body_methods is not None
            else (("dflash2", "dfly2") if draft_quant is None else draft_quant.draft_body_methods)
        )
        spec = None if root is None else root.speculation
        spec_method = (
            None if spec is None else (
                draft_quant.effective_method(spec) if draft_quant is not None else spec.method
            )
        )
        if (
            self.inherit_dflash2_draft_body
            and spec is not None
            and spec_method in body_methods
            and self.enabled
            and eff_scope in self.inherit_draft_body_scopes
        ):
            explicit_body = None if draft_quant is None else draft_quant.draft_body_quantization
            if explicit_body is None:
                entries.append(("speculation.draft_body_quantization", ParameterScope.DRAFT_WEIGHT, "mxfp8"))
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        args = ["--online-mxfp8"]
        if len(self.supported_scopes) > 1:
            args.extend(["--online-mxfp8-scope", self.effective_scope])
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        return {
            "online_mxfp8": self.enabled,
            "online_mxfp8_scope": self.effective_scope,
        }

    def status_parts(self, context: ParameterContext) -> list[str]:
        return [f"online MXFP8 {self.effective_scope}"] if self.enabled else []


@dataclass(frozen=True)
class DraftQuantizationParameters(ParameterGroup):
    """Independent quantization overrides for learned proposal heads and bodies."""

    manifest_prefix: ClassVar[str | None] = "speculation"
    dict_section: ClassVar[str | None] = "speculation"
    default_group: ClassVar[str | None] = "advanced options"

    draft_head_quantization: str | None = param(
        None,
        flag="--draft-head-quantization",
        choices_attr="draft_head_choices",
        enabled_attr="draft_head_choices",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label="checkpoint precision",
        help="prepare a separate quantized vocabulary head for learned draft proposals;"
             " target verification retains its precision",
        help_extra=lambda g, _: g.draft_head_help_extra,
    )
    draft_body_quantization: str | None = param(
        None,
        flag="--draft-body-quantization",
        choices_attr="draft_body_choices",
        enabled_attr="draft_body_choices",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label="checkpoint precision",
        help="prepare eligible draft-body projections in a quantized format independently of"
             " target and proposal-head precision",
    )
    markov_head_quantization: str | None = param(
        None,
        flag="--markov-head-quantization",
        choices_attr="markov_head_choices",
        enabled_attr="markov_head_choices",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label="checkpoint precision",
        help="prepare the draft Markov transition projection in a quantized format",
    )
    draft_head_choices: tuple[str, ...] = ()
    draft_head_help_extra: str | None = None
    draft_body_choices: tuple[str, ...] = ()
    draft_body_methods: tuple[str, ...] = ("dflash2", "dfly2")
    default_method: str | None = None
    markov_head_choices: tuple[str, ...] = ()

    def effective_method(self, speculation) -> str | None:
        if speculation is None:
            return None
        return speculation.method if speculation.method is not None else self.default_method

    def validate(self, context: ParameterContext) -> None:
        alias = context.alias
        root = context.root
        spec = None if root is None else root.speculation
        for label, value, choices, kind in (
            ("--draft-head-quantization", self.draft_head_quantization, self.draft_head_choices, "proposal head format"),
            ("--markov-head-quantization", self.markov_head_quantization, self.markov_head_choices, "proposal head format"),
            ("--draft-body-quantization", self.draft_body_quantization, self.draft_body_choices, "draft body format"),
        ):
            if value is None:
                continue
            if value not in choices:
                raise UsageError(f"{label} {value}: {alias} does not prepare this {kind}")
            if spec is None or spec.draft_tokens < 1:
                if label == "--draft-body-quantization":
                    raise UsageError("draft body quantization requires positive learned draft depth")
                raise UsageError("draft head quantization requires positive learned draft depth")
        method = self.effective_method(spec)
        if (self.draft_body_quantization is not None and spec is not None
                and method not in self.draft_body_methods):
            if not self.draft_body_methods:
                raise UsageError(f"--draft-body-quantization is not supported for {alias}")
            methods = " or ".join(self.draft_body_methods)
            raise UsageError(f"--draft-body-quantization requires --speculative-method {methods}")

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        if context.root is None or context.root.speculation is None:
            return []
        return super().manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if context.root is None or context.root.speculation is None or context.root.speculation.draft_tokens < 1:
            return []
        return super().reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        if context is not None and context.root is not None and context.root.speculation is None:
            return {}
        section: dict[str, Any] = {}
        if self.draft_head_choices:
            section["draft_head_quantization"] = self.draft_head_quantization
        if self.draft_body_choices and self.draft_body_quantization is not None:
            section["draft_body_quantization"] = self.draft_body_quantization
        if self.markov_head_choices:
            section["markov_head_quantization"] = self.markov_head_quantization
        return {"speculation": section} if section else {}

    def status_parts(self, context: ParameterContext) -> list[str]:
        if context.root is None or context.root.speculation is None:
            return []
        parts = []
        if self.draft_body_quantization is not None:
            parts.append(f"draft body {self.draft_body_quantization.upper()}")
        if self.draft_head_quantization is not None:
            parts.append(f"draft head {self.draft_head_quantization.upper()}")
        if self.markov_head_quantization is not None:
            parts.append(f"markov head {self.markov_head_quantization.upper()}")
        return [", ".join(parts)] if parts else []


@dataclass(frozen=True)
class TieredMoeOffloadParameters(ParameterGroup):
    """3-tier (VRAM / Host RAM / NVMe) predictive MoE routed-expert offloading."""

    default_group: ClassVar[str | None] = "capacity and compression"

    enabled: bool = param(
        False,
        flag="--enable-offload",
        manifest_key="tiered_moe_offload",
        dict_key="tiered_moe_offload",
        scope=ParameterScope.DEPLOYMENT,
        default_label="disabled",
        help="export one unified core containing both fixed-residency and tiered MoE offload "
             "deployments sharing 4 KiB-aligned routed-expert slabs on disk (add --offload-only to "
             "export only the offload deployment); enables tiered MoE offload directly on debug-serve and bench",
        status_label=lambda v: "tiered MoE offload" if v else None,
    )
    offload_only: bool = param(
        False,
        flag="--offload-only",
        manifest_key="offload_only",
        dict_key="offload_only",
        scope=ParameterScope.NONE,
        default_label="disabled",
        help="with --enable-offload on export: export only the tiered MoE offload deployment without "
             "a resident deployment (for export GPUs smaller than the full resident model)",
    )
    predictor_mode: str = param(
        "auto",
        flag="--offload-predictor",
        metavar="MODE",
        choices=("auto", "learned", "direct", "none"),
        manifest_key="offload_predictor",
        dict_key="offload_predictor",
        scope=ParameterScope.DEPLOYMENT,
        default_label="auto",
        help="lookahead predictor for tiered MoE offload: auto (use recipe default — learned predictor on TP=1 "
             "when published or provided, or demand-only with published knapsack placement on multi-GPU TrellisMX "
             "recipes that opt in via default_multi_gpu_predictor='none'), learned (ShadowRecurDepthAttn + "
             "Embed-Reshaper), direct (zero-parameter router projection), or none (demand-only, no network fetch "
             "unless --offload-predictor-weights is passed)",
    )
    predictor_weights: str | None = param(
        None,
        flag="--offload-predictor-weights",
        metavar="PATH",
        value_type=str,
        manifest_key="offload_predictor_weights",
        dict_key="offload_predictor_weights",
        scope=ParameterScope.DEPLOYMENT,
        help="local safetensors path or hf://<repo>/<file>[@<rev>] URI for ShadowRecurDepthAttn weights and/or "
             "knapsack priorities; omitted learned exports fetch the pinned checkpoint from "
             "local-inference-lab/hyperflare-offload-predictors",
    )
    extents_dir: str | None = param(
        None,
        flag="--offload-extents-dir",
        metavar="DIR",
        value_type=str,
        manifest_key="offload_extents_dir",
        dict_key="offload_extents_dir",
        scope=ParameterScope.NONE,
        help="directory for packed 4 KiB-aligned external expert extent segments (reused across exports when matching)",
    )
    offload_max_concurrency: str | None = param(
        None,
        flag="--offload-max-concurrency",
        metavar="N|TP:N,...",
        value_type=str,
        manifest_key="offload_max_concurrency",
        dict_key="offload_max_concurrency",
        scope=ParameterScope.NONE,
        default_label="4 (clamped offload default)",
        help="maximum simultaneously active requests for tiered MoE offload (-pool) deployments "
             "(single integer N or per-TP schedule TP:N,... for unified --tp export; default: 4)",
    )
    offloaded_expert_bytes: int = 0
    default_predictor_model: str | None = None
    default_multi_gpu_predictor: str | None = None
    default_max_concurrency: int = 4
    default_draft_tokens: int = 5
    default_speculative_token_capacity: int = 8
    auto_extents_dir: bool = False
    unified_offload_child: bool = False
    unified_offload_max_concurrency: int | None = None
    SUPPORTED_GPU_CAPABILITIES: ClassVar[tuple[tuple[int, int], ...]] = ((12, 0), (12, 1))

    @property
    def _has_user_extents_dir(self) -> bool:
        """True when ``extents_dir`` was explicitly supplied by the user rather than auto-staged."""
        return self.extents_dir is not None and not self.auto_extents_dir

    @classmethod
    def supports_gpus(cls, gpus) -> bool:
        """True when at least one GPU is present and every GPU is SM120 or SM121."""
        return bool(gpus) and all(gpu.capability in cls.SUPPORTED_GPU_CAPABILITIES for gpu in gpus)

    def resolve_extents_dir(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ) -> str:
        """Resolve the shared 4 KiB-aligned routed-expert extents directory for export."""
        import hashlib
        from pathlib import Path

        if self.extents_dir is not None:
            return self.extents_dir
        if staging_dir is not None:
            return str(Path(staging_dir) / "tiered-moe-extents")
        model_tag = context.recipe.name if context.recipe is not None else "model"
        parts = [model_tag]
        checkpoint = context.checkpoint
        if checkpoint is not None:
            key = hashlib.sha256(
                f"{checkpoint.alias}\0{checkpoint.repository}\0{checkpoint.revision}".encode()
            ).hexdigest()[:16]
            parts.append(key)
        lcm_shards = getattr(context, "lcm_shards", None)
        if lcm_shards is not None:
            parts.append(f"lcm{lcm_shards}")
        elif context.world_size is not None:
            parts.append(f"tp{context.world_size}")
        return str(Path(kernel_cache) / "tiered-moe-extents" / "-".join(parts))

    def __post_init__(self) -> None:
        if self.default_multi_gpu_predictor not in (None, "learned", "direct", "none"):
            raise ValueError(
                "default_multi_gpu_predictor must be one of None, 'learned', 'direct', or 'none', "
                f"got {self.default_multi_gpu_predictor!r}"
            )

    @property
    def uses_shared_extents(self) -> bool:
        """True when routed experts pack into or share 4 KiB-aligned extent slabs."""
        return self.enabled or self.extents_dir is not None

    def adjust_resolved(self, root: Any, context: ParameterContext) -> Any:
        """Apply offload/shared-slab defaults when omitted on resolved deployment parameters."""
        if self.uses_shared_extents:
            scale_group = getattr(root, "expert_scale_compression", None)
            if (
                isinstance(scale_group, ExpertScaleCompressionParameters)
                and scale_group.encoding is not None
                and scale_group.is_implicit_default(context)
            ):
                root = replace(
                    root,
                    expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
                )
        if not self.enabled:
            return root
        if not self.offload_only and context.command == "export":
            return root
        explicit = context.explicit_flags
        updates: dict[str, Any] = {}
        max_concurrency = root.max_concurrency
        clamp_vision = False
        if self.unified_offload_child:
            target_mc = (
                self.unified_offload_max_concurrency
                if self.unified_offload_max_concurrency is not None
                else min(max_concurrency, self.default_max_concurrency)
            )
            if target_mc != max_concurrency:
                max_concurrency = target_mc
                updates["max_concurrency"] = max_concurrency
                clamp_vision = True
            if hasattr(root, "tiered_moe_offload"):
                updates["tiered_moe_offload"] = replace(
                    self,
                    unified_offload_child=False,
                    unified_offload_max_concurrency=None,
                )
        elif self.offload_max_concurrency is not None:
            # Leave conflicting or non-export per-TP combinations untouched so validate() emits the canonical error.
            if "--max-concurrency" not in explicit:
                from ignition.parameters import parse_tp_int_schedule, resolve_tp_int_value

                parsed_offload_mc = parse_tp_int_schedule(
                    self.offload_max_concurrency,
                    flag="--offload-max-concurrency",
                    min_value=1,
                    max_value=getattr(root, "max_concurrency_limit", None),
                )
                if not (
                    isinstance(parsed_offload_mc, dict)
                    and (self.offload_only or (context.command is not None and context.command != "export"))
                ):
                    tp_sizes = tuple(getattr(context, "tp_sizes", ()))
                    default_offload_mc = min(max_concurrency, self.default_max_concurrency)
                    resolved_mc, resolved_explicit = resolve_tp_int_value(
                        parsed_offload_mc,
                        tp=context.world_size,
                        tp_sizes=tp_sizes,
                        default=default_offload_mc,
                        flag="--offload-max-concurrency",
                    )
                    if resolved_explicit or max_concurrency > self.default_max_concurrency:
                        max_concurrency = resolved_mc
                        updates["max_concurrency"] = max_concurrency
                        clamp_vision = not resolved_explicit
        elif "--max-concurrency" not in explicit and max_concurrency > self.default_max_concurrency:
            max_concurrency = self.default_max_concurrency
            updates["max_concurrency"] = max_concurrency
            clamp_vision = True
        if (
            clamp_vision
            and root.vision is not None
            and root.vision.image_concurrency is not None
            and root.vision.image_concurrency > max_concurrency
        ):
            updates["vision"] = replace(root.vision, image_concurrency=max_concurrency)
        spec = root.speculation
        if spec is not None and spec.draft_tokens > 0:
            default_spec = getattr(context.defaults, "speculation", None) if context.defaults is not None else None
            spec_updates: dict[str, Any] = {}
            draft_tokens = spec.draft_tokens
            if "--mtp-draft-tokens" not in explicit and draft_tokens > self.default_draft_tokens:
                draft_tokens = self.default_draft_tokens
                spec_updates["draft_tokens"] = draft_tokens
            if "--speculative-token-capacity" not in explicit:
                # Unified offload strips --speculative-token-capacity from child argv, so start from the
                # recipe default before clamping rather than inheriting a lower parent CLI override.
                base_spec = (
                    replace(spec, token_capacity=default_spec.token_capacity)
                    if (self.unified_offload_child and default_spec is not None)
                    else spec
                )
                target_cap = max(draft_tokens + 1, self.default_speculative_token_capacity)
                if base_spec.effective_token_capacity(max_concurrency) > target_cap:
                    spec_updates["token_capacity"] = target_cap
                elif base_spec.token_capacity != spec.token_capacity:
                    spec_updates["token_capacity"] = base_spec.token_capacity
            if "--speculative-graph-budget" not in explicit and spec.packed_verification and spec.graph_budget is not None:
                spec_updates["graph_budget"] = None
            if spec_updates:
                updates["speculation"] = replace(spec, **spec_updates)
        return replace(root, **updates) if updates else root

    def resolved_predictor_mode(self, *, world_size: int | None = None) -> str:
        """Resolve ``auto`` predictor mode for the target tensor-parallel world size.

        When ``world_size > 1`` and the recipe sets ``default_multi_gpu_predictor`` (e.g. ``"none"``
        for high-residency DeepSeek-V4.1 TrellisMX TP>=2 offload), ``auto`` resolves to that mode
        while still allowing knapsack priorities from the pinned predictor checkpoint. Otherwise
        ``auto`` resolves to ``learned`` when weights or a published predictor exist, else ``none``.
        Explicit ``--offload-predictor`` overrides are always honored.
        """
        if self.predictor_mode != "auto":
            return self.predictor_mode
        if world_size is not None and world_size > 1 and self.default_multi_gpu_predictor is not None:
            return self.default_multi_gpu_predictor
        if self.predictor_weights is not None or self.default_predictor_model is not None:
            return "learned"
        return "none"

    def uses_default_knapsack(self, *, world_size: int | None = None) -> bool:
        """True when ``auto`` resolved to multi-GPU ``none`` and should still fetch pinned knapsack priorities."""
        return (
            self.predictor_mode == "auto"
            and world_size is not None
            and world_size > 1
            and self.default_multi_gpu_predictor == "none"
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.offload_only and not self.enabled:
            raise UsageError("--offload-only requires --enable-offload")
        if self.offload_only and context.command is not None and context.command != "export":
            raise UsageError("--offload-only is supported by ignition export only")
        if not self.enabled:
            if (
                self.predictor_mode != "auto"
                or self.predictor_weights is not None
            ):
                raise UsageError(
                    "--offload-predictor and --offload-predictor-weights "
                    "require --enable-offload"
                )
            if self.offload_max_concurrency is not None:
                raise UsageError("--offload-max-concurrency requires --enable-offload")
            if self.extents_dir is not None and any(
                gpu.capability not in self.SUPPORTED_GPU_CAPABILITIES for gpu in context.gpus
            ):
                raise UsageError("--offload-extents-dir requires SM120/SM121 packed FP4 experts")
            return
        root = context.root
        if self.offload_max_concurrency is not None:
            from ignition.parameters import parse_tp_int_schedule, validate_tp_int_schedule

            parsed_offload_mc = parse_tp_int_schedule(
                self.offload_max_concurrency,
                flag="--offload-max-concurrency",
                min_value=1,
                max_value=getattr(root, "max_concurrency_limit", None) if root is not None else None,
            )
            if isinstance(parsed_offload_mc, dict):
                if context.command is not None and context.command != "export":
                    raise UsageError(
                        "--offload-max-concurrency per-TP mapping is supported by ignition export with --tp only"
                    )
                if self.offload_only:
                    raise UsageError(
                        "--offload-max-concurrency per-TP mapping is for unified export; "
                        "use --max-concurrency TP:N,... with --offload-only"
                    )
                validate_tp_int_schedule(
                    parsed_offload_mc,
                    tp_sizes=tuple(getattr(context, "tp_sizes", ())),
                    flag="--offload-max-concurrency",
                )
            if (
                (self.offload_only or (context.command is not None and context.command != "export"))
                and "--max-concurrency" in context.explicit_flags
            ):
                raise UsageError(
                    "--offload-max-concurrency cannot accompany explicit --max-concurrency outside unified export"
                )
        if (
            self.predictor_mode == "learned"
            and self.predictor_weights is None
            and self.default_predictor_model is None
        ):
            raise UsageError(
                "--offload-predictor learned requires --offload-predictor-weights PATH "
                "for models without a published predictor"
            )
        if any(gpu.capability not in self.SUPPORTED_GPU_CAPABILITIES for gpu in context.gpus):
            raise UsageError("--enable-offload requires SM120/SM121 packed FP4 experts")
        if root is not None and root.mixed_prefill is not None and root.mixed_prefill.enabled:
            raise UsageError("--enable-offload cannot accompany --mixed-prefill")

    def _preserves_parent_offload_concurrency(self, context: ParameterContext) -> bool:
        """True when the unified offload child inherits parent concurrency and speculative caps."""
        return False

    def unified_export_variants(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        if not self.enabled or self.offload_only:
            return None
        from dataclasses import replace
        from ignition.parameters import (
            UnifiedExportVariant,
            parse_tp_int_schedule,
            resolve_tp_int_value,
        )

        lcm_shards = getattr(context, "lcm_shards", None)
        extents_dir = self.resolve_extents_dir(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        optional_resident = lcm_shards is not None
        auto_extents_dir = self.extents_dir is None
        preserve_parent_offload = self._preserves_parent_offload_concurrency(context)
        offload_mc: int | None = None
        if not preserve_parent_offload and self.offload_max_concurrency is not None:
            parsed_offload_mc = parse_tp_int_schedule(
                self.offload_max_concurrency,
                flag="--offload-max-concurrency",
                min_value=1,
                max_value=getattr(context.root, "max_concurrency_limit", None) if context.root is not None else None,
            )
            resolved_mc, resolved_explicit = resolve_tp_int_value(
                parsed_offload_mc,
                tp=context.world_size,
                tp_sizes=tuple(getattr(context, "tp_sizes", ())),
                default=self.default_max_concurrency,
                flag="--offload-max-concurrency",
            )
            if resolved_explicit:
                offload_mc = resolved_mc
        if preserve_parent_offload:
            if "--max-concurrency" in context.explicit_flags and context.root is not None:
                planned_offload_mc = context.root.max_concurrency
            elif context.root is not None:
                planned_offload_mc = min(context.root.max_concurrency, self.default_max_concurrency)
            else:
                planned_offload_mc = self.default_max_concurrency
        elif offload_mc is not None:
            planned_offload_mc = offload_mc
        elif "--max-concurrency" in context.explicit_flags and context.defaults is not None:
            # Stripping --max-concurrency returns the offload child to the recipe default before clamping.
            planned_offload_mc = min(context.defaults.max_concurrency, self.default_max_concurrency)
        elif context.root is not None:
            planned_offload_mc = min(context.root.max_concurrency, self.default_max_concurrency)
        else:
            planned_offload_mc = self.default_max_concurrency
        clamp_image_concurrency = (
            context.root is not None
            and context.root.vision is not None
            and context.root.vision.image_concurrency is not None
            and context.root.vision.image_concurrency > planned_offload_mc
        )
        resident = replace(
            self,
            enabled=False,
            offload_only=False,
            predictor_mode="auto",
            predictor_weights=None,
            extents_dir=extents_dir,
            offload_max_concurrency=None,
            auto_extents_dir=auto_extents_dir,
            unified_offload_child=False,
            unified_offload_max_concurrency=None,
        )
        offload = replace(
            self,
            enabled=True,
            offload_only=True,
            extents_dir=extents_dir,
            offload_max_concurrency=None,
            auto_extents_dir=auto_extents_dir,
            unified_offload_child=not preserve_parent_offload,
            unified_offload_max_concurrency=None if preserve_parent_offload else planned_offload_mc,
        )
        offload_strip = [
            "--enable-offload",
            "--offload-only",
            "--offload-extents-dir",
            "--offload-max-concurrency",
        ]
        if not preserve_parent_offload:
            offload_strip.extend((
                "--max-concurrency",
                "--speculative-token-capacity",
                "--speculative-graph-budget",
            ))
        if clamp_image_concurrency:
            offload_strip.append("--image-concurrency")
        offload_extra = [
            "--enable-offload",
            "--offload-only",
            "--offload-extents-dir",
            extents_dir,
        ]
        if clamp_image_concurrency:
            offload_extra.extend(("--image-concurrency", str(planned_offload_mc)))
        if offload_mc is not None:
            offload_extra.extend(("--max-concurrency", str(offload_mc)))
        return (
            UnifiedExportVariant(
                label="resident",
                group=resident,
                strip_flags=(
                    "--enable-offload",
                    "--offload-only",
                    "--offload-predictor",
                    "--offload-predictor-weights",
                    "--offload-extents-dir",
                    "--offload-max-concurrency",
                ),
                extra_args=("--offload-extents-dir", extents_dir),
                optional_on_capacity_error=optional_resident,
            ),
            UnifiedExportVariant(
                label="offload",
                group=offload,
                strip_flags=tuple(offload_strip),
                extra_args=tuple(offload_extra),
                optional_on_capacity_error=False,
            ),
        )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if not self.enabled or self.offloaded_expert_bytes <= 0:
            return weights_bytes
        if not self.offload_only and getattr(context, "command", None) == "export":
            return weights_bytes
        world = getattr(context, "world_size", None)
        return max(0, weights_bytes - self.offloaded_expert_bytes // (1 if world is None else max(1, world)))

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return ["--offload-extents-dir", self.extents_dir] if self._has_user_extents_dir else []
        args = ["--enable-offload"]
        if self.offload_only:
            args.append("--offload-only")
        if self.predictor_mode != "auto":
            args.extend(["--offload-predictor", self.predictor_mode])
        if self.predictor_weights is not None:
            args.extend(["--offload-predictor-weights", self.predictor_weights])
        if (
            self.offload_max_concurrency is not None
            and not self.offload_only
            and getattr(context, "command", None) in (None, "export")
        ):
            args.extend(["--offload-max-concurrency", self.offload_max_concurrency])
        if self._has_user_extents_dir:
            args.extend(["--offload-extents-dir", self.extents_dir])
        return args

    def status_parts(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return ["shared slab extents"] if self._has_user_extents_dir else []
        mode = self.resolved_predictor_mode(world_size=getattr(context, "world_size", None))
        if not self.offload_only and getattr(context, "command", None) == "export":
            return [f"unified resident + tiered MoE offload ({mode})"]
        return [f"tiered MoE offload ({mode})"]


@dataclass(frozen=True)
class KvCacheDtypeParameters(ParameterGroup):
    """Precision of paged global KV cache storage."""

    default_group: ClassVar[str | None] = "capacity and compression"

    dtype: str = param(
        "fp8",
        flag="--kv-cache-dtype",
        metavar="DTYPE",
        choices_attr="supported_dtypes",
        enabled_fn=lambda g, _: len(g.supported_dtypes) > 1,
        manifest_key="kv_cache_dtype",
        dict_key="kv_cache_dtype",
        scope=ParameterScope.DEPLOYMENT,
        default_label="fp8",
        help="precision of KV cache storage; nvfp4 uses SM120/SM121 block-16 4-or-6"
             " NVFP4 (nvfp4_4o6k), reducing global KV page bytes by 43.75% (+77.8% global KV capacity);"
             " bf16 uses native 16-bit BF16 KV storage",
        status_label=lambda v: f"KV cache {v.upper()}" if v != "fp8" else None,
    )
    supported_dtypes: tuple[str, ...] = ("fp8", "nvfp4")
    # Per-rank FP8 byte counts of the global target KV planes quantized to nvfp4_4o6k, keyed by world_size.
    nvfp4_global_page_bytes: tuple[tuple[int, int], ...] = ()
    # Picklable callback mapping (fp8_costs, ParameterContext) -> (bf16_state_row_bytes, bf16_page_bytes).
    bf16_rank_costs_fn: Callable[[Any, ParameterContext], tuple[int, int]] | None = None

    def __post_init__(self):
        if not self.supported_dtypes or any(not isinstance(v, str) or not v for v in self.supported_dtypes):
            raise ValueError("supported_dtypes must be a nonempty tuple of precision names")
        seen_worlds: set[int] = set()
        for world_size, nbytes in self.nvfp4_global_page_bytes:
            if type(world_size) is not int or world_size <= 0 or type(nbytes) is not int or nbytes <= 0 or nbytes % 16:
                raise ValueError("nvfp4_global_page_bytes entries must be positive (world_size, 16-aligned bytes)")
            if world_size in seen_worlds:
                raise ValueError(f"duplicate nvfp4_global_page_bytes entry for world_size={world_size}")
            seen_worlds.add(world_size)
        if self.bf16_rank_costs_fn is not None and not callable(self.bf16_rank_costs_fn):
            raise TypeError("bf16_rank_costs_fn must be callable or None")

    def _global_fp8_page_bytes(self, context: ParameterContext) -> int:
        assert context.world_size is not None
        global_fp8_bytes = dict(self.nvfp4_global_page_bytes).get(context.world_size)
        if global_fp8_bytes is None:
            raise UsageError(
                f"--kv-cache-dtype nvfp4 has no declared global KV page byte count for {context.alias}"
                f" at TP={context.world_size}"
            )
        return global_fp8_bytes

    def _require_bf16_rank_costs_fn(self, context: ParameterContext) -> Callable[[Any, ParameterContext], tuple[int, int]]:
        if self.bf16_rank_costs_fn is None:
            raise UsageError(
                f"--kv-cache-dtype bf16 has no declared BF16 cost mapping for {context.alias}"
            )
        return self.bf16_rank_costs_fn

    def _bf16_costs_for(self, costs: Any, context: ParameterContext) -> tuple[int, int]:
        fn = self._require_bf16_rank_costs_fn(context)
        bf16_row, bf16_page = fn(costs, context)
        if type(bf16_row) is not int or type(bf16_page) is not int or bf16_row <= 0 or bf16_page <= 0:
            raise ValueError(
                f"bf16_rank_costs_fn must return positive (state_row_bytes, page_bytes) ints,"
                f" got ({bf16_row!r}, {bf16_page!r})"
            )
        return bf16_row, bf16_page

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.dtype == "bf16":
            self._require_bf16_rank_costs_fn(context)
            return
        if self.dtype != "nvfp4":
            return
        if context.gpus and any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
            raise UsageError("--kv-cache-dtype nvfp4 requires SM120 or SM121 GPUs")
        if context.recipe is not None and context.recipe.page_tokens != 128:
            raise UsageError(
                f"--kv-cache-dtype nvfp4 requires 128-token KV pages"
                f" ({context.alias} uses {context.recipe.page_tokens})"
            )
        if context.world_size is not None:
            self._global_fp8_page_bytes(context)

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        costs = super().adjust_rank_costs(costs, context)
        if self.dtype == "bf16":
            bf16_row, bf16_page = self._bf16_costs_for(costs, context)
            return replace(costs, state_row_bytes=bf16_row, page_bytes=bf16_page)
        if self.dtype != "nvfp4" or context.world_size is None:
            return costs
        saved = self._global_fp8_page_bytes(context) * 7 // 16
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes - saved,
            page_bytes=costs.page_bytes - saved,
        )


@dataclass(frozen=True)
class BpeShadowGuardParameters(ParameterGroup):
    """Opt-in multilingual byte-level BPE split-prefix shadow guard parameters."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        False,
        flag="--bpe-shadow-guard",
        manifest_key="bpe_shadow_guard",
        dict_key="bpe_shadow_guard",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="off",
        help="enable deterministic multilingual byte-level BPE split-prefix shadow logit suppression "
             "for incomplete-tail cross-character bridge pairs on full-vocabulary sampling paths "
             "(activates on unconstrained requests with temperature=1.0 and 0 < top_p < 1)",
        status_label=lambda v: "BPE shadow guard" if v else None,
    )
    penalty: float = param(
        -8.0,
        flag="--bpe-shadow-penalty",
        metavar="DELTA",
        value_type=float,
        manifest_key="bpe_shadow_penalty",
        dict_key="bpe_shadow_penalty",
        scope=ParameterScope.DEPLOYMENT,
        default_label="-8.0",
        help="logit delta added to the incomplete-UTF-8 prefix shadow token when the guard fires "
             "(range [-100.0, 0.0); requires --bpe-shadow-guard)",
    )
    gap_min: float = param(
        1.25,
        flag="--bpe-shadow-gap-min",
        metavar="GAP",
        value_type=float,
        manifest_key="bpe_shadow_gap_min",
        dict_key="bpe_shadow_gap_min",
        scope=ParameterScope.DEPLOYMENT,
        default_label="1.25",
        help="minimum FP32 logit margin between the complete argmax token and its incomplete-UTF-8 "
             "prefix shadow required before intervention (range (0.0, 50.0]; requires --bpe-shadow-guard)",
    )
    max_tail_r: float = param(
        0.25,
        flag="--bpe-shadow-max-tail-r",
        metavar="RATIO",
        value_type=float,
        manifest_key="bpe_shadow_max_tail_r",
        dict_key="bpe_shadow_max_tail_r",
        scope=ParameterScope.DEPLOYMENT,
        default_label="0.25",
        help="maximum non-(M, P) softmax mass ratio relative to the argmax token allowed for intervention "
             "(range [0.0, 0.99]; requires --bpe-shadow-guard)",
    )

    def __post_init__(self) -> None:
        import math

        if type(self.enabled) is not bool:
            raise TypeError("bpe_shadow_guard.enabled must be a boolean")
        for name, val, lo, hi, lo_strict, hi_strict in (
            ("penalty", self.penalty, -100.0, 0.0, False, True),
            ("gap_min", self.gap_min, 0.0, 50.0, True, False),
            ("max_tail_r", self.max_tail_r, 0.0, 0.99, False, False),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"bpe_shadow_guard.{name} must be finite, got {val!r}")
            fval = float(val)
            if (fval <= lo if lo_strict else fval < lo) or (fval >= hi if hi_strict else fval > hi):
                raise ValueError(f"bpe_shadow_guard.{name} out of valid range: {val!r}")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled:
            dependent = (
                "--bpe-shadow-penalty",
                "--bpe-shadow-gap-min",
                "--bpe-shadow-max-tail-r",
            )
            if (
                any(flag in context.explicit_flags for flag in dependent)
                or self.penalty != -8.0
                or self.gap_min != 1.25
                or self.max_tail_r != 0.25
            ):
                raise UsageError(
                    "--bpe-shadow-penalty, --bpe-shadow-gap-min, and --bpe-shadow-max-tail-r "
                    "require --bpe-shadow-guard"
                )


def kivi_bms_kv_block_bytes(
    *,
    kv_heads: int,
    head_dim: int,
    block_size: int = 64,
    value_group_size: int | None = 64,
    bms_mean_bits: int = 4,
    enable_bms: bool = True,
) -> int:
    """Device bytes for one packed KIVI 3-bit + SealKV BMS KV block in one attention layer."""
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive integer, got {kv_heads!r}")
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim!r}")
    if type(block_size) is not int or block_size <= 0 or block_size % 8 != 0:
        raise ValueError(f"block_size must be a positive multiple of 8, got {block_size!r}")
    v_group = head_dim if value_group_size is None else value_group_size
    if type(v_group) is not int or v_group <= 0 or v_group % 8 != 0 or head_dim % v_group != 0:
        raise ValueError(f"value_group_size ({value_group_size!r}) must divide head_dim ({head_dim}) in multiples of 8")
    if bms_mean_bits not in (4, 16):
        raise ValueError(f"bms_mean_bits must be 4 or 16, got {bms_mean_bits!r}")
    num_v_groups = head_dim // v_group
    key_code_bytes = kv_heads * head_dim * (block_size // 8) * 3
    value_code_bytes = kv_heads * block_size * (head_dim // 8) * 3
    key_meta_bytes = kv_heads * head_dim * 2 * 2
    value_meta_bytes = kv_heads * block_size * num_v_groups * 2 * 2
    if not enable_bms:
        bms_bytes = 0
    elif bms_mean_bits == 4:
        bms_bytes = 2 * (kv_heads * (head_dim // 2) + kv_heads * 2)
    else:
        bms_bytes = 2 * (kv_heads * head_dim * 2)
    return key_code_bytes + key_meta_bytes + value_code_bytes + value_meta_bytes + bms_bytes


@dataclass(frozen=True)
class KiviBmsKvParameters(ParameterGroup):
    """Packed KIVI 3-bit + SealKV Block-Mean Subtraction (BMS) KV cache controls."""

    default_group: ClassVar[str | None] = "capacity and compression"

    enabled: bool = param(
        False,
        flag="--kivi-bms-kv",
        manifest_key="kivi_bms_kv",
        dict_key="kivi_bms_kv",
        scope=ParameterScope.DEPLOYMENT,
        default_label="disabled",
        help="enable packed 3-bit KIVI KV quantization with SealKV Block-Mean Subtraction (BMS)"
             " for draft VRAM compression (~4.5-4.7x smaller than BF16)",
        status_label=lambda v: "KIVI 3-bit + BMS KV" if v else None,
    )
    block_size: int = param(
        64,
        flag="--kivi-bms-block-size",
        metavar="TOKENS",
        value_type=int,
        manifest_key="kivi_bms_block_size",
        dict_key="kivi_bms_block_size",
        scope=ParameterScope.DEPLOYMENT,
        default_label="64",
        help="sequence block length for SealKV BMS mean subtraction and per-channel key quantization",
    )
    residual_length: int = param(
        64,
        flag="--kivi-bms-residual-length",
        metavar="TOKENS",
        value_type=int,
        manifest_key="kivi_bms_residual_length",
        dict_key="kivi_bms_residual_length",
        scope=ParameterScope.DEPLOYMENT,
        default_label="64",
        help="recent BF16 residual token window retained before flushing full blocks into packed 3-bit storage",
    )
    bms_mean_bits: int = param(
        4,
        flag="--kivi-bms-mean-bits",
        metavar="BITS",
        value_type=int,
        choices=(4, 16),
        manifest_key="kivi_bms_mean_bits",
        dict_key="kivi_bms_mean_bits",
        scope=ParameterScope.DEPLOYMENT,
        default_label="4",
        help="precision of per-channel BMS block-mean records (4-bit offset-binary with FP16 scale, or FP16)",
    )
    value_group_size: int | None = param(
        64,
        flag="--kivi-bms-value-group-size",
        metavar="DIM",
        value_type=int,
        manifest_key="kivi_bms_value_group_size",
        dict_key="kivi_bms_value_group_size",
        scope=ParameterScope.DEPLOYMENT,
        default_label="64",
        help="per-token value quantization group size along head_dim (must divide head_dim in multiples of 8)",
    )

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("kivi_bms_kv enabled must be a boolean")
        if type(self.block_size) is not int or self.block_size <= 0 or self.block_size % 8 != 0:
            raise ValueError(f"kivi_bms_block_size must be a positive multiple of 8, got {self.block_size!r}")
        if type(self.residual_length) is not int or self.residual_length < 0:
            raise ValueError(f"kivi_bms_residual_length must be non-negative, got {self.residual_length!r}")
        if self.bms_mean_bits not in (4, 16):
            raise ValueError(f"kivi_bms_mean_bits must be 4 or 16, got {self.bms_mean_bits!r}")
        if self.value_group_size is not None and (
            type(self.value_group_size) is not int
            or self.value_group_size <= 0
            or self.value_group_size % 8 != 0
        ):
            raise ValueError(
                f"kivi_bms_value_group_size must be None or a positive multiple of 8, got {self.value_group_size!r}"
            )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled:
            explicit = context.explicit_flags
            for flag in (
                "--kivi-bms-block-size",
                "--kivi-bms-residual-length",
                "--kivi-bms-mean-bits",
                "--kivi-bms-value-group-size",
            ):
                if flag in explicit:
                    raise UsageError(f"{flag} requires --kivi-bms-kv")
            return
        if context.recipe is not None and context.recipe.page_tokens is not None:
            if context.recipe.page_tokens % self.block_size != 0:
                raise UsageError(
                    f"--kivi-bms-block-size {self.block_size} must divide"
                    f" {context.alias} page_tokens ({context.recipe.page_tokens})"
                )

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        args = ["--kivi-bms-kv"]
        if self.block_size != 64:
            args.extend(["--kivi-bms-block-size", str(self.block_size)])
        if self.residual_length != 64:
            args.extend(["--kivi-bms-residual-length", str(self.residual_length)])
        if self.bms_mean_bits != 4:
            args.extend(["--kivi-bms-mean-bits", str(self.bms_mean_bits)])
        if self.value_group_size is not None and self.value_group_size != 64:
            args.extend(["--kivi-bms-value-group-size", str(self.value_group_size)])
        return args
