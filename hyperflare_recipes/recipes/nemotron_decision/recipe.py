# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe declaration and CLI parameters for NVIDIA Nemotron 3.5 Decision 8B stateless ENCODE cores."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import (
    BF16_DEVICE_BYTES,
    BF16_REPOSITORY,
    BF16_REVISION,
    BF16_STORED_BYTES,
    DEFAULT_CONTEXT,
    DEFAULT_MAX_CONCURRENCY,
    MAX_DECISION_INPUT_TOKENS,
    MXFP8_DEVICE_BYTES,
    NVFP4_DEVICE_BYTES,
    NVFP4_REPOSITORY,
    NVFP4_REVISION,
    NVFP4_STORED_BYTES,
    QUANTIZATION_CHOICES,
    encode_buckets_for,
    matches_nemotron_decision_config,
)

_DEFAULT_PACKED_TOKENS = 16_384
_EXTRA_PACKED_TOKEN_BYTES = 262_144  # 256 KiB/token (H=4096 scratch + graph-pool temporaries)
_GRAPH_BYTES = 6 << 30  # 6.0 GiB non-weight budget at 16,384 packed tokens
_STATELESS_RANKS = MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=0, graph_bytes=_GRAPH_BYTES)})


@dataclass(frozen=True)
class NemotronDecisionParameters(RecipeParameters):
    """Preparation parameters for stateless zero-KV Nemotron-3.5-Decision-8B ENCODE cores."""

    quantization: str = param(
        "checkpoint",
        flag="--quantization",
        group="capacity and compression",
        metavar="MODE",
        choices=QUANTIZATION_CHOICES,
        manifest_key="quantization",
        dict_key="quantization",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint",
        help="weight precision: checkpoint preserves BF16 or ModelOpt NVFP4/FP8 weights as stored;"
             " mxfp8 quantizes BF16 linear projections online to blockscaled MXFP8",
        status_label=lambda v: None if v == "checkpoint" else f"quantization {v.upper()}",
    )
    max_sequence_tokens: int | None = param(
        None,
        flag="--max-sequence-tokens",
        group="capacity and compression",
        metavar="TOKENS",
        value_type=int,
        min_value=64,
        max_value=MAX_DECISION_INPUT_TOKENS,
        multiple_of=64,
        manifest_key="max_sequence_tokens",
        dict_key="max_sequence_tokens",
        scope=ParameterScope.DEPLOYMENT,
        default_label=f"{DEFAULT_CONTEXT:,} (up to {MAX_DECISION_INPUT_TOKENS:,})",
        help=f"maximum tokens per decision question read (64..{MAX_DECISION_INPUT_TOKENS:,}, multiple of 64; defaults to {DEFAULT_CONTEXT:,})",
        status_label=lambda v: f"max sequence {v:,}" if v is not None and v != DEFAULT_CONTEXT else None,
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()

    def _checkpoint_max_pos(self, context: ParameterContext) -> int:
        max_pos = MAX_DECISION_INPUT_TOKENS
        if context.checkpoint is not None and context.checkpoint.context is not None:
            max_pos = min(max_pos, context.checkpoint.context)
        return (max_pos // 64) * 64

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(
                f"{context.alias}: multi-token speculation is not supported for stateless decision cores"
            )
        if self.vision is not None:
            raise UsageError(
                f"{context.alias}: vision inputs are not supported for text decision cores"
            )
        if self.prompt_logprobs is not None and self.prompt_logprobs.enabled:
            raise UsageError(
                f"{context.alias}: --prompt-logprobs is not supported for stateless decision cores"
            )
        if self.mixed_prefill is not None and self.mixed_prefill.enabled:
            raise UsageError(
                f"{context.alias}: --mixed-prefill is not supported for stateless decision cores"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"--quantization for {context.alias} must be one of {', '.join(QUANTIZATION_CHOICES)};"
                f" got {self.quantization!r}"
            )
        if (
            self.quantization == "mxfp8"
            and context.checkpoint is not None
            and not context.checkpoint.online_quantized_device_bytes
        ):
            raise UsageError(
                f"{context.alias} already stores pre-quantized ModelOpt NVFP4/FP8 weights; omit --quantization mxfp8"
            )
        if self.max_sequence_tokens is not None and (
            type(self.max_sequence_tokens) is not int
            or not 64 <= self.max_sequence_tokens <= MAX_DECISION_INPUT_TOKENS
            or self.max_sequence_tokens % 64 != 0
        ):
            raise UsageError(
                f"--max-sequence-tokens for {context.alias} must be a multiple of 64 from 64 through"
                f" {MAX_DECISION_INPUT_TOKENS:,}; got {self.max_sequence_tokens!r}"
            )
        super().validate(context)

    def adjust_context(self, base_context: int, context: ParameterContext) -> int:
        del base_context
        max_pos = self._checkpoint_max_pos(context)
        if self.max_sequence_tokens is None:
            return min(DEFAULT_CONTEXT, max_pos)
        if self.max_sequence_tokens > max_pos:
            raise UsageError(
                f"--max-sequence-tokens {self.max_sequence_tokens:,} exceeds {context.alias} maximum"
                f" input tokens ({max_pos:,})"
            )
        return self.max_sequence_tokens

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.quantization != "mxfp8":
            return weights_bytes
        if context.recipe is not None and context.checkpoint is not None and context.world_size is not None:
            quantized = context.checkpoint.online_quantized_device_bytes.get("mxfp8")
            if quantized is not None:
                return context.recipe.base_weights_bytes(
                    context.checkpoint,
                    context.world_size,
                    None,
                    device_bytes=quantized,
                )
        return round(weights_bytes * (MXFP8_DEVICE_BYTES / BF16_DEVICE_BYTES))

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        effective_ctx = self.adjust_context(DEFAULT_CONTEXT, context)
        eff_conc = (
            self.max_concurrency
            if type(self.max_concurrency) is int and self.max_concurrency >= 1
            else DEFAULT_MAX_CONCURRENCY
        )
        max_packed = max(p for _, _, p in encode_buckets_for(effective_ctx, min(eff_conc, 64)))
        if max_packed <= _DEFAULT_PACKED_TOKENS:
            return costs
        extra_tokens = max_packed - _DEFAULT_PACKED_TOKENS
        extra_bytes = extra_tokens * _EXTRA_PACKED_TOKEN_BYTES
        return replace(costs, graph_bytes=costs.graph_bytes + extra_bytes)


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate an unregistered Nemotron-3.5-Decision-8B directory."""
    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if "model_type" not in raw and "hidden_size" not in raw:
        return None
    if not matches_nemotron_decision_config(raw):
        raise UsageError(
            f"{metadata} does not match the supported 34-layer H=4096 Nemotron-3.5-Decision-8B configuration"
        )
    has_qcfg = raw.get("quantization_config") is not None
    online_q = MappingProxyType({}) if has_qcfg else MappingProxyType({"mxfp8": MXFP8_DEVICE_BYTES})
    dev_bytes = min(replacement.stored_bytes, NVFP4_DEVICE_BYTES if has_qcfg else BF16_DEVICE_BYTES)
    updated = replace(
        replacement,
        device_bytes=dev_bytes,
        online_quantized_device_bytes=online_q,
    )
    return None if updated == replacement else updated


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
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Nemotron-3.5-Decision-8B preparation supports one local GPU (TP=1)")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    served_name = plan.checkpoint.repository if plan.checkpoint is not None else RECIPE.served_model_name
    aliases = (plan.checkpoint.alias,) if plan.checkpoint is not None else None
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        served_model_name=served_name,
        served_aliases=aliases,
    )


def usage(prepared):
    return (RankUsage(0, prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="nemotron_decision",
    served_model_name=BF16_REPOSITORY,
    sampling_defaults=None,
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    checkpoints=(
        Checkpoint(
            alias="nemotron-3.5-decision-8b-bf16",
            repository=BF16_REPOSITORY,
            revision=BF16_REVISION,
            architecture="NemotronForDecision",
            stored_bytes=BF16_STORED_BYTES,
            device_bytes=BF16_DEVICE_BYTES,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": MXFP8_DEVICE_BYTES}),
        ),
        Checkpoint(
            alias="nemotron-3.5-decision-8b-nvfp4",
            repository=NVFP4_REPOSITORY,
            revision=NVFP4_REVISION,
            architecture="NemotronForDecision",
            stored_bytes=NVFP4_STORED_BYTES,
            device_bytes=NVFP4_DEVICE_BYTES,
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=0,
    parameters=NemotronDecisionParameters(
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
        max_concurrency_limit=64,
        prefill_chunk=DEFAULT_CONTEXT,
    ),
    verification_rows=0,
    ranks=_STATELESS_RANKS,
    plain_ranks=_STATELESS_RANKS,
)
