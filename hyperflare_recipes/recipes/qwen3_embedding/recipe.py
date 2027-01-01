# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe declaration and CLI parameters for Qwen/Qwen3-Embedding-4B stateless ENCODE cores."""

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
    DEFAULT_CONTEXT,
    DEFAULT_MAX_CONCURRENCY,
    MAX_POSITION_EMBEDDINGS,
    MXFP8_DEVICE_BYTES,
    PINNED_REPOSITORY,
    PINNED_REVISION,
    QUANTIZATION_CHOICES,
    STORED_BYTES,
    encode_buckets_for,
    matches_qwen3_embedding_config,
)

# Measured SM120 non-weight VRAM peak at 16,384-token packed ENCODE capacity is ~4.52 GiB
# (12,190 MiB total BF16 peak minus 7,670.9 MiB BF16 weights; 9,086 MiB MXFP8 peak minus 4,422.5 MiB
# MXFP8 weights), covering EncodeScratch, b12x ScratchArena, graph-pool eager FP32 RMSNorm/RoPE
# temporaries, and 16 captured CUDA graph executables. Budget 5.0 GiB up through 16,384 packed tokens
# plus 192 KiB per additional packed token above 16,384 (8.0 GiB at default 32,768; 9.5 GiB at 40,960).
_BASELINE_PACKED_TOKENS_16K = 16_384
_BASELINE_GRAPH_BYTES_16K = 5 << 30  # 5.0 GiB
_EXTRA_PACKED_TOKEN_BYTES = 196_608  # 192 KiB/token (scratch + graph-pool FP32 temporaries)
_DEFAULT_GRAPH_BYTES = (
    _BASELINE_GRAPH_BYTES_16K + (DEFAULT_CONTEXT - _BASELINE_PACKED_TOKENS_16K) * _EXTRA_PACKED_TOKEN_BYTES
)  # 8.0 GiB at 32,768 default packed capacity
_STATELESS_RANKS = MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=0, graph_bytes=_DEFAULT_GRAPH_BYTES)})


@dataclass(frozen=True)
class Qwen3EmbeddingParameters(RecipeParameters):
    """Preparation parameters for stateless zero-KV Qwen3-Embedding-4B ENCODE cores."""

    quantization: str = param(
        "bf16",
        flag="--quantization",
        group="capacity and compression",
        metavar="MODE",
        choices=QUANTIZATION_CHOICES,
        manifest_key="quantization",
        dict_key="quantization",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="bf16",
        help="weight and projection precision: bf16 preserves checkpoint BF16 weights losslessly;"
             " mxfp8 quantizes linear projections to blockscaled MXFP8 while retaining BF16 embeddings, norms, and causal attention",
        status_label=lambda v: "lossless BF16" if v == "bf16" else f"quantization {v.upper()}",
    )
    max_sequence_tokens: int | None = param(
        None,
        flag="--max-sequence-tokens",
        group="capacity and compression",
        metavar="TOKENS",
        value_type=int,
        min_value=64,
        max_value=MAX_POSITION_EMBEDDINGS,
        multiple_of=64,
        manifest_key="max_sequence_tokens",
        dict_key="max_sequence_tokens",
        scope=ParameterScope.DEPLOYMENT,
        default_label=f"{DEFAULT_CONTEXT:,} (capped to checkpoint)",
        help=f"maximum input sequence length in tokens (64..{MAX_POSITION_EMBEDDINGS:,}, multiple of 64; defaults to min({DEFAULT_CONTEXT:,}, checkpoint max_position_embeddings))",
        status_label=lambda v: f"max sequence {v:,}" if v is not None and v != DEFAULT_CONTEXT else None,
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()

    def _checkpoint_max_pos(self, context: ParameterContext) -> int:
        max_pos = MAX_POSITION_EMBEDDINGS
        if context.checkpoint is not None and context.checkpoint.context is not None:
            max_pos = min(max_pos, context.checkpoint.context)
        return (max_pos // 64) * 64

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(
                f"{context.alias}: multi-token speculation is not supported for stateless embedding cores"
            )
        if self.vision is not None:
            raise UsageError(
                f"{context.alias}: vision inputs are not supported for text embedding cores"
            )
        if self.prompt_logprobs is not None and self.prompt_logprobs.enabled:
            raise UsageError(
                f"{context.alias}: --prompt-logprobs is not supported for stateless embedding cores"
            )
        if self.mixed_prefill is not None and self.mixed_prefill.enabled:
            raise UsageError(
                f"{context.alias}: --mixed-prefill is not supported for stateless embedding cores"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"--quantization for {context.alias} must be one of {', '.join(QUANTIZATION_CHOICES)};"
                f" got {self.quantization!r}"
            )
        if self.max_sequence_tokens is not None and (
            type(self.max_sequence_tokens) is not int
            or not 64 <= self.max_sequence_tokens <= MAX_POSITION_EMBEDDINGS
            or self.max_sequence_tokens % 64 != 0
        ):
            raise UsageError(
                f"--max-sequence-tokens for {context.alias} must be a multiple of 64 from 64 through"
                f" {MAX_POSITION_EMBEDDINGS:,}; got {self.max_sequence_tokens!r}"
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
                f" position embeddings ({max_pos:,})"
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
        eff_conc = self.max_concurrency if type(self.max_concurrency) is int and self.max_concurrency >= 1 else DEFAULT_MAX_CONCURRENCY
        max_packed = max(p for _, _, p in encode_buckets_for(effective_ctx, min(eff_conc, 64)))
        extra_tokens = max(0, max_packed - _BASELINE_PACKED_TOKENS_16K)
        target_graph_bytes = _BASELINE_GRAPH_BYTES_16K + extra_tokens * _EXTRA_PACKED_TOKEN_BYTES
        delta_bytes = target_graph_bytes - _DEFAULT_GRAPH_BYTES
        if delta_bytes == 0:
            return costs
        return replace(costs, graph_bytes=costs.graph_bytes + delta_bytes)


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate an unregistered Qwen3 replacement directory and reject non-embedding checkpoints."""
    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if "model_type" not in raw and "hidden_size" not in raw:
        # Minimal architecture-only discovery fixtures defer full geometry validation to preparation.
        return None
    if not matches_qwen3_embedding_config(raw):
        raise UsageError(
            f"{metadata} does not match the supported 36-layer H=2560 Qwen3-Embedding-4B configuration"
        )
    pooling_path = metadata / "1_Pooling" / "config.json"
    if pooling_path.is_file():
        pooling = json.loads(pooling_path.read_text(encoding="utf-8"))
        if not pooling.get("pooling_mode_lasttoken", False):
            raise UsageError(
                f"{metadata / '1_Pooling/config.json'} must enable pooling_mode_lasttoken for Qwen3-Embedding-4B"
            )
    max_pos = raw.get("max_position_embeddings")
    if max_pos is not None and (type(max_pos) is not int or max_pos < 64):
        raise UsageError(
            f"Qwen3-Embedding checkpoint max_position_embeddings ({max_pos!r}) must be an integer >= 64"
        )
    if type(max_pos) is int and max_pos < MAX_POSITION_EMBEDDINGS:
        aligned = (max_pos // 64) * 64
        if aligned < 64:
            raise UsageError("Qwen3-Embedding max_position_embeddings must be at least 64")
        return replace(replacement, context=aligned)
    return None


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
        raise ValueError("Qwen3-Embedding-4B preparation supports one local GPU (TP=1)")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(0, prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen3_embedding",
    served_model_name=PINNED_REPOSITORY,
    sampling_defaults=None,
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    checkpoints=(
        Checkpoint(
            alias="qwen3-embedding-4b",
            repository=PINNED_REPOSITORY,
            revision=PINNED_REVISION,
            architecture="Qwen3ForCausalLM",
            stored_bytes=STORED_BYTES,
            device_bytes=BF16_DEVICE_BYTES,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": MXFP8_DEVICE_BYTES}),
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=0,
    parameters=Qwen3EmbeddingParameters(
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
        max_concurrency_limit=64,
        prefill_chunk=DEFAULT_CONTEXT,
    ),
    verification_rows=0,
    ranks=_STATELESS_RANKS,
    plain_ranks=_STATELESS_RANKS,
)
