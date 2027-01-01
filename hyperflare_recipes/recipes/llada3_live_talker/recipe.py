# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable recipe declaration for LLaDA3.0-Live Talker 24 kHz streaming TTS."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import DEFAULT_CONTEXT, DEFAULT_PREFILL_CHUNK, PAGE_TOKENS, resolve_talker_dir

# Exact safetensors and resident device bytes for inclusionAI/LLaDA3.0-Live talker/model.safetensors
# @ b7a2ee167b7ef057a8708a5daf357c5baaa76d3f:
# - stored_bytes: 4,974,588,948 B (talker/model.safetensors)
# - device_bytes (bf16 Talker + MTP + FeedbackRouter, fp32 Code2Wav): 4,971,208,964 B
# - online_quantized_device_bytes["mxfp8"] (b12x MXFP8 2D linears in Talker & MTP, fp32 Code2Wav): 3,190,497_540 B
_STORED_BYTES = 4_974_588_948
_BF16_DEVICE_BYTES = 4_971_208_964
_MXFP8_DEVICE_BYTES = 3_190_497_540

# Matches bootstrap.py CoreStorage pools: `kv_pages = (max_active * (max_ctx // PAGE_TOKENS), 1024)`
# uint8 and `state_pool = (max_active + 1, 512)` uint8; per-slot dense 28-layer Talker KV
# (939.5 MB @ 8,192 ctx), 19-layer MTP KV (15.3 MB), FP32 Code2Wav streaming state, and the
# CUDA graph capture pool reside in `graph_bytes_for_concurrency(max_concurrency)`.
_TALKER_PAGE_BYTES = 1024
_TALKER_STATE_ROW_BYTES = 512
_BASE_GRAPH_BYTES = 572 << 20
_SLOT_STATE_BYTES = 964 << 20
_DEFAULT_MAX_CONCURRENCY = 4
_MAX_CONCURRENCY_LIMIT = 8


def graph_bytes_for_concurrency(max_concurrency: int) -> int:
    """Device bytes for CUDA graphs, scratch workspaces, and per-slot Talker/MTP/Code2Wav caches."""
    slots = request_capacity(max_concurrency)
    return _BASE_GRAPH_BYTES + slots * _SLOT_STATE_BYTES


_GRAPH_BYTES = graph_bytes_for_concurrency(_DEFAULT_MAX_CONCURRENCY)
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")
_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))
_PLAIN_RANKS = MappingProxyType(
    {
        1: RankCosts(
            state_row_bytes=_TALKER_STATE_ROW_BYTES,
            page_bytes=_TALKER_PAGE_BYTES,
            graph_bytes=_GRAPH_BYTES,
            page_tokens=PAGE_TOKENS,
        )
    }
)


@dataclass(frozen=True)
class LLaDA3LiveTalkerParameters(RecipeParameters):
    """Preparation parameters for single-GPU LLaDA3.0-Live Talker."""

    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        manifest_key="quantization",
        dict_key="quantization",
        default_label="bf16",
        help="weight precision for Talker backbone and Temporal MTP 2D linears (bf16 or online b12x mxfp8; Code2Wav stays fp32)",
        status_label=lambda v: "online MXFP8" if v == "mxfp8" else None,
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()

    def __post_init__(self) -> None:
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported LLaDA3.0-Live Talker quantization {self.quantization!r}; "
                f"expected one of {_VALID_QUANTIZATIONS}"
            )

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: multi-token speculation flags are not supported")
        super().validate(context)
        if context.world_size is not None and context.world_size != 1:
            raise UsageError(f"{context.alias}: single-GPU preparation requires world_size=1, got {context.world_size}")
        request_capacity(self.max_concurrency)
        if self.quantization == "mxfp8":
            unsupported = sorted(
                {
                    gpu.capability
                    for gpu in context.gpus
                    if gpu.capability is not None and gpu.capability not in _SUPPORTED_CAPABILITIES
                }
            )
            if unsupported:
                caps = ", ".join(f"sm_{maj}{min_}" for maj, min_ in unsupported)
                raise UsageError(
                    f"{context.alias}: --quantization mxfp8 requires SM120/SM121 GPUs; unsupported capability: {caps}"
                )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        base = super().adjust_weights_bytes(weights_bytes, context)
        if self.quantization == "mxfp8" and context.checkpoint is not None:
            qmap = getattr(context.checkpoint, "online_quantized_device_bytes", None) or {}
            if "mxfp8" in qmap:
                return int(qmap["mxfp8"])
        return base

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        return replace(costs, graph_bytes=graph_bytes_for_concurrency(self.max_concurrency))


def _shard_names(snapshot: Path) -> tuple[str, ...] | None:
    root = Path(snapshot)
    if (root / "talker" / "model.safetensors").is_file() or (root / "talker" / "config.json").is_file():
        return ("talker/model.safetensors",)
    return None


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    talker_dir = resolve_talker_dir(metadata)
    st_path = talker_dir / "model.safetensors"
    if not st_path.is_file():
        return None
    size = st_path.stat().st_size
    if size <= 0 or size == _STORED_BYTES:
        return None
    scale = size / _STORED_BYTES
    bf16_dev = min(size, max(1, round(_BF16_DEVICE_BYTES * scale)))
    mx_dev = min(bf16_dev, max(1, round(_MXFP8_DEVICE_BYTES * scale)))
    updated = replace(
        replacement,
        stored_bytes=size,
        device_bytes=bf16_dev,
        online_quantized_device_bytes=MappingProxyType({"mxfp8": mx_dev}),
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
    """Prepare single-GPU LLaDA3.0-Live Talker CUDA graphs and runtime contract."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise UsageError("LLaDA3.0-Live Talker preparation supports one local GPU (world_size=1)")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        device=0,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report single-GPU pages and free device memory after preparation."""
    report = prepared.memory_report
    return (RankUsage(report["pages"], report["free_device_bytes"]),)


_CHECKPOINT = Checkpoint(
    alias="llada3.0-live-talker",
    repository="inclusionAI/LLaDA3.0-Live",
    revision="b7a2ee167b7ef057a8708a5daf357c5baaa76d3f",
    architecture="LLaDA3LiveTalkerForConditionalGeneration",
    stored_bytes=_STORED_BYTES,
    device_bytes=_BF16_DEVICE_BYTES,
    online_quantized_device_bytes=MappingProxyType({"mxfp8": _MXFP8_DEVICE_BYTES}),
)

RECIPE = Recipe(
    name="llada3_live_talker",
    served_model_name="LLaDA3.0-Live-Talker",
    prepare=prepare,
    usage=usage,
    # Verified against the inclusionAI/LLaDA3.0-Live@b7a2ee167b7ef057a8708a5daf357c5baaa76d3f
    # model card (`README.md`, which omits standalone Talker sampling hyperparameters) and
    # upstream Talker reference code (`talker/infer_demo.py:93-96` and
    # `talker/modeling_llada3_live_talker.py:822-826`, matching `talker/config.json`:
    # `temperature=0.70`, `top_p=0.90`, `top_k=30`, `repetition_penalty=1.05`).
    sampling_defaults=SamplingDefaults(
        temperature=0.7,
        top_p=0.9,
        top_k=30,
        min_p=0.0,
        repetition_penalty=1.05,
        ranges={
            "temperature": SamplingRange(0.01, 2.0),
            "top_p": SamplingRange(0.01, 1.0),
            "top_k": SamplingRange(-1, 2048),
            "min_p": SamplingRange(0.0, 1.0),
            "repetition_penalty": SamplingRange(1.0, 2.0),
        },
    ),
    checkpoints=(_CHECKPOINT,),
    context=DEFAULT_CONTEXT,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=LLaDA3LiveTalkerParameters(
        max_concurrency=_DEFAULT_MAX_CONCURRENCY,
        max_concurrency_limit=_MAX_CONCURRENCY_LIMIT,
        prefill_chunk=DEFAULT_PREFILL_CHUNK,
    ),
    ranks=_PLAIN_RANKS,
    plain_ranks=_PLAIN_RANKS,
    inspect_replacement=_inspect_replacement,
    shard_names=_shard_names,
)
