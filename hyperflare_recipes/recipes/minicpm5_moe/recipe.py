# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable recipe declaration and VRAM cost planning for MiniCPM5-15B-A2.5B."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_linear_bytes,
)
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import ARCHITECTURE, MODEL_ID, PAGE_TOKENS, REVISION

_CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES = any(
    item.name == "online_quantized_device_bytes" for item in fields(Checkpoint)
)

# 28 full-attention layers, each with two 128-channel K/V heads over 128-token pages.
FP8_PAGE_BYTES = 28 * 2 * PAGE_TOKENS * 2 * 128  # 1,835,008
BF16_PAGE_BYTES = FP8_PAGE_BYTES * 2  # 3,670,016
FP8_STATE_ROW_BYTES = FP8_PAGE_BYTES + 4096 + 256  # 1,839,360
BF16_STATE_ROW_BYTES = BF16_PAGE_BYTES + 4096 + 256  # 3,674,368
_GRAPH_BYTES = 2 << 30

# Exact indexed safetensors bytes across all 6 shards of openbmb/MiniCPM5-15B-A2.5B@060a3266.
STORED_BYTES = 30_005_121_920
DEVICE_BYTES = 30_005_121_920
# Online MXFP8 converts 28 attention (qgkv_proj, o_proj), 1 dense MLP, and 27 shared_experts MLPs.
ONLINE_MXFP8_DEVICE_BYTES = 29_190_181_760
NVFP4_EXPERTS_SAVED_BYTES = 27 * (160 * 3 * 2048 * 512 * 2 - (160 * 3 * 2048 * 512 * 9 // 16 + 160 * 8))


@dataclass(frozen=True)
class MiniCPM5MoECheckpoint(Checkpoint):
    """MiniCPM5-MoE checkpoint carrying online NVFP4 expert byte savings."""

    expert_nvfp4_saved_bytes: int = 0


def _online_mxfp8_kwargs(quantized_device_bytes: int) -> dict[str, Any]:
    if not _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        return {}
    return {"online_quantized_device_bytes": MappingProxyType({"all": quantized_device_bytes})}


def _estimate_device_bytes(config) -> int:
    hidden = config.hidden
    vocab = config.vocabulary
    total = vocab * hidden * 2  # embed_tokens
    if not config.tie_word_embeddings:
        total += vocab * hidden * 2  # lm_head
    total += hidden * 2  # final norm

    attn_bytes = (
        2 * config.num_attention_heads * config.head_dim * hidden
        + 2 * config.num_kv_heads * config.head_dim * hidden
        + hidden * config.num_attention_heads * config.head_dim
    ) * 2
    norm_bytes = 2 * hidden * 2
    dense_bytes = 3 * config.intermediate_size * hidden * 2
    sparse_bytes = (
        config.num_experts * hidden * 2  # gate.weight (BF16)
        + config.num_experts * 4  # e_score_correction_bias (FP32)
        + 3 * config.shared_intermediate * hidden * 2  # shared_experts
        + config.num_experts * 3 * config.moe_intermediate * hidden * 2  # routed experts
    )
    for kind in config.mlp_layer_types:
        total += norm_bytes + attn_bytes + (dense_bytes if kind == "dense" else sparse_bytes)
    return total


def _online_mxfp8_device_bytes(config, base_device_bytes: int) -> int | None:
    hidden = config.hidden
    heads = config.num_attention_heads
    kv_heads = config.num_kv_heads
    dim = config.head_dim
    attn_shapes = (
        ((2 * heads + 2 * kv_heads) * dim, hidden),
        (hidden, heads * dim),
    )
    dense_shapes = (
        (2 * config.intermediate_size, hidden),
        (hidden, config.intermediate_size),
    )
    shared_shapes = (
        (2 * config.shared_intermediate, hidden),
        (hidden, config.shared_intermediate),
    )
    if any(r <= 0 or c <= 0 or c % 32 != 0 for r, c in (*attn_shapes, *dense_shapes, *shared_shapes)):
        return None
    dense_layers = sum(1 for k in config.mlp_layer_types if k == "dense")
    sparse_layers = sum(1 for k in config.mlp_layer_types if k == "sparse")
    bf16_total = (
        config.num_layers * sum(r * c * 2 for r, c in attn_shapes)
        + dense_layers * sum(r * c * 2 for r, c in dense_shapes)
        + sparse_layers * sum(r * c * 2 for r, c in shared_shapes)
    )
    mxfp8_total = (
        config.num_layers * sum(mxfp8_linear_bytes(r, c) for r, c in attn_shapes)
        + dense_layers * sum(mxfp8_linear_bytes(r, c) for r, c in dense_shapes)
        + sparse_layers * sum(mxfp8_linear_bytes(r, c) for r, c in shared_shapes)
    )
    saving = bf16_total - mxfp8_total
    if saving <= 0 or bf16_total > base_device_bytes:
        return None
    return base_device_bytes - saving


def _expert_nvfp4_savings(config) -> int:
    padded = (config.moe_intermediate + 127) // 128 * 128
    bf16_layer = config.num_experts * 3 * config.hidden * config.moe_intermediate * 2
    nvfp4_layer = config.num_experts * 3 * config.hidden * padded * 9 // 16 + config.num_experts * 8
    sparse_layers = sum(1 for k in config.mlp_layer_types if k == "sparse")
    return sparse_layers * max(0, bf16_layer - nvfp4_layer)


def _bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    if (costs.state_row_bytes, costs.page_bytes) == (FP8_STATE_ROW_BYTES, FP8_PAGE_BYTES):
        return BF16_STATE_ROW_BYTES, BF16_PAGE_BYTES
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(f"--kv-cache-dtype bf16 requires positive FP8 rank costs for {context.alias}")
    return costs.state_row_bytes + costs.page_bytes, costs.page_bytes * 2


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .config import ModelConfig, kv_page_bytes, state_row_bytes

    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise UsageError(f"MiniCPM5-MoE config.json in {metadata} must be a JSON object")
    if "num_hidden_layers" not in raw and "hidden_size" not in raw:
        return None
    try:
        config = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(f"{metadata / 'config.json'}: {exc}") from exc

    max_pos = config.max_position_embeddings
    effective_context = (min(max_pos, RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"MiniCPM5-MoE max_position_embeddings ({max_pos}) must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context

    page = kv_page_bytes(config, kv_cache_dtype="fp8")
    row = state_row_bytes(config, kv_cache_dtype="fp8")
    graph_bytes = (1 << 30) if replacement.stored_bytes <= (4 << 30) else _GRAPH_BYTES
    ranks = MappingProxyType({1: RankCosts(row, page, graph_bytes)})
    device_bytes = min(replacement.stored_bytes, _estimate_device_bytes(config))
    online_quant_kwargs: dict[str, Any] = {}
    if _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        q_base = _online_mxfp8_device_bytes(config, device_bytes)
        online_quant_kwargs["online_quantized_device_bytes"] = (
            MappingProxyType({"all": q_base}) if q_base is not None else {}
        )
    nvfp4_saved = _expert_nvfp4_savings(config)
    base_kwargs = {f.name: getattr(replacement, f.name) for f in fields(Checkpoint)}
    base_kwargs.update(
        device_bytes=device_bytes,
        draft_bytes=0,
        expansion_bytes=0,
        ranks=ranks,
        plain_ranks=ranks,
        context=context,
        **online_quant_kwargs,
    )
    updated = MiniCPM5MoECheckpoint(**base_kwargs, expert_nvfp4_saved_bytes=nvfp4_saved)
    return None if updated == replacement else updated


@dataclass(frozen=True)
class MiniCPM5MoEParameters(RecipeParameters):
    """Preparation parameters for MiniCPM5-15B-A2.5B checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(inherit_dflash2_draft_body=False)
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="fp8",
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_bf16_rank_costs,
    )
    expert_quantization: str | None = param(
        None,
        flag="--expert-quantization",
        choices=("nvfp4",),
        group="capacity and compression",
        scope=ParameterScope.TARGET_WEIGHT,
        manifest_key="expert_quantization",
        default_label="checkpoint precision",
        help="quantize BF16 routed experts online to NVFP4 W4A16 (18.19 GiB weight reduction on 16 GiB GPUs)",
        status_label=lambda v: f"experts {v.upper()}" if v else None,
    )

    def capacity_relief_options(self, context: ParameterContext) -> list[str]:
        options = super().capacity_relief_options(context)
        if self.expert_quantization is None:
            options.append("--expert-quantization nvfp4")
        return options

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.expert_quantization == "nvfp4":
            saved = getattr(context.checkpoint, "expert_nvfp4_saved_bytes", None)
            delta = NVFP4_EXPERTS_SAVED_BYTES if saved is None else int(saved)
            weights_bytes = max(1, weights_bytes - delta)
        return weights_bytes

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: multi-token speculation is not supported")
        super().validate(context)

    def validate_for_benchmark(self, settings: Any, context: ParameterContext) -> None:
        super().validate_for_benchmark(settings, context)
        if not settings.prefill:
            raise UsageError(
                f"{context.alias}: ignition bench without --prefill requires speculative decoding; pass --prefill"
            )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs: bool = False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("MiniCPM5-15B-A2.5B preparation supports one local GPU")
    selection = plan.benchmark_selection
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    if selection is not None:
        kwargs["parameters"] = replace(kwargs["parameters"], max_concurrency=selection.max_batch)
    config = PreparationConfig(
        **kwargs,
        benchmark_selection=selection,
        sampling_defaults=plan.recipe.sampling_defaults,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_RANKS = MappingProxyType({1: RankCosts(FP8_STATE_ROW_BYTES, FP8_PAGE_BYTES, _GRAPH_BYTES)})

RECIPE = Recipe(
    name="minicpm5_moe",
    served_model_name="MiniCPM5-15B-A2.5B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Sampling defaults verified from the openbmb/MiniCPM5-15B-A2.5B model card:
    # default thinking mode recommends temperature=1.0 (0.7 in alternative/non-thinking presets),
    # top_p=0.95 (0.80 in non-thinking mode), top_k=-1 (disabled in thinking mode),
    # min_p=0.0, presence_penalty=0.0 (0.5..1.5 in non-thinking mode), and
    # repetition_penalty=1.0 (up to 1.05 when suppressing repetition).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.7, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "presence_penalty": SamplingRange(0.0, 1.5),
            "repetition_penalty": SamplingRange(1.0, 1.05),
        },
    ),
    checkpoints=(
        MiniCPM5MoECheckpoint(
            alias="minicpm5-15b-a2.5b",
            repository=MODEL_ID,
            revision=REVISION,
            architecture=ARCHITECTURE,
            stored_bytes=STORED_BYTES,
            device_bytes=DEVICE_BYTES,
            draft_bytes=0,
            expansion_bytes=0,
            **_online_mxfp8_kwargs(ONLINE_MXFP8_DEVICE_BYTES),
            ranks=_RANKS,
            plain_ranks=_RANKS,
            expert_nvfp4_saved_bytes=NVFP4_EXPERTS_SAVED_BYTES,
        ),
    ),
    context=524_288,
    page_tokens=PAGE_TOKENS,
    parameters=MiniCPM5MoEParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=4096,
        speculation=None,
        vision=None,
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=None,
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    benchmark_language_model_only=True,
    speculation_study=False,
    ranks=_RANKS,
    plain_ranks=_RANKS,
)
