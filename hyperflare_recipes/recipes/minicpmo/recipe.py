# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable recipe declaration and VRAM cost planning for MiniCPM-o 5.5."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_linear_bytes,
)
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
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import (
    AUDIO_MAX_TOKENS,
    AUDIO_UPLOAD_BYTES,
    PAGE_TOKENS,
    VISION_UPLOAD_BYTES,
    audio_tower_bytes,
    vision_slot_bytes,
    vision_tower_bytes,
)

_CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES = any(
    item.name == "online_quantized_device_bytes" for item in fields(Checkpoint)
)


@dataclass(frozen=True)
class MiniCPMOCheckpoint(Checkpoint):
    """MiniCPM-o checkpoint carrying ``audio_hidden`` and online NVFP4 expert byte savings."""

    audio_hidden: int | None = None
    expert_nvfp4_saved_bytes: int = 0


def _checkpoint_audio_hidden(checkpoint: Any) -> int | None:
    return getattr(checkpoint, "audio_hidden", None) if checkpoint is not None else None


def _audio_supported(context: ParameterContext | None) -> bool:
    if context is None or context.checkpoint is None:
        return True
    return _checkpoint_audio_hidden(context.checkpoint) is not None


def _vision_supported(context: ParameterContext | None) -> bool:
    if context is None or context.checkpoint is None or not context.checkpoint.ranks:
        return True
    return any(cost.vision_bytes > 0 for cost in context.checkpoint.ranks.values())

MODEL_ID = "openbmb/MiniCPM-o-5_5"
REVISION = "b2edea784972888c43d42ce5c76d97ea5814d4b9"
ARCHITECTURE = "MiniCPMO"

# Ten full-attention layers, each with two 256-channel K/V heads over 128-token pages.
FP8_PAGE_BYTES = 10 * 2 * PAGE_TOKENS * 2 * 256  # 1,310,720
BF16_PAGE_BYTES = FP8_PAGE_BYTES * 2  # 2,621,440
# Thirty GDN layers (8192x3 BF16 conv + 32x128x128 FP32 recurrent) + 20 KV page planes + tail.
FP8_STATE_ROW_BYTES = 65_704_192
BF16_STATE_ROW_BYTES = 67_014_912
FP8_IMAGE_STATE_ROW_BYTES = FP8_STATE_ROW_BYTES + 256  # 65,704,448
BF16_IMAGE_STATE_ROW_BYTES = BF16_STATE_ROW_BYTES + 256  # 67,015,168
VISION_TOWER_BYTES = vision_tower_bytes(2048)  # 1,105,972,064
VISION_BYTES = VISION_TOWER_BYTES + VISION_UPLOAD_BYTES  # 1,144,769,404
VISION_SLOT_BYTES = vision_slot_bytes(2048)  # 33,554,432
_GRAPH_BYTES = 4 << 30

# Indexed safetensors bytes across all 16 shards and resident llm.* language-backbone bytes.
STORED_BYTES = 71_889_658_276
LLM_DEVICE_BYTES = 69_319_976_192
ONLINE_MXFP8_DEVICE_BYTES = 67_999_139_072
NVFP4_EXPERTS_SAVED_BYTES = 40 * (256 * 3 * 2048 * 512 * 2 - (256 * 3 * 2048 * 512 * 9 // 16 + 256 * 8))


def _expert_nvfp4_savings(config) -> int:
    """Device bytes saved by online quantization of BF16 routed experts to NVFP4 W4A16."""
    padded = (config.moe_intermediate + 127) // 128 * 128
    bf16_layer = config.num_experts * 3 * config.hidden * config.moe_intermediate * 2
    nvfp4_layer = config.num_experts * 3 * config.hidden * padded * 9 // 16 + config.num_experts * 8
    return len(config.layers) * max(0, bf16_layer - nvfp4_layer)


def _online_mxfp8_kwargs(quantized_device_bytes: int) -> dict[str, Any]:
    if not _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        return {}
    return {"online_quantized_device_bytes": MappingProxyType({"all": quantized_device_bytes})}


def _online_mxfp8_device_bytes(config, base_device_bytes: int) -> int | None:
    """Resident language-model device bytes after online MXFP8 conversion of dense and shared-expert linears."""
    if config.quantization:
        return None
    hidden = config.hidden
    shared_inter = config.shared_intermediate
    attn_heads = config.text["num_attention_heads"]
    kv_heads = config.text["num_key_value_heads"]
    head_dim = config.text["head_dim"]
    k_heads = config.gdn_key_heads
    v_heads = config.gdn_value_heads

    full_shapes = (
        ((2 * attn_heads + 2 * kv_heads) * head_dim, hidden),
        (hidden, attn_heads * head_dim),
        (2 * shared_inter, hidden),
        (hidden, shared_inter),
    )
    linear_shapes = (
        ((2 * k_heads + 2 * v_heads) * 128, hidden),
        (2 * v_heads, hidden),
        (hidden, v_heads * 128),
        (2 * shared_inter, hidden),
        (hidden, shared_inter),
    )
    if any(rows <= 0 or cols <= 0 or cols % 32 != 0 for rows, cols in (*full_shapes, *linear_shapes)):
        return None
    full_layers = sum(1 for kind in config.layers if kind == "full_attention")
    linear_layers = sum(1 for kind in config.layers if kind == "linear_attention")
    bf16_linear = (
        full_layers * sum(rows * cols * 2 for rows, cols in full_shapes)
        + linear_layers * sum(rows * cols * 2 for rows, cols in linear_shapes)
    )
    mxfp8_linear = (
        full_layers * sum(mxfp8_linear_bytes(rows, cols) for rows, cols in full_shapes)
        + linear_layers * sum(mxfp8_linear_bytes(rows, cols) for rows, cols in linear_shapes)
    )
    saving = bf16_linear - mxfp8_linear
    if saving <= 0 or bf16_linear > base_device_bytes:
        return None
    return base_device_bytes - saving


def _minicpmo_bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Map FP8 KV rank costs to exact 128-token BF16 KV state-row and page costs."""
    if (costs.state_row_bytes, costs.page_bytes) == (FP8_STATE_ROW_BYTES, FP8_PAGE_BYTES):
        return BF16_STATE_ROW_BYTES, BF16_PAGE_BYTES
    if (costs.state_row_bytes, costs.page_bytes) == (FP8_IMAGE_STATE_ROW_BYTES, FP8_PAGE_BYTES):
        return BF16_IMAGE_STATE_ROW_BYTES, BF16_PAGE_BYTES
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype bf16 requires positive FP8 rank costs for {context.alias}"
        )
    # Every 128-token FP8 KV plane is 256-byte-aligned; doubling KV width adds one FP8 page per continuation row.
    return costs.state_row_bytes + costs.page_bytes, costs.page_bytes * 2


def _estimate_llm_device_bytes(config) -> int:
    """Exact BF16 parameter byte count for a MiniCPM-o Qwen3.5-MoE language backbone."""
    hidden = config.hidden
    vocab = config.vocabulary
    experts = config.num_experts
    moe_inter = config.moe_intermediate
    shared_inter = config.shared_intermediate
    attn_heads = config.text["num_attention_heads"]
    kv_heads = config.text["num_key_value_heads"]
    head_dim = config.text["head_dim"]
    k_heads = config.gdn_key_heads
    v_heads = config.gdn_value_heads
    conv_dim = config.gdn_conv_dim

    total_bytes = vocab * hidden * 2  # embed_tokens.weight (BF16)
    if not config.tie_word_embeddings:
        total_bytes += vocab * hidden * 2  # lm_head.weight (BF16)
    total_bytes += hidden * 2  # final norm.weight (BF16)

    moe_bytes = (
        experts * hidden * 2  # gate.weight
        + 1 * hidden * 2  # shared_expert_gate.weight
        + (2 * shared_inter * hidden + hidden * shared_inter) * 2  # shared_expert
        + experts * (2 * moe_inter * hidden + hidden * moe_inter) * 2  # experts
    )
    full_attn_bytes = (
        (2 * attn_heads * head_dim * hidden + 2 * kv_heads * head_dim * hidden + hidden * attn_heads * head_dim) * 2
        + 2 * head_dim * 2  # q_norm + k_norm
    )
    gdn_attn_bytes = (
        (conv_dim * hidden + v_heads * 128 * hidden + 2 * v_heads * hidden + hidden * v_heads * 128) * 2
        + conv_dim * 4 * 2  # conv1d.weight (BF16)
        + v_heads * 2  # dt_bias (BF16)
        + v_heads * 2  # A_log (BF16)
        + 128 * 2  # norm.weight (BF16)
    )
    layer_norm_bytes = 2 * hidden * 2  # input_layernorm + post_attention_layernorm

    for kind in config.layers:
        attn_bytes = full_attn_bytes if kind == "full_attention" else gdn_attn_bytes
        total_bytes += layer_norm_bytes + attn_bytes + moe_bytes
    return total_bytes


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate local or unpinned MiniCPMO metadata and derive geometry-exact RankCosts."""
    from .config import (
        ModelConfig,
        extract_text_config,
        kv_page_bytes,
        state_row_bytes,
        supports_audio_config,
        supports_vision_config,
    )

    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise UsageError(f"MiniCPM-o config.json in {metadata} must be a JSON object")
    extracted = extract_text_config(raw)
    if "num_hidden_layers" not in extracted and "hidden_size" not in extracted:
        return None  # Minimal discovery fixtures defer full structural validation to preparation.
    try:
        config = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(f"{metadata / 'config.json'}: {exc}") from exc

    max_pos = config.text["max_position_embeddings"]
    effective_context = (min(max_pos, RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"MiniCPM-o max_position_embeddings ({max_pos}) must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context

    page = kv_page_bytes(config, kv_cache_dtype="fp8")
    row = state_row_bytes(config, kv_cache_dtype="fp8", rotary_offset=False)
    graph_bytes = (1 << 30) if replacement.stored_bytes <= (4 << 30) else _GRAPH_BYTES
    has_vision = supports_vision_config(config)
    rank_cost = (
        RankCosts(
            row,
            page,
            graph_bytes,
            vision_bytes=vision_tower_bytes(config.hidden) + VISION_UPLOAD_BYTES,
            vision_slot_bytes=vision_slot_bytes(config.hidden),
            image_state_row_bytes=state_row_bytes(config, kv_cache_dtype="fp8", rotary_offset=True),
        )
        if has_vision
        else RankCosts(row, page, graph_bytes)
    )
    ranks = MappingProxyType({1: rank_cost})

    estimated_llm = _estimate_llm_device_bytes(config)
    device_bytes = min(replacement.stored_bytes, estimated_llm) if not config.quantization else replacement.stored_bytes
    online_quant_kwargs: dict[str, Any] = {}
    if _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        quantized_base = _online_mxfp8_device_bytes(config, device_bytes)
        online_quant_kwargs["online_quantized_device_bytes"] = (
            MappingProxyType({"all": quantized_base}) if quantized_base is not None else {}
        )
    audio_hidden = config.hidden if supports_audio_config(config) else None
    nvfp4_saved = _expert_nvfp4_savings(config) if not config.quantization else 0
    if isinstance(replacement, MiniCPMOCheckpoint):
        updated = replace(
            replacement,
            device_bytes=device_bytes,
            draft_bytes=0,
            expansion_bytes=0,
            ranks=ranks,
            plain_ranks=ranks,
            context=context,
            audio_hidden=audio_hidden,
            expert_nvfp4_saved_bytes=nvfp4_saved,
            **online_quant_kwargs,
        )
    else:
        base_kwargs = {f.name: getattr(replacement, f.name) for f in fields(Checkpoint)}
        base_kwargs.update(
            device_bytes=device_bytes,
            draft_bytes=0,
            expansion_bytes=0,
            ranks=ranks,
            plain_ranks=ranks,
            context=context,
            audio_hidden=audio_hidden,
            expert_nvfp4_saved_bytes=nvfp4_saved,
            **online_quant_kwargs,
        )
        updated = MiniCPMOCheckpoint(**base_kwargs)
    return None if updated == replacement else updated


@dataclass(frozen=True)
class MiniCPMOAudioParameters(ParameterGroup):
    """Preparation control for the MiniCPM-o 5.5 Whisper-medium audio encoder."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        True,
        negated_flag="--no-audio",
        manifest_key="audio_encoder",
        dict_key="audio_encoder",
        scope=ParameterScope.COMBINE,
        default_label="enabled",
        help="omit the MiniCPM-o 5.5 Whisper audio encoder and transcription endpoints",
        status_label=lambda v: "no audio" if not v else None,
    )

    def capacity_relief_options(self, context: ParameterContext) -> list[str]:
        if self.enabled and _audio_supported(context):
            return ["--no-audio"]
        return []

    def status_parts(self, context: ParameterContext) -> list[str]:
        if not _audio_supported(context):
            return []
        return super().status_parts(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not _audio_supported(context):
            return []
        return super().reproduction_args(context)

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        if not self.enabled:
            return costs
        hidden = _checkpoint_audio_hidden(context.checkpoint)
        if hidden is None:
            return costs
        max_concurrency = context.root.max_concurrency if context.root is not None else 4
        slots = request_capacity(max_concurrency)
        extra = audio_tower_bytes(hidden) + AUDIO_UPLOAD_BYTES + slots * AUDIO_MAX_TOKENS * hidden * 2
        return replace(costs, graph_bytes=costs.graph_bytes + extra)


@dataclass(frozen=True)
class MiniCPMOParameters(RecipeParameters):
    """Preparation parameters for MiniCPM-o 5.5 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(inherit_dflash2_draft_body=False)
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="fp8",
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_minicpmo_bf16_rank_costs,
    )
    expert_quantization: str | None = param(
        None,
        flag="--expert-quantization",
        choices=("nvfp4",),
        group="capacity and compression",
        scope=ParameterScope.TARGET_WEIGHT,
        manifest_key="expert_quantization",
        default_label="checkpoint precision",
        help="quantize BF16 routed experts online to NVFP4 W4A16 (43.12 GiB weight reduction on 32 GiB GPUs)",
        status_label=lambda v: f"experts {v.upper()}" if v else None,
    )
    audio: MiniCPMOAudioParameters = MiniCPMOAudioParameters()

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

    def _for_context(self, context: ParameterContext | None) -> MiniCPMOParameters:
        updated = self
        if updated.audio.enabled and not _audio_supported(context):
            updated = replace(updated, audio=replace(updated.audio, enabled=False))
        if (
            updated.vision is not None
            and not updated.vision.language_model_only
            and not _vision_supported(context)
        ):
            updated = replace(
                updated,
                vision=replace(updated.vision, language_model_only=True, image_concurrency=None),
            )
        return updated

    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> MiniCPMOParameters:
        resolved = super().resolve(args, configuration, alias, context)
        if resolved.audio.enabled and not _audio_supported(context):
            resolved = replace(resolved, audio=replace(resolved.audio, enabled=False))
        if (
            resolved.vision is not None
            and not resolved.vision.language_model_only
            and not _vision_supported(context)
            and "--image-concurrency" not in context.explicit_flags
        ):
            resolved = replace(
                resolved,
                vision=replace(resolved.vision, language_model_only=True, image_concurrency=None),
            )
        return resolved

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

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        return super(MiniCPMOParameters, self._for_context(context)).manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        return super(MiniCPMOParameters, self._for_context(context)).reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        return super(MiniCPMOParameters, self._for_context(context)).to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        return super(MiniCPMOParameters, self._for_context(context)).status_parts(context)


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
        raise ValueError("MiniCPM-o 5.5 preparation supports one local GPU")
    selection = plan.benchmark_selection
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    if selection is not None:
        params = kwargs["parameters"]
        kwargs["parameters"] = replace(
            params,
            max_concurrency=selection.max_batch,
            audio=replace(params.audio, enabled=False),
            vision=(
                None
                if params.vision is None
                else replace(params.vision, language_model_only=True, image_concurrency=None)
            ),
        )
    else:
        params = kwargs["parameters"]
        if not _audio_supported(plan.parameter_context) and params.audio.enabled:
            params = replace(params, audio=replace(params.audio, enabled=False))
        if (
            params.vision is not None
            and not params.vision.language_model_only
            and not _vision_supported(plan.parameter_context)
        ):
            params = replace(
                params,
                vision=replace(params.vision, language_model_only=True, image_concurrency=None),
            )
        kwargs["parameters"] = params
    config = PreparationConfig(
        **kwargs,
        benchmark_selection=selection,
        sampling_defaults=plan.recipe.sampling_defaults,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_RANKS = MappingProxyType(
    {
        1: RankCosts(
            FP8_STATE_ROW_BYTES,
            FP8_PAGE_BYTES,
            _GRAPH_BYTES,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=FP8_IMAGE_STATE_ROW_BYTES,
        )
    }
)

RECIPE = Recipe(
    name="minicpmo",
    served_model_name="MiniCPM-o-5_5",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Turn-based sampling recommendations linked from the openbmb/MiniCPM-o-5_5 model card
    # (https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md and vllm.md):
    # default chat uses temperature=0.7 (0.1 for speech reconstruction, 0.3 for audio understanding,
    # up to 1.0 for general generation), top_p=0.8 (0.95 in vLLM examples), top_k=100, and
    # repetition_penalty=1.02 (1.0..1.05 across OpenBMB turn-based presets).
    sampling_defaults=SamplingDefaults(
        temperature=0.7,
        top_p=0.8,
        top_k=100,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.02,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.1, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "top_k": SamplingRange(20, 100),
            "repetition_penalty": SamplingRange(1.0, 1.05),
        },
    ),
    checkpoints=(
        MiniCPMOCheckpoint(
            alias="minicpm-o-5.5",
            repository=MODEL_ID,
            revision=REVISION,
            architecture=ARCHITECTURE,
            stored_bytes=STORED_BYTES,
            device_bytes=LLM_DEVICE_BYTES,
            draft_bytes=0,
            expansion_bytes=0,
            **_online_mxfp8_kwargs(ONLINE_MXFP8_DEVICE_BYTES),
            ranks=_RANKS,
            plain_ranks=_RANKS,
            audio_hidden=2048,
            expert_nvfp4_saved_bytes=NVFP4_EXPERTS_SAVED_BYTES,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=MiniCPMOParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=4096,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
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
