# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Structural checkpoint configuration for the MiniCPM-o 5.5 hybrid GDN and MoE backbone."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ignition.preparation.quantization import quantized_layers

MODEL_ID = "openbmb/MiniCPM-o-5_5"
REVISION = "b2edea784972888c43d42ce5c76d97ea5814d4b9"
ARCHITECTURE = "MiniCPMO"
TEXT_PREFIX = "llm.model"
LM_HEAD_PREFIX = "llm.lm_head"
PAGE_TOKENS = 128
DEFAULT_SECTIONS = (11, 11, 10)
KV_CACHE_DTYPES = ("fp8", "bf16")

# 24-layer 1024-dim Whisper-medium audio encoder (`apm.*`) + 2-layer ReLU MLP (`audio_projection_layer.*`).
AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1
AUDIO_MAX_DURATION_S = 30
AUDIO_MAX_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_MAX_DURATION_S
AUDIO_N_FFT = 400
AUDIO_HOP_LENGTH = 160
AUDIO_NUM_MEL_BINS = 80
AUDIO_DYNAMIC_RANGE_DB = 8.0
AUDIO_MEL_FLOOR = 1e-10
AUDIO_MAX_MEL_FRAMES = AUDIO_MAX_SAMPLES // AUDIO_HOP_LENGTH
AUDIO_MAX_CNN_FRAMES = (AUDIO_MAX_MEL_FRAMES - 1) // 2 + 1
AUDIO_POOL_STEP = 5
AUDIO_CHUNK_LENGTH_S = 1.0
AUDIO_ATTENTION_CHUNK_FRAMES = 50
AUDIO_MAX_TOKENS = (AUDIO_MAX_CNN_FRAMES - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1
AUDIO_D_MODEL = 1024
AUDIO_HEADS = 16
AUDIO_FFN_DIM = 4096
AUDIO_LAYERS = 24
AUDIO_START_TOKEN_ID = 248_070
AUDIO_END_TOKEN_ID = 248_071
AUDIO_TOKEN_ID = 248_076
# 367 BF16 `apm.*` parameters (614,432,768 B); projector bytes scale with `text_hidden` (12,591,104 B at 2048).
AUDIO_APM_BYTES = 614_432_768
AUDIO_UPLOAD_BYTES = AUDIO_CHANNELS * AUDIO_MAX_SAMPLES * 4 + 32

# 27-layer 1152-dim SigLIP/NaViT vision encoder (`vpm.*`) + 2x2 window merger + 2x2 downsample MLP (`resampler.*`).
VISION_NUM_CHANNELS = 3
VISION_PATCH_SIZE = 14
VISION_PATCH_FEATURES = VISION_NUM_CHANNELS * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 588
VISION_SPATIAL_MERGE_SIZE = 4
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE  # 16
VISION_SCALE_RESOLUTION = 448
VISION_MAX_SLICE_NUMS = 9
VISION_MAX_VIEWS = 1 + VISION_MAX_SLICE_NUMS  # thumbnail + up to 9 high-res slices
VISION_IMAGE_SIZE = 980
VISION_POSITION_GRID_SIZE = VISION_IMAGE_SIZE // VISION_PATCH_SIZE  # 70
VISION_NUM_POSITIONS = VISION_POSITION_GRID_SIZE * VISION_POSITION_GRID_SIZE  # 4900
VISION_HIDDEN_SIZE = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN_SIZE // VISION_HEADS  # 72
VISION_INTERMEDIATE_SIZE = 4304
VISION_LAYERS = 27
VISION_INSERT_LAYER_ID = 6
VISION_WINDOW_KERNEL_SIZE = (2, 2)
VISION_MERGE_KERNEL_SIZE = (2, 2)
VISION_MERGER_TIMES = 1
VISION_MERGED_HIDDEN_SIZE = VISION_HIDDEN_SIZE * 4  # 4608
VISION_WINDOW_INTERMEDIATE_SIZE = VISION_INTERMEDIATE_SIZE * 4  # 17216
VISION_LAYER_NORM_EPS = 1e-6
VISION_TOKEN_ID = 248_077  # `<unk>` visual placeholder (disjoint from `<|audio_pad|>` = 248076)
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 4096, 8192, 16384)
VISION_MAX_PATCHES = VISION_PATCH_CAPACITIES[-1]
VISION_FEATURES_PER_REQUEST = 8192
VISION_MAX_IMAGES = 64
# 453 BF16 `vpm.*` parameters (1,044,598,624 B); `resampler.mlp.0.*` scales with `text_hidden` (61,373,440 B at 2048).
VISION_VPM_BYTES = 1_044_598_624
VISION_UPLOAD_BYTES = VISION_MAX_PATCHES * VISION_PATCH_FEATURES * 4 + VISION_MAX_PATCHES * 2 * 8 + 28


def vision_resampler_bytes(text_hidden: int) -> int:
    """Return BF16 byte count for ``resampler.mlp.0`` (LayerNorm(4608) -> Linear(4608, 4608) -> GELU -> Linear(4608, H))."""
    m = VISION_MERGED_HIDDEN_SIZE
    return (m + m + m * m + m + text_hidden * m + text_hidden) * 2


def vision_tower_bytes(text_hidden: int = 2048) -> int:
    """Return resident BF16 byte count for ``vpm.*`` plus ``resampler.mlp.0.*``."""
    return VISION_VPM_BYTES + vision_resampler_bytes(text_hidden)


def vision_slot_bytes(text_hidden: int = 2048) -> int:
    """Return BF16 byte count for one per-request vision feature arena slot."""
    return VISION_FEATURES_PER_REQUEST * text_hidden * 2


def matches_supported_vision_contract(
    config: Any,
    *,
    insert_layer_id: Any = VISION_INSERT_LAYER_ID,
    merge_kernel_size: Any = VISION_MERGE_KERNEL_SIZE,
    merger_times: Any = VISION_MERGER_TIMES,
    downsample_mode: Any = "16x",
    drop_vision_last_layer: Any = False,
    mrope_mode: Any = "canvas",
) -> bool:
    """Return whether ``config`` matches the 27-layer 1152-dim MiniCPMV4.7 vision tower contract."""
    if config is None:
        return False
    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    win = get("window_kernel_size", VISION_WINDOW_KERNEL_SIZE)
    merge = merge_kernel_size
    cfg_insert = get("insert_layer_id", insert_layer_id)
    return (
        get("model_type", "minicpmv4_7_vision") == "minicpmv4_7_vision"
        and get("hidden_size") == VISION_HIDDEN_SIZE
        and get("intermediate_size") == VISION_INTERMEDIATE_SIZE
        and get("num_hidden_layers") == VISION_LAYERS
        and get("num_attention_heads") == VISION_HEADS
        and get("num_channels", VISION_NUM_CHANNELS) == VISION_NUM_CHANNELS
        and get("patch_size") == VISION_PATCH_SIZE
        and get("image_size") == VISION_IMAGE_SIZE
        and get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
        and _matches_numeric(get("layer_norm_eps", VISION_LAYER_NORM_EPS), VISION_LAYER_NORM_EPS)
        and isinstance(win, (list, tuple))
        and tuple(win) == VISION_WINDOW_KERNEL_SIZE
        and type(cfg_insert) is int
        and cfg_insert == VISION_INSERT_LAYER_ID
        and type(insert_layer_id) is int
        and insert_layer_id == VISION_INSERT_LAYER_ID
        and isinstance(merge, (list, tuple))
        and tuple(merge) == VISION_MERGE_KERNEL_SIZE
        and type(merger_times) is int
        and merger_times == VISION_MERGER_TIMES
        and downsample_mode == "16x"
        and bool(drop_vision_last_layer) is False
        and mrope_mode == "canvas"
    )


def supports_vision_config(config: ModelConfig) -> bool:
    """Return whether a parsed ``ModelConfig`` carries the supported MiniCPMV4.7 vision tower contract."""
    return bool(
        config.init_vision
        and matches_supported_vision_contract(
            config.vision_config,
            insert_layer_id=config.insert_layer_id,
            merge_kernel_size=config.merge_kernel_size,
            merger_times=config.merger_times,
            downsample_mode=config.downsample_mode,
            drop_vision_last_layer=config.drop_vision_last_layer,
            mrope_mode=config.mrope_mode,
        )
    )


def _matches_numeric(value: Any, expected: float) -> bool:
    return type(value) in (int, float) and float(value) == expected


def audio_projector_bytes(text_hidden: int) -> int:
    """Return BF16 byte count for ``audio_projection_layer`` (Linear(1024, H) -> ReLU -> Linear(H, H))."""
    return (text_hidden * AUDIO_D_MODEL + text_hidden + text_hidden * text_hidden + text_hidden) * 2


def audio_tower_bytes(text_hidden: int = 2048) -> int:
    """Return resident BF16 byte count for ``apm.*`` plus ``audio_projection_layer.*``."""
    return AUDIO_APM_BYTES + audio_projector_bytes(text_hidden)


def audio_token_count(num_samples: int) -> int:
    """Return the exact 10 Hz pooled Whisper soft-token count for a 16 kHz mono clip length."""
    if num_samples <= 0:
        return 0
    mel_frames = min((num_samples + AUDIO_HOP_LENGTH - 1) // AUDIO_HOP_LENGTH, AUDIO_MAX_MEL_FRAMES)
    cnn_frames = (mel_frames - 1) // 2 + 1
    if cnn_frames < AUDIO_POOL_STEP:
        return 0
    return (cnn_frames - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1


def matches_supported_audio_contract(
    config: Any,
    *,
    pool_step: Any = AUDIO_POOL_STEP,
    chunk_length: Any = AUDIO_CHUNK_LENGTH_S,
) -> bool:
    """Return whether ``config`` matches the 24-layer 1024-dim MiniCPM-o Whisper audio tower contract."""
    if config is None:
        return False
    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    encoder_layers = get("encoder_layers", get("num_hidden_layers"))
    return (
        get("model_type", "whisper") == "whisper"
        and get("d_model") == AUDIO_D_MODEL
        and encoder_layers == AUDIO_LAYERS
        and get("num_hidden_layers", encoder_layers) == AUDIO_LAYERS
        and get("encoder_attention_heads") == AUDIO_HEADS
        and get("encoder_ffn_dim") == AUDIO_FFN_DIM
        and get("activation_function", "gelu") == "gelu"
        and get("num_mel_bins", AUDIO_NUM_MEL_BINS) == AUDIO_NUM_MEL_BINS
        and get("max_source_positions", AUDIO_MAX_CNN_FRAMES) == AUDIO_MAX_CNN_FRAMES
        and bool(get("scale_embedding", False)) is False
        and type(pool_step) is int
        and pool_step == AUDIO_POOL_STEP
        and _matches_numeric(chunk_length, AUDIO_CHUNK_LENGTH_S)
    )


def supports_audio_config(config: ModelConfig) -> bool:
    """Return whether a parsed ``ModelConfig`` carries the supported Whisper audio tower contract."""
    return bool(
        config.init_audio
        and matches_supported_audio_contract(
            config.audio_config,
            pool_step=config.audio_pool_step,
            chunk_length=config.audio_chunk_length,
        )
    )

_TEXT_CONFIG_KEYS = (
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "full_attention_interval",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "max_position_embeddings",
    "mlp_only_layers",
    "moe_intermediate_size",
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    "num_attention_heads",
    "num_experts",
    "num_experts_per_tok",
    "num_hidden_layers",
    "num_key_value_heads",
    "output_router_logits",
    "rms_norm_eps",
    "rope_parameters",
    "router_aux_loss_coef",
    "shared_expert_intermediate_size",
    "tie_word_embeddings",
    "use_cache",
    "vocab_size",
)


def validate_kv_cache_dtype(kv_cache_dtype: str) -> str:
    """Validate paged KV storage precision selector for MiniCPM-o 5.5."""
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(
            f"unsupported MiniCPM-o KV cache dtype {kv_cache_dtype!r}; expected one of {KV_CACHE_DTYPES}"
        )
    return kv_cache_dtype


def kv_itemsize(kv_cache_dtype: str) -> int:
    """Return byte width of one stored KV element for ``fp8`` or ``bf16``."""
    return 1 if validate_kv_cache_dtype(kv_cache_dtype) == "fp8" else 2


def rotary_sections(rotary: dict[str, Any]) -> tuple[int, int, int]:
    """Return validated three-axis interleaved rotary frequency-pair section counts."""
    sections = rotary.get("mrope_section", DEFAULT_SECTIONS)
    if not isinstance(sections, (list, tuple)):
        raise ValueError("MiniCPM-o rotary geometry requires three position sections")
    parsed = tuple(sections)
    if len(parsed) != 3 or any(type(size) is not int or size <= 0 for size in parsed):
        raise ValueError("MiniCPM-o rotary geometry requires three positive integer sections")
    return parsed  # type: ignore[return-value]


def rotary_axes(rotary: dict[str, Any], pairs: int):
    """Return per-pair axis indices for three-axis interleaved M-RoPE positions."""
    import torch

    sections = rotary_sections(rotary)
    if sum(sections) != pairs:
        raise ValueError("MiniCPM-o rotary sections must cover every rotated frequency pair")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis : size * 3 : 3] = axis
    return axes


def _parse_quantization(raw: dict[str, Any]) -> dict[str, Any]:
    quant = raw.get("quantization_config")
    if quant is None:
        return {}
    return dict(quantized_layers(raw))


def _resolve_tie_word_embeddings(raw: dict[str, Any], text: dict[str, Any]) -> bool:
    top_tie = raw.get("tie_word_embeddings")
    text_tie = text.get("tie_word_embeddings")
    if top_tie is not None and type(top_tie) is not bool:
        raise ValueError(f"unsupported MiniCPM-o tie_word_embeddings: {top_tie!r}")
    if text_tie is not None and type(text_tie) is not bool:
        raise ValueError(f"unsupported MiniCPM-o tie_word_embeddings: {text_tie!r}")
    if top_tie is not None and text_tie is not None and top_tie != text_tie:
        raise ValueError("conflicting top-level and text_config tie_word_embeddings declarations")
    if text_tie is not None:
        return text_tie
    if top_tie is not None:
        return top_tie
    return False


def extract_text_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized ``Qwen3_5MoeTextConfig`` fields from top-level or nested ``config.json``."""
    nested = raw.get("text_config")
    if isinstance(nested, dict):
        source = nested
        model_type = nested.get("model_type", raw.get("text_model_type"))
    else:
        source = raw
        model_type = raw.get("text_model_type", raw.get("model_type"))
    text = {key: source[key] for key in _TEXT_CONFIG_KEYS if key in source}
    text["model_type"] = model_type
    text["tie_word_embeddings"] = _resolve_tie_word_embeddings(raw, text)
    text.setdefault("attn_output_gate", True)
    return text


def kv_page_bytes(config: ModelConfig, *, kv_cache_dtype: str | None = None) -> int:
    """Physical KV page bytes across all full-attention decoder layers."""
    dtype = config.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
    itemsize = kv_itemsize(dtype)
    full_layers = sum(1 for kind in config.layers if kind == "full_attention")
    return full_layers * 2 * PAGE_TOKENS * config.text["num_key_value_heads"] * config.text["head_dim"] * itemsize


def state_row_bytes(
    config: ModelConfig,
    *,
    kv_cache_dtype: str | None = None,
    rotary_offset: bool = False,
) -> int:
    """256-byte-aligned continuation row bytes matching ``StateLayout.from_specs`` without PyTorch."""
    def align256(value: int) -> int:
        return (value + 255) // 256 * 256

    dtype = config.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
    itemsize = kv_itemsize(dtype)
    conv_bytes = config.gdn_conv_dim * 3 * 2
    recurrent_bytes = config.gdn_value_heads * 128 * 128 * 4
    page_field_bytes = PAGE_TOKENS * config.text["num_key_value_heads"] * config.text["head_dim"] * itemsize

    regions: list[int] = []
    for kind in config.layers:
        if kind == "linear_attention":
            regions.extend((conv_bytes, recurrent_bytes))
    for kind in config.layers:
        if kind == "full_attention":
            regions.extend((page_field_bytes, page_field_bytes))
    regions.extend((config.hidden * 2, 8))
    if rotary_offset:
        regions.append(8)

    offset = 0
    for nbytes in regions:
        offset = align256(offset) + nbytes
    return align256(offset)


@dataclass(frozen=True)
class ModelConfig:
    text: dict[str, Any]
    quantization: dict[str, Any]
    kv_cache_dtype: str = "fp8"
    audio_config: dict[str, Any] | None = None
    init_audio: bool = False
    audio_pool_step: int = AUDIO_POOL_STEP
    audio_chunk_length: float = AUDIO_CHUNK_LENGTH_S
    audio_token_id: int = AUDIO_TOKEN_ID
    vision_config: dict[str, Any] | None = None
    init_vision: bool = False
    insert_layer_id: int = VISION_INSERT_LAYER_ID
    merge_kernel_size: tuple[int, int] = VISION_MERGE_KERNEL_SIZE
    merger_times: int = VISION_MERGER_TIMES
    downsample_mode: str = "16x"
    drop_vision_last_layer: bool = False
    mrope_mode: str = "canvas"
    vision_token_id: int = VISION_TOKEN_ID

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, kv_cache_dtype: str = "fp8") -> ModelConfig:
        """Validate structural language-backbone configuration from parsed ``config.json``."""
        validate_kv_cache_dtype(kv_cache_dtype)
        if not isinstance(raw, dict):
            raise ValueError("MiniCPM-o configuration must be a JSON object")
        if raw.get("architectures") != [ARCHITECTURE]:
            raise ValueError(f"MiniCPM-o preparation requires architectures={[ARCHITECTURE]!r}")
        text = extract_text_config(raw)
        required = {
            "model_type": "qwen3_5_moe_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "head_dim": 256,
        }
        for name, expected in required.items():
            if text.get(name) != expected:
                raise ValueError(f"unsupported MiniCPM-o {name}: {text.get(name)!r} (expected {expected!r})")

        positive_ints = (
            "hidden_size",
            "vocab_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "max_position_embeddings",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
        for name in positive_ints:
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"MiniCPM-o requires a positive integer {name}")

        if text["hidden_size"] % 32 != 0:
            raise ValueError("MiniCPM-o hidden_size must be a multiple of 32")
        num_experts = text["num_experts"]
        top_k = text["num_experts_per_tok"]
        if num_experts > 1024 or (num_experts & (num_experts - 1)) != 0:
            raise ValueError(f"MiniCPM-o num_experts must be a power of two <= 1024, got {num_experts}")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"MiniCPM-o num_experts_per_tok ({top_k}) must lie in [1, {num_experts}]")
        if text["moe_intermediate_size"] % 16 != 0:
            raise ValueError("MiniCPM-o moe_intermediate_size must be a multiple of 16")
        if text["shared_expert_intermediate_size"] % 32 != 0:
            raise ValueError("MiniCPM-o shared_expert_intermediate_size must be a multiple of 32")
        if text.get("mlp_only_layers", []):
            raise ValueError("MiniCPM-o preparation requires sparse MoE across all decoder layers")

        layers = text.get("layer_types", ())
        if (
            not isinstance(layers, (list, tuple))
            or len(layers) != text["num_hidden_layers"]
            or any(kind not in ("linear_attention", "full_attention") for kind in layers)
        ):
            raise ValueError("MiniCPM-o layer_types must classify every layer as linear_attention or full_attention")
        if (
            text["num_attention_heads"] % text["num_key_value_heads"] != 0
            or text["linear_num_value_heads"] % text["linear_num_key_heads"] != 0
        ):
            raise ValueError("MiniCPM-o query and value head counts must divide their key head counts")
        if text["linear_num_value_heads"] // text["linear_num_key_heads"] not in (1, 2, 3):
            raise ValueError("unsupported MiniCPM-o linear_num_value_heads/linear_num_key_heads ratio")

        rope = text.get("rope_parameters", {})
        if not isinstance(rope, dict) or rope.get("rope_type") != "default" or rope.get("partial_rotary_factor") != 0.25:
            raise ValueError("MiniCPM-o preparation requires default partial rotary embeddings (factor 0.25)")
        if not 0 < float(rope.get("rope_theta", 0)) or not 0 < float(text.get("rms_norm_eps", 0)):
            raise ValueError("MiniCPM-o rotary theta and normalization epsilon must be positive")

        raw_audio = raw.get("audio_config")
        if raw_audio is not None and not isinstance(raw_audio, dict):
            raise ValueError("MiniCPM-o audio_config must be a JSON object when present")
        audio_config = dict(raw_audio) if isinstance(raw_audio, dict) else None
        raw_init_audio = raw.get("init_audio", audio_config is not None)
        if type(raw_init_audio) is not bool:
            raise ValueError(f"MiniCPM-o init_audio must be a boolean, got {raw_init_audio!r}")
        pool_step = raw.get("audio_pool_step", AUDIO_POOL_STEP)
        if type(pool_step) is not int or pool_step <= 0:
            raise ValueError(f"MiniCPM-o audio_pool_step must be a positive integer, got {pool_step!r}")
        chunk_length = raw.get("audio_chunk_length", AUDIO_CHUNK_LENGTH_S)
        if type(chunk_length) not in (int, float) or float(chunk_length) <= 0:
            raise ValueError(f"MiniCPM-o audio_chunk_length must be positive, got {chunk_length!r}")
        raw_audio_tok = raw.get("audio_token_id", AUDIO_TOKEN_ID)
        if type(raw_audio_tok) is not int or raw_audio_tok < 0:
            raise ValueError(f"MiniCPM-o audio_token_id must be a non-negative integer, got {raw_audio_tok!r}")
        if ("audio_token_id" in raw or (audio_config is not None and raw_init_audio)) and raw_audio_tok >= text["vocab_size"]:
            raise ValueError(
                f"MiniCPM-o audio_token_id ({raw_audio_tok}) must lie below vocab_size ({text['vocab_size']})"
            )

        raw_vision = raw.get("vision_config")
        if raw_vision is not None and not isinstance(raw_vision, dict):
            raise ValueError("MiniCPM-o vision_config must be a JSON object when present")
        vision_config = dict(raw_vision) if isinstance(raw_vision, dict) else None
        raw_init_vision = raw.get("init_vision", vision_config is not None)
        if type(raw_init_vision) is not bool:
            raise ValueError(f"MiniCPM-o init_vision must be a boolean, got {raw_init_vision!r}")
        insert_layer_id = raw.get(
            "insert_layer_id",
            vision_config.get("insert_layer_id", VISION_INSERT_LAYER_ID) if vision_config is not None else VISION_INSERT_LAYER_ID,
        )
        if type(insert_layer_id) is not int:
            raise ValueError(f"MiniCPM-o insert_layer_id must be an integer, got {insert_layer_id!r}")
        raw_merge = raw.get("merge_kernel_size", VISION_MERGE_KERNEL_SIZE)
        if (
            not isinstance(raw_merge, (list, tuple))
            or len(raw_merge) != 2
            or any(type(v) is not int or v <= 0 for v in raw_merge)
        ):
            raise ValueError(f"MiniCPM-o merge_kernel_size must be a 2-tuple of positive ints, got {raw_merge!r}")
        merger_times = raw.get("merger_times", VISION_MERGER_TIMES)
        if type(merger_times) is not int or merger_times <= 0:
            raise ValueError(f"MiniCPM-o merger_times must be a positive integer, got {merger_times!r}")
        downsample_mode = raw.get("downsample_mode", "16x")
        if not isinstance(downsample_mode, str) or not downsample_mode:
            raise ValueError(f"MiniCPM-o downsample_mode must be a non-empty string, got {downsample_mode!r}")
        drop_vision_last = raw.get("drop_vision_last_layer", False)
        if type(drop_vision_last) is not bool:
            raise ValueError(f"MiniCPM-o drop_vision_last_layer must be a boolean, got {drop_vision_last!r}")
        mrope_mode = raw.get("mrope_mode", "canvas")
        if not isinstance(mrope_mode, str) or not mrope_mode:
            raise ValueError(f"MiniCPM-o mrope_mode must be a non-empty string, got {mrope_mode!r}")
        raw_vision_tok = raw.get("vision_token_id", VISION_TOKEN_ID)
        if type(raw_vision_tok) is not int or raw_vision_tok < 0:
            raise ValueError(f"MiniCPM-o vision_token_id must be a non-negative integer, got {raw_vision_tok!r}")
        if ("vision_token_id" in raw or (vision_config is not None and raw_init_vision)) and raw_vision_tok >= text["vocab_size"]:
            raise ValueError(
                f"MiniCPM-o vision_token_id ({raw_vision_tok}) must lie below vocab_size ({text['vocab_size']})"
            )

        return cls(
            text=text,
            quantization=_parse_quantization(raw),
            kv_cache_dtype=kv_cache_dtype,
            audio_config=audio_config,
            init_audio=raw_init_audio,
            audio_pool_step=pool_step,
            audio_chunk_length=float(chunk_length),
            audio_token_id=raw_audio_tok,
            vision_config=vision_config,
            init_vision=raw_init_vision,
            insert_layer_id=insert_layer_id,
            merge_kernel_size=(int(raw_merge[0]), int(raw_merge[1])),
            merger_times=merger_times,
            downsample_mode=downsample_mode,
            drop_vision_last_layer=drop_vision_last,
            mrope_mode=mrope_mode,
            vision_token_id=raw_vision_tok,
        )

    @classmethod
    def load(cls, snapshot: Path | str, *, kv_cache_dtype: str = "fp8") -> ModelConfig:
        """Load and validate structural configuration from a checkpoint snapshot directory."""
        raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw, kv_cache_dtype=kv_cache_dtype)

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.text["layer_types"])

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocabulary(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def num_experts(self) -> int:
        return int(self.text["num_experts"])

    @property
    def top_k(self) -> int:
        return int(self.text["num_experts_per_tok"])

    @property
    def moe_intermediate(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def shared_intermediate(self) -> int:
        return int(self.text["shared_expert_intermediate_size"])

    @property
    def gdn_key_heads(self) -> int:
        return int(self.text["linear_num_key_heads"])

    @property
    def gdn_value_heads(self) -> int:
        return int(self.text["linear_num_value_heads"])

    @property
    def gdn_conv_dim(self) -> int:
        return (2 * self.gdn_key_heads + self.gdn_value_heads) * 128

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_value_heads * 128

    @property
    def tie_word_embeddings(self) -> bool:
        return bool(self.text.get("tie_word_embeddings", False))

    @property
    def pack_gdn_inputs(self) -> bool:
        from ignition.preparation.quantization import linear_format

        names = tuple(
            f"{TEXT_PREFIX}.layers.{index}.linear_attn.in_proj_{part}"
            for index, kind in enumerate(self.layers)
            if kind == "linear_attention"
            for part in ("qkv", "z", "b", "a")
        )
        return bool(names) and all(
            name in self.quantization and linear_format(self.quantization, name) == "mxfp8"
            for name in names
        )
