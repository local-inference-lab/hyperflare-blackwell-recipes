# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ModelContract v3 declarations, chat frontend syntax, and lossless KV codec encodings for MiniCPM-o 5.5."""

from __future__ import annotations

from functools import partial
import math

from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    AUDIO_CHANNELS,
    AUDIO_MAX_SAMPLES,
    AUDIO_SAMPLE_RATE,
    PAGE_TOKENS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_TOKEN_ID,
    validate_kv_cache_dtype,
)

VOCABULARY = 248_168
VISION = dict(
    features_per_request=VISION_FEATURES_PER_REQUEST,
    max_images=VISION_MAX_IMAGES,
    patches_per_feature=VISION_PATCHES_PER_FEATURE,
    patch_capacities=list(VISION_PATCH_CAPACITIES),
    patch_features=VISION_PATCH_FEATURES,
)

# Exact MiniCPM-o 5.5 audio soft-token framing: 16 kHz mono PCM -> ceil(samples / 160)
# Whisper mel frames (clamped to 3,000) -> (mel - 1) // 2 + 1 stride-2 CNN frames ->
# (cnn - 5) // 5 + 1 AvgPool1d(5, 5) 10 Hz soft tokens (max 300 tokens for 30 s),
# injected at `<|audio_pad|>` (248076, keeping audio placeholders disjoint from
# vision `<unk>` = 248077) inside `<|audio_start|>...<|audio_end|>` using MiniCPM-o's
# audio-turn assistant prefix (`enable_thinking=False`, `use_tts_template=True` ->
# `<think>\n\n</think>\n\n<|tts_bos|>`, terminating on `<|tts_eos|>` or `<|im_end|>`).
_MINICPMO_AUDIO_TOKEN_COUNT = (
    "{%- set mel = ((audio_samples + 159) // 160) if audio_samples > 0 else 0 -%}"
    "{%- set mel = 3000 if mel > 3000 else mel -%}"
    "{%- set cnn = ((mel - 1) // 2 + 1) if mel > 0 else 0 -%}"
    "{%- set n = ((cnn - 5) // 5 + 1) if cnn >= 5 else 0 -%}"
)
MINICPMO_TRANSCRIPTION_TEMPLATE = (
    _MINICPMO_AUDIO_TOKEN_COUNT
    + "<|im_start|>user\n"
    + '{% if language in ("zh", "zh-CN", "zh-TW", "cmn", "Chinese", "chinese") %}'
    + "请仔细听这段音频片段，并将其内容逐字记录。{% if prompt %} 上下文：{{ prompt }}{% endif %}"
    + "{% else %}"
    + "Please listen to the audio snippet carefully and transcribe the content"
    + "{% if language %} in {{ language }}{% endif %}."
    + "{% if prompt %} Context: {{ prompt }}{% endif %}"
    + "{% endif %}\n"
    + "<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|><|im_end|>\n"
    + "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>"
)
MINICPMO_TRANSLATION_TEMPLATE = (
    _MINICPMO_AUDIO_TOKEN_COUNT
    + "<|im_start|>user\n"
    + "Please listen to the audio snippet carefully and translate the speech"
    + "{% if language %} from {{ language }}{% endif %} into English."
    + "{% if prompt %} Context: {{ prompt }}{% endif %}\n"
    + "<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|><|im_end|>\n"
    + "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>"
)


def transcription_frontend() -> dict:
    """Build the MiniCPM-o 5.5 transcription and translation frontend contract."""
    return c.transcription_frontend(
        prompt_template=MINICPMO_TRANSCRIPTION_TEMPLATE,
        translation_prompt_template=MINICPMO_TRANSLATION_TEMPLATE,
        default_max_tokens_per_second=8,
        default_max_tokens_offset=32,
    )


def frontend(*, vision: bool = False, vision_token_id: int = VISION_TOKEN_ID) -> dict:
    """Declare Qwen-coder tool parsing, ``<think>`` reasoning tags, ``system`` prefix boundary, and optional sliced-canvas vision."""
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>", "<|tts_eos|>"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        image_preparation=p.SLICED_CANVAS_IMAGE_PREPARATION if vision else None,
        image_layout=p.SLICED_CANVAS_IMAGE_LAYOUT if vision else None,
        position_dimensions=3 if vision else 0,
        image_tokens=dict(feature_token=int(vision_token_id)) if vision else None,
    )


FRONTEND = frontend()


def checkpoint_encoding(name: str, dtype, shape, *, kv_cache_dtype: str = "fp8"):
    """Lossless Selene KV codec encoding for one contiguous MiniCPM-o continuation or page field."""
    validate_kv_cache_dtype(kv_cache_dtype)
    base = name.removeprefix("cache.")
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        if kv_cache_dtype == "bf16":
            num_bytes = math.prod(tuple(shape))
            if num_bytes > 0 and num_bytes % 2 == 0:
                return c.CodecEncoding.BFLOAT16
        elif tuple(shape) == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int = VOCABULARY,
    audio: bool = False,
    audio_slots: int = 0,
    vision: bool = False,
    image_slots: int = 0,
    vision_token_id: int = VISION_TOKEN_ID,
) -> dict:
    """Build the version-3 serving ModelContract for MiniCPM-o 5.5."""
    vision_active = bool(vision) or image_slots > 0
    if vision_active and image_slots <= 0:
        raise ValueError("MiniCPM-o vision contract requires positive image_slots")
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision_active:
        raise ValueError("MiniCPM-o vision graphs require vision=True and positive image_slots")
    inputs = {
        kind: c.text_inputs(kind)
        for kind in kinds
        if kind not in ("audio_encode", "vision")
    }
    vision_sigs = [s for s in signatures.values() if s.kind == "vision"]
    if vision_active and not vision_sigs:
        raise ValueError("MiniCPM-o vision contract requires at least one vision graph signature")
    if vision_sigs:
        inputs["vision"] = c.vision_inputs(
            {field for s in vision_sigs for field in s.inputs}
        )
    audio_encode_sigs = [s for s in signatures.values() if s.kind == "audio_encode"]
    if audio and not audio_encode_sigs:
        raise ValueError("MiniCPM-o audio contract requires at least one audio_encode graph signature")
    if audio_encode_sigs:
        inputs["audio_encode"] = c.audio_encode_inputs(
            {field for s in audio_encode_sigs for field in s.inputs}
        )
    mixed_contract_inputs(inputs, world_size=1)
    strip_fields = [
        "vision_left",
        "vision_right",
        "language_indices",
    ]
    if not vision_active:
        strip_fields.extend(
            (
                "prefill_positions",
                "vision_token_indices",
                "vision_feature_slot",
            )
        )
    if not audio:
        strip_fields.append("audio_feature_slots")
    for kind, values in inputs.items():
        if kind in ("audio_encode", "vision"):
            continue
        for field in strip_fields:
            values.pop(field, None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=None)
    if vision_active:
        prefill_kinds = (p.PREFILL, p.SCORED_PREFILL, p.MIXED) + (
            (p.TERMINAL_PREFILL,) if hasattr(p, "TERMINAL_PREFILL") else ()
        )
        missing = [
            graph["graph"]
            for graph in graphs
            if graph["kind"] in prefill_kinds
            and not any(value["source"] == p.PROMPT_POSITION for value in graph["inputs"])
        ]
        if missing:
            raise ValueError("three-axis prefill graphs must bind prompt positions: " + ", ".join(missing))
    kv_dtype_name = getattr(pool, "kv_cache_dtype", "fp8")
    encoding = partial(checkpoint_encoding, kv_cache_dtype=kv_dtype_name)
    frontend_contract = frontend(vision=vision_active, vision_token_id=vision_token_id)
    audio_input = None
    if audio:
        frontend_contract["transcription"] = transcription_frontend()
        audio_input = c.audio_input_capacity(
            sample_rate=AUDIO_SAMPLE_RATE,
            channels=AUDIO_CHANNELS,
            max_samples=AUDIO_MAX_SAMPLES,
            feature_slots=audio_slots,
        )
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision={**VISION, "feature_slots": int(image_slots)} if vision_active else None,
        audio_input=audio_input,
        frontend=frontend_contract,
    )
