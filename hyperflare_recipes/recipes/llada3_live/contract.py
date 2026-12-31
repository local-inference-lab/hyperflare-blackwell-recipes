# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios runtime contract, Dense MLA LATENT_576 history regions, and transcription/chat-audio frontend."""

from __future__ import annotations

from collections.abc import Sequence

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    AUDIO_CHANNELS,
    AUDIO_HOP_LENGTH,
    AUDIO_MEL_WINDOW,
    AUDIO_MIN_SAMPLES,
    AUDIO_SAMPLE_RATE,
    AUDIO_TOKENS_PER_100_FRAMES,
    DEFAULT_MAX_AUDIO_CHUNKS,
    LATENT_PAGE_BYTES,
    PAGE_TOKENS,
    audio_max_samples,
    validate_max_audio_chunks,
)

LLADA3_LIVE_LANGUAGES: tuple[str, ...] = ("zh", "en")


def _audio_token_count_prelude(max_chunks: int) -> str:
    max_s = audio_max_samples(max_chunks)
    return (
        f"{{%- set clamped = {max_s} if audio_samples > {max_s} else audio_samples -%}}"
        f"{{%- set mel = (clamped // {AUDIO_HOP_LENGTH}) if clamped >= {AUDIO_MIN_SAMPLES} else 0 -%}}"
        f"{{%- set n = ((mel // {AUDIO_MEL_WINDOW}) * {AUDIO_TOKENS_PER_100_FRAMES}"
        f" + ((mel % {AUDIO_MEL_WINDOW} + 7) // 8)) if mel > 0 else 0 -%}}"
    )


def transcription_prompt_template(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> str:
    """Return the ChatML Jinja prompt template for ``/v1/audio/transcriptions`` and ``input_audio`` splicing."""
    return (
        _audio_token_count_prelude(max_chunks)
        + "<|im_start|>user\n"
        + "<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|>\n"
        + "{% if prompt %}{{ prompt }}{% else %}"
        + "Transcribe the spoken audio verbatim{% if language %} ({{ language }}){% endif %}.{% endif %}"
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def translation_prompt_template(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> str:
    """Return the ChatML Jinja prompt template for ``/v1/audio/translations``."""
    return (
        _audio_token_count_prelude(max_chunks)
        + "<|im_start|>user\n"
        + "<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|>\n"
        + "{% if prompt %}{{ prompt }}{% else %}"
        + "Translate the spoken audio{% if language %} from {{ language }}{% endif %} into English.{% endif %}"
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def transcription_frontend(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> dict:
    """Build the LLaDA3.0-Live ``TranscriptionFrontendContract`` enabling ``/v1/chat/completions`` ``input_audio``."""
    return c.transcription_frontend(
        prompt_template=transcription_prompt_template(max_chunks),
        translation_prompt_template=translation_prompt_template(max_chunks),
        languages=LLADA3_LIVE_LANGUAGES,
        default_language="",
        default_max_tokens_per_second=12,
        default_max_tokens_offset=64,
    )


def frontend_contract(
    *,
    max_audio_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
    rejected_tokens: Sequence[int] = (),
) -> dict:
    """Build the ChatML + ``<think>`` + ``<tool_call>`` + transcription ``FrontendContract``."""
    return c.frontend(
        tools=p.QWEN_CODER,
        reasoning_open="<think>",
        reasoning_close="</think>",
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        rejected_tokens=list(rejected_tokens),
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_end="<|im_end|>",
        ),
        transcription=transcription_frontend(max_audio_chunks),
    )


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV-checkpoint field encoding for Dense MLA ``LATENT_576`` pages and KDA ``FLOAT32_MATRIX_128``."""
    base = name.removeprefix("cache.")
    dims = tuple(shape)
    if str(dtype) == "torch.uint8" and base.endswith((".latent", ".latent_page")):
        if len(dims) == 1 and dims[0] == LATENT_PAGE_BYTES:
            return c.CodecEncoding.LATENT_576
        if len(dims) == 2 and dims[1] == LATENT_PAGE_BYTES and dims[0] > 0:
            return c.CodecEncoding.LATENT_576
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures: dict,
    buffers: dict,
    pool,
    *,
    vocabulary: int,
    audio_slots: int,
    max_audio_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
    rejected_tokens: Sequence[int] = (),
) -> dict:
    """Build the Helios ``PreparedContract`` for single-GPU LLaDA3.0-Live Thinker."""
    validate_max_audio_chunks(max_audio_chunks)
    if type(audio_slots) is not int or audio_slots <= 0:
        raise ValueError("LLaDA3.0-Live contract requires positive audio_slots")
    kinds = {s.kind for s in signatures.values()}
    audio_encode_sigs = [s for s in signatures.values() if s.kind == "audio_encode"]
    if not audio_encode_sigs:
        raise ValueError("LLaDA3.0-Live contract requires an audio_encode graph signature")

    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "audio_encode"}
    inputs["audio_encode"] = c.audio_encode_inputs(
        {field for s in audio_encode_sigs for field in s.inputs}
    )

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_LATENT, replicated=True)
        for name, tensor in pool.pages.items()
    ]
    audio_input = c.audio_input_capacity(
        sample_rate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        max_samples=audio_max_samples(max_audio_chunks),
        feature_slots=audio_slots,
    )
    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=checkpoint_encoding,
        ),
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=pending,
            cursor=None,
            buffers=buffers,
        ),
        audio_input=audio_input,
        frontend=frontend_contract(
            max_audio_chunks=max_audio_chunks,
            rejected_tokens=rejected_tokens,
        ),
        core_parameters=[],
    )
