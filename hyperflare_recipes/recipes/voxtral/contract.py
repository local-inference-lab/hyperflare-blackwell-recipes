# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Voxtral serving contract (AUDIO_ENCODE + transcription/translation + Mistral v7 text chat)."""

from __future__ import annotations

from functools import partial
import math

import torch

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import (
    AUDIO_CHANNELS,
    AUDIO_CHUNK_SAMPLES,
    AUDIO_SAMPLE_RATE,
    AUDIO_TOKENS_PER_CHUNK,
    DEFAULT_MAX_AUDIO_CHUNKS,
    PAGE_TOKENS,
    audio_max_samples,
    validate_max_audio_chunks,
)
from .pool import resolve_kv_dtype

FRONTEND = dict(
    tools=None,
    reasoning=None,
    assistant_marker="[/INST]",
    message_end_markers=["</s>"],
    prefix_boundary=None,
    position_dimensions=0,
    rejected_tokens=[],
    image_preparation=None,
    image_layout=None,
    image_tokens=None,
)


VOXTRAL_LANGUAGES: tuple[str, ...] = ("en", "fr", "de", "es", "it", "pt", "nl", "hi")


def _audio_token_count_prelude(max_chunks: int) -> str:
    limit = validate_max_audio_chunks(max_chunks)
    return (
        f"{{%- set chunks = ((audio_samples - 1) // {AUDIO_CHUNK_SAMPLES}) + 1 if audio_samples > 0 else 0 -%}}"
        f"{{%- set chunks = {limit} if chunks > {limit} else chunks -%}}"
        f"{{%- set n = chunks * {AUDIO_TOKENS_PER_CHUNK} -%}}"
    )


def transcription_prompt_template(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> str:
    """Return the Jinja prompt template for ``/v1/audio/transcriptions``.

    Uses Voxtral's native ``[TRANSCRIBE]`` mode (``<s>[INST][BEGIN_AUDIO][AUDIO]*n[/INST][lang:XX][TRANSCRIBE]``)
    by default, and switches to audio-instruct transcription when a caller supplies
    an explicit ``prompt`` hint.
    """
    return (
        _audio_token_count_prelude(max_chunks)
        + "{%- if prompt -%}"
        + "<s>[INST][BEGIN_AUDIO]{{ '[AUDIO]' * n }}"
        + "Transcribe this audio{% if language %} in {{ language }}{% endif %}. Context: {{ prompt }}[/INST]"
        + "{%- else -%}"
        + "<s>[INST][BEGIN_AUDIO]{{ '[AUDIO]' * n }}[/INST]"
        + "{% if language %}lang:{{ language }}{% endif %}[TRANSCRIBE]"
        + "{%- endif -%}"
    )


def translation_prompt_template(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> str:
    """Return the Jinja prompt template for ``/v1/audio/translations``.

    Uses Voxtral audio-instruct mode: defaults to translating into English, or
    follows an explicit caller ``prompt`` (for example, targeting another language).
    """
    return (
        _audio_token_count_prelude(max_chunks)
        + "<s>[INST][BEGIN_AUDIO]{{ '[AUDIO]' * n }}"
        + "{% if prompt %}{{ prompt }}{% else %}"
        + "Translate this audio{% if language %} from {{ language }}{% endif %} to English.{% endif %}[/INST]"
    )


def transcription_frontend(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> dict:
    """Build the Voxtral TranscriptionFrontendContract parameterized by ``max_chunks``."""
    return c.transcription_frontend(
        prompt_template=transcription_prompt_template(max_chunks),
        translation_prompt_template=translation_prompt_template(max_chunks),
        languages=VOXTRAL_LANGUAGES,
        default_language="",
        default_max_tokens_per_second=8,
        default_max_tokens_offset=32,
    )


def checkpoint_encoding(name, dtype, shape, *, kv_dtype: torch.dtype | str = torch.float8_e4m3fn):
    """Lossless KV codec encoding for Voxtral FP8 or BF16 paged KV planes."""
    resolved = resolve_kv_dtype(kv_dtype)
    base = name.removeprefix("cache.")
    dims = tuple(shape)
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        if resolved == torch.bfloat16:
            num_elements = math.prod(dims)
            if num_elements > 0 and num_elements % 2 == 0:
                return c.CodecEncoding.BFLOAT16
        return c.CodecEncoding.BYTES
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    audio_slots: int,
    max_audio_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
):
    validate_max_audio_chunks(max_audio_chunks)
    if type(audio_slots) is not int or audio_slots <= 0:
        raise ValueError("Voxtral contract requires positive audio_slots")
    kinds = {s.kind for s in signatures.values()}
    audio_encode_sigs = [s for s in signatures.values() if s.kind == "audio_encode"]
    if not audio_encode_sigs:
        raise ValueError("Voxtral contract requires an audio_encode graph signature")

    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "audio_encode"}
    bind_sampling_grammar_contract(inputs)
    inputs["audio_encode"] = c.audio_encode_inputs(
        {field for s in audio_encode_sigs for field in s.inputs}
    )

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    kv_dtype = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.float8_e4m3fn))
    frontend_contract = {
        **FRONTEND,
        "transcription": transcription_frontend(max_audio_chunks),
    }
    audio_input = c.audio_input_capacity(
        sample_rate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        max_samples=audio_max_samples(max_audio_chunks),
        feature_slots=audio_slots,
    )
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_dtype=kv_dtype),
        ),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=None),
        audio_input=audio_input,
        frontend=frontend_contract,
    )
