# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hyperflare #1140 autoregressive streaming TTS + zero-shot voice-cloning contract for Qwen3-TTS."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import AUDIO_FEATURE_SLOTS, LANGUAGES, MAX_REF_SAMPLES, PAGE_TOKENS, SAMPLE_RATE

SPEECH_FRONTEND = c.speech_frontend(
    languages=LANGUAGES,
    default_language="english",
    supports_instructions=False,
)

AUDIO_INPUT = c.audio_input_capacity(
    sample_rate=SAMPLE_RATE,
    channels=1,
    max_samples=MAX_REF_SAMPLES,
    feature_slots=AUDIO_FEATURE_SLOTS,
    supports_ref_text=False,
)

FRONTEND = dict(
    tools=None,
    reasoning=None,
    image_preparation=None,
    image_layout=None,
    position_dimensions=0,
    rejected_tokens=[],
    assistant_marker="<|im_start|>assistant\n",
    message_end_markers=["<|im_end|>"],
    prefix_boundary=None,
    image_tokens=None,
    speech=SPEECH_FRONTEND,
)


def prepare(signatures, buffers, pool, *, vocabulary: int, input_vocabulary: int):
    inputs = {}
    for kind in {s.kind for s in signatures.values()}:
        if kind == "audio_encode":
            inputs[kind] = c.audio_encode_inputs({f for s in signatures.values() if s.kind == kind for f in s.inputs})
        else:
            inputs[kind] = c.text_inputs(kind)

    outputs = {}
    default_set = False
    for name, sig in signatures.items():
        if sig.kind in ("terminal_prefill", "decode", "resume"):
            buf_name = f"audio_pcm_b{sig.batch_capacity}"
            is_default = (not default_set) and sig.kind == "terminal_prefill" and sig.batch_capacity == 1
            if is_default:
                default_set = True
            outputs[name] = [c.output_binding(buf_name, p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=is_default)]
        elif sig.kind == "prefill":
            outputs[name] = []

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    regions = [c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
               for name, tensor in pool.pages.items()]
    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=input_vocabulary,
        audio_input=AUDIO_INPUT,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=c.graph_contracts(
            signatures, inputs, continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            outputs=outputs, buffers=buffers,
        ),
        frontend=FRONTEND,
    )
