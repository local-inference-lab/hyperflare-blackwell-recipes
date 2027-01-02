# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 text inputs, continuation state, and paged attention storage."""

from functools import partial
import math

import torch

from hyperflare_recipes.components.image_specs import (
    GEMMA4_BOI_TOKEN_ID,
    GEMMA4_EOI_TOKEN_ID,
    GEMMA4_IMAGE_TOKEN_ID,
    GEMMA4_SUPPORTED_SOFT_TOKENS,
)
from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    AUDIO_CHANNELS,
    AUDIO_MAX_SAMPLES,
    AUDIO_SAMPLE_RATE,
    PAGE_TOKENS,
    VISION_FEATURES,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_POOLING,
)
from .pool import resolve_kv_dtype


FRONTEND = c.frontend(
    tools=p.GEMMA_CALL,
    assistant_marker="<|turn>model\n",
    message_end_markers=["<turn|>", "<|tool_response>", "<eos>"],
    prefix_boundary=c.prefix_boundary(
        ["system", "developer"],
        append_role="user",
        minimum_messages=0,
        required_start="<bos><|turn>system\n",
        required_marker="<turn|>",
    ),
)
FRONTEND["reasoning"] = dict(
    kind=p.CHANNEL_THOUGHT,
    open="<|channel>thought",
    close="<channel|>",
    wrapping_newlines=1,
    terminal_markers=["<|tool_call>"],
)


def checkpoint_encoding(name, dtype, shape, *, kv_dtype: torch.dtype | str = torch.float8_e4m3fn):
    """Return KV codec encoding for one contiguous Gemma 4 checkpoint field."""
    base = name.removeprefix("cache.")
    if kv_dtype == "nvfp4" and base.startswith("layer") and str(dtype) == "torch.uint8":
        return c.CodecEncoding.BYTES
    resolved_kv_dtype = resolve_kv_dtype(kv_dtype)
    dims = tuple(shape)
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value", ".value_lo", ".value_hi")):
        if resolved_kv_dtype == torch.bfloat16:
            num_elements = math.prod(dims)
            if num_elements > 0 and num_elements % 2 == 0:
                return c.CodecEncoding.BFLOAT16
        elif dims == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


VISION = dict(
    features_per_request=VISION_FEATURES,
    max_images=VISION_MAX_IMAGES,
    patches_per_feature=VISION_POOLING * VISION_POOLING,
    patch_features=VISION_PATCH_FEATURES,
    patch_capacities=list(VISION_PATCH_CAPACITIES),
)
VISION_FRONTEND = {
    **FRONTEND,
    "image_preparation": p.AREA_BUDGET_IMAGE_PREPARATION,
    "image_layout": p.BRACKETED_IMAGE_LAYOUT,
    "image_tokens": dict(
        feature_token=GEMMA4_IMAGE_TOKEN_ID,
        span=dict(
            start_token=GEMMA4_BOI_TOKEN_ID,
            end_token=GEMMA4_EOI_TOKEN_ID,
            max_tokens=max(GEMMA4_SUPPORTED_SOFT_TOKENS) + 2,
            interior_tokens=[],
            unscoped_tokens=[],
        ),
    ),
}

# Exact Gemma 4 audio soft-token framing: 10 ms mel frames (hop 160 at 16 kHz,
# semicausal left pad 160, window 321) followed by two stride-2 Conv2d layers
# (40 ms / soft token, max 750 tokens for 30 s), matching AutoProcessor's
# non-thinking chat template (`enable_thinking=False`, no `<|think|>` system turn).
_GEMMA4_AUDIO_TOKEN_COUNT = (
    "{%- set mel = ((audio_samples - 1) // 160) if audio_samples > 160 else 0 -%}"
    "{%- set mel = 2999 if mel > 2999 else mel -%}"
    "{%- set n = (((mel + 1) // 2 + 1) // 2) if mel > 0 else 0 -%}"
)
GEMMA4_TRANSCRIPTION_TEMPLATE = (
    _GEMMA4_AUDIO_TOKEN_COUNT
    + "<bos><|turn>user\n"
    + "Transcribe the following speech{% if language %} in {{ language }}{% endif %}."
    + "{% if prompt %} Context: {{ prompt }}{% endif %}"
    + "<|audio>{{ '<|audio|>' * n }}<audio|><turn|>\n"
    + "<|turn>model\n"
)
GEMMA4_TRANSLATION_TEMPLATE = (
    _GEMMA4_AUDIO_TOKEN_COUNT
    + "<bos><|turn>user\n"
    + "Translate the following speech{% if language %} from {{ language }}{% endif %} into English."
    + "{% if prompt %} Context: {{ prompt }}{% endif %}"
    + "<|audio>{{ '<|audio|>' * n }}<audio|><turn|>\n"
    + "<|turn>model\n"
)
def transcription_frontend():
    """Build the Gemma 4 transcription/translation frontend contract lazily when audio is enabled."""
    return c.transcription_frontend(
        prompt_template=GEMMA4_TRANSCRIPTION_TEMPLATE,
        translation_prompt_template=GEMMA4_TRANSLATION_TEMPLATE,
        default_max_tokens_per_second=8,
        default_max_tokens_offset=32,
    )


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary,
    world_size: int = 1,
    mtp: bool = False,
    vision: bool = False,
    image_slots: int = 0,
    audio: bool = False,
    audio_slots: int = 0,
    config=None,
):
    inputs = {
        kind: c.text_inputs(kind)
        for kind in {s.kind for s in signatures.values()}
        if kind not in ("vision", "audio_encode")
    }
    inputs["vision"] = c.vision_inputs(
        {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
    )
    audio_encode_sigs = [s for s in signatures.values() if s.kind == "audio_encode"]
    if audio and not audio_encode_sigs:
        raise ValueError("Gemma 4 audio contract requires at least one audio_encode graph signature")
    if audio_encode_sigs:
        inputs["audio_encode"] = c.audio_encode_inputs(
            {field for s in audio_encode_sigs for field in s.inputs}
        )
    mixed_contract_inputs(inputs, world_size=world_size)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view(
                "state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes
            ),
            lag_tokens=0,
        )
        if mtp
        else None
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(
            buffers,
            f"cache.{name}",
            tensor,
            p.PAGED_KEY_VALUE,
            replicated=(
                config is not None
                and config.layer_kv_heads(int(name.split(".")[0].removeprefix("layer"))) == 1
            ),
        )
        for name, tensor in pool.pages.items()
    ]
    kv_dtype = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.float8_e4m3fn))
    if getattr(pool, "kv_cache_dtype", None) == "nvfp4":
        kv_dtype = "nvfp4"
    frontend_contract = dict(VISION_FRONTEND if vision else FRONTEND)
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
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor),
        vision={**VISION, "feature_slots": image_slots} if vision else None,
        audio_input=audio_input,
        frontend=frontend_contract,
    )
