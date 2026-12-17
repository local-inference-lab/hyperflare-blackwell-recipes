# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ChatML + FishOmni audio input contract and paged KV/GDN continuation contract."""

from __future__ import annotations

from functools import partial
import math

from hyperflare_recipes.components.paged_state import validate_kv_cache_dtype
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    AUDIO_FEATURES_PER_REQUEST,
    AUDIO_FRAME_CAPACITIES,
    AUDIO_FRAMES_PER_FEATURE,
    AUDIO_MAX_CLIPS,
    AUDIO_MEL_BINS,
    PAGE_TOKENS,
)
from .frontend import FRONTEND

AUDIO = dict(
    features_per_request=AUDIO_FEATURES_PER_REQUEST,
    max_clips=AUDIO_MAX_CLIPS,
    frames_per_feature=AUDIO_FRAMES_PER_FEATURE,
    frame_capacities=list(AUDIO_FRAME_CAPACITIES),
    mel_bins=AUDIO_MEL_BINS,
)


def checkpoint_encoding(name, dtype, shape, *, kv_cache_dtype="fp8"):
    kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if kv_cache_dtype == "nvfp4" and dtype_name == "torch.uint8" and base.startswith("layer"):
        return c.CodecEncoding.BYTES
    if dtype_name == "torch.uint8" and base.endswith((".key", ".value")) and dims == (PAGE_TOKENS * 512,):
        return c.CodecEncoding.FP8_PAGE_512
    if (dtype_name == "torch.float8_e4m3fn" and base.endswith((".key", ".value"))
            and len(dims) >= 2 and dims[0] > 0 and dims[0] % 64 == 0 and math.prod(dims[1:]) == 512):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, audio_slots=2, vocabulary, draft_lag=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "audio"}
    if any(s.kind == "audio" for s in signatures.values()):
        inputs["audio"] = c.audio_inputs({field for s in signatures.values() if s.kind == "audio" for field in s.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(
        state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
        lag_tokens=draft_lag,
    )
    regions = [c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
               for name, tensor in pool.pages.items()]
    field_encoding = partial(checkpoint_encoding, kv_cache_dtype=getattr(pool, "kv_cache_dtype", "fp8"))
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=field_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=c.graph_contracts(
            signatures, inputs, continuation=continuation,
            pending=c.state_view("request_pending_token", 8), cursor=cursor,
        ),
        audio={**AUDIO, "feature_slots": audio_slots},
        frontend=FRONTEND,
    )
