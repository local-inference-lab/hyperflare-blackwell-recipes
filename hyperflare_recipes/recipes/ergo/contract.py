# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo text graph bindings, continuation state, and global paged KV history contract."""

from functools import partial
import math

from hyperflare_recipes.components.paged_state import validate_kv_cache_dtype
from hyperflare_recipes.components.steering import bind_steering_contract
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .frontend import FRONTEND
from .pool import PAGE_TOKENS


def checkpoint_encoding(name, dtype, shape, *, kv_cache_dtype: str = "fp8"):
    """Lossless KV codec encoding for one contiguous Ergo checkpoint field."""
    kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8":
        if base.startswith("draft") and base.endswith((".key", ".value")) and math.prod(dims) > 0 and math.prod(dims) % 2 == 0:
            return c.CodecEncoding.BFLOAT16
        if base.startswith("layer") and kv_cache_dtype == "nvfp4":
            return c.CodecEncoding.BYTES
        if base.startswith("layer") and base.endswith((".key", ".value")) and dims == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    if (dtype_name == "torch.float8_e4m3fn" and base.startswith("layer") and base.endswith((".key", ".value"))
            and len(dims) >= 2 and dims[0] > 0 and dims[0] % 64 == 0 and math.prod(dims[1:]) == 512):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, vocabulary, drafting: bool = False, steering_enabled: bool = False):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    core_parameters = bind_steering_contract(inputs, enabled=steering_enabled)
    bind_sampling_grammar_contract(inputs)
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0,
        )
        if drafting
        else None
    )
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    kv_cache_dtype = getattr(pool, "kv_cache_dtype", "fp8")
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_cache_dtype=kv_cache_dtype),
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
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        frontend=FRONTEND,
        core_parameters=core_parameters,
    )
