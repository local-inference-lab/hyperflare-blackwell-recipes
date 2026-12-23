# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, 656-byte / 132-byte paged KV contract, and GLM frontend syntax."""

from __future__ import annotations

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .recipe import PAGE_TOKENS

VOCABULARY = 154880
INPUT_VOCABULARY = 154880

FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=[*range(154830, 154836), 154854, 154855],
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
)


def checkpoint_encoding(name: str, dtype: object, shape: tuple[int, ...]) -> int:
    """Lossless KV codec encoding for one contiguous GLM-5 / GLM-5.3 checkpoint field."""
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8" and base.endswith((".index", ".index_page")):
        nbytes = math.prod(dims)
        if nbytes > 0 and nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
            return c.CodecEncoding.INDEX_132
    if dtype_name == "torch.float8_e4m3fn" and base.startswith("draft") and base.endswith((".key", ".value")):
        nbytes = math.prod(dims)
        if nbytes > 0 and nbytes % c.CodecEncoding.FP8_PAGE_512.block_bytes == 0:
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int = PAGE_TOKENS,
    draft_lag: int | None = None,
    rows: int = 1,
    regions=(),
):
    cache_regions = list(regions)
    for name, tensor in pool.pages.items():
        cache_regions.append(
            c.history_region(
                buffers,
                f"cache.{name}",
                tensor,
                p.PAGED_LATENT,
                tokens_per_record=1,
            )
        )
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
        rows=rows,
    )
    page_tables = [
        dict(buffer="page_tables", page_offset=0),
        *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
    ]
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, cache_regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *cache_regions,
        ],
        graphs=graphs,
        vision=None,
        frontend=FRONTEND,
    )
