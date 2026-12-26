# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios runtime contract, paged KV/index regions, and frontend metadata for Ling-3.3-flash."""

from __future__ import annotations

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .dcp import PAGE_RECORDS
from .state import LATENT_RECORD_BYTES, MLAState

VOCABULARY = 157184
INPUT_VOCABULARY = 157184
INDEX_RECORD_BYTES = 132
INDEX_POOLS_PER_PAGE = 64

IMAGE_PATCH_TOKEN_ID = 157157
IMAGE_START_TOKEN_ID = 157158
IMAGE_END_TOKEN_ID = 157159
VIDEO_PATCH_TOKEN_ID = 156909
VIDEO_START_TOKEN_ID = 157160
VIDEO_END_TOKEN_ID = 157161

# Verified against inclusionAI/Ling-3.3-flash chat_template.jinja.
FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<role>ASSISTANT</role>\n",
    message_end_markers=["<|role_end|>"],
    rejected_tokens=[
        IMAGE_PATCH_TOKEN_ID,
        IMAGE_START_TOKEN_ID,
        IMAGE_END_TOKEN_ID,
        VIDEO_PATCH_TOKEN_ID,
        VIDEO_START_TOKEN_ID,
        VIDEO_END_TOKEN_ID,
    ],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="<role>SYSTEM</role>",
        required_end="<|role_end|>",
    ),
)


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV codec encoding for Ling-3.3-flash 656-byte GLM_NSA latent and C4 index FP8 planes."""
    if str(dtype) == "torch.uint8":
        dims = tuple(shape)
        if (
            name.endswith((".latent", ".latent_page"))
            and len(dims) >= 2
            and dims[-1] == LATENT_RECORD_BYTES
            and dims[-2] > 0
            and dims[-2] % 64 == 0
        ):
            latent_656 = getattr(c.CodecEncoding, "LATENT_656", None)
            nbytes = math.prod(dims)
            if (
                latent_656 is not None
                and nbytes > 0
                and nbytes % latent_656.block_bytes == 0
            ):
                return latent_656
            return c.CodecEncoding.BYTES
        if (
            name.endswith((".index", ".index_page"))
            and len(dims) >= 2
            and dims[-2:] == (INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES)
        ):
            nbytes = math.prod(dims)
            if nbytes > 0 and nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
                return c.CodecEncoding.INDEX_132
    return c.default_field_encoding(name, dtype, shape)


def mla_history_regions(
    buffers: dict, layers, *, page_tokens: int, replicated: bool
) -> list[dict]:
    """Declare ``PAGED_LATENT`` history regions for the 9 CSA Sparse MLA layers.

    Under ``DCP = 1`` every TP rank stores identical latent and C4 index records
    (``replicated=True``); under ``DCP > 1`` ranks own disjoint 4-token groups
    (``replicated=False``).
    """
    if type(replicated) is not bool:
        raise ValueError("replicated must be a bool")
    if (
        type(page_tokens) is not int
        or page_tokens <= 0
        or page_tokens % PAGE_RECORDS != 0
    ):
        raise ValueError(
            f"page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens}"
        )
    regions: list[dict] = []
    for layer_idx, state in enumerate(layers):
        if isinstance(state, MLAState):
            regions.append(
                c.history_region(
                    buffers,
                    f"cache.{layer_idx}.latent",
                    state.cache.view(-1, 4, 64, LATENT_RECORD_BYTES),
                    p.PAGED_LATENT,
                    tokens_per_record=page_tokens // PAGE_RECORDS,
                    replicated=replicated,
                )
            )
            regions.append(
                c.history_region(
                    buffers,
                    f"cache.{layer_idx}.index",
                    state.index.cache,
                    p.PAGED_LATENT,
                    tokens_per_record=page_tokens // INDEX_POOLS_PER_PAGE,
                    replicated=replicated,
                )
            )
    return regions


def prepare(
    signatures: dict,
    buffers: dict,
    pool,
    *,
    page_tokens: int,
    replicated: bool,
    rows: int = 1,
    embedding_tables=(),
    regions=None,
):
    """Build the Helios ``PreparedContract`` for one Ling-3.3-flash rank."""
    if regions is None:
        regions = mla_history_regions(
            buffers,
            pool.decoder.layers,
            page_tokens=page_tokens,
            replicated=replicated,
        )
    inputs = {
        kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}
    }
    for values in inputs.values():
        for field in (
            "prefill_positions",
            "vision_token_indices",
            "vision_feature_slot",
        ):
            values.pop(field, None)

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=None,
        rows=rows,
        embedding_tables=embedding_tables,
    )
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool, regions, buffers, field_encoding=checkpoint_encoding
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
        graphs=graphs,
        vision=None,
        frontend=FRONTEND,
    )


__all__ = [
    "FRONTEND",
    "IMAGE_END_TOKEN_ID",
    "IMAGE_PATCH_TOKEN_ID",
    "IMAGE_START_TOKEN_ID",
    "INDEX_POOLS_PER_PAGE",
    "INDEX_RECORD_BYTES",
    "INPUT_VOCABULARY",
    "PAGE_RECORDS",
    "VIDEO_END_TOKEN_ID",
    "VIDEO_PATCH_TOKEN_ID",
    "VIDEO_START_TOKEN_ID",
    "VOCABULARY",
    "checkpoint_encoding",
    "mla_history_regions",
    "prepare",
]
