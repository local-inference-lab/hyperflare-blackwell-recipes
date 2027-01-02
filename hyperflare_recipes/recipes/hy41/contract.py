# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash text-only serving contract: 1M context, latent/index pages, Hy frontend."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import INDEX_HEAD_DIM, INDEX_KPOOL, LATENT_RECORD_BYTES, PAGE_TOKENS, SWA_WINDOW

VOCABULARY = 120_832
# Internal reserved image tokens still pass the frontend for the vision-off recipe.
INPUT_VOCABULARY = 120_832
# Hy chat markers (chat_template.jinja): <｜hy_start:opensource｜>role<｜hy_middle:opensource｜>.
HY_START = "<｜hy_start:opensource｜>"
HY_MIDDLE = "<｜hy_middle:opensource｜>"
HY_END = "<｜hy_end:opensource｜>"
FRONTEND = c.frontend(
    # Hy4.1's trained tool-call format is GLM argument tags with the :opensource suffix:
    # <tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource>.
    # Flare derives the four arg tags from tool_open/tool_close (glm_argument_tags).
    # The model also emits the envelope inside its think block (the template leaves
    # <think:opensource> open under reasoning_effort=high); the declared opener must
    # end reasoning or the call is streamed out as reasoning text and never parsed.
    tools=p.GLM_ARGUMENT_TAGS,
    tool_open="<tool_call:opensource>",
    tool_close="</tool_call:opensource>",
    terminal_markers=["<tool_call:opensource>"],
    assistant_marker=HY_START + "assistant" + HY_MIDDLE,
    message_end_markers=[HY_START + "user" + HY_MIDDLE, HY_END],
    prefix_boundary=c.prefix_boundary(["system"]),
    reasoning_open="<think:opensource>",
    reasoning_close="</think:opensource>",
)


def checkpoint_encoding(name: str, dtype, shape) -> int:
    """Lossless codec for the FP16 latent and pooled-key pages and FP32 continuation buffers.

    The page record shapes are fixed by the declared pool layout; a page whose shape
    disagrees with the layout fails closed rather than silently taking the generic
    byte codec (a wrong-shaped region is a layout bug, not a new field).
    """
    del dtype
    dims = tuple(shape)
    base = name.removeprefix("cache.")
    if base.endswith(".latent_page"):
        expected = (PAGE_TOKENS * LATENT_RECORD_BYTES,)
        if dims != expected:
            raise ValueError(f"{name}: latent page shape {dims} != {expected}")
        return c.CodecEncoding.BYTES
    if base.endswith(".index_page"):
        expected = (PAGE_TOKENS // INDEX_KPOOL * INDEX_HEAD_DIM * 2,)
        if dims != expected:
            raise ValueError(f"{name}: index page shape {dims} != {expected}")
        return c.CodecEncoding.BYTES
    if ".window" in base:
        expected = (SWA_WINDOW * LATENT_RECORD_BYTES,)
        if dims != expected:
            raise ValueError(f"{name}: sliding window shape {dims} != {expected}")
        return c.CodecEncoding.BYTES
    return c.CodecEncoding.BYTES


def prepare(signatures, buffers, pool, *, rows=1, embedding_tables=(), vision=False,
            image_slots=0):
    """Assemble the Hy4.1-flash contract for captured or planned signatures.

    ``vision=False`` keeps the text-only contract byte-identical; ``vision=True``
    binds the HY4 image = vision graph inputs, image capacities, and frontend.
    """
    kinds = {signature.kind for signature in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision:
        inputs["vision"] = c.vision_inputs({
            field for signature in signatures.values() if signature.kind == "vision"
            for field in signature.inputs
        })
    else:
        inputs["vision"] = c.vision_inputs(set())
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = []
    for name, tensor in pool.pages.items():
        regions.append(c.history_region(
            buffers, "cache." + name, tensor, p.PAGED_LATENT,
            tokens_per_record=INDEX_KPOOL if "index_page" in name else 1,
            replicated=True,
        ))
    # Speculative rounds commit a consumed-tokens cursor (draft_context_lag=0)
    # which Helios validates against the graph contract; declare it when any
    # speculative graph is present (mirrors qwen38_dense/contract.py).
    mtp = any(getattr(signature, "speculation_enabled", False) for signature in signatures.values())
    if mtp:
        consumed = pool.layout.region("consumed_tokens")
        cursor = dict(
            state=c.state_view("state_pool", pool.layout.row_bytes,
                               offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0)
    else:
        cursor = None
    graphs = c.graph_contracts(
        signatures, inputs, continuation=continuation, pending=pending, cursor=cursor,
        rows=rows, embedding_tables=embedding_tables,
    )
    if vision:
        from .vision import frontend_contract

        vision_contract = {
            "feature_slots": image_slots,
            "max_images": 8,
            "features_per_request": 4096,
            "patches_per_feature": 4,
            "patch_capacities": [256, 1024, 4096, 16384],
        }
        frontend = frontend_contract(vision=True)
    else:
        vision_contract = {"feature_slots": 0, "max_images": 0, "features_per_request": 0,
                           "patches_per_feature": 0, "patch_capacities": []}
        frontend = FRONTEND
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=graphs,
        vision=vision_contract,
        frontend=frontend,
    )
