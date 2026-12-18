# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios runtime contract for NemoChonk (zero Helios ABI changes)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import VOCAB_SIZE

# Reserve multimodal/audio control tokens from prompt input in text-only mode:
# [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13, [AUDIO]=24, [BEGIN_AUDIO]=25.
TEXT_REJECTED_TOKENS = (10, 12, 13, 24, 25)
# In multimodal mode, [IMG]=10 is allowed as the template image placeholder (validated
# 1-to-1 by Helios's Pixtral layout expander); break/end/audio tokens stay rejected in input.
MULTIMODAL_REJECTED_TOKENS = (12, 13, 24, 25)

# Maximum row-broken image span length for a 1540x1540 image: 55 merged rows * (55 [IMG] + 1 delimiter).
MAX_IMAGE_SPAN_TOKENS = 55 * 56
IMAGE_BREAK_TOKEN_ID = 12
IMAGE_END_TOKEN_ID = 13

_BASE_FRONTEND_KWARGS = dict(
    tools=p.DELIMITED_ARGS_JSON,
    tool_open="[TOOL_CALLS]",
    tool_close="",
    args_marker="[ARGS]",
    call_id_marker="[CALL_ID]",
    wrapping_newlines=0,
    reasoning_open="[THINK]",
    reasoning_close="[/THINK]",
    terminal_markers=("[TOOL_CALLS]",),
    assistant_marker="[/INST]",
    message_end_markers=["</s>", "[/TOOL_RESULTS]"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="<s>[SYSTEM_PROMPT]",
        required_marker="[/SYSTEM_PROMPT]",
    ),
)

FRONTEND = c.frontend(
    **_BASE_FRONTEND_KWARGS,
    rejected_tokens=list(TEXT_REJECTED_TOKENS),
)


def vision_frontend(image_token_id: int = 10) -> dict:
    """Build Helios ``FrontendContract`` for NemoChonk multimodal serving (Flare v0.7.6+)."""
    return c.frontend(
        **_BASE_FRONTEND_KWARGS,
        image_preparation=p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION,
        image_layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        position_dimensions=0,
        image_tokens=dict(
            feature_token=int(image_token_id),
            span=dict(
                start_token=int(image_token_id),
                end_token=IMAGE_END_TOKEN_ID,
                max_tokens=MAX_IMAGE_SPAN_TOKENS,
                interior_tokens=[IMAGE_BREAK_TOKEN_ID],
                unscoped_tokens=[],
            ),
        ),
        rejected_tokens=list(MULTIMODAL_REJECTED_TOKENS),
    )


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int,
    draft_lag: int | None,
    rows: int = 1,
    embedding_tables=(),
    regions=(),
    vision: dict | None = None,
    vision_input_names: tuple[str, ...] = (),
    image_token_id: int = 10,
):
    """Build the Helios ``ModelContract`` for NemoChonk Nano or Flash."""
    inputs = {
        kind: c.text_inputs(kind)
        for kind in {s.kind for s in signatures.values()}
        if kind != "vision"
    }
    if vision is not None:
        inputs["vision"] = c.vision_inputs(vision_input_names)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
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
        embedding_tables=embedding_tables,
    )
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    return c.model_contract(
        vocabulary=VOCAB_SIZE,
        input_vocabulary=VOCAB_SIZE,
        page_tokens=page_tokens,
        page_tables=page_tables,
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
        vision=vision,
        frontend=vision_frontend(image_token_id) if vision is not None else FRONTEND,
    )
