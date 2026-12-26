# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios runtime contract for GLM-5.4 (3D MRoPE, images + timestamped video, native FP8 D576 KV)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    IMAGE_END_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    KV_ROW_BYTES,
    PAGE_TOKENS,
    VIDEO_END_TOKEN_ID,
    VIDEO_START_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VOCAB_SIZE,
)
from .vision_state import FEATURES, MAX_VISUAL_GRIDS, PATCH_CAPACITIES

VISION = dict(
    features_per_request=FEATURES,
    max_images=MAX_VISUAL_GRIDS,
    patches_per_feature=4,
    patch_capacities=list(PATCH_CAPACITIES),
)

# Video input settings matching RadixArk/GLM-5.4-NVFP4 processor_config.json
# and Glm5NextProcessor timestamped-bracketed framing.
VIDEO_SETTINGS = dict(
    temporal_patch_size=2,
    chunk_frames=2,
    fps=2.0,
    min_frames=2,
    max_frames=MAX_VISUAL_GRIDS * 2,  # 512 sampled frames = 256 frame pairs
    min_pixels=16 * 2 * 28 * 28,
    max_pixels=240_000 * 2 * 28 * 28,
    framing=getattr(p, "TIMESTAMPED_BRACKETED_VIDEO_FRAMING", 2),
)

# Text-only mode rejects multimodal control tokens (154830..154835, 154854, 154855).
TEXT_REJECTED_TOKENS = [*range(154830, 154836), IMAGE_TOKEN_ID, VIDEO_TOKEN_ID]
# Multimodal mode permits image (154830, 154831, 154854) and video (154832, 154833, 154855) tokens,
# keeping only audio control tokens (154834, 154835) rejected.
MULTIMODAL_REJECTED_TOKENS = [154834, 154835]

FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=TEXT_REJECTED_TOKENS,
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
    reasoning_effort=("low", "high", "max"),
    default_reasoning_effort="max",
)


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV codec encoding for GLM-5.4 native FP8 D576 MLA and planar 132B index pages.

    Selene's ``LATENT_576`` codec operates on 128-token blocks (73,728 B), while GLM-5.4's
    64-token MLA pages are 36,864 B (stored losslessly as ``BYTES``) and its 64-token planar
    index pages are 8,448 B (exact ``INDEX_132`` block size).
    """
    if str(dtype) == "torch.uint8":
        if name.endswith((".kv", ".kv_page")):
            page_bytes = int(shape[-1]) if len(shape) >= 1 else 0
            if len(shape) >= 2 and int(shape[-1]) == KV_ROW_BYTES:
                page_bytes = int(shape[-2]) * KV_ROW_BYTES
            if page_bytes > 0 and page_bytes % c.CodecEncoding.LATENT_576.block_bytes == 0:
                return c.CodecEncoding.LATENT_576
            return c.CodecEncoding.BYTES
        if name.endswith((".index", ".index_page")):
            nbytes = 1
            for dim in shape:
                nbytes *= int(dim)
            if nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
                return c.CodecEncoding.INDEX_132
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int = PAGE_TOKENS,
    draft_lag: int | None = None,
    rows: int = 1,
    embedding_tables=(),
    regions=(),
    image_slots: int = 4,
):
    """Build Helios ``ModelContract`` for GLM-5.4 with 3D MRoPE, image+video vision, and native FP8 KV."""
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    has_vision = any(s.kind == "vision" for s in signatures.values())
    vision = None
    frontend = FRONTEND
    if has_vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
        vision_caps = sorted({int(s.token_capacity) for s in signatures.values() if s.kind == "vision"})
        vision = {**VISION, "patch_capacities": vision_caps, "feature_slots": image_slots}
        image_tokens: dict = dict(feature_token=IMAGE_TOKEN_ID, span=None)
        if hasattr(p, "ImageTokenLayout") and "video_feature_token" in p.ImageTokenLayout.DESCRIPTOR.fields_by_name:
            image_tokens["video_feature_token"] = VIDEO_TOKEN_ID
        frontend = {
            **FRONTEND,
            "position_dimensions": 3,
            "rejected_tokens": MULTIMODAL_REJECTED_TOKENS,
            "image_preparation": p.GLM_IMAGE_PREPARATION,
            "image_layout": p.GLM_IMAGE_LAYOUT,
            "image_tokens": image_tokens,
        }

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
        buffers=buffers,
    )
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    return c.model_contract(
        vocabulary=VOCAB_SIZE,
        input_vocabulary=VOCAB_SIZE,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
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
        frontend=frontend,
    )
