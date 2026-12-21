# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL serving contract (PatchMerge + Bracketed vision, 3D MRoPE paged GQA)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import FEATURES_PER_REQUEST, PAGE_TOKENS, PATCH_CAPACITIES


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for PaddleOCR-VL BF16 or FP8 paged KV planes."""
    base = name.removeprefix("cache.")
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        return c.CodecEncoding.BYTES
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    frontend: dict,
    image_slots: int = 8,
    patch_capacities=PATCH_CAPACITIES,
):
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    for prefill_kind in ("prefill", "terminal_prefill"):
        if prefill_kind in inputs:
            inputs[prefill_kind]["vision_feature_slots"] = c.binding(
                "vision_feature_slots", p.IMAGE_FEATURE_SLOT, p.SUBMISSION_ROW, padding=-1
            )
    if "vision" in kinds:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    mtp = any(s.speculation_enabled for s in signatures.values())
    consumed = pool.layout.region("consumed_tokens") if mtp else None
    cursor = (
        dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=0,
        )
        if mtp
        else None
    )
    regions = [
        c.history_region(buffers, "cache." + name, tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=c.state_view("request_pending_token", 8),
        cursor=cursor,
    )
    vision = None
    if "vision" in kinds:
        vision = dict(
            feature_slots=image_slots,
            features_per_request=FEATURES_PER_REQUEST,
            max_images=4,
            patches_per_feature=4,
            patch_features=1176,
            patch_capacities=list(patch_capacities),
        )
    else:
        frontend = {
            k: v
            for k, v in frontend.items()
            if k not in ("image_tokens", "image_preparation", "image_layout")
        }
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=vision,
        frontend=frontend,
    )
