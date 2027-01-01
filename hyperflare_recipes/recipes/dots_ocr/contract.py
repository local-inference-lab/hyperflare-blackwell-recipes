# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dots.OCR serving contract (PatchMerge + Bracketed vision, 1D RoPE paged GQA)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import FEATURES_PER_REQUEST, PAGE_TOKENS, PATCH_CAPACITIES


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for Dots.OCR BF16 or FP8 paged KV planes."""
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
    image_slots: int = 4,
    patch_capacities=PATCH_CAPACITIES,
):
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    bind_sampling_grammar_contract(inputs)
    if "vision" in kinds:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    regions = [
        c.history_region(buffers, "cache." + name, tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=c.state_view("request_pending_token", 8),
        cursor=None,
    )
    vision = None
    if "vision" in kinds:
        vision = dict(
            feature_slots=image_slots,
            features_per_request=FEATURES_PER_REQUEST,
            max_images=8,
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
