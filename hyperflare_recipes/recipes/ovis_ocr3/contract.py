# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""OvisOCR3 serving contract (Qwen 3D mRoPE vision + GDN recurrent & paged full-attention KV)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import FEATURES_PER_REQUEST, PAGE_TOKENS, PATCH_CAPACITIES, VOCABULARY
from .frontend import frontend_contract

VISION_DECLARATION = {
    "features_per_request": FEATURES_PER_REQUEST,
    "max_images": 8,
    "patches_per_feature": 4,
    "patch_capacities": list(PATCH_CAPACITIES),
}


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV and recurrent-state codec encoding for OvisOCR3."""
    base = name.removeprefix("cache.")
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        if tuple(shape) == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
        return c.CodecEncoding.BYTES
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int = VOCABULARY,
    image_slots: int = 4,
    patch_capacities=PATCH_CAPACITIES,
):
    """Declare OvisOCR3 ModelContract (3D mRoPE vision + GDN continuation + paged KV)."""
    vision = image_slots > 0
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision:
        raise ValueError("vision graphs require the image frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    bind_sampling_grammar_contract(inputs)
    if vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    else:
        for values in inputs.values():
            for field in (
                "prefill_positions",
                "vision_token_indices",
                "vision_feature_slot",
                "vision_left",
                "vision_right",
            ):
                values.pop(field, None)

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=None,
    )
    if vision:
        prefill_kinds = (p.PREFILL, p.SCORED_PREFILL, p.MIXED) + (
            (p.TERMINAL_PREFILL,) if hasattr(p, "TERMINAL_PREFILL") else ()
        )
        missing = [
            graph["graph"]
            for graph in graphs
            if graph["kind"] in prefill_kinds
            and not any(value["source"] == p.PROMPT_POSITION for value in graph["inputs"])
        ]
        if missing:
            raise ValueError("three-axis prefill graphs must bind prompt positions: " + ", ".join(missing))

    vision_block = (
        {
            **VISION_DECLARATION,
            "patch_capacities": list(patch_capacities),
            "feature_slots": image_slots,
        }
        if vision
        else None
    )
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
        vision=vision_block,
        frontend=frontend_contract(vision=vision),
    )
