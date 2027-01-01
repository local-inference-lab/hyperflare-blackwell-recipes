# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatML frontend, image crops, paged GQA and compressed region summaries."""

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import PAGE_TOKENS
from .vision import FEATURES, PATCH_CAPACITIES

FRONTEND = c.frontend(tools=p.QWEN_CODER, terminal_markers=["<tool_call>"],
    assistant_marker="<|im_start|>assistant\n", message_end_markers=["<|im_end|>"],
    prefix_boundary=c.prefix_boundary(["system", "developer"], append_role="user", minimum_messages=0,
        required_start="<|im_start|>system\n", required_marker="<|im_end|>"),
    image_tokens={"feature_token": 128001, "span": None},
    image_preparation=p.STEP_IMAGE_PREPARATION, image_layout=p.STEP_IMAGE_LAYOUT)
FRONTEND["tools"]["wrapping_newlines"] = 1


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for one contiguous Step-5 checkpoint field."""
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8" and base.endswith((".key", ".value")) and dims == (PAGE_TOKENS * 512,):
        return c.CodecEncoding.FP8_PAGE_512
    if (dtype_name == "torch.float8_e4m3fn" and base.endswith((".key", ".value"))
            and len(dims) >= 2 and dims[0] > 0 and dims[0] % 64 == 0 and math.prod(dims[1:]) == 512):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, image_slots=4, vocabulary, mtp):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    bind_sampling_grammar_contract(inputs)
    inputs["vision"] = c.vision_inputs({field for s in signatures.values() if s.kind == "vision" for field in s.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = {"state": c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset,
                                    nbytes=consumed.nbytes), "lag_tokens": 0} if mtp else None
    config = getattr(pool, "config", None)
    regions = [c.history_region(buffers, f"cache.{name}", tensor,
        p.PAGED_LATENT if name.endswith(".index") else p.PAGED_KEY_VALUE,
        tokens_per_record=8 if name.endswith(".index") else 1,
        replicated=(name.endswith(".index")
            or (config is not None and config.attention(int(name.split(".")[0].removeprefix("layer"))).kv_heads == 1)))
        for name, tensor in pool.pages.items()]
    return c.model_contract(vocabulary=vocabulary, page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[{"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0}, *regions],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation,
                                 pending=c.state_view("request_pending_token", 8), cursor=cursor),
        vision={"feature_slots": image_slots, "features_per_request": FEATURES, "max_images": 4, "patches_per_feature": 16,
                    "patch_capacities": list(PATCH_CAPACITIES)}, frontend=FRONTEND)
