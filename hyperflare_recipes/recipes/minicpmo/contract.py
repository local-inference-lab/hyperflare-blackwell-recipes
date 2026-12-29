# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ModelContract v3 declarations, chat frontend syntax, and lossless KV codec encodings for MiniCPM-o 5.5."""

from __future__ import annotations

from functools import partial
import math

from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS, validate_kv_cache_dtype

VOCABULARY = 248_168


def frontend() -> dict:
    """Declare Qwen-coder tool parsing, ``<think>`` reasoning tags, and ``system`` prefix boundary."""
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        position_dimensions=0,
    )


FRONTEND = frontend()


def checkpoint_encoding(name: str, dtype, shape, *, kv_cache_dtype: str = "fp8"):
    """Lossless Selene KV codec encoding for one contiguous MiniCPM-o continuation or page field."""
    validate_kv_cache_dtype(kv_cache_dtype)
    base = name.removeprefix("cache.")
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        if kv_cache_dtype == "bf16":
            num_bytes = math.prod(tuple(shape))
            if num_bytes > 0 and num_bytes % 2 == 0:
                return c.CodecEncoding.BFLOAT16
        elif tuple(shape) == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, vocabulary: int = VOCABULARY) -> dict:
    """Build the version-3 serving ModelContract for the MiniCPM-o 5.5 language backbone."""
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds}
    mixed_contract_inputs(inputs, world_size=1)
    for values in inputs.values():
        for field in (
            "prefill_positions",
            "vision_token_indices",
            "vision_feature_slot",
            "vision_left",
            "vision_right",
            "language_indices",
            "audio_feature_slots",
        ):
            values.pop(field, None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=None)
    kv_dtype_name = getattr(pool, "kv_cache_dtype", "fp8")
    encoding = partial(checkpoint_encoding, kv_cache_dtype=kv_dtype_name)
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=None,
        frontend=FRONTEND,
    )
