# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed M3 graph inputs, complete continuations, and GQA/index page bindings."""

from functools import partial

from hyperflare_recipes.components.paged_state import validate_kv_cache_dtype
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import PAGE_TOKENS


def checkpoint_encoding(name, dtype, shape, *, kv_cache_dtype="fp8"):
    """Lossless KV codec encoding for one contiguous MiniMax M3 checkpoint field."""
    if (validate_kv_cache_dtype(kv_cache_dtype) == "fp8" and str(dtype) == "torch.uint8"
            and name.endswith((".key", ".value")) and tuple(shape) == (PAGE_TOKENS * 512,)):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, vocabulary, frontend, image_slots=4, dspark=False):
    kinds = {signature.kind for signature in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    bind_sampling_grammar_contract(inputs)
    if "vision" in kinds:
        inputs["vision"] = c.vision_inputs({field for signature in signatures.values()
            if signature.kind == "vision" for field in signature.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = dict(state=c.state_view("state_pool", pool.layout.row_bytes,
        offset=consumed.offset, nbytes=consumed.nbytes), lag_tokens=0) if dspark else None
    regions = [c.history_region(buffers, "cache." + name, tensor,
        p.PAGED_LATENT if name.endswith(".index") else p.PAGED_KEY_VALUE,
        replicated=name.endswith(".index"))
        for name, tensor in pool.pages.items()]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation,
        pending=c.state_view("request_pending_token", 8), cursor=cursor)
    vision = None
    if "vision" in kinds:
        from .vision import FEATURES, PATCH_CAPACITIES

        vision = dict(feature_slots=image_slots, features_per_request=FEATURES,
            max_images=4, patches_per_feature=4, patch_capacities=list(PATCH_CAPACITIES))
    else:
        frontend = {name: value for name, value in frontend.items()
            if name not in ("image_tokens", "image_preparation", "image_layout")}
    field_encoding = partial(checkpoint_encoding, kv_cache_dtype=getattr(pool, "kv_cache_dtype", "fp8"))
    return c.model_contract(vocabulary=vocabulary, page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=field_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=graphs, vision=vision, frontend=frontend)
