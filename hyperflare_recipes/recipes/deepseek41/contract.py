# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, and frontend syntax."""

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.steering import bind_steering_contract
from .pool import INTERLEAVED_KV_SLAB_NAME

VOCABULARY = 129280
INPUT_VOCABULARY = 129284
PATCH_CAPACITIES = (576, 1152, 2304, 4608, 9216)
VISION = dict(features_per_request=4096, max_images=4, patches_per_feature=9, patch_capacities=PATCH_CAPACITIES)
TEXT_VISION = dict(features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[])
FRONTEND = c.frontend(tools=p.DSML, tag_separator=" ", assistant_marker="<｜Assistant｜>",
    message_end_markers=["<｜User｜>", "<｜end▁of▁sentence｜>"], rejected_tokens=[129264],
    prefix_boundary=c.prefix_boundary(["system"]))
# Internal input IDs distinguish image types without changing the model vocabulary.
# Every image position receives a learned delimiter or a feature before the backbone.
VISION_FRONTEND = c.frontend(tools=p.DSML, tag_separator=" ", assistant_marker="<｜Assistant｜>",
    message_end_markers=["<｜User｜>", "<｜end▁of▁sentence｜>"],
    prefix_boundary=c.prefix_boundary(["system"]),
    image_tokens=dict(feature_token=129281, span=dict(start_token=129280, end_token=129283,
        max_tokens=1024, interior_tokens=[129282], unscoped_tokens=[])),
    image_preparation=p.DEEPSEEK_ROW_MAJOR_IMAGE_PREPARATION, image_layout=p.DEEPSEEK_ROW_MAJOR_IMAGE_LAYOUT)


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for one contiguous DeepSeek-V4.1 checkpoint field."""
    if str(dtype) == "torch.uint8":
        nbytes = math.prod(shape)
        if name.endswith(".window") and nbytes > 0 and nbytes % c.CodecEncoding.WINDOW_FP4.block_bytes == 0:
            return c.CodecEncoding.WINDOW_FP4
        if name.endswith(".latent_page") and nbytes > 0 and nbytes % c.CodecEncoding.LATENT_FP4.block_bytes == 0:
            return c.CodecEncoding.LATENT_FP4
    return c.default_field_encoding(name, dtype, shape)


def _validate_plane_encoding(encoding, *, offset: int, length: int, label: str) -> int:
    if not isinstance(encoding, c.CodecEncoding):
        encoding = c.CodecEncoding(int(encoding))
    if offset % encoding.offset_alignment != 0:
        raise ValueError(
            f"codec field {label} offset {offset} must align to {encoding.offset_alignment} bytes"
        )
    if length <= 0 or length % encoding.block_bytes != 0:
        raise ValueError(
            f"codec field {label} length {length} must be a positive multiple of {encoding.block_bytes} bytes"
        )
    return int(encoding)


def _expand_plane_fields(buffer_name: str, base_offset: int, planes, dtype):
    fields = []
    for plane in planes:
        offset = base_offset + plane.offset
        encoding = _validate_plane_encoding(
            checkpoint_encoding(plane.name, dtype, (plane.nbytes,)),
            offset=offset,
            length=plane.nbytes,
            label=f"{buffer_name}:{plane.name}",
        )
        fields.append(dict(
            buffer=buffer_name,
            offset=offset,
            length=plane.nbytes,
            encoding=encoding,
        ))
    return fields


def _expand_interleaved_codec_layout(codec_layout, pool):
    """Expand single-slab KV codec fields into typed per-plane slices for Selene."""
    kv_slab = getattr(pool, "kv_slab", None)
    if codec_layout is None or kv_slab is None:
        return codec_layout
    planes = getattr(pool, "page_planes", ())
    if not planes:
        raise ValueError("interleaved KV slab pool requires non-empty page_planes")
    slab_bytes = int(kv_slab.shape[1])
    state_kv = pool.layout.region(INTERLEAVED_KV_SLAB_NAME)
    if state_kv.nbytes != slab_bytes:
        raise ValueError(
            f"interleaved state region {INTERLEAVED_KV_SLAB_NAME!r} size {state_kv.nbytes}"
            f" disagrees with slab width {slab_bytes}"
        )
    slab_buffer = "cache." + INTERLEAVED_KV_SLAB_NAME
    expanded = []
    expanded_state = False
    expanded_cache = False
    for entry in codec_layout["fields"]:
        if (
            entry["buffer"] == "state_pool"
            and entry["offset"] == state_kv.offset
            and entry["length"] == slab_bytes
        ):
            expanded.extend(_expand_plane_fields("state_pool", state_kv.offset, planes, kv_slab.dtype))
            expanded_state = True
        elif (
            entry["buffer"] == slab_buffer
            and entry["offset"] == 0
            and entry["length"] == slab_bytes
        ):
            expanded.extend(_expand_plane_fields(slab_buffer, 0, planes, kv_slab.dtype))
            expanded_cache = True
        else:
            expanded.append(entry)
    if not (expanded_state and expanded_cache):
        raise ValueError("interleaved KV codec layout did not cover both state_pool and cache.kv_pages")
    return dict(codec_layout, fields=expanded)


def prepare(signatures, buffers, pool, *, image_slots=4, page_tokens, draft_lag, rows=1, embedding_tables=(),
            regions=(), steering=False):
    regions = list(regions)
    kv_slab = getattr(pool, "kv_slab", None)
    if kv_slab is not None:
        regions.append(c.history_region(buffers, "cache." + INTERLEAVED_KV_SLAB_NAME, kv_slab,
            p.PAGED_LATENT, tokens_per_record=page_tokens))
    else:
        for name, tensor in pool.pages.items():
            layer = int(name.split(".")[0].removeprefix("layer"))
            ratio = (pool.geometry.layers[layer].ratio if hasattr(pool, "geometry")
                     else pool.config.text["compress_ratios"][layer])
            regions.append(c.history_region(buffers, "cache." + name, tensor, p.PAGED_LATENT,
                tokens_per_record=ratio))
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    inputs["vision"] = c.vision_inputs({field for s in signatures.values() if s.kind == "vision" for field in s.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(state=c.state_view("state_pool", pool.layout.row_bytes,
        offset=consumed.offset, nbytes=consumed.nbytes), lag_tokens=draft_lag)
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending,
        cursor=cursor, rows=rows, embedding_tables=embedding_tables)
    vision = any(s.kind == "vision" for s in signatures.values())
    codec_layout = _expand_interleaved_codec_layout(
        c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        pool,
    )
    return c.model_contract(vocabulary=VOCABULARY, input_vocabulary=INPUT_VOCABULARY if vision else VOCABULARY,
        page_tokens=page_tokens, page_tables=[dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else [])],
        codec_layout=codec_layout,
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=graphs, vision={**VISION, "feature_slots": image_slots} if vision else TEXT_VISION,
        frontend=VISION_FRONTEND if vision else FRONTEND,
        core_parameters=core_parameters)
