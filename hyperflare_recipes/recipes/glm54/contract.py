# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, paged latent and indexer storage, and frontend syntax for GLM-5.4."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

from hyperflare_recipes.components.steering import bind_steering_contract
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

VOCABULARY = 154880
INPUT_VOCABULARY = 154880
LATENT_RECORD_BYTES = 656
INDEX_RECORD_BYTES = 132
INDEX_TOPK = 2048
PAGE_RECORDS = 64
LOOP_SWA_WINDOW = 128

VISION = dict(
    features_per_request=8192,
    max_images=4,
    patches_per_feature=4,
    patch_capacities=[64, 256, 1024, 4096, 16384, 32768],
)
FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=[*range(154830, 154836), 154854, 154855],
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
)


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV codec encoding for one contiguous GLM-5.4 checkpoint field.

    Index pages of trailing shape ``(64, 132)`` use ``CodecEncoding.INDEX_132``.
    Latent pages and cycle-1 SWA rings of trailing shape ``(64 * k, 656)`` use
    ``CodecEncoding.LATENT_656`` when provided by the installed runtime codec
    table and ``CodecEncoding.BYTES`` otherwise.
    """
    if str(dtype) == "torch.uint8":
        dims = tuple(shape)
        if (
            name.endswith((".latent", ".latent_page"))
            and len(dims) >= 2
            and dims[-1] == LATENT_RECORD_BYTES
            and dims[-2] > 0
            and dims[-2] % PAGE_RECORDS == 0
        ):
            latent_656 = getattr(c.CodecEncoding, "LATENT_656", None)
            nbytes = math.prod(dims)
            if latent_656 is not None and nbytes > 0 and nbytes % latent_656.block_bytes == 0:
                return latent_656
            return c.CodecEncoding.BYTES
        if name.endswith((".index", ".index_page")) and len(dims) >= 2 and dims[-2:] == (
            PAGE_RECORDS,
            INDEX_RECORD_BYTES,
        ):
            nbytes = math.prod(dims)
            if nbytes > 0 and nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
                return c.CodecEncoding.INDEX_132
    return c.default_field_encoding(name, dtype, shape)


def local_page_blocks(
    page_tokens: int, *, context_ranks: int = 1, paged_swa: bool = False
) -> int:
    """Return the number of rank-local 64-record blocks in a logical page."""
    if (
        type(page_tokens) is not int
        or page_tokens <= 0
        or page_tokens % PAGE_RECORDS != 0
    ):
        raise ValueError(
            f"GLM-5.4 page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}"
        )
    if type(context_ranks) is not int or context_ranks not in (1, 4, 8):
        raise ValueError("GLM-5.4 context_ranks must be 1, 4, or 8")
    if context_ranks > 1:
        if paged_swa:
            raise ValueError(
                "GLM-5.4 context parallelism requires ring SWA, not paged_swa"
            )
        if page_tokens != PAGE_RECORDS * context_ranks:
            raise ValueError(
                f"GLM-5.4 context parallelism requires page_tokens={PAGE_RECORDS * context_ranks}"
            )
    return page_tokens // (PAGE_RECORDS * context_ranks)


def _page_view(tensor: torch.Tensor, *, blocks_per_page: int, record_bytes: int, label: str) -> torch.Tensor:
    """View a paged uint8 tensor so axis 0 indexes logical KV pages."""
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
        raise ValueError(f"{label}: expected a uint8 paged cache tensor")
    if tensor.ndim == 3 and tensor.shape[1:] == (PAGE_RECORDS, record_bytes):
        if blocks_per_page == 1:
            return tensor
        if tensor.shape[0] % blocks_per_page != 0:
            raise ValueError(
                f"{label}: block count {tensor.shape[0]} is not divisible by blocks_per_page {blocks_per_page}"
            )
        return tensor.view(-1, blocks_per_page, PAGE_RECORDS, record_bytes)
    if tensor.ndim == 4 and tensor.shape[1:] == (blocks_per_page, PAGE_RECORDS, record_bytes):
        return tensor
    raise ValueError(
        f"{label}: expected shape (N, {PAGE_RECORDS}, {record_bytes}) or "
        f"(pages, {blocks_per_page}, {PAGE_RECORDS}, {record_bytes}), got {tuple(tensor.shape)}"
    )


def _extract_latent_tensor(entry) -> torch.Tensor | None:
    if entry is None:
        return None
    if isinstance(entry, torch.Tensor):
        return entry
    for attr in ("cache", "latent"):
        tensor = getattr(entry, attr, None)
        if isinstance(tensor, torch.Tensor):
            return tensor
    return None


def _extract_index_tensor(entry) -> torch.Tensor | None:
    if entry is None or isinstance(entry, torch.Tensor):
        return None
    index = getattr(entry, "index", None)
    if index is None:
        return None
    if isinstance(index, torch.Tensor):
        return index
    cache = getattr(index, "cache", None)
    return cache if isinstance(cache, torch.Tensor) else None


def _extract_loop_tensor(entry) -> torch.Tensor | None:
    if entry is None or isinstance(entry, torch.Tensor):
        return None
    for attr in ("loop_cache", "swa_cache", "cycle1_cache"):
        tensor = getattr(entry, attr, None)
        if isinstance(tensor, torch.Tensor):
            return tensor
    return None


def mla_history_regions(
    buffers: dict[str, torch.Tensor],
    layers,
    *,
    page_tokens: int,
    replicated: bool,
    loop_layers=None,
    mtp_layer=None,
    loop_start: int = 26,
    loop_swa_window: int = LOOP_SWA_WINDOW,
    paged_swa: bool = False,
    context_ranks: int = 1,
) -> list[dict]:
    """Register GLM-5.4 paged latent, optional paged cycle-1 SWA, and full-indexer regions.

    GLM-5.4 stores 78 full-context MLA ``(64, 656)`` ``PAGED_LATENT`` planes and
    21 full-indexer ``(64, 132)`` ``PAGED_LATENT`` planes (plus 1 latent plane
    and 1 indexer plane for MTP layer 78 when speculating). Unlike pooled
    indexers, GLM-5.4 writes one 132-byte index record per token
    (``index_group_size=1``). When ``paged_swa=True``, the 28 cycle-1 loop
    layers (26..53) also register ``(64, 656)`` ``PAGED_LATENT`` planes; in ring
    mode (``paged_swa=False``), cycle-1 SWA rings live directly inside
    ``state_pool`` (``CONTINUATION_STATE``) and are omitted from external KV
    history regions.
    """
    if type(replicated) is not bool:
        raise ValueError("MLA history region replicated flag must be a bool")
    if type(paged_swa) is not bool:
        raise ValueError("MLA history region paged_swa flag must be a bool")
    blocks_per_page = local_page_blocks(
        page_tokens, context_ranks=context_ranks, paged_swa=paged_swa
    )
    if context_ranks > 1 and replicated:
        raise ValueError("GLM-5.4 context-sharded history cannot be replicated")
    if type(loop_swa_window) is not int or loop_swa_window <= 0:
        raise ValueError(f"GLM-5.4 loop_swa_window must be a positive integer, got {loop_swa_window!r}")

    cache_regions: list[dict] = []

    def register_latent(name: str, tensor: torch.Tensor) -> None:
        view = _page_view(tensor, blocks_per_page=blocks_per_page, record_bytes=LATENT_RECORD_BYTES, label=name)
        cache_regions.append(
            c.history_region(
                buffers,
                name,
                view,
                p.PAGED_LATENT,
                tokens_per_record=1,
                window_tokens=0,
                replicated=replicated,
            )
        )

    def register_index(name: str, tensor: torch.Tensor) -> None:
        view = _page_view(tensor, blocks_per_page=blocks_per_page, record_bytes=INDEX_RECORD_BYTES, label=name)
        cache_regions.append(
            c.history_region(
                buffers,
                name,
                view,
                p.PAGED_LATENT,
                tokens_per_record=1,
                window_tokens=0,
                replicated=replicated,
            )
        )

    for layer_idx, state in enumerate(layers):
        latent = _extract_latent_tensor(state)
        if latent is not None:
            register_latent(f"cache.{layer_idx}.latent", latent)
        if paged_swa and loop_layers is None:
            loop_tensor = _extract_loop_tensor(state)
            if loop_tensor is not None:
                register_latent(f"cache.{layer_idx}.loop1.latent", loop_tensor)
        index_tensor = _extract_index_tensor(state)
        if index_tensor is not None:
            register_index(f"cache.{layer_idx}.index", index_tensor)

    if paged_swa and loop_layers is not None:
        items = (
            sorted(loop_layers.items())
            if isinstance(loop_layers, Mapping)
            else [(loop_start + offset, entry) for offset, entry in enumerate(loop_layers)]
        )
        for layer_idx, entry in items:
            latent = _extract_latent_tensor(entry)
            if latent is None:
                raise ValueError(f"cycle-1 loop layer {layer_idx} is missing its latent cache tensor")
            register_latent(f"cache.{layer_idx}.loop1.latent", latent)

    if mtp_layer is not None:
        mtp_idx = len(layers)
        latent = _extract_latent_tensor(mtp_layer)
        if latent is None:
            raise ValueError(f"MTP layer {mtp_idx} is missing its latent cache tensor")
        register_latent(f"cache.{mtp_idx}.latent", latent)
        index_tensor = _extract_index_tensor(mtp_layer)
        if index_tensor is not None:
            register_index(f"cache.{mtp_idx}.index", index_tensor)

    return cache_regions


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
    image_slots: int = 4,
    steering: bool = False,
):
    """Build the Helios ``PreparedContract`` for a GLM-5.4 rank."""
    has_vision = any(s.kind == "vision" for s in signatures.values())
    if has_vision and image_slots <= 0:
        raise ValueError("vision graphs require positive image_slots")
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    vision = None
    frontend = FRONTEND
    if has_vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
        vision = {**VISION, "feature_slots": image_slots}
        frontend = {
            **FRONTEND,
            "position_dimensions": 3,
            # Image (154830/154831/154854) and video (154832/154833/154855) markers are active;
            # audio markers (154834/154835) remain rejected.
            "rejected_tokens": [154834, 154835],
            "image_preparation": p.GLM_IMAGE_PREPARATION,
            "image_layout": p.GLM_IMAGE_LAYOUT,
            "image_tokens": dict(feature_token=154854, video_feature_token=154855, span=None),
        }
    else:
        for values in inputs.values():
            for field in ("prefill_positions", "vision_token_indices", "vision_feature_slot"):
                values.pop(field, None)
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
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens,
        page_tables=[
            dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
        ],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=vision,
        frontend=frontend,
        core_parameters=core_parameters,
    )
