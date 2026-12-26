# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, KV codec layout, and frontend contract for Mistral 5."""

from __future__ import annotations

from functools import partial

from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from hyperflare_recipes.components.steering import bind_steering_contract
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .frontend import VOCABULARY, frontend_contract
from .pool import PAGE_TOKENS
from .vision_state import FEATURES, PATCH_CAPACITIES, PATCH_FEATURES, PATCHES_PER_FEATURE

VISION = dict(
    features_per_request=FEATURES,
    max_images=4,
    patches_per_feature=PATCHES_PER_FEATURE,
    patch_capacities=list(PATCH_CAPACITIES),
    patch_features=PATCH_FEATURES,
)


def checkpoint_encoding(
    name: str,
    dtype,
    shape,
    *,
    mtp_fp8_kv_cache: bool = False,
) -> c.CodecEncoding:
    """Lossless KV codec encoding for one contiguous Mistral 5 checkpoint field."""
    dtype_name = str(dtype)
    dims = tuple(int(d) for d in shape)
    if dtype_name == "torch.uint8":
        # Planar 64-token FP8 DSA index-key pages (64 * 132 = 8448 bytes per page).
        if name.endswith(".index_k") and dims and dims[-1] == 8448:
            return c.CodecEncoding.INDEX_132
        # BF16 MTP KV planes store 16-bit elements inside uint8 byte buffers (64 * 256 * 2 = 32768 bytes per page).
        # Block-128 FP8 MTP KV and scale planes use raw byte encoding, matching target Sparse MQA FP8 planes.
        if not mtp_fp8_kv_cache and name.endswith(("mtp.key", "mtp.value")) and dims and dims[-1] % 2 == 0:
            return c.CodecEncoding.BFLOAT16
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    image_slots: int = 4,
    vocabulary: int = VOCABULARY,
    draft_lag: int | None = None,
    include_vision: bool | None = None,
    page_tokens: int = PAGE_TOKENS,
    replicated: bool | None = None,
    steering: bool = False,
):
    """Build the version-3 Helios ModelContract for a prepared Mistral 5 rank."""
    if replicated is not None and type(replicated) is not bool:
        raise ValueError("Mistral 5 history region replicated flag must be a bool or None")
    allow_replicated = (page_tokens == PAGE_TOKENS) if replicated is None else replicated
    kinds = {sig.kind for sig in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    mixed_contract_inputs(inputs, world_size=1)
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    has_vision_graphs = "vision" in kinds
    vision_enabled = has_vision_graphs if include_vision is None else bool(include_vision)
    if vision_enabled and has_vision_graphs:
        vision_fields = {field for sig in signatures.values() if sig.kind == "vision" for field in sig.inputs}
        inputs["vision"] = c.vision_inputs(vision_fields)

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
    )

    config = getattr(pool, "config", None)
    kv_regions = [
        c.history_region(
            buffers,
            f"cache.{name}",
            tensor,
            p.PAGED_KEY_VALUE,
            replicated=(allow_replicated and (name.endswith(".index_k") or config is None or config.n_kv_heads == 1)),
        )
        for name, tensor in pool.pages.items()
    ]
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
        *kv_regions,
    ]
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    vision = {**VISION, "feature_slots": image_slots} if vision_enabled else None
    frontend = frontend_contract(include_vision=vision_enabled)
    has_mtp_planes = any(name.startswith("mtp.") for name in pool.pages) or any(
        region.name.startswith("mtp.") for region in getattr(pool.layout, "regions", ())
    )
    if has_mtp_planes:
        has_mtp_scales = (
            "mtp.key_scales" in pool.pages
            or "mtp.value_scales" in pool.pages
            or any(
                region.name in ("mtp.key_scales", "mtp.value_scales")
                for region in getattr(pool.layout, "regions", ())
            )
        )
        if hasattr(pool, "mtp_uses_fp8_kv"):
            mtp_fp8_kv_cache = bool(pool.mtp_uses_fp8_kv)
            if mtp_fp8_kv_cache != has_mtp_scales:
                raise ValueError(
                    f"Mistral 5 state pool mtp_uses_fp8_kv={mtp_fp8_kv_cache} disagrees with MTP scale planes"
                )
        elif has_mtp_scales:
            raise ValueError(
                "Mistral 5 state pool with FP8 MTP scale planes must explicitly declare mtp_uses_fp8_kv"
            )
        else:
            mtp_fp8_kv_cache = False
    else:
        mtp_fp8_kv_cache = False
    field_encoding = (
        partial(checkpoint_encoding, mtp_fp8_kv_cache=True)
        if mtp_fp8_kv_cache
        else checkpoint_encoding
    )

    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=field_encoding),
        regions=regions,
        graphs=graphs,
        vision=vision,
        frontend=frontend,
        core_parameters=core_parameters,
    )


__all__ = [
    "VISION",
    "checkpoint_encoding",
    "prepare",
]
