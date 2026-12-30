# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replicated lightweight weight container for read-only GlobalKVTap cross-attention bridges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

ALLOWED_GLOBAL_KV_TAP_PLACEMENTS = frozenset({"post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"})
DEFAULT_GLOBAL_KV_TAP_PREFIXES = (
    "mtp.2.global_kv_tap",
    "mtp.1.global_kv_tap",
    "model.layers.mtp.2.global_kv_tap",
    "model.layers.mtp.1.global_kv_tap",
    "global_kv_tap",
)
REQUIRED_GLOBAL_KV_TAP_SUFFIXES = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)
_ALLOWED_GLOBAL_KV_TAP_DTYPES = (torch.bfloat16, torch.float32, torch.float16)


def default_global_kv_tap_placement_for_prefix(prefix: str | None) -> str:
    """Infer default GlobalKVTap placement from a resolved tensor key prefix."""
    if isinstance(prefix, str):
        norm = prefix.rstrip(".")
        if norm in ("mtp.1.global_kv_tap", "model.layers.mtp.1.global_kv_tap"):
            return "pre_mtp1_ffn"
    return "post_mtp2"


def validate_global_kv_tap_config(
    *,
    placement: str | None = "post_mtp2",
    index_widen_width: int | None = 1,
    max_batch: int | None = 15,
) -> tuple[str, int, int]:
    """Validate optional GlobalKVTap placement, index widening width, and max batch gate."""
    resolved_placement = "post_mtp2" if placement is None else str(placement)
    if resolved_placement not in ALLOWED_GLOBAL_KV_TAP_PLACEMENTS:
        raise ValueError(
            f"Unsupported global_kv_tap placement {resolved_placement!r}; "
            f"allowed: {sorted(ALLOWED_GLOBAL_KV_TAP_PLACEMENTS)}"
        )
    resolved_widen = 1 if index_widen_width is None else index_widen_width
    if isinstance(resolved_widen, bool) or not isinstance(resolved_widen, int):
        raise ValueError(f"global_kv_tap.index_widen_width must be an integer, got {resolved_widen!r}")
    if not 1 <= resolved_widen <= 16:
        raise ValueError(
            f"global_kv_tap.index_widen_width must be in [1, 16], got {resolved_widen}"
        )
    resolved_max_batch = 15 if max_batch is None else max_batch
    if isinstance(resolved_max_batch, bool) or not isinstance(resolved_max_batch, int) or resolved_max_batch < 0:
        raise ValueError(f"global_kv_tap.max_batch must be a non-negative integer, got {resolved_max_batch!r}")
    return resolved_placement, resolved_widen, resolved_max_batch


def resolve_manifest_global_kv_tap_config(
    gkv_meta: Mapping[str, Any] | None,
) -> tuple[bool, str, int, int, str | None]:
    """Extract validated GlobalKVTap fields from manifest metadata, short-circuiting disabled entries."""
    if not isinstance(gkv_meta, Mapping) or not bool(gkv_meta.get("enabled", False)):
        return False, "post_mtp2", 1, 15, None
    raw_prefix = gkv_meta.get("prefix")
    gkv_prefix = str(raw_prefix) if isinstance(raw_prefix, str) and raw_prefix else None
    raw_placement = gkv_meta.get("placement")
    default_placement = default_global_kv_tap_placement_for_prefix(gkv_prefix)
    gkv_placement, gkv_widen_width, gkv_max_batch = validate_global_kv_tap_config(
        placement=default_placement if raw_placement is None else raw_placement,
        index_widen_width=gkv_meta.get("index_widen_width"),
        max_batch=gkv_meta.get("max_batch"),
    )
    return True, gkv_placement, gkv_widen_width, gkv_max_batch, gkv_prefix


def resolve_global_kv_tap_prefix(
    keys: Mapping[str, Any],
    prefix: str | None = None,
    *,
    fallback_prefixes: tuple[str, ...] = DEFAULT_GLOBAL_KV_TAP_PREFIXES,
) -> str | None:
    """Resolve the tensor key prefix of GlobalKVTap weights present in ``keys``, or ``None``.

    When ``prefix`` is provided, only that prefix and its ``model.layers.`` toggle are probed;
    ``fallback_prefixes`` is consulted only when ``prefix is None``.
    """
    candidates: list[str] = []
    if prefix is not None:
        norm = prefix.rstrip(".")
        candidates.append(norm)
        if norm.startswith("model.layers."):
            candidates.append(norm.removeprefix("model.layers."))
        elif norm:
            candidates.append(f"model.layers.{norm}")
    else:
        for cand in fallback_prefixes:
            candidates.append(cand.rstrip("."))
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        key_prefix = f"{cand}." if cand else ""
        if any(f"{key_prefix}{s}" in keys for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES):
            return cand
    return None


@weight_container(("in_norm", "q_down", "q_norm", "q_up", "attn_sink", "o_down", "o_up"))
@dataclass(frozen=True)
class GlobalKVTapWeights:
    """Replicated zero-VRAM read-only Global-KV cross-attention bridge weights.

    All seven weight tensors are authored floating-point parameters (BF16 projections and
    norms plus FP32 ``attn_sink``), never quantized. ``placement`` and ``max_batch`` are
    consumer-side routing metadata fields not enforced by ``PreparedGlobalKVTap``.
    """

    in_norm: torch.Tensor
    q_down: torch.Tensor
    q_norm: torch.Tensor
    q_up: torch.Tensor
    attn_sink: torch.Tensor
    o_down: torch.Tensor
    o_up: torch.Tensor
    num_heads: int
    head_dim: int
    q_rank: int
    o_rank: int
    kv_source_layer: int
    index_source_layer: int
    placement: str = "post_mtp2"
    index_widen_width: int = 1
    max_batch: int = 15

    @property
    def dim(self) -> int:
        return int(self.in_norm.shape[0])

    @property
    def parameter_count(self) -> int:
        return sum(
            int(t.numel())
            for t in (
                self.in_norm,
                self.q_down,
                self.q_norm,
                self.q_up,
                self.attn_sink,
                self.o_down,
                self.o_up,
            )
        )

    @classmethod
    def _validate_and_build(
        cls,
        *,
        in_norm: torch.Tensor,
        q_down: torch.Tensor,
        q_norm: torch.Tensor,
        q_up: torch.Tensor,
        attn_sink: torch.Tensor,
        o_down: torch.Tensor,
        o_up: torch.Tensor,
        head_dim: int,
        kv_source_layer: int,
        index_source_layer: int,
        placement: str | None = "post_mtp2",
        index_widen_width: int | None = 1,
        max_batch: int | None = 15,
    ) -> "GlobalKVTapWeights":
        resolved_placement, resolved_widen, resolved_max_batch = validate_global_kv_tap_config(
            placement=placement,
            index_widen_width=index_widen_width,
            max_batch=max_batch,
        )
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError(f"global_kv_tap.head_dim must be a positive integer, got {head_dim!r}")
        if isinstance(kv_source_layer, bool) or not isinstance(kv_source_layer, int) or kv_source_layer < 0:
            raise ValueError(
                f"global_kv_tap.kv_source_layer must be a non-negative integer, got {kv_source_layer!r}"
            )
        if isinstance(index_source_layer, bool) or not isinstance(index_source_layer, int) or index_source_layer < 0:
            raise ValueError(
                f"global_kv_tap.index_source_layer must be a non-negative integer, got {index_source_layer!r}"
            )
        if in_norm.ndim != 1 or int(in_norm.shape[0]) <= 0:
            raise ValueError(f"global_kv_tap.in_norm must be 1D with positive size, got {tuple(in_norm.shape)}")
        dim = int(in_norm.shape[0])
        if q_down.ndim != 2 or int(q_down.shape[1]) != dim or int(q_down.shape[0]) <= 0:
            raise ValueError(f"global_kv_tap.q_down must have shape [q_rank, {dim}], got {tuple(q_down.shape)}")
        q_rank = int(q_down.shape[0])
        if q_norm.ndim != 1 or int(q_norm.shape[0]) != q_rank:
            raise ValueError(f"global_kv_tap.q_norm must have shape ({q_rank},), got {tuple(q_norm.shape)}")
        if (
            q_up.ndim != 2
            or int(q_up.shape[1]) != q_rank
            or int(q_up.shape[0]) <= 0
            or int(q_up.shape[0]) % head_dim != 0
        ):
            raise ValueError(
                f"global_kv_tap.q_up must have shape [H*{head_dim}, {q_rank}], got {tuple(q_up.shape)}"
            )
        num_heads = int(q_up.shape[0]) // head_dim
        if attn_sink.ndim != 1 or int(attn_sink.shape[0]) != num_heads:
            raise ValueError(
                f"global_kv_tap.attn_sink must have shape ({num_heads},), got {tuple(attn_sink.shape)}"
            )
        if o_down.ndim != 2 or int(o_down.shape[1]) != num_heads * head_dim or int(o_down.shape[0]) <= 0:
            raise ValueError(
                f"global_kv_tap.o_down must have shape [o_rank, {num_heads * head_dim}], got {tuple(o_down.shape)}"
            )
        o_rank = int(o_down.shape[0])
        if o_up.ndim != 2 or tuple(o_up.shape) != (dim, o_rank):
            raise ValueError(
                f"global_kv_tap.o_up must have shape ({dim}, {o_rank}), got {tuple(o_up.shape)}"
            )
        for name, tensor in (
            ("in_norm", in_norm),
            ("q_down", q_down),
            ("q_norm", q_norm),
            ("q_up", q_up),
            ("attn_sink", attn_sink),
            ("o_down", o_down),
            ("o_up", o_up),
        ):
            if tensor.dtype not in _ALLOWED_GLOBAL_KV_TAP_DTYPES:
                raise ValueError(
                    f"global_kv_tap.{name} must be an unquantized floating-point tensor "
                    f"(bfloat16, float32, or float16), got {tensor.dtype}"
                )
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"global_kv_tap.{name} contains non-finite values")
            record_numeric_tensor(tensor)
        return cls(
            in_norm=in_norm,
            q_down=q_down,
            q_norm=q_norm,
            q_up=q_up,
            attn_sink=attn_sink,
            o_down=o_down,
            o_up=o_up,
            num_heads=num_heads,
            head_dim=head_dim,
            q_rank=q_rank,
            o_rank=o_rank,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
            placement=resolved_placement,
            index_widen_width=resolved_widen,
            max_batch=resolved_max_batch,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        kv_source_layer: int,
        index_source_layer: int,
        prefix: str | None = None,
        head_dim: int = 512,
        placement: str | None = None,
        index_widen_width: int | None = 1,
        max_batch: int | None = 15,
    ) -> "GlobalKVTapWeights":
        """Validate and upload floating-point ``GlobalKVTap`` tensors to persistent device storage."""
        dev = torch.device(device)
        if prefix is None:
            resolved_prefix = resolve_global_kv_tap_prefix(tensors, None)
            if resolved_prefix is None:
                resolved_prefix = "mtp.2.global_kv_tap"
        else:
            resolved_prefix = prefix.rstrip(".")
        resolved_placement = (
            default_global_kv_tap_placement_for_prefix(resolved_prefix)
            if placement is None
            else placement
        )
        key_prefix = f"{resolved_prefix}." if resolved_prefix else ""
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in tensors]
        if missing:
            raise KeyError(f"GlobalKVTap missing required tensors: {missing}")

        def _upload(suffix: str, dtype: torch.dtype) -> torch.Tensor:
            src = tensors[f"{key_prefix}{suffix}"]
            if src.dtype not in _ALLOWED_GLOBAL_KV_TAP_DTYPES:
                raise ValueError(
                    f"GlobalKVTap tensor {key_prefix}{suffix!r} must be unquantized floating-point "
                    f"(bfloat16, float32, or float16), got {src.dtype}"
                )
            return persistent_copy(src.detach().to(device=dev, dtype=dtype).contiguous())

        return cls._validate_and_build(
            in_norm=_upload("in_norm.weight", torch.bfloat16),
            q_down=_upload("q_down.weight", torch.bfloat16),
            q_norm=_upload("q_norm.weight", torch.bfloat16),
            q_up=_upload("q_up.weight", torch.bfloat16),
            attn_sink=_upload("attn_sink", torch.float32),
            o_down=_upload("o_down.weight", torch.bfloat16),
            o_up=_upload("o_up.weight", torch.bfloat16),
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
            placement=resolved_placement,
            index_widen_width=index_widen_width,
            max_batch=max_batch,
        )

    @classmethod
    def load_from_loader(
        cls,
        loader,
        *,
        kv_source_layer: int,
        index_source_layer: int,
        prefix: str | None = None,
        fallback_prefixes: tuple[str, ...] = DEFAULT_GLOBAL_KV_TAP_PREFIXES,
        head_dim: int = 512,
        placement: str | None = None,
        index_widen_width: int | None = 1,
        max_batch: int | None = 15,
    ) -> "GlobalKVTapWeights | None":
        """Load optional floating-point ``GlobalKVTap`` tensors from a weight loader; return ``None`` when absent."""
        sources = getattr(loader, "_sources", None)
        if not isinstance(sources, Mapping):
            return None
        resolved_prefix = resolve_global_kv_tap_prefix(
            sources, prefix, fallback_prefixes=fallback_prefixes
        )
        if resolved_prefix is None:
            return None
        resolved_placement = (
            default_global_kv_tap_placement_for_prefix(resolved_prefix)
            if placement is None
            else placement
        )
        key_prefix = f"{resolved_prefix}." if resolved_prefix else ""
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in sources]
        if missing:
            raise KeyError(f"Incomplete GlobalKVTap tensor set in checkpoint; missing: {missing}")
        for suffix in REQUIRED_GLOBAL_KV_TAP_SUFFIXES:
            meta = sources[f"{key_prefix}{suffix}"]
            src_dtype = getattr(meta, "dtype", None)
            if isinstance(src_dtype, torch.dtype) and src_dtype not in _ALLOWED_GLOBAL_KV_TAP_DTYPES:
                raise ValueError(
                    f"GlobalKVTap checkpoint tensor {key_prefix}{suffix!r} must be unquantized floating-point "
                    f"(bfloat16, float32, or float16), got {src_dtype}"
                )
        loader._require_open()
        in_norm = loader._queue_tensor(f"{key_prefix}in_norm.weight", dtype=torch.bfloat16)
        q_down = loader._queue_tensor(f"{key_prefix}q_down.weight", dtype=torch.bfloat16)
        q_norm = loader._queue_tensor(f"{key_prefix}q_norm.weight", dtype=torch.bfloat16)
        q_up = loader._queue_tensor(f"{key_prefix}q_up.weight", dtype=torch.bfloat16)
        o_down = loader._queue_tensor(f"{key_prefix}o_down.weight", dtype=torch.bfloat16)
        o_up = loader._queue_tensor(f"{key_prefix}o_up.weight", dtype=torch.bfloat16)
        attn_sink = loader._queue_tensor(f"{key_prefix}attn_sink", dtype=torch.float32)
        loader._session.flush()
        return cls._validate_and_build(
            in_norm=in_norm,
            q_down=q_down,
            q_norm=q_norm,
            q_up=q_up,
            attn_sink=attn_sink,
            o_down=o_down,
            o_up=o_up,
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
            placement=resolved_placement,
            index_widen_width=index_widen_width,
            max_batch=max_batch,
        )


__all__ = [
    "ALLOWED_GLOBAL_KV_TAP_PLACEMENTS",
    "DEFAULT_GLOBAL_KV_TAP_PREFIXES",
    "GlobalKVTapWeights",
    "REQUIRED_GLOBAL_KV_TAP_SUFFIXES",
    "default_global_kv_tap_placement_for_prefix",
    "resolve_global_kv_tap_prefix",
    "resolve_manifest_global_kv_tap_config",
    "validate_global_kv_tap_config",
]
