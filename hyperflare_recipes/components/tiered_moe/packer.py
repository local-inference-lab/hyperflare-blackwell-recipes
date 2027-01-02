# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Predictor checkpoint schema, configuration, slab layout, and external extent packer."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from typing import TYPE_CHECKING, Any, ClassVar
import uuid

import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.bvt_moe import (
    BVT_N32K64_RATE_IDS,
    BVT_N32K64_RATE_K_STEP,
    BVT_N32K64_RATE_S_BITS,
    _ALLOWED_LUT_TENSOR_KEYS,
    _ALLOWED_W2_LUT_TENSOR_KEYS,
    _N32K64_DUAL2_DELTA3_RATE_IDS,
    _N32K64_DUAL2_RATE_IDS,
    _N32K64_RATE_SB_BYTES,
    _resolve_lut_key,
    _resolve_matrix_sign_xor_modes,
    _runtime_supported_dual2_rates,
    _validate_lut_tensor,
)
from hyperflare_recipes.components.tiered_moe.ops import (
    require_nvfp4_w1_rows,
    temporary_expert_loading,
)
from hyperflare_recipes.components.weights import (
    W4A8_WEIGHT_PACK_STANDARD,
    expert_w4a8_weight_pack,
    normalize_w4a8_weight_pack as _normalize_w4a8_weight_pack,
    retained_storage_context,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

ALIGN_4K = 4096
DEFAULT_RING_CAPACITY = 1024
DEFAULT_COMPLETION_SLOTS = 8192
SEGMENT_TARGET_BYTES = 4 << 30  # ~4 GiB per 4 KiB-aligned external extent shard
SCALES_CACHE_VERSION = 2
CANONICAL_SEGMENT_MAX_BYTES = 2 << 30  # 2 GiB whole-record cap for canonical atom and SFB segments
MAX_CANONICAL_ATOMS_PER_EXPERT = 254  # n_cmds = atoms_per_expert + 1 <= 255 fits in uint8_t
CANONICAL_ATOM_FORMAT = "canonical_mxfp4_atom_v2"
CANONICAL_SFB_FORMAT = "canonical_mxfp4_sfb_v2"
CANONICAL_DIR_FORMAT = "canonical_mxfp4_v2"

DEFAULT_PREDICTOR_REPOSITORY = "local-inference-lab/hyperflare-offload-predictors"
DEFAULT_PREDICTOR_REVISION = "1ce9d152dbce94db317fa7314e11530b0d27520d"
DEFAULT_PREDICTOR_REVISIONS: Mapping[str, str] = {
    "deepseek41-trellismx-2.35bpw": "b09964561d8f5cfdf5667c5bdd09733faa5db0c6",
}
DEFAULT_PREDICTOR_MODELS: frozenset[str] = frozenset({
    "glm53",
    "qwen38",
    "deepseek41",
    "deepseek41-trellismx-2.35bpw",
})


def default_predictor_revision(model_tag: str) -> str:
    """Return the pinned Hugging Face revision for a published offload predictor tag."""
    return DEFAULT_PREDICTOR_REVISIONS.get(model_tag, DEFAULT_PREDICTOR_REVISION)

MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128
SHADOW_ATTN_DIM = 256

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in", "shared.e_up",
    "shared.gru_ns", "shared.gru_nu",
    "shared.gru_gz_w", "shared.gru_gz_b",
    "shared.gru_gr_w", "shared.gru_gr_b",
    "shared.gru_gc_w", "shared.gru_gc_b",
    "shared.da_nw", "shared.da_qw", "shared.da_kvw", "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)
SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a", "lora_b", "p_in_b", "e_emb", "film_g", "film_b", "q_dma_w", "q_dma_b",
)
SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g", "nv_film_b", "q_nvme_w", "q_nvme_b",
)
SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
SHADOW_LAYER_QUANT_KEYS: frozenset[str] = frozenset({"lora_a", "lora_b", "e_emb", "q_dma_w", "q_nvme_w"})
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")
SHADOW_CTX_KEYS: tuple[str, ...] = (
    "ctx.norm_w",
    "ctx.fc1_w",
    "ctx.fc1_b",
    "ctx.fc2_w",
    "ctx.fc2_b",
)
SHADOW_CTX_OPTIONAL_KEYS: tuple[str, ...] = (
    "ctx.h0_gate",
    "ctx.h0_null",
    "ctx.meta",
)

ROUTER_SCORE_MODES: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}

try:
    from b12x.moe._shared.p8.rates import (
        RATE_CODE as TRELLIS_RATE_CODE,
        RATE_TILE_U32 as TRELLIS_RATE_TILE_U32,
        normalize_rate_set as normalize_trellis_rate_set,
    )
except ImportError:
    TRELLIS_RATE_CODE: dict[str, int] = {"k2": 0, "p25": 1, "k3": 2, "k4": 3, "k5": 4}
    TRELLIS_RATE_TILE_U32: dict[str, int] = {"k2": 16, "p25": 20, "k3": 24, "k4": 32, "k5": 40}

    def normalize_trellis_rate_set(raw: str) -> tuple[str, ...]:
        return tuple(r.strip() for r in raw.split(",") if r.strip())


def trellis_min_dummy_pool_bytes(num_experts: int, hidden_size: int, intermediate_size: int) -> int:
    """Return the minimum placeholder byte pool size required for external-pool P8NativeTPMoE init."""
    return max(32 << 20, num_experts * max(2 * intermediate_size, hidden_size) * 16)


def _bvt_k_step_map(
    rate_ids: Sequence[int] | None = None,
    rate_k_step: Sequence[int] | None = None,
) -> dict[int, int]:
    canonical = {int(rid): int(sb) // 128 for rid, sb in _N32K64_RATE_SB_BYTES.items()}
    if rate_ids is None and rate_k_step is None:
        return canonical
    ids = tuple(int(x) for x in (BVT_N32K64_RATE_IDS if rate_ids is None else rate_ids))
    steps = tuple(int(x) for x in (BVT_N32K64_RATE_K_STEP if rate_k_step is None else rate_k_step))
    if len(ids) != len(steps) or not ids:
        raise ValueError(f"BVT rate_ids {ids} and rate_k_step {steps} must be non-empty and equal length")
    resolved = dict(zip(ids, steps, strict=True))
    # Preserve canonical 10-rate dual-plane sizes {8, 9, 10, 12} when manifests declare only the 6 base rates.
    for rid, k_step in canonical.items():
        if rid in _N32K64_DUAL2_RATE_IDS and rid not in resolved:
            resolved[rid] = k_step
    return resolved


def bvt_rate_w1_w2_bytes(
    hidden_size: int,
    atom_intermediate_size: int,
    r1: int,
    r2: int,
    *,
    gated: bool = True,
    tile_layout: str = "hyb_n32k64",
    rate_ids: Sequence[int] | None = None,
    rate_k_step: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Return exact per-atom ``(w1_bytes, w2_bytes)`` for one BVT ``(r1, r2)`` rate class."""
    H = int(hidden_size)
    I_atom = int(atom_intermediate_size)
    if H <= 0 or I_atom <= 0 or (H % 64) != 0 or (I_atom % 64) != 0:
        raise ValueError(
            f"BVT requires positive hidden_size ({H}) and atom_intermediate_size ({I_atom}) divisible by 64"
        )
    if str(tile_layout).strip() != "hyb_n32k64":
        raise ValueError(f"tiered BVT offload requires tile_layout='hyb_n32k64', got {tile_layout!r}")
    k_step_by_id = _bvt_k_step_map(rate_ids, rate_k_step)
    if int(r1) not in k_step_by_id or int(r2) not in k_step_by_id:
        raise ValueError(f"unsupported BVT rate pair {(int(r1), int(r2))}; known rate_ids={sorted(k_step_by_id)}")
    w1_rows = 2 * I_atom if gated else I_atom
    num1 = w1_rows * H * k_step_by_id[int(r1)]
    num2 = H * I_atom * k_step_by_id[int(r2)]
    if (num1 % 16) != 0 or (num2 % 16) != 0:
        raise ValueError(f"BVT byte calculation not byte-aligned for H={H}, I_atom={I_atom}, rates={(r1, r2)}")
    w1_b = num1 // 16
    w2_b = num2 // 16
    if (w1_b % ALIGN_4K) != 0 or (w2_b % ALIGN_4K) != 0:
        raise ValueError(
            f"BVT per-atom extent bytes must be exact 4 KiB multiples (0 padding): "
            f"got w1={w1_b}, w2={w2_b} for H={H}, I_atom={I_atom}, rates={(r1, r2)}"
        )
    return w1_b, w2_b


def bvt_min_dummy_pool_bytes(rate_bytes: Sequence[int]) -> int:
    """Minimum placeholder pool size covering at least one full max-rate BVT expert slab."""
    max_b = max((int(b) for b in rate_bytes), default=0)
    return max(max_b, 2 << 20)


def layer_transient_scope(storage: Any = None):
    """Return an isolated per-layer CoreStorage transient scope when outside an outer retention scope."""
    if storage is None:
        from ignition.preparation.persistent import active_core_storage

        storage = active_core_storage()
    if storage is not None and not storage._retention_scope:
        return storage.transient()
    return contextlib.nullcontext()


def trellismx_lcm_atom_bytes(
    rate: str,
    *,
    hidden: int,
    global_intermediate: int,
    lcm_shards: int,
) -> tuple[int, int]:
    """Return ``(half_atom_bytes, atom_bytes)`` for one ``[gate, up, down]`` LCM canonical atom."""
    if rate not in TRELLIS_RATE_TILE_U32:
        raise ValueError(f"unsupported TrellisMX rate {rate!r}")
    if lcm_shards <= 0 or global_intermediate % lcm_shards != 0:
        raise ValueError(
            f"global_intermediate={global_intermediate} must be divisible by lcm_shards={lcm_shards}"
        )
    atom_inter = global_intermediate // lcm_shards
    if hidden % 16 != 0 or atom_inter % 16 != 0:
        raise ValueError(
            f"TrellisMX LCM atoms require 16-aligned tiles; got hidden={hidden}, atom_inter={atom_inter}"
        )
    tile_bytes = 4 * TRELLIS_RATE_TILE_U32[rate]
    half_atom_bytes = (hidden // 16) * (atom_inter // 16) * tile_bytes
    return half_atom_bytes, 3 * half_atom_bytes


def pack_trellismx_lcm_atoms(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, str],
    *,
    lcm_shards: int,
    align_bytes: int = ALIGN_4K,
) -> tuple[dict[int, torch.Tensor], dict[str, tuple[int, int, int]]]:
    """Slice one TP-rank (or TP=1 full) TrellisMX layer into canonical rate-grouped LCM shard slabs.

    Each returned shard ``s`` (for the ``C = lcm_shards // src_tp`` canonical shards owned by ``rank``)
    is a flat contiguous ``uint8`` tensor grouped contiguously by rate in ``meta["rate_set"]`` order.
    Within each rate group, expert slot ``j`` stores ``[gate_atom | up_atom | down_atom]`` with
    exact ``align_bytes`` (4 KiB) alignment and zero padding.

    Returns ``(shard_bytes, rate_layout)`` where ``rate_layout[rate] = (source_offset, atom_bytes, count)``.
    """
    src_tp = int(meta.get("tp_size", meta.get("world_size", "1")))
    src_rank = int(meta.get("rank", "0"))
    hidden = int(meta["hidden_size"])
    local_inter = int(meta["local_intermediate_size"])
    global_inter = local_inter * src_tp
    if lcm_shards <= 0 or lcm_shards % src_tp != 0:
        raise ValueError(f"lcm_shards={lcm_shards} must be a positive multiple of source tp_size={src_tp}")
    if not (0 <= src_rank < src_tp):
        raise ValueError(f"source rank={src_rank} out of range for source tp_size={src_tp}")

    chunks_per_rank = lcm_shards // src_tp
    atom_inter = global_inter // lcm_shards
    atom_tiles = atom_inter // 16
    rates_u8 = tensors["expert_rate_u8"].detach().cpu().contiguous()
    rate_set = normalize_trellis_rate_set(meta.get("rate_set", "k2,p25,k3,k4"))

    shard_ids = [src_rank * chunks_per_rank + c for c in range(chunks_per_rank)]
    shard_parts: dict[int, list[torch.Tensor]] = {sid: [] for sid in shard_ids}
    rate_layout: dict[str, tuple[int, int, int]] = {}
    running_offset = 0

    for rate in rate_set:
        code = TRELLIS_RATE_CODE[rate]
        count = int((rates_u8 == code).sum().item())
        if count == 0:
            continue
        half_atom_bytes, atom_bytes = trellismx_lcm_atom_bytes(
            rate,
            hidden=hidden,
            global_intermediate=global_inter,
            lcm_shards=lcm_shards,
        )
        if align_bytes > 0 and (atom_bytes % align_bytes) != 0:
            raise ValueError(
                f"TrellisMX LCM atom for rate={rate!r} (M={lcm_shards}) is {atom_bytes} B, "
                f"not aligned to {align_bytes} B"
            )
        w13 = tensors[f"w13_trellis_{rate}"].detach().cpu().contiguous()
        w2 = tensors[f"w2_trellis_{rate}"].detach().cpu().contiguous()
        tile_i16 = 2 * TRELLIS_RATE_TILE_U32[rate]
        expected_w13 = (2, count, hidden // 16, local_inter // 16, tile_i16)
        expected_w2 = (count, local_inter // 16, hidden // 16, tile_i16)
        if tuple(w13.shape) != expected_w13:
            raise ValueError(f"w13_trellis_{rate} expected {expected_w13}, got {tuple(w13.shape)}")
        if tuple(w2.shape) != expected_w2:
            raise ValueError(f"w2_trellis_{rate} expected {expected_w2}, got {tuple(w2.shape)}")

        rate_layout[rate] = (running_offset, atom_bytes, count)
        running_offset += count * atom_bytes

        for c, sid in enumerate(shard_ids):
            t0 = c * atom_tiles
            gate_c = w13[0, :, :, t0 : t0 + atom_tiles, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            up_c = w13[1, :, :, t0 : t0 + atom_tiles, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            down_c = w2[:, t0 : t0 + atom_tiles, :, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            packed = torch.cat((gate_c, up_c, down_c), dim=1).reshape(-1).contiguous()
            shard_parts[sid].append(packed)

    shard_bytes = {
        sid: (torch.cat(parts, dim=0).contiguous() if parts else torch.empty((0,), dtype=torch.uint8))
        for sid, parts in shard_parts.items()
    }
    return shard_bytes, rate_layout


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _write_bytes_atomic(path, json.dumps(payload, indent=2).encode("utf-8"))


def _save_torch_atomic(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        digest = _file_sha256(tmp)
        tmp.replace(path)
        return digest
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _safe_rel_subdir(parent: Path, name: Any) -> Path | None:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    return parent / name


def _has_trustworthy_checkpoint_key(checkpoint_key: str | None) -> bool:
    return isinstance(checkpoint_key, str) and bool(checkpoint_key) and not checkpoint_key.startswith("hdr:")


def _validate_n64_geometry(size_n: int, group_rows: int, q_cols: int, *, label: str = "N64 W4A8") -> None:
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"{label}: size_n must be a positive integer, got {size_n!r}")
    if type(group_rows) is not int or group_rows <= 0:
        raise ValueError(f"{label}: group_rows must be a positive integer, got {group_rows!r}")
    if type(q_cols) is not int or q_cols <= 0:
        raise ValueError(f"{label}: q_cols must be a positive integer, got {q_cols!r}")
    if size_n % group_rows != 0:
        raise ValueError(f"{label}: size_n ({size_n}) must be divisible by group_rows ({group_rows})")
    if group_rows % 32 != 0:
        raise ValueError(f"{label}: group_rows ({group_rows}) must be a multiple of 32")
    if q_cols % 4 != 0:
        raise ValueError(f"{label}: q_cols ({q_cols}, K={q_cols * 8}) must be a multiple of 4 (K % 32 == 0)")


@lru_cache(maxsize=32)
def _w4a8_n64_perm_indices(size_n: int, group_rows: int, q_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(forward_src_idx, inverse_dst_idx)`` int64 permutations for b12x N64 W4A8 repack.

    ``forward_src_idx[dst_word] = logical_word`` matches b12x ``_qweight_to_w4a8_n64_kernel`` with
    ``row_rotation = 0``; ``inverse_dst_idx[logical_word] = dst_word`` recovers exact logical order.
    """
    _validate_n64_geometry(size_n, group_rows, q_cols)
    expert_words = size_n * q_cols
    local = torch.arange(expert_words, dtype=torch.int64)
    group_words = group_rows * q_cols
    group = local // group_words
    group_local = local - group * group_words

    full_n_tiles = group_rows // 128
    full_n_words = full_n_tiles * 128 * q_cols
    if group_rows % 128:
        n_tail = group_local >= full_n_words
        nt = torch.where(n_tail, full_n_tiles, group_local // (128 * q_cols))
        n_rows = torch.where(n_tail, group_rows % 128, 128)
        within_n = torch.where(
            n_tail,
            group_local - full_n_words,
            group_local - nt * 128 * q_cols,
        )
    else:
        nt = group_local // (128 * q_cols)
        n_rows = torch.full_like(local, 128)
        within_n = group_local - nt * 128 * q_cols

    full_k_tiles = q_cols // 16
    full_k_words = full_k_tiles * n_rows * 16
    if q_cols % 16:
        k_tail = within_n >= full_k_words
        kt = torch.where(k_tail, full_k_tiles, within_n // (n_rows * 16))
        within_kt = torch.where(
            k_tail,
            within_n - full_k_words,
            within_n - kt * n_rows * 16,
        )
    else:
        kt = within_n // (n_rows * 16)
        within_kt = within_n - kt * n_rows * 16

    n32_count = n_rows // 32
    k32 = within_kt // (n32_count * 128)
    within_k32 = within_kt - k32 * n32_count * 128
    n32 = within_k32 // 128
    inner = within_k32 - n32 * 128
    n8 = inner & 3
    combined = inner >> 2
    cgrp = combined & 3
    r8 = combined >> 2
    row = group * group_rows + nt * 128 + n32 * 32 + n8 * 8 + r8
    col = kt * 16 + k32 * 4 + cgrp
    fwd_idx = row * q_cols + col
    inv_idx = torch.empty_like(fwd_idx)
    inv_idx[fwd_idx] = local
    return fwd_idx, inv_idx


def _layer_w4a8_weight_pack(impl: Any) -> str:
    return expert_w4a8_weight_pack(impl) or W4A8_WEIGHT_PACK_STANDARD


def _apply_w4a8_canonical_lane_u32(words_c4: torch.Tensor) -> torch.Tensor:
    """Apply canonical ``[4c..4c+3, 16+4c..16+4c+3]`` lane alignment along axis -2 (size 4)."""
    u = words_c4.to(torch.int64) & 0xFFFFFFFF
    w0 = u[..., 0, :]
    w1 = u[..., 1, :]
    w2 = u[..., 2, :]
    w3 = u[..., 3, :]
    c0 = (w0 & 0xFFFF) | ((w2 & 0xFFFF) << 16)
    c1 = ((w0 >> 16) & 0xFFFF) | (((w2 >> 16) & 0xFFFF) << 16)
    c2 = (w1 & 0xFFFF) | ((w3 & 0xFFFF) << 16)
    c3 = ((w1 >> 16) & 0xFFFF) | (((w3 >> 16) & 0xFFFF) << 16)
    stacked = torch.stack((c0, c1, c2, c3), dim=-2)
    return torch.where(stacked >= 0x80000000, stacked - 0x100000000, stacked).to(torch.int32)


def _invert_w4a8_canonical_lane_u32(words_c4: torch.Tensor) -> torch.Tensor:
    """Invert :func:`_apply_w4a8_canonical_lane_u32` along axis -2 (size 4)."""
    u = words_c4.to(torch.int64) & 0xFFFFFFFF
    c0 = u[..., 0, :]
    c1 = u[..., 1, :]
    c2 = u[..., 2, :]
    c3 = u[..., 3, :]
    w0 = (c0 & 0xFFFF) | ((c1 & 0xFFFF) << 16)
    w1 = (c2 & 0xFFFF) | ((c3 & 0xFFFF) << 16)
    w2 = ((c0 >> 16) & 0xFFFF) | (((c1 >> 16) & 0xFFFF) << 16)
    w3 = ((c2 >> 16) & 0xFFFF) | (((c3 >> 16) & 0xFFFF) << 16)
    stacked = torch.stack((w0, w1, w2, w3), dim=-2)
    return torch.where(stacked >= 0x80000000, stacked - 0x100000000, stacked).to(torch.int32)


def _apply_w4a8_nibble_split_u32(words: torch.Tensor) -> torch.Tensor:
    """Permute every int32 word's 8 FP4 nibbles ``[n0..n7] -> [n0,n4,n1,n5,n2,n6,n3,n7]``."""
    u = words.to(torch.int64) & 0xFFFFFFFF
    out = (
        (u & 0x0000000F)
        | ((u & 0x000000F0) << 4)
        | ((u & 0x00000F00) << 8)
        | ((u & 0x0000F000) << 12)
        | ((u & 0x000F0000) >> 12)
        | ((u & 0x00F00000) >> 8)
        | ((u & 0x0F000000) >> 4)
        | (u & 0xF0000000)
    )
    return torch.where(out >= 0x80000000, out - 0x100000000, out).to(torch.int32)


def _invert_w4a8_nibble_split_u32(words: torch.Tensor) -> torch.Tensor:
    """Invert :func:`_apply_w4a8_nibble_split_u32` (``[n0,n4,n1,n5,n2,n6,n3,n7] -> [n0..n7]``)."""
    u = words.to(torch.int64) & 0xFFFFFFFF
    out = (
        (u & 0x0000000F)
        | ((u & 0x00000F00) >> 4)
        | ((u & 0x000F0000) >> 8)
        | ((u & 0x0F000000) >> 12)
        | ((u & 0x000000F0) << 12)
        | ((u & 0x0000F000) << 8)
        | ((u & 0x00F00000) << 4)
        | (u & 0xF0000000)
    )
    return torch.where(out >= 0x80000000, out - 0x100000000, out).to(torch.int32)


def repack_w4a8_weight(
    logical: torch.Tensor,
    *,
    size_n: int,
    size_k: int,
    n64_repack: bool,
    group_rows: int | None = None,
    weight_pack: str = "standard",
) -> torch.Tensor:
    """Repack logical MXFP4 ``[E, size_n, size_k // 2]`` uint8 into b12x W4A8 int32 storage."""
    resolved_pack = _normalize_w4a8_weight_pack(weight_pack)
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"size_n must be a positive integer, got {size_n!r}")
    if type(size_k) is not int or size_k <= 0 or size_k % 8 != 0:
        raise ValueError(f"size_k must be a positive multiple of 8, got {size_k!r}")
    if logical.ndim != 3 or logical.dtype != torch.uint8 or tuple(logical.shape[1:]) != (size_n, size_k // 2):
        raise ValueError(
            f"logical MXFP4 weight must be uint8 [E, {size_n}, {size_k // 2}], "
            f"got {logical.dtype} {tuple(logical.shape)}"
        )
    E = int(logical.shape[0])
    q_cols = size_k // 8
    src_i32 = logical.contiguous().view(torch.int32).reshape(E, size_n, q_cols)
    if n64_repack:
        g_rows = size_n if group_rows is None else int(group_rows)
        _validate_n64_geometry(size_n, g_rows, q_cols, label="repack_w4a8_weight")
        fwd_idx, _ = _w4a8_n64_perm_indices(size_n, g_rows, q_cols)
        if fwd_idx.device != src_i32.device:
            fwd_idx = fwd_idx.to(device=src_i32.device)
        out = src_i32.reshape(E, size_n * q_cols).index_select(1, fwd_idx).contiguous()
        if resolved_pack == "canonical_presplit":
            # Every (group, nt, kt, k32, n32) block has inner shape (r8=8, cgrp=4, n8=4).
            out_c4 = out.reshape(E, -1, 4, 4)
            out_c4 = _apply_w4a8_canonical_lane_u32(out_c4)
            out_c4 = _apply_w4a8_nibble_split_u32(out_c4)
            out = out_c4.reshape(E, size_n * q_cols).contiguous()
        return out

    nt = -(-size_n // 256)
    kt = -(-size_k // 128)
    padded_n = nt * 256
    padded_k_words = kt * 16
    if padded_n == size_n and padded_k_words == q_cols:
        padded = src_i32
    elif group_rows not in (None, size_n) and padded_n != size_n:
        half_rows = int(group_rows)
        if half_rows <= 0 or size_n != 2 * half_rows:
            raise ValueError(f"gated RP tail requires size_n == 2 * group_rows, got {size_n} vs {half_rows}")
        half_pad = -(-half_rows // 128) * 128
        padded = torch.zeros((E, padded_n, padded_k_words), dtype=torch.int32, device=src_i32.device)
        padded[:, :half_rows, :q_cols].copy_(src_i32[:, :half_rows, :])
        padded[:, half_pad : half_pad + half_rows, :q_cols].copy_(src_i32[:, half_rows : 2 * half_rows, :])
    else:
        padded = torch.zeros((E, padded_n, padded_k_words), dtype=torch.int32, device=src_i32.device)
        padded[:, :size_n, :q_cols].copy_(src_i32)
    b_perm = padded.reshape(E, nt, 8, 4, 8, kt, 4, 4).permute(0, 1, 5, 6, 2, 4, 7, 3)
    if resolved_pack == "canonical_presplit":
        b_perm = _apply_w4a8_canonical_lane_u32(b_perm)
        b_perm = _apply_w4a8_nibble_split_u32(b_perm)
    return b_perm.contiguous().reshape(E, nt, kt, 4, 8, 32, 4)


def unrepack_w4a8_weight(
    repacked: torch.Tensor,
    *,
    size_n: int,
    size_k: int,
    n64_repack: bool,
    group_rows: int | None = None,
    weight_pack: str = "standard",
) -> torch.Tensor:
    """Invert b12x W4A8 repacked int32 storage back to logical ``[E, size_n, size_k // 2]`` uint8."""
    resolved_pack = _normalize_w4a8_weight_pack(weight_pack)
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"size_n must be a positive integer, got {size_n!r}")
    if type(size_k) is not int or size_k <= 0 or size_k % 8 != 0:
        raise ValueError(f"size_k must be a positive multiple of 8, got {size_k!r}")
    if repacked.ndim < 2:
        raise ValueError(f"repacked W4A8 weight must have at least 2 dims, got {tuple(repacked.shape)}")
    E = int(repacked.shape[0])
    q_cols = size_k // 8
    dst_i32 = repacked.contiguous().view(torch.int32)
    if n64_repack:
        g_rows = size_n if group_rows is None else int(group_rows)
        _validate_n64_geometry(size_n, g_rows, q_cols, label="unrepack_w4a8_weight")
        expected_words = E * size_n * q_cols
        if dst_i32.numel() != expected_words:
            raise ValueError(
                f"N64 repacked weight word count {dst_i32.numel()} != expected {expected_words}"
            )
        flat = dst_i32.reshape(E, size_n * q_cols)
        if resolved_pack == "canonical_presplit":
            flat_c4 = flat.reshape(E, -1, 4, 4)
            flat_c4 = _invert_w4a8_nibble_split_u32(flat_c4)
            flat_c4 = _invert_w4a8_canonical_lane_u32(flat_c4)
            flat = flat_c4.reshape(E, size_n * q_cols).contiguous()
        _, inv_idx = _w4a8_n64_perm_indices(size_n, g_rows, q_cols)
        if inv_idx.device != flat.device:
            inv_idx = inv_idx.to(device=flat.device)
        logical_i32 = flat.index_select(1, inv_idx).contiguous()
        return logical_i32.view(torch.uint8).reshape(E, size_n, size_k // 2)

    nt = -(-size_n // 256)
    kt = -(-size_k // 128)
    expected_words = E * nt * kt * 4096
    if dst_i32.numel() != expected_words:
        raise ValueError(
            f"W4A8 RP repacked weight word count {dst_i32.numel()} != expected {expected_words}"
        )
    dst_perm = dst_i32.reshape(E, nt, kt, 4, 8, 8, 4, 4)
    if resolved_pack == "canonical_presplit":
        dst_perm = _invert_w4a8_nibble_split_u32(dst_perm)
        dst_perm = _invert_w4a8_canonical_lane_u32(dst_perm)
    logical_i32 = (
        dst_perm.permute(0, 1, 4, 7, 5, 2, 3, 6)
        .contiguous()
        .reshape(E, nt * 256, kt * 16)
    )
    if group_rows not in (None, size_n) and nt * 256 != size_n:
        half_rows = int(group_rows)
        half_pad = -(-half_rows // 128) * 128
        logical_i32 = torch.cat(
            (logical_i32[:, :half_rows, :q_cols], logical_i32[:, half_pad : half_pad + half_rows, :q_cols]),
            dim=1,
        ).contiguous()
    else:
        logical_i32 = logical_i32[:, :size_n, :q_cols].contiguous()
    return logical_i32.view(torch.uint8).reshape(E, size_n, size_k // 2)


def unrepack_w4a8_to_logical(
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    n64_repack: bool,
    weight_pack: str = "standard",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover canonical logical ``(w3_up, w1_gate, w2_down)`` uint8 tensors from b12x W4A8 storage."""
    resolved_pack = _normalize_w4a8_weight_pack(weight_pack)
    w13_u8 = unrepack_w4a8_weight(
        w13_rp,
        size_n=2 * intermediate_size,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=intermediate_size,
        weight_pack=resolved_pack,
    )
    w2_u8 = unrepack_w4a8_weight(
        w2_rp,
        size_n=hidden_size,
        size_k=intermediate_size,
        n64_repack=n64_repack,
        group_rows=hidden_size,
        weight_pack=resolved_pack,
    )
    return (
        w13_u8[:, :intermediate_size, :].contiguous(),
        w13_u8[:, intermediate_size:, :].contiguous(),
        w2_u8.contiguous(),
    )


def _is_mxfp4_layer(impl: Any) -> bool:
    """Return True when ``impl`` uses MXFP4 experts (``w4a8_mx`` / ``fp4_e8m0_k32``), regardless of ``w13_layout``."""
    rep = getattr(impl, "representation", None)
    rep_val = getattr(rep, "value", None) if rep is not None else None
    plan = getattr(impl, "plan", None)
    quant_mode = str(getattr(rep, "quant_mode", None) or getattr(plan, "quant_mode", None) or "").lower()
    source_fmt = str(
        getattr(rep_val, "source_format", None) or getattr(plan, "source_format", None) or ""
    ).lower()
    return quant_mode == "w4a8_mx" or source_fmt == "fp4_e8m0_k32"


def _is_w4a8_mxfp4_layer(impl: Any, *, allow_missing_sfb: bool = False) -> bool:
    """Return True when ``impl`` holds canonical-eligible b12x MXFP4 ``w4a8_mx`` (``fp4_e8m0_k32``, ``w13``) repacked experts."""
    rep = getattr(impl, "representation", None)
    if rep is None:
        return False
    rep_val = getattr(rep, "value", None)
    if rep_val is None:
        return False
    plan = getattr(impl, "plan", None)
    quant_mode = str(getattr(rep, "quant_mode", None) or getattr(plan, "quant_mode", None) or "").lower()
    source_fmt = str(
        getattr(rep_val, "source_format", None) or getattr(plan, "source_format", None) or ""
    ).lower()
    w13_layout = str(getattr(plan, "w13_layout", None) or "w13").lower()
    required_attrs = ("w13_rp", "w2_rp") if allow_missing_sfb else ("w13_rp", "w2_rp", "w13_sfb", "w2_sfb")
    return (
        quant_mode == "w4a8_mx"
        and source_fmt == "fp4_e8m0_k32"
        and w13_layout == "w13"
        and all(
            isinstance(getattr(rep_val, attr, None), torch.Tensor)
            for attr in required_attrs
        )
    )


def _segment_slices_for_layer(
    layer_idx: int,
    num_experts: int,
    recs_per_seg: int,
) -> list[tuple[int, int, int, int]]:
    """Split layer ``layer_idx`` records into ``(seg_idx, rec_in_seg, e_start, count)`` slices."""
    out: list[tuple[int, int, int, int]] = []
    e = 0
    while e < num_experts:
        global_rec = layer_idx * num_experts + e
        seg_idx = global_rec // recs_per_seg
        rec_in_seg = global_rec % recs_per_seg
        take = min(num_experts - e, recs_per_seg - rec_in_seg)
        out.append((seg_idx, rec_in_seg, e, take))
        e += take
    return out


@dataclass
class _SegmentWriterState:
    staging_dir: Path | None = None
    seg_idx: int = -1
    recs_in_seg: int = 0
    total_recs: int = 0
    file: Any = None
    _hasher: Any = None
    segment_paths: list[Path] = field(default_factory=list)
    segment_digests: list[str] = field(default_factory=list)

    def _finish_current_segment(self) -> None:
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.file.close()
            self.file = None
            assert self._hasher is not None
            self.segment_digests.append(self._hasher.hexdigest())
            self._hasher = None

    def write_records(
        self,
        packed_u8: torch.Tensor,
        *,
        recs_per_seg: int,
        seg_name_fn: Callable[[int], str],
    ) -> None:
        assert self.staging_dir is not None
        mv = memoryview(packed_u8.contiguous().numpy())
        total = int(packed_u8.shape[0])
        written = 0
        while written < total:
            if self.file is None or self.recs_in_seg >= recs_per_seg:
                self._finish_current_segment()
                self.seg_idx += 1
                self.staging_dir.mkdir(parents=True, exist_ok=True)
                seg_path = self.staging_dir / seg_name_fn(self.seg_idx)
                self.file = seg_path.open("wb")
                self._hasher = hashlib.sha256()
                self.segment_paths.append(seg_path)
                self.recs_in_seg = 0
            take = min(total - written, recs_per_seg - self.recs_in_seg)
            chunk = mv[written : written + take]
            self.file.write(chunk)
            assert self._hasher is not None
            self._hasher.update(chunk)
            self.recs_in_seg += take
            self.total_recs += take
            written += take

    def close(self) -> None:
        self._finish_current_segment()

    def cleanup(self) -> None:
        if self.file is not None:
            try:
                self.file.close()
            finally:
                self.file = None
                self._hasher = None
        if self.staging_dir is not None and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)


@dataclass
class _TrellisAtomWriterState:
    seg_idx: int = -1
    cur_seg_bytes: int = 0
    file: Any = None
    segment_bytes: list[int] = field(default_factory=list)
    layer_placements: list[dict[str, Any]] = field(default_factory=list)

    def write_layer(
        self,
        layer_u8: torch.Tensor,
        *,
        rate_counts: list[int],
        max_seg_bytes: int,
        seg_path_fn: Callable[[int], Path],
    ) -> tuple[int, int]:
        nbytes = int(layer_u8.numel())
        if self.file is None or (self.cur_seg_bytes + nbytes > max_seg_bytes and self.cur_seg_bytes > 0):
            if self.file is not None:
                self.file.flush()
                self.file.close()
                self.segment_bytes.append(self.cur_seg_bytes)
            self.seg_idx += 1
            seg_path = seg_path_fn(self.seg_idx)
            seg_path.parent.mkdir(parents=True, exist_ok=True)
            self.file = seg_path.open("wb")
            self.cur_seg_bytes = 0
        offset = self.cur_seg_bytes
        if nbytes > 0:
            self.file.write(memoryview(layer_u8.contiguous().numpy()))
            self.cur_seg_bytes += nbytes
        self.layer_placements.append({
            "seg_idx": self.seg_idx,
            "offset": offset,
            "nbytes": nbytes,
            "rate_counts": list(rate_counts),
        })
        return self.seg_idx, offset

    def close(self) -> None:
        if self.file is not None:
            self.file.flush()
            self.file.close()
            self.segment_bytes.append(self.cur_seg_bytes)
            self.file = None


def parse_hf_weights_uri(spec: str) -> tuple[str, str, str | None] | None:
    """Parse ``hf://<owner>/<repo>/<filename>[@<revision>]`` into ``(repo_id, filename, revision)``.

    Returns ``None`` for ordinary filesystem paths that do not start with ``hf://``.
    """
    if not spec.startswith("hf://"):
        return None
    rest = spec[len("hf://"):]
    revision: str | None = None
    if "@" in rest:
        rest, rev = rest.rsplit("@", 1)
        if not rev:
            raise ValueError(f"empty revision in Hugging Face predictor URI {spec!r}")
        revision = rev
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"Hugging Face predictor URI {spec!r} must have the form "
            "'hf://<owner>/<repo>/<filename>[@<revision>]'"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


def resolve_predictor_weights(
    predictor_mode: str,
    predictor_weights: str | Path | None,
    *,
    model_tag: str | None = None,
    hub_cache: Path | str | None = None,
    include_default_knapsack: bool = False,
) -> Path | None:
    """Resolve local or Hugging Face predictor weights into a local safetensors path.

    - Explicit local paths are returned as-is without network access.
    - Explicit ``hf://<owner>/<repo>/<filename>[@<revision>]`` URIs download the named
      file into ``hub_cache``.
    - When ``predictor_weights`` is omitted and ``predictor_mode == "learned"``, fetches
      ``{model_tag}/model.safetensors`` from :data:`DEFAULT_PREDICTOR_REPOSITORY` at
      :data:`DEFAULT_PREDICTOR_REVISION`.
    - When ``predictor_weights`` is omitted and ``include_default_knapsack`` is true for a
      model in :data:`DEFAULT_PREDICTOR_MODELS`, fetches the same pinned checkpoint so
      demand-only (``none``) multi-GPU runs retain knapsack hot-expert placement without
      loading ShadowRecur predictor tensors onto the GPU.
    - When ``predictor_weights`` is omitted, ``include_default_knapsack`` is false, and
      ``predictor_mode`` is ``"direct"`` or ``"none"``, returns ``None`` without network access.
    """
    if predictor_weights is not None:
        spec_str = str(predictor_weights)
        parsed = parse_hf_weights_uri(spec_str)
        if parsed is None:
            return Path(spec_str)
        repo_id, filename, revision = parsed
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    if predictor_mode == "learned" and (model_tag is None or model_tag not in DEFAULT_PREDICTOR_MODELS):
        raise ValueError(
            f"no published offload predictor for model {model_tag!r}; "
            "pass --offload-predictor-weights PATH"
        )
    if (
        predictor_mode == "learned"
        or (include_default_knapsack and model_tag is not None and model_tag in DEFAULT_PREDICTOR_MODELS)
    ):
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DEFAULT_PREDICTOR_REPOSITORY,
            filename=f"{model_tag}/model.safetensors",
            revision=default_predictor_revision(model_tag),
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    return None


def quantize_rowwise_int8_packed(weight: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D matrix ``[M, K]`` (``K % 16 == 0``) into ``[M, K + 16]`` int8 with FP32 row scales.

    Bytes ``[0..K)`` hold symmetric signed int8 weights and bytes ``[K..K+4)`` hold the
    little-endian float32 scale for each row, keeping every row 16-byte aligned for ``uint4`` loads.
    """
    if weight.ndim != 2 or weight.shape[1] < 16 or (weight.shape[1] % 16) != 0:
        raise ValueError(f"rowwise INT8 packing requires 2D tensor with K % 16 == 0, got {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).contiguous()
    q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
    packed = torch.zeros((rows, cols + 16), dtype=torch.int8, device=weight.device)
    packed[:, :cols] = q
    packed[:, cols : cols + 4] = scale.view(torch.int8)
    return packed


def validate_offload_checkpoint(
    raw: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool,
) -> dict[str, int]:
    """Validate knapsack and ShadowRecurDepthAttn checkpoint keys and tensor shapes."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for horizon_key in ("predictor.k_dma", "predictor.k_nvme"):
        if horizon_key in raw and raw[horizon_key].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {horizon_key!r} must have at least 1 element")

    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    if num_layers <= 1 or num_layers > MAX_SHADOW_LAYERS:
        raise ValueError(f"ShadowRecurDepthAttn requires 2 <= num_layers <= {MAX_SHADOW_LAYERS}, got {num_layers}")
    if num_experts <= 0 or num_experts > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"ShadowRecurDepthAttn requires 1 <= num_experts <= {MAX_SUPPORTED_EXPERTS}, got {num_experts}"
        )
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn requires hidden_size to be a positive multiple of 8, got {hidden_size}")

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        preview = ", ".join(missing_shared[:5])
        suffix = f" (+{len(missing_shared) - 5} more)" if len(missing_shared) > 5 else ""
        raise ValueError(
            f"predictor checkpoint is not a valid ShadowRecurDepthAttn file; missing shared tensors: {preview}{suffix}"
        )
    allowed_keys.update(SHADOW_SHARED_KEYS)

    p_in_shape = tuple(raw["shared.p_in"].shape)
    if len(p_in_shape) != 2 or p_in_shape[1] != hidden_size:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.p_in' has shape {p_in_shape}, expected (D, {hidden_size})"
        )
    d_model = int(p_in_shape[0])
    if d_model <= 0 or d_model > 1024 or (d_model % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn d_model must be a multiple of 8 in (0, 1024], got {d_model}")

    e_up_shape = tuple(raw["shared.e_up"].shape)
    if len(e_up_shape) != 2 or e_up_shape[0] != d_model:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.e_up' has shape {e_up_shape}, expected ({d_model}, E_dim)"
        )
    e_dim = int(e_up_shape[1])
    if e_dim <= 0 or e_dim > 512 or (e_dim % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn e_dim must be a multiple of 8 in (0, 512], got {e_dim}")

    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for layer_i in range(num_layers - 1):
        missing_req = [f"L{layer_i}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS if f"L{layer_i}.{k}" not in raw]
        if missing_req:
            raise ValueError(
                f"predictor checkpoint missing required ShadowRecurDepthAttn layer tensors for L{layer_i}: "
                f"{', '.join(missing_req)}"
            )
        allowed_keys.update(f"L{layer_i}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{layer_i}.meta")

        lora_a_shape = tuple(raw[f"L{layer_i}.lora_a"].shape)
        if len(lora_a_shape) != 2 or lora_a_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'L{layer_i}.lora_a' has shape {lora_a_shape}, expected (R_in, {hidden_size})"
            )
        r_in = int(lora_a_shape[0])
        if r_in <= 0 or r_in > 512 or (r_in % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn L{layer_i}.lora_a rank must be a multiple of 8 in (0, 512], got {r_in}")
        _expect_shape(f"L{layer_i}.lora_b", (d_model, r_in))
        _expect_shape(f"L{layer_i}.p_in_b", (d_model,))
        _expect_shape(f"L{layer_i}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{layer_i}.film_g", (4, d_model))
        _expect_shape(f"L{layer_i}.film_b", (4, d_model))
        _expect_shape(f"L{layer_i}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{layer_i}.q_dma_b", (num_experts,))

        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{layer_i}.{k}" in raw]
        if nvme_present and len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
            missing_nv = [f"L{layer_i}.{k}" for k in SHADOW_LAYER_NVME_KEYS if f"L{layer_i}.{k}" not in raw]
            raise ValueError(
                f"predictor checkpoint has partial NVMe horizon tensors for L{layer_i}; missing: {', '.join(missing_nv)}"
            )
        if nvme_present:
            allowed_keys.update(f"L{layer_i}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{layer_i}.nv_film_g", (d_model,))
            _expect_shape(f"L{layer_i}.nv_film_b", (d_model,))
            _expect_shape(f"L{layer_i}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{layer_i}.q_nvme_b", (num_experts,))

        meta_k = f"L{layer_i}.meta"
        if meta_k in raw and (raw[meta_k].ndim != 1 or raw[meta_k].numel() < 6):
            raise ValueError(
                f"predictor checkpoint tensor {meta_k!r} has shape {tuple(raw[meta_k].shape)}, expected 1D with >= 6 elements"
            )

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        if el >= num_layers:
            continue
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        missing_emb = [f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS if f"{prefix}{k}" not in raw]
        if missing_emb:
            raise ValueError(f"predictor checkpoint missing Embed-Reshaper tensors: {', '.join(missing_emb)}")
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")
        allowed_keys.add(f"{prefix}fc1_ctx_w")

        fc1_shape = tuple(raw[f"{prefix}fc1_w"].shape)
        if len(fc1_shape) != 2 or fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}fc1_w' has shape {fc1_shape}, expected (R_e, {hidden_size})"
            )
        r_e = int(fc1_shape[0])
        if r_e <= 0 or r_e > 1024 or (r_e % 8) != 0:
            raise ValueError(f"Embed-Reshaper '{prefix}fc1_w' rank must be a multiple of 8 in (0, 1024], got {r_e}")
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}fc1_ctx_w" in raw:
            _expect_shape(f"{prefix}fc1_ctx_w", (r_e, hidden_size))
            if not raw[f"{prefix}fc1_ctx_w"].is_floating_point():
                raise ValueError(
                    f"predictor checkpoint tensor '{prefix}fc1_ctx_w' must have floating-point dtype, "
                    f"got {raw[f'{prefix}fc1_ctx_w'].dtype}"
                )
        if f"{prefix}meta" in raw and (raw[f"{prefix}meta"].ndim != 1 or raw[f"{prefix}meta"].numel() < 3):
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}meta' has shape {tuple(raw[f'{prefix}meta'].shape)}, "
                f"expected 1D with >= 3 elements"
            )
        max_embed_r = max(max_embed_r, r_e)

    ctx_present = any(k.startswith("ctx.") for k in raw)
    if ctx_present:
        missing_ctx = [k for k in SHADOW_CTX_KEYS if k not in raw]
        if missing_ctx:
            raise ValueError(
                f"predictor checkpoint has partial draft-context tensors; missing: {', '.join(missing_ctx)}"
            )
        allowed_keys.update(SHADOW_CTX_KEYS)
        allowed_keys.update(SHADOW_CTX_OPTIONAL_KEYS)
        for ck in SHADOW_CTX_KEYS:
            if not raw[ck].is_floating_point():
                raise ValueError(
                    f"predictor checkpoint tensor {ck!r} must have floating-point dtype, got {raw[ck].dtype}"
                )
        _expect_shape("ctx.norm_w", (hidden_size,))
        ctx_fc1_shape = tuple(raw["ctx.fc1_w"].shape)
        if len(ctx_fc1_shape) != 2 or ctx_fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'ctx.fc1_w' has shape {ctx_fc1_shape}, expected (R_ctx, {hidden_size})"
            )
        ctx_r = int(ctx_fc1_shape[0])
        if ctx_r <= 0 or ctx_r > 1024 or (ctx_r % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn 'ctx.fc1_w' rank must be a multiple of 8 in (0, 1024], got {ctx_r}")
        _expect_shape("ctx.fc1_b", (ctx_r,))
        _expect_shape("ctx.fc2_w", (d_model, ctx_r))
        _expect_shape("ctx.fc2_b", (d_model,))
        for opt_vec in ("ctx.h0_gate", "ctx.h0_null"):
            if opt_vec in raw:
                _expect_shape(opt_vec, (d_model,))
                if not raw[opt_vec].is_floating_point():
                    raise ValueError(
                        f"predictor checkpoint tensor {opt_vec!r} must have floating-point dtype, "
                        f"got {raw[opt_vec].dtype}"
                    )
        if "ctx.meta" in raw:
            cm = raw["ctx.meta"]
            if cm.ndim != 1 or cm.numel() < 1:
                raise ValueError(
                    f"predictor checkpoint tensor 'ctx.meta' has shape {tuple(cm.shape)}, expected 1D with >= 1 element"
                )
            if not (cm.is_floating_point() or cm.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                raise ValueError(f"predictor checkpoint tensor 'ctx.meta' has unsupported dtype {cm.dtype}")
            raw_mode = float(cm.float().reshape(-1)[0].item())
            if raw_mode not in (0.0, 1.0, 2.0):
                raise ValueError(f"predictor checkpoint 'ctx.meta' ctx_mode must be 0, 1, or 2, got {raw_mode}")

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        suffix = f" (+{len(unexpected) - 5} more)" if len(unexpected) > 5 else ""
        raise ValueError(f"predictor checkpoint contains unsupported tensors: {preview}{suffix}")

    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}


@dataclass(frozen=True)
class TieredMoeConfig:
    """Model-agnostic geometry and predictor configuration for 3-tier MoE offload."""

    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    extents_dir: Path
    predictor_mode: str = "none"  # "learned", "direct", or "none"
    predictor_weights_path: Path | None = None
    s_active_decode: int = 96
    s_active_prefill: int = 128
    max_decode_tokens: int = 8
    is_sigmoid_router: bool = False
    router_score_mode: str | None = None  # "softmax", "sigmoid", or "sqrtsoftplus"
    k_dma: int = 2
    k_nvme: int = 4
    rank: int = 0
    world_size: int = 1
    ring_capacity: int = DEFAULT_RING_CAPACITY
    completion_slots: int = DEFAULT_COMPLETION_SLOTS
    max_host_pool_bytes: int = 0
    channel_name: str = "tiered_moe"
    max_bg_inflight: int = 48
    lcm_shards: int | None = None
    shared_base_dir: Path | None = None
    model_tag: str = ""
    checkpoint_key: str | None = None
    include_mtp: bool = False

    def __post_init__(self) -> None:
        if self.predictor_mode not in ("learned", "direct", "none"):
            raise ValueError(f"unsupported predictor_mode {self.predictor_mode!r}")
        if self.predictor_mode == "learned" and self.predictor_weights_path is None:
            raise ValueError("predictor_mode='learned' requires predictor_weights_path")
        if self.router_score_mode is None:
            object.__setattr__(self, "router_score_mode", "sigmoid" if self.is_sigmoid_router else "softmax")
        elif self.router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router_score_mode {self.router_score_mode!r}")
        if self.world_size <= 0 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid tensor-parallel rank/world_size: rank={self.rank}, world_size={self.world_size}")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError(f"lcm_shards must be a positive integer, got {self.lcm_shards!r}")
            if self.lcm_shards > 1 and (self.lcm_shards % self.world_size) != 0:
                raise ValueError(
                    f"lcm_shards ({self.lcm_shards}) must be divisible by world_size ({self.world_size})"
                )
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_experts <= 0 or self.num_experts > MAX_SUPPORTED_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.s_active_decode <= 0 or self.s_active_prefill <= 0:
            raise ValueError("staging capacities must be positive")
        if self.s_active_max > 256:
            raise ValueError("staging capacity must not exceed 256")
        if self.max_decode_tokens <= 0:
            raise ValueError("max_decode_tokens must be positive")

    @property
    def router_score_code(self) -> int:
        assert self.router_score_mode is not None
        return ROUTER_SCORE_MODES[self.router_score_mode]

    @property
    def s_active_max(self) -> int:
        return max(self.s_active_decode, self.s_active_prefill)


@dataclass(frozen=True)
class _RepresentationSpec:
    """Metadata needed to reconstruct a b12x repacked representation on the shared staging buffer."""

    rep_cls: type
    quant_mode: str
    layout: Any
    val_cls: type
    field_names: tuple[str, str, str, str]  # (w1, w2, w1s, w2s) attribute names on val_cls
    has_global_scales: bool
    workspace_spec: tuple[tuple[int, ...], torch.dtype] | None
    scalar_meta: dict[str, Any]


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte geometry of one 4 KiB-aligned packed b12x FP4 expert slab (4-tensor, or 2-tensor with resident CSF scales)."""

    b_w1: int
    b_w2: int
    b_w1s: int
    b_w2s: int
    slab_bytes: int
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1s_shape: tuple[int, ...]
    w2s_shape: tuple[int, ...]
    w1_dtype: torch.dtype
    w2_dtype: torch.dtype
    w1s_dtype: torch.dtype
    w2s_dtype: torch.dtype
    template_outer_plan: Any
    template_impl_plan: Any
    template_impl_type: type
    template_rep_spec: _RepresentationSpec | None = None
    template_a4_prefill_scales: bool = False
    template_w13_normalized: bool = False
    atoms_per_expert: int = 0
    atom_bytes: int = 0
    sfb_aligned_bytes: int = 0
    n64_repack: bool = False
    weight_pack: str = "standard"
    i_atom: int = 0
    first_atom: int = 0
    lcm_shards: int = 0
    csf_resident_scales: bool = False
    csf_destination: int = 0


@dataclass(frozen=True)
class TrellisSlabLayout:
    """Variable-rate per-expert byte geometry for zero-copy TrellisMX P8 offloading."""

    rate_bytes: tuple[int, ...]
    max_slab_bytes: int
    total_model_bytes: int
    atoms_per_expert: int = 0
    first_atom: int = 0
    lcm_shards: int = 0
    rate_set: tuple[str, ...] = ()
    atom_rate_bytes: tuple[int, ...] = ()


@dataclass(frozen=True)
class BvtSlabLayout:
    """Variable-rate per-expert byte geometry for zero-unpack BVT HYB-E4M3 offloading."""

    rate_classes: tuple[tuple[int, int], ...]
    rate_w1_bytes: tuple[int, ...]
    rate_w2_bytes: tuple[int, ...]
    rate_atom_bytes: tuple[int, ...]
    rate_bytes: tuple[int, ...]
    max_slab_bytes: int
    total_model_bytes: int
    atoms_per_expert: int = 1
    first_atom: int = 0
    lcm_shards: int = 2
    atom_intermediate_size: int = 0
    tile_layout: str = "hyb_n32k64"
    sign_xor_mode: str = "hash_msb_d2"


_P8_RUNTIME_PERSISTENT_ATTRS = (
    "scale_component_packed",
    "ones",
    "expert_rate",
    "w13_expert_base_upload",
    "w13_expert_base",
    "w2_expert_base",
    "sentinel",
    "zero_lut",
    "zero_rotation",
)


def _tensor_storage_key(tensor: torch.Tensor) -> tuple:
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


def _view_persisted_storage(base: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor | None:
    """Return a view of ``base`` matching ``tensor``'s byte offset, dtype, and shape when exact."""
    if not base.is_contiguous():
        return None
    if tensor.is_contiguous():
        byte_offset = tensor.storage_offset() * tensor.element_size()
        byte_end = byte_offset + tensor.nbytes
        if byte_offset < 0 or byte_end > base.nbytes:
            return None
        return base.reshape(-1).view(torch.uint8)[byte_offset:byte_end].view(tensor.dtype).reshape(tensor.shape)
    if (
        base.dtype == tensor.dtype
        and base.storage_offset() == 0
        and tensor.storage_offset() >= 0
        and all(step >= 0 for step in tensor.stride())
    ):
        span = 1 + sum((size - 1) * step for size, step in zip(tensor.shape, tensor.stride()))
        if tensor.storage_offset() + span <= base.numel():
            return base.reshape(-1).as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
    return None


def persist_p8_runtime_fields(
    p8_rt: Any,
    *,
    include_streams: bool = False,
    return_storage_map: bool = False,
) -> dict[int, torch.Tensor] | None:
    """Copy P8 runtime persistent tensors into Ignition's CoreStorage arena and record metadata.

    When ``active_core_storage()`` is absent, skips ``persistent_copy`` while still recording
    numeric tensor metadata. Supports inline CSF scale payloads, separate uniform K4 scale
    planes, and compact aliased scale storage without duplicating aliased buffers. When
    ``include_streams`` is True, persists ``w13_stream``/``w2_stream`` and rebinds
    ``w13_dummy``/``w2_dummy`` directly onto the persisted storage (or copies unaliased
    dummy descriptors) so no runtime allocation remains pinned in a transient pool.
    """
    import dataclasses

    from ignition.preparation.persistent import active_core_storage

    rt_device = getattr(p8_rt, "device", None)
    device_type = None if rt_device is None else torch.device(rt_device).type
    persist = active_core_storage() is not None
    moved: dict[tuple, torch.Tensor] = {}
    storage_map: dict[int, torch.Tensor] = {}

    def _move(tensor: Any) -> Any:
        if not persist or not isinstance(tensor, torch.Tensor):
            return tensor
        if device_type is not None and tensor.device.type != device_type:
            return tensor
        key = _tensor_storage_key(tensor)
        copied = moved.get(key)
        if copied is None:
            old_storage = tensor.untyped_storage()
            base = storage_map.get(old_storage.data_ptr())
            if base is not None:
                copied = _view_persisted_storage(base, tensor)
            if copied is None:
                copied = persistent_copy(tensor)
                if (
                    tensor.storage_offset() == 0
                    and tensor.is_contiguous()
                    and tensor.nbytes == old_storage.nbytes()
                ):
                    storage_map[old_storage.data_ptr()] = copied
            moved[key] = copied
        return copied

    if include_streams:
        streams_moved = False
        for attr in ("w13_stream", "w2_stream"):
            tensor = getattr(p8_rt, attr, None)
            if isinstance(tensor, torch.Tensor):
                moved_tensor = _move(tensor)
                if moved_tensor is not tensor:
                    setattr(p8_rt, attr, moved_tensor)
                    streams_moved = True
                record_numeric_tensor(moved_tensor)
                del tensor

        for dummy_attr, stream_attr, dim1 in (
            ("w13_dummy", "w13_stream", 2 * int(getattr(p8_rt, "intermediate", 0))),
            ("w2_dummy", "w2_stream", int(getattr(p8_rt, "hidden", 0))),
        ):
            dummy = getattr(p8_rt, dummy_attr, None)
            stream = getattr(p8_rt, stream_attr, None)
            if isinstance(dummy, torch.Tensor):
                moved_dummy = _move(dummy)
                if moved_dummy is not dummy:
                    setattr(p8_rt, dummy_attr, moved_dummy)
                if not isinstance(stream, torch.Tensor) or (
                    moved_dummy.untyped_storage().data_ptr() != stream.untyped_storage().data_ptr()
                ):
                    record_numeric_tensor(moved_dummy)
                del dummy
            elif (
                streams_moved
                and isinstance(stream, torch.Tensor)
                and hasattr(p8_rt, "experts")
                and dim1 > 0
            ):
                experts = int(p8_rt.experts)
                row_bytes = (stream.numel() * stream.element_size()) // (experts * dim1) if experts > 0 else 0
                if experts > 0 and row_bytes > 0:
                    setattr(
                        p8_rt,
                        dummy_attr,
                        stream.reshape(-1)
                        .view(torch.uint8)[: experts * dim1 * row_bytes]
                        .reshape(experts, dim1, row_bytes),
                    )
        if persist and streams_moved and device_type != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    has_csf_payload = (
        getattr(p8_rt, "w13_csf_payload", None) is not None
        or getattr(p8_rt, "w2_csf_payload", None) is not None
    )
    if has_csf_payload:
        csf_moved = False
        for payload_attr, sfb_attr, scale_attr in (
            ("w13_csf_payload", "w13_sfb", "w13_scale_mx"),
            ("w2_csf_payload", "w2_sfb", "w2_scale_mx"),
        ):
            payload = getattr(p8_rt, payload_attr, None)
            if payload is not None:
                storage = _move(payload.storage)
                if storage is not payload.storage:
                    setattr(p8_rt, payload_attr, dataclasses.replace(payload, storage=storage))
                    sfb = storage.reshape(-1).view(torch.int32)
                    setattr(p8_rt, sfb_attr, sfb)
                    setattr(p8_rt, scale_attr, sfb)
                    csf_moved = True
                del payload
                sfb = getattr(p8_rt, sfb_attr, None)
                if isinstance(sfb, torch.Tensor):
                    record_numeric_tensor(sfb)
        if include_streams and persist and csf_moved and device_type != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for sfb_attr, scale_attr in (("w13_sfb", "w13_scale_mx"), ("w2_sfb", "w2_scale_mx")):
            sfb = getattr(p8_rt, sfb_attr, None)
            moved_sfb = None
            if isinstance(sfb, torch.Tensor):
                moved_sfb = _move(sfb)
                if moved_sfb is not sfb:
                    setattr(p8_rt, sfb_attr, moved_sfb)
                record_numeric_tensor(moved_sfb)
            scale_mx = getattr(p8_rt, scale_attr, None)
            if isinstance(scale_mx, torch.Tensor):
                moved_scale = _move(scale_mx)
                if moved_scale is not scale_mx:
                    setattr(p8_rt, scale_attr, moved_scale)
                if moved_sfb is None or (
                    moved_scale.untyped_storage().data_ptr() != moved_sfb.untyped_storage().data_ptr()
                ):
                    record_numeric_tensor(moved_scale)

    for attr in _P8_RUNTIME_PERSISTENT_ATTRS:
        tensor = getattr(p8_rt, attr, None)
        if isinstance(tensor, torch.Tensor):
            moved_tensor = _move(tensor)
            if moved_tensor is not tensor:
                setattr(p8_rt, attr, moved_tensor)
            record_numeric_tensor(moved_tensor)

    return storage_map if return_storage_map else None


def _bvt_runtime(prepared: Any) -> Any | None:
    """Return the bound BvtNativeTPMoE / MultiAtom runtime for a BVT layer, or None."""
    if prepared is None:
        return None
    for attr in ("_bvt_runtime", "bvt_runtime"):
        direct = getattr(prepared, attr, None)
        if direct is not None:
            return direct
    direct_p8 = getattr(prepared, "_trellismx_p8_runtime", None)
    if direct_p8 is not None and bool(getattr(direct_p8, "is_bvt_pair8k", False)):
        return direct_p8
    try:
        from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    except ImportError:
        return None
    attachment = trellismx_p8_attachment(prepared)
    rt = None if attachment is None else getattr(attachment, "runtime", None)
    if rt is not None and bool(getattr(rt, "is_bvt_pair8k", False)):
        return rt
    return None


def _is_bvt_layer(prepared: Any) -> bool:
    """Return True when ``prepared`` is an offloaded or resident BVT HYB-E4M3 layer."""
    if prepared is None:
        return False
    return bool(getattr(prepared, "_is_bvt", False)) or _bvt_runtime(prepared) is not None


def _trellismx_p8_runtime(prepared: Any) -> Any | None:
    """Return the bound P8NativeTPMoE runtime for a resident TrellisMX PreparedExperts, or None."""
    direct = getattr(prepared, "_trellismx_p8_runtime", None)
    if direct is not None:
        return None if bool(getattr(direct, "is_bvt_pair8k", False)) else direct
    try:
        from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    except ImportError:
        return None
    attachment = trellismx_p8_attachment(prepared)
    rt = None if attachment is None else getattr(attachment, "runtime", None)
    if rt is not None and bool(getattr(rt, "is_bvt_pair8k", False)):
        return None
    return rt


@weight_container(("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas", "w1_csf", "w2_csf"))
@dataclass(frozen=True)
class OffloadedLayerScales:
    """Resident per-expert FP32 scales (and optional resident NVFP4 CSF planes) kept in VRAM.

    Carries its MoE layer index and a private back-reference to the bound
    :class:`TieredMoeRuntime` so shared ``PreparedRoutedExperts`` dispatches
    automatically without threading offload handles through recipe layers.
    """

    _is_offloaded_layer_scales: ClassVar[bool] = True

    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    layer: int = -1
    w1_csf: torch.Tensor | None = None
    w2_csf: torch.Tensor | None = None

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)


def _normalize_expert_scale_cpu(
    tensor: torch.Tensor, *, num_experts: int, name: str
) -> torch.Tensor:
    """Normalize scalar/1-element or per-expert scale tensors to contiguous float32 (num_experts,)."""
    flat = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return flat.expand(num_experts).contiguous()
    if flat.numel() == num_experts:
        return flat.contiguous()
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


def _normalize_expert_scale(
    tensor: torch.Tensor, *, num_experts: int, device: torch.device, name: str
) -> torch.Tensor:
    """Normalize a layer scale tensor to a persistent contiguous float32 (num_experts,) vector."""
    flat = tensor.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return persistent_copy(flat.expand(num_experts).contiguous())
    if flat.numel() == num_experts:
        return persistent_copy(flat.contiguous())
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


@weight_container((
    "w13_sfb", "w2_sfb", "scale_component_packed",
    "ones", "expert_rate", "sentinel", "zero_lut", "zero_rotation",
))
@dataclass(frozen=True)
class OffloadedTrellisLayer:
    """Resident inline-CSF scales & coupled vectors for one offloaded TrellisMX P8 layer."""

    _is_offloaded_layer_scales: ClassVar[bool] = True
    _is_trellis_p8: ClassVar[bool] = True

    w13_sfb: torch.Tensor
    w2_sfb: torch.Tensor
    scale_component_packed: torch.Tensor
    ones: torch.Tensor
    expert_rate: torch.Tensor
    sentinel: torch.Tensor
    zero_lut: torch.Tensor
    zero_rotation: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    global_intermediate_size: int
    top_k: int
    swiglu_limit: float
    layer: int = -1

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    @property
    def p8_runtime(self) -> Any:
        return getattr(self, "_p8_runtime", None)

    @property
    def sidecar_metadata(self) -> dict[str, str]:
        return getattr(self, "_sidecar_metadata", {})

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)

    def bind_p8_runtime(self, p8_runtime: Any, metadata: Mapping[str, str]) -> None:
        object.__setattr__(self, "_p8_runtime", p8_runtime)
        object.__setattr__(self, "_sidecar_metadata", dict(metadata))


@weight_container((
    "w1_expert_rates",
    "w2_expert_rates",
    "expert_rate_cls",
    "w1_row_scales_atoms",
    "w2_row_scales_atoms",
    "lut_u16",
    "w2_lut_u16",
))
@dataclass(frozen=True)
class OffloadedBvtLayer:
    """Resident per-atom FP16 row scales, rates, and LUT for one offloaded BVT HYB-E4M3 layer."""

    _is_offloaded_layer_scales: ClassVar[bool] = True
    _is_bvt: ClassVar[bool] = True

    w1_expert_rates: torch.Tensor
    w2_expert_rates: torch.Tensor
    expert_rate_cls: torch.Tensor
    w1_row_scales_atoms: tuple[torch.Tensor, ...]
    w2_row_scales_atoms: tuple[torch.Tensor, ...]
    lut_u16: torch.Tensor
    rate_classes: tuple[tuple[int, int], ...]
    rate_w1_bytes: tuple[int, ...]
    rate_atom_bytes: tuple[int, ...]
    bvt_meta: dict[str, Any]
    atoms_per_expert: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    global_intermediate_size: int
    top_k: int
    swiglu_limit: float
    routed_scaling_factor: float = 1.0
    layer: int = -1
    w2_lut_u16: torch.Tensor | None = None

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    @property
    def bvt_runtime(self) -> Any:
        return getattr(self, "_bvt_runtime", None)

    @property
    def sidecar_metadata(self) -> dict[str, str]:
        return getattr(self, "_sidecar_metadata", {})

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)

    def bind_bvt_runtime(self, bvt_runtime: Any, metadata: Mapping[str, str]) -> None:
        object.__setattr__(self, "_bvt_runtime", bvt_runtime)
        object.__setattr__(self, "_sidecar_metadata", dict(metadata))

    def to_serializable_state(self) -> dict[str, Any]:
        """Return a CPU-portable dict representation for checkpoint/unit-test roundtrips."""
        return {
            "w1_expert_rates": self.w1_expert_rates.detach().cpu(),
            "w2_expert_rates": self.w2_expert_rates.detach().cpu(),
            "expert_rate_cls": self.expert_rate_cls.detach().cpu(),
            "w1_row_scales_atoms": [t.detach().cpu() for t in self.w1_row_scales_atoms],
            "w2_row_scales_atoms": [t.detach().cpu() for t in self.w2_row_scales_atoms],
            "lut_u16": self.lut_u16.detach().cpu(),
            "w2_lut_u16": None if self.w2_lut_u16 is None else self.w2_lut_u16.detach().cpu(),
            "rate_classes": [list(p) for p in self.rate_classes],
            "rate_w1_bytes": list(self.rate_w1_bytes),
            "rate_atom_bytes": list(self.rate_atom_bytes),
            "bvt_meta": dict(self.bvt_meta),
            "atoms_per_expert": int(self.atoms_per_expert),
            "num_experts": int(self.num_experts),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "global_intermediate_size": int(self.global_intermediate_size),
            "top_k": int(self.top_k),
            "swiglu_limit": float(self.swiglu_limit),
            "routed_scaling_factor": float(self.routed_scaling_factor),
            "layer": int(self.layer),
        }

    @classmethod
    def from_serializable_state(
        cls,
        state: Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
    ) -> OffloadedBvtLayer:
        """Reconstruct an ``OffloadedBvtLayer`` from :meth:`to_serializable_state`."""
        dev = torch.device(device)
        return cls(
            w1_expert_rates=state["w1_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous(),
            w2_expert_rates=state["w2_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous(),
            expert_rate_cls=state["expert_rate_cls"].to(device=dev, dtype=torch.int32).contiguous(),
            w1_row_scales_atoms=tuple(
                t.to(device=dev, dtype=torch.float16).contiguous() for t in state["w1_row_scales_atoms"]
            ),
            w2_row_scales_atoms=tuple(
                t.to(device=dev, dtype=torch.float16).contiguous() for t in state["w2_row_scales_atoms"]
            ),
            lut_u16=state["lut_u16"].to(device=dev).contiguous(),
            rate_classes=tuple((int(p[0]), int(p[1])) for p in state["rate_classes"]),
            rate_w1_bytes=tuple(int(x) for x in state["rate_w1_bytes"]),
            rate_atom_bytes=tuple(int(x) for x in state["rate_atom_bytes"]),
            bvt_meta=dict(state["bvt_meta"]),
            atoms_per_expert=int(state["atoms_per_expert"]),
            num_experts=int(state["num_experts"]),
            hidden_size=int(state["hidden_size"]),
            intermediate_size=int(state["intermediate_size"]),
            global_intermediate_size=int(state["global_intermediate_size"]),
            top_k=int(state["top_k"]),
            swiglu_limit=float(state["swiglu_limit"]),
            routed_scaling_factor=float(state.get("routed_scaling_factor", 1.0)),
            layer=int(state.get("layer", -1)),
            w2_lut_u16=(
                None
                if state.get("w2_lut_u16") is None
                else state["w2_lut_u16"].to(device=dev).contiguous()
            ),
        )


def _validated_nvfp4_csf_destination(impl: Any, *, owner: str) -> int:
    """Validate and return matching resident NVFP4 CSF scale destination (0 or 1)."""
    d1 = int(getattr(impl.nvfp4_csf.first.scales, "destination", 0))
    d2 = int(getattr(impl.nvfp4_csf.second.scales, "destination", 0))
    if d1 != d2 or d1 not in (0, 1):
        raise ValueError(
            f"{owner} with resident NVFP4 CSF scales require matching destination in (0, 1), got {(d1, d2)}"
        )
    return d1


class TieredExpertExtentPacker:
    """Streams one MoE layer at a time into 4 KiB-aligned external extent segments.

    In single-extent mode, packs each expert's 4-tensor b12x slab contiguously and reuses
    serialized segments when ``extents_manifest.json`` matches. In canonical multi-extent
    mode (``lcm_shards > 1`` on MXFP4 ``w4a8_mx`` layers), writes shared logical weight atoms
    under ``canonical_mxfp4_atoms/`` plus per-TP SFB segments under ``sfb_tp{W}_r{r}/``.
    """

    def __init__(
        self,
        config: TieredMoeConfig,
        *,
        lcm_shards: int | None = None,
        canonical_segment_max_bytes: int = CANONICAL_SEGMENT_MAX_BYTES,
        bvt_rate_classes: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        self.config = config
        eff_lcm = config.lcm_shards if lcm_shards is None else lcm_shards
        if eff_lcm is not None:
            if type(eff_lcm) is not int or eff_lcm <= 0:
                raise ValueError(f"lcm_shards must be a positive integer, got {eff_lcm!r}")
            if eff_lcm > 1 and (eff_lcm % config.world_size) != 0:
                raise ValueError(
                    f"lcm_shards ({eff_lcm}) must be divisible by world_size ({config.world_size})"
                )
        self.lcm_shards: int | None = eff_lcm
        if canonical_segment_max_bytes <= 0:
            raise ValueError("canonical_segment_max_bytes must be positive")
        self._canonical_segment_max_bytes = int(canonical_segment_max_bytes)

        self.extents_dir = Path(config.extents_dir)
        self.extents_dir.mkdir(parents=True, exist_ok=True)
        self.shared_base_dir = (
            Path(config.shared_base_dir) if config.shared_base_dir is not None else self.extents_dir
        )
        self.canonical_dir = self.shared_base_dir / "canonical_mxfp4_atoms"
        self.canonical_trellis_dir = self.shared_base_dir / "canonical_trellismx_atoms"
        self.canonical_bvt_dir = self.shared_base_dir / "canonical_bvt_atoms"
        self.sfb_dir = self.shared_base_dir / f"sfb_tp{config.world_size}_r{config.rank}"

        self.layout: ExpertSlabLayout | None = None
        self.trellis_layout: TrellisSlabLayout | None = None
        self.bvt_layout: BvtSlabLayout | None = None
        self.layer_scales: list[OffloadedLayerScales] = []
        self._gen_id = f"gen-{uuid.uuid4().hex[:16]}"
        self.trellis_layers: list[OffloadedTrellisLayer] = []
        self.bvt_layers: list[OffloadedBvtLayer] = []
        self.expert_rates_cpu: list[torch.Tensor] = []
        self._bvt_preset_rate_classes: tuple[tuple[int, int], ...] | None = (
            tuple(sorted({(int(r1), int(r2)) for r1, r2 in bvt_rate_classes}))
            if bvt_rate_classes is not None
            else None
        )
        self._bvt_rate_classes: tuple[tuple[int, int], ...] | None = None
        self._bvt_rate_w1_bytes: tuple[int, ...] | None = None
        self._bvt_rate_w2_bytes: tuple[int, ...] | None = None
        self._bvt_rate_atom_bytes: tuple[int, ...] | None = None
        self._bvt_rate_bytes: tuple[int, ...] | None = None
        self._bvt_atom_inter: int = 0
        self._bvt_tile_layout: str = "hyb_n32k64"
        self._bvt_sign_xor_mode: str = "hash_msb_d2"
        self._bvt_manifest_sha256: str = ""
        self._canonical_bvt_mode = False
        self._bvt_atom_reuse: dict[int, bool] = {}
        self._bvt_atom_manifests: dict[int, dict[str, Any]] = {}
        self._bvt_atom_writers: dict[int, _TrellisAtomWriterState] = {}
        self._bvt_layer_dir_entries: list[list[tuple[int, int, int]]] = []
        self._resident_bvt_layers: list[
            tuple[Any, int, tuple[tuple[int, int, int, int, int, int, int], ...]]
        ] = []
        self._trellis_rate_set: tuple[str, ...] | None = None
        self._trellis_rate_bytes: tuple[int, ...] | None = None
        self._trellis_atom_rate_bytes: tuple[int, ...] | None = None
        self._trellis_manifest_sha256: str = ""
        self._reuse_existing = False
        self._canonical_mode = False
        self._canonical_trellis_mode = False
        self._atom_reuse: dict[int, bool] = {}
        self._atom_writers: dict[int, _SegmentWriterState] = {}
        self._atom_seg_dirs: dict[int, Path] = {}
        self._atom_old_seg_dirs: dict[int, Path] = {}
        self._atom_generations: dict[int, str] = {}
        self._atom_seg_sha256: dict[int, list[str]] = {}
        self._atom_layer_sha256: dict[int, list[str]] = {}
        self._trellis_atom_reuse: dict[int, bool] = {}
        self._trellis_atom_manifests: dict[int, dict[str, Any]] = {}
        self._trellis_atom_writers: dict[int, _TrellisAtomWriterState] = {}
        self._trellis_layer_dir_entries: list[list[tuple[int, int, int]]] = []
        self._trellis_dummy_pool: torch.Tensor | None = None
        self._sfb_reuse = False
        self._sfb_writer = _SegmentWriterState()
        self._sfb_seg_dir: Path | None = None
        self._sfb_old_seg_dir: Path | None = None
        self._sfb_generation: str | None = None
        self._sfb_seg_sha256: list[str] = []
        self._sfb_layer_sha256: list[str] = []
        self._rank_old_gen_dir: Path | None = None
        self._rank_staging_dir: Path | None = None
        self._atom_recs_per_seg = 0
        self._sfb_recs_per_seg: int | None = None
        self._manifest_path = self.extents_dir / "extents_manifest.json"
        self._dir_path = self.extents_dir / "directory.bin"
        self._scales_path = self.extents_dir / "layer_scales.pt"
        self._cached_scales_cpu: list[dict[str, torch.Tensor] | None] | None = None
        self._scales_to_save: list[dict[str, torch.Tensor]] = []
        self._seg_paths: list[Path] = []
        self._seg_names: list[str] = []
        self._cur_seg_file: Any = None
        self._cur_seg_idx = -1
        self._cur_seg_offset = 0
        self._dir_entries: list[tuple[int, int, int]] = []
        self._existing_dir_entries: list[tuple[int, int, int]] | None = None
        self._resident_layers: list[tuple[fused_moe.PreparedExperts, int, int]] = []
        # Per-layer resident TrellisMX bindings: (p8_runtime, seg_idx, rate_spans)
        # where each rate_span is (rate_idx, count, seg_offset, w13_byte_off, w2_byte_off, half_local_bytes).
        self._resident_trellis_layers: list[
            tuple[Any, int, tuple[tuple[int, int, int, int, int, int], ...]]
        ] = []
        self._finalized = False

    @property
    def uses_canonical_atoms(self) -> bool:
        """True when canonical multi-extent MXFP4 logical atom packing is active."""
        return self._canonical_mode

    @property
    def uses_canonical_trellis_atoms(self) -> bool:
        """True when canonical multi-TP LCM TrellisMX atom packing is active."""
        return self._canonical_trellis_mode

    @property
    def uses_canonical_bvt_atoms(self) -> bool:
        """True when canonical multi-TP LCM BVT atom packing is active."""
        return self._canonical_bvt_mode

    @property
    def segment_names(self) -> tuple[str, ...]:
        """Canonical payload names aligned with finalized segment paths, or empty in legacy mode."""
        return tuple(self._seg_names)

    def resident_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, nbytes)`` ranges covering all attached resident MoE weight/scale buffers."""
        ranges: list[tuple[int, int]] = []
        csf_resident = bool(self.layout is not None and self.layout.csf_resident_scales)
        for prepared, _, _ in self._resident_layers:
            impl = prepared._impl
            tensors = (
                (impl.w1_fp4, impl.w2_fp4)
                if (csf_resident or getattr(impl, "nvfp4_csf", None) is not None)
                else (impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale)
            )
            for tensor in tensors:
                ranges.append((int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size())))
        for p8_rt, _, _ in self._resident_trellis_layers:
            for tensor in (p8_rt.w13_stream, p8_rt.w2_stream):
                ranges.append((int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size())))
        for bvt_rt, _, _ in self._resident_bvt_layers:
            for tensor in (bvt_rt.w1_codes, bvt_rt.w2_codes):
                ranges.append((int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size())))
        return tuple(ranges)

    def _load_cached_scales_if_present(
        self,
        *,
        a4_prefill_scales: bool | None = None,
        csf_resident_scales: bool | None = None,
        csf_destination: int | None = None,
        w13_normalized: bool | None = None,
    ) -> None:
        if self._cached_scales_cpu is not None or not self._scales_path.exists():
            return
        try:
            loaded = torch.load(self._scales_path, map_location="cpu", weights_only=True)
            if (
                isinstance(loaded, dict)
                and loaded.get("version") == SCALES_CACHE_VERSION
                and (a4_prefill_scales is None or loaded.get("a4_prefill_scales") is a4_prefill_scales)
                and (
                    csf_resident_scales is None
                    or bool(loaded.get("csf_resident_scales", False)) is bool(csf_resident_scales)
                )
                and (
                    csf_destination is None
                    or int(loaded.get("csf_destination", 0)) == int(csf_destination)
                )
                and (
                    w13_normalized is None
                    or bool(loaded.get("w13_normalized", False)) is bool(w13_normalized)
                )
                and loaded.get("num_experts") == self.config.num_experts
                and isinstance(loaded.get("layers"), list)
                and len(loaded["layers"]) == self.config.num_layers
            ):
                self._cached_scales_cpu = loaded["layers"]
        except Exception:
            self._cached_scales_cpu = None

    def _check_existing(self, layout: ExpertSlabLayout) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        try:
            meta_weight_pack = _normalize_w4a8_weight_pack(meta.get("weight_pack"))
        except (TypeError, ValueError):
            return False
        if (
            meta.get("format", "single_slab_v1") != "single_slab_v1"
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size", self.config.intermediate_size) != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
            or bool(meta.get("csf_resident_scales", False)) != bool(layout.csf_resident_scales)
            or int(meta.get("csf_destination", 0)) != int(layout.csf_destination)
            or bool(meta.get("w13_normalized", False)) != bool(layout.template_w13_normalized)
            or meta_weight_pack != _normalize_w4a8_weight_pack(layout.weight_pack)
        ):
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * 24
        if self._dir_path.stat().st_size != expected_dir_bytes:
            return False
        if (
            self._scales_path.exists()
            and meta.get("scales_version") == SCALES_CACHE_VERSION
            and meta.get("a4_prefill_scales") is layout.template_a4_prefill_scales
            and bool(meta.get("csf_resident_scales", False)) == bool(layout.csf_resident_scales)
            and int(meta.get("csf_destination", 0)) == int(layout.csf_destination)
            and bool(meta.get("w13_normalized", False)) == bool(layout.template_w13_normalized)
        ):
            self._load_cached_scales_if_present(
                a4_prefill_scales=layout.template_a4_prefill_scales,
                csf_resident_scales=layout.csf_resident_scales,
                csf_destination=layout.csf_destination,
                w13_normalized=layout.template_w13_normalized,
            )
        self._seg_paths = segs
        raw_dir = self._dir_path.read_bytes()
        self._existing_dir_entries = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", raw_dir)
        ]
        return True

    def _canonical_atom_manifest_path(self, atom_idx: int) -> Path:
        return self.canonical_dir / f"atom_{atom_idx:02d}.manifest.json"

    def _canonical_atom_seg_path(self, atom_idx: int, seg_idx: int) -> Path:
        return self._atom_seg_dirs[atom_idx] / f"atom_{atom_idx:02d}_seg_{seg_idx:03d}.bin"

    def _sfb_manifest_path(self) -> Path:
        return self.sfb_dir / "sfb.manifest.json"

    def _sfb_seg_path(self, seg_idx: int) -> Path:
        assert self._sfb_seg_dir is not None
        return self._sfb_seg_dir / f"sfb_seg_{seg_idx:03d}.bin"

    def _expected_segment_record_counts(self, recs_per_seg: int) -> list[int]:
        if recs_per_seg <= 0:
            raise ValueError(f"recs_per_seg must be positive, got {recs_per_seg}")
        total = self.config.num_layers * self.config.num_experts
        counts: list[int] = []
        rem = total
        while rem > 0:
            take = min(rem, recs_per_seg)
            counts.append(take)
            rem -= take
        return counts

    def _check_existing_atom(self, atom_idx: int, layout: ExpertSlabLayout, recs_per_seg: int) -> bool:
        manifest_path = self._canonical_atom_manifest_path(atom_idx)
        if not manifest_path.exists():
            return False
        try:
            meta = json.loads(manifest_path.read_text())
        except Exception:
            return False
        old_dir = _safe_rel_subdir(self.canonical_dir, meta.get("segments_dir"))
        if old_dir is not None:
            self._atom_old_seg_dirs[atom_idx] = old_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        expected_counts = self._expected_segment_record_counts(recs_per_seg)
        expected_names = [f"atom_{atom_idx:02d}_seg_{k:03d}.bin" for k in range(len(expected_counts))]
        seg_digests = meta.get("segment_sha256")
        layer_digests = meta.get("layer_sha256")
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_ATOM_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_dir is None
            or not old_dir.is_dir()
            or meta.get("model_tag") != self.config.model_tag
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("atom_index") != atom_idx
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("i_atom") != layout.i_atom
            or meta.get("atom_bytes") != layout.atom_bytes
            or meta.get("records_per_segment") != recs_per_seg
            or meta.get("segments") != expected_names
            or not isinstance(seg_digests, list)
            or len(seg_digests) != len(expected_names)
            or not all(isinstance(d, str) and len(d) == 64 for d in seg_digests)
            or not isinstance(layer_digests, list)
            or len(layer_digests) != self.config.num_layers
            or not all(isinstance(d, str) and len(d) == 64 for d in layer_digests)
        ):
            return False
        for k, (name, rec_count, expected_sha) in enumerate(
            zip(expected_names, expected_counts, seg_digests, strict=True)
        ):
            seg_path = old_dir / name
            if not seg_path.is_file() or seg_path.stat().st_size != rec_count * layout.atom_bytes:
                return False
            actual_sha = _file_sha256(seg_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"existing canonical atom segment {seg_path} failed SHA-256 verification "
                    f"(corrupted or does not match resident weights); use a fresh --offload-extents-dir"
                )
        self._atom_seg_dirs[atom_idx] = old_dir
        self._atom_generations[atom_idx] = generation
        self._atom_seg_sha256[atom_idx] = list(seg_digests)
        self._atom_layer_sha256[atom_idx] = list(layer_digests)
        return True

    def _check_existing_sfb(self, layout: ExpertSlabLayout, recs_per_seg: int) -> bool:
        manifest_path = self._sfb_manifest_path()
        if not manifest_path.exists():
            return False
        try:
            meta = json.loads(manifest_path.read_text())
        except Exception:
            return False
        old_dir = _safe_rel_subdir(self.sfb_dir, meta.get("segments_dir"))
        if old_dir is not None:
            self._sfb_old_seg_dir = old_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        expected_counts = self._expected_segment_record_counts(recs_per_seg)
        expected_names = [f"sfb_seg_{k:03d}.bin" for k in range(len(expected_counts))]
        seg_digests = meta.get("segment_sha256")
        layer_digests = meta.get("layer_sha256")
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_SFB_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_dir is None
            or not old_dir.is_dir()
            or meta.get("model_tag") != self.config.model_tag
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("world_size") != self.config.world_size
            or meta.get("rank") != self.config.rank
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
            or meta.get("sfb_aligned_bytes") != layout.sfb_aligned_bytes
            or meta.get("n64_repack") != layout.n64_repack
            or meta.get("records_per_segment") != recs_per_seg
            or meta.get("segments") != expected_names
            or not isinstance(seg_digests, list)
            or len(seg_digests) != len(expected_names)
            or not all(isinstance(d, str) and len(d) == 64 for d in seg_digests)
            or not isinstance(layer_digests, list)
            or len(layer_digests) != self.config.num_layers
            or not all(isinstance(d, str) and len(d) == 64 for d in layer_digests)
        ):
            return False
        for k, (name, rec_count, expected_sha) in enumerate(
            zip(expected_names, expected_counts, seg_digests, strict=True)
        ):
            seg_path = old_dir / name
            if not seg_path.is_file() or seg_path.stat().st_size != rec_count * layout.sfb_aligned_bytes:
                return False
            actual_sha = _file_sha256(seg_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"existing canonical SFB segment {seg_path} failed SHA-256 verification "
                    f"(corrupted or does not match resident scales); use a fresh --offload-extents-dir"
                )
        self._sfb_seg_dir = old_dir
        self._sfb_generation = generation
        self._sfb_seg_sha256 = list(seg_digests)
        self._sfb_layer_sha256 = list(layer_digests)
        return True

    def _check_existing_canonical_dir(self, layout: ExpertSlabLayout) -> bool:
        if not self._manifest_path.exists():
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        old_gen_dir = _safe_rel_subdir(self.extents_dir, meta.get("generation_dir"))
        if old_gen_dir is not None:
            self._rank_old_gen_dir = old_gen_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_DIR_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_gen_dir is None
            or not old_gen_dir.is_dir()
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("rank") != self.config.rank
            or meta.get("world_size") != self.config.world_size
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("atoms_per_expert") != layout.atoms_per_expert
            or meta.get("atom_bytes") != layout.atom_bytes
            or meta.get("sfb_aligned_bytes") != layout.sfb_aligned_bytes
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
            or meta.get("a4_prefill_scales") is not layout.template_a4_prefill_scales
            or bool(meta.get("w13_normalized", False)) != bool(layout.template_w13_normalized)
            or bool(meta.get("csf_resident_scales", False)) != bool(layout.csf_resident_scales)
            or meta.get("scales_version") != SCALES_CACHE_VERSION
        ):
            return False

        my_atoms = tuple(range(layout.first_atom, layout.first_atom + layout.atoms_per_expert))
        expected_atom_gens = {str(c): self._atom_generations.get(c) for c in my_atoms}
        expected_atom_shas = {str(c): self._atom_seg_sha256.get(c) for c in my_atoms}
        if (
            meta.get("atom_generations") != expected_atom_gens
            or meta.get("atom_segment_sha256") != expected_atom_shas
            or meta.get("sfb_generation") != self._sfb_generation
            or meta.get("sfb_segment_sha256") != self._sfb_seg_sha256
        ):
            return False

        dir_path = old_gen_dir / "directory.bin"
        expected_dir_bytes = (
            self.config.num_layers * self.config.num_experts * (layout.atoms_per_expert + 1) * 24
        )
        dir_sha = meta.get("dir_sha256")
        if (
            not dir_path.is_file()
            or dir_path.stat().st_size != expected_dir_bytes
            or not isinstance(dir_sha, str)
            or len(dir_sha) != 64
        ):
            return False
        if _file_sha256(dir_path) != dir_sha:
            raise ValueError(
                f"existing canonical extent directory {dir_path} failed SHA-256 verification; "
                "use a fresh --offload-extents-dir"
            )

        scales_sha = meta.get("scales_sha256")
        if isinstance(scales_sha, str) and len(scales_sha) == 64:
            scales_path = old_gen_dir / "layer_scales.pt"
            if not scales_path.is_file():
                return False
            if _file_sha256(scales_path) != scales_sha:
                raise ValueError(
                    f"existing canonical layer scales {scales_path} failed SHA-256 verification; "
                    "use a fresh --offload-extents-dir"
                )
            try:
                loaded = torch.load(scales_path, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ValueError(f"existing canonical layer scales {scales_path} could not be loaded") from exc
            if (
                isinstance(loaded, dict)
                and loaded.get("version") == SCALES_CACHE_VERSION
                and loaded.get("generation") == generation
                and loaded.get("checkpoint_key") == self.config.checkpoint_key
                and loaded.get("a4_prefill_scales") is layout.template_a4_prefill_scales
                and bool(loaded.get("w13_normalized", False)) is bool(layout.template_w13_normalized)
                and bool(loaded.get("csf_resident_scales", False)) is bool(layout.csf_resident_scales)
                and loaded.get("num_experts") == self.config.num_experts
                and isinstance(loaded.get("layers"), list)
                and len(loaded["layers"]) == self.config.num_layers
            ):
                self._cached_scales_cpu = loaded["layers"]
            else:
                return False

        self._dir_path = dir_path
        return True

    def _init_canonical_layout(
        self,
        *,
        prepared: fused_moe.PreparedExperts,
        impl: Any,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1s: torch.Tensor | None,
        w2s: torch.Tensor | None,
        b_w1: int,
        b_w2: int,
        b_w1s: int,
        b_w2s: int,
        rep_spec: _RepresentationSpec | None,
        template_a4_prefill_scales: bool = False,
        template_w13_normalized: bool = False,
        csf_resident: bool = False,
    ) -> ExpertSlabLayout:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        M = self.lcm_shards
        C = M // self.config.world_size
        if C > MAX_CANONICAL_ATOMS_PER_EXPERT:
            raise ValueError(
                f"canonical MXFP4 atoms_per_expert ({C}) exceeds maximum supported count "
                f"{MAX_CANONICAL_ATOMS_PER_EXPERT} (transfer group width fits in uint8)"
            )
        first_atom = self.config.rank * C
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        if I_local % C != 0:
            raise ValueError(
                f"canonical MXFP4 atom packing requires intermediate_size ({I_local}) "
                f"divisible by atoms_per_expert ({C})"
            )
        i_atom = I_local // C
        if H % 8 != 0 or i_atom % 8 != 0:
            raise ValueError(
                f"canonical MXFP4 atom packing requires hidden_size ({H}) and i_atom ({i_atom}) multiples of 8"
            )
        b_half_atom = i_atom * (H // 2)
        b_w2_atom = H * (i_atom // 2)
        atom_bytes = 2 * b_half_atom + b_w2_atom
        if atom_bytes % ALIGN_4K != 0:
            raise ValueError(
                f"canonical MXFP4 atom_bytes ({atom_bytes}) must be a multiple of {ALIGN_4K} "
                f"(H={H}, i_atom={i_atom})"
            )
        if b_w1 + b_w2 != C * atom_bytes:
            raise ValueError(
                f"canonical MXFP4 atom packing requires exact repacked weight size "
                f"b_w1 + b_w2 ({b_w1 + b_w2}) == atoms_per_expert * atom_bytes ({C * atom_bytes})"
            )
        sfb_aligned_bytes = 0 if csf_resident else _round_up(b_w1s + b_w2s, ALIGN_4K)
        slab_bytes = C * atom_bytes + sfb_aligned_bytes
        n64_repack = bool(getattr(impl.representation.value, "n64_repack", False))
        weight_pack = _normalize_w4a8_weight_pack(
            getattr(impl.representation.value, "weight_pack", "standard")
        )
        if n64_repack:
            _validate_n64_geometry(2 * I_local, I_local, H // 8, label="canonical N64 w13")
            _validate_n64_geometry(H, H, I_local // 8, label="canonical N64 w2")

        if csf_resident:
            # Canonical resident MXFP4 CSF keeps block scales in per-TP CSF buffers
            # and never allocates offload staging scale buffers.
            w1s_shape: tuple[int, ...] = ()
            w2s_shape: tuple[int, ...] = ()
            w1s_dtype = torch.uint8
            w2s_dtype = torch.uint8
        else:
            assert w1s is not None and w2s is not None
            w1s_shape = tuple(w1s.shape[1:])
            w2s_shape = tuple(w2s.shape[1:])
            w1s_dtype = w1s.dtype
            w2s_dtype = w2s.dtype
        layout = ExpertSlabLayout(
            b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
            w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
            w1s_shape=w1s_shape, w2s_shape=w2s_shape,
            w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s_dtype, w2s_dtype=w2s_dtype,
            template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
            template_rep_spec=rep_spec,
            template_a4_prefill_scales=template_a4_prefill_scales,
            template_w13_normalized=template_w13_normalized,
            atoms_per_expert=C,
            atom_bytes=atom_bytes,
            sfb_aligned_bytes=sfb_aligned_bytes,
            n64_repack=n64_repack,
            weight_pack=weight_pack,
            i_atom=i_atom,
            first_atom=first_atom,
            lcm_shards=M,
            csf_resident_scales=csf_resident,
        )
        self._canonical_mode = True
        self._atom_recs_per_seg = max(1, self._canonical_segment_max_bytes // atom_bytes)
        my_atoms = range(first_atom, first_atom + C)
        self._atom_reuse = {
            c: self._check_existing_atom(c, layout, self._atom_recs_per_seg)
            for c in my_atoms
        }
        self._atom_writers = {
            c: _SegmentWriterState(staging_dir=self.canonical_dir / f".staging_{self._gen_id}_atom_{c:02d}")
            for c in my_atoms
            if not self._atom_reuse[c]
        }
        for c in self._atom_writers:
            self._atom_layer_sha256[c] = []
        if csf_resident:
            # Canonical resident MXFP4 CSF only reads/publishes canonical_mxfp4_atoms/
            # and must never probe or touch offload's SFB segments or tp{W}_rank{r}/
            # extents_manifest.json / directory.bin / layer_scales.pt.
            self._sfb_recs_per_seg = None
            self._sfb_reuse = True
            self._sfb_generation = None
            self._sfb_seg_sha256 = []
            self._sfb_layer_sha256 = []
            self._reuse_existing = all(self._atom_reuse.values())
        else:
            self._sfb_recs_per_seg = max(1, self._canonical_segment_max_bytes // sfb_aligned_bytes)
            self._sfb_reuse = self._check_existing_sfb(layout, self._sfb_recs_per_seg)
            if not self._sfb_reuse:
                self._sfb_writer = _SegmentWriterState(staging_dir=self.sfb_dir / f".staging_{self._gen_id}_sfb")
                self._sfb_layer_sha256 = []
            dir_reuse = self._check_existing_canonical_dir(layout)
            self._reuse_existing = (
                all(self._atom_reuse.values())
                and self._sfb_reuse
                and dir_reuse
            )
        return layout

    def _validate_logical_tensors(
        self,
        logical_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(logical_tensors) != 3:
            raise ValueError(f"logical_loader must return (w3_u8, w1_u8, w2_u8), got {len(logical_tensors)} tensors")
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        expected_shapes = (
            (num_experts, I_local, H // 2),
            (num_experts, I_local, H // 2),
            (num_experts, H, I_local // 2),
        )
        out: list[torch.Tensor] = []
        for name, tensor, expected in zip(("w3_u8", "w1_u8", "w2_u8"), logical_tensors, expected_shapes, strict=True):
            if tensor.dtype == torch.int8:
                tensor = tensor.view(torch.uint8)
            if tensor.dtype != torch.uint8:
                raise ValueError(f"logical_loader {name} must be uint8, got {tensor.dtype}")
            if tuple(tensor.shape) != expected:
                raise ValueError(f"logical_loader {name} shape {tuple(tensor.shape)} != expected {expected}")
            out.append(tensor.detach().to(device="cpu", dtype=torch.uint8).contiguous())
        return out[0], out[1], out[2]

    def _pack_canonical_layer(
        self,
        layer_idx: int,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1s: torch.Tensor | None,
        w2s: torch.Tensor | None,
        *,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None,
        verify_existing: bool,
        allow_logical_loader_for_verify: bool = True,
    ) -> None:
        assert self.layout is not None
        layout = self.layout
        E = self.config.num_experts
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        I_atom = layout.i_atom
        C = layout.atoms_per_expert
        first_atom = layout.first_atom
        my_atoms = tuple(range(first_atom, first_atom + C))
        b_half_atom = I_atom * (H // 2)
        b_w2_atom = H * (I_atom // 2)
        atom_bytes = layout.atom_bytes

        atoms_to_write = [c for c in my_atoms if not self._atom_reuse[c]]
        reused_atoms = [c for c in my_atoms if self._atom_reuse[c]] if verify_existing else []
        cached_logical: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if atoms_to_write or reused_atoms:
            use_loader = logical_loader is not None and (bool(atoms_to_write) or allow_logical_loader_for_verify)
            if use_loader:
                assert logical_loader is not None
                with temporary_expert_loading():
                    raw_logical = logical_loader()
                cached_logical = self._validate_logical_tensors(raw_logical, num_experts=E)
                del raw_logical
            else:
                with temporary_expert_loading():
                    # Unrepack in small chunks (8 experts on CUDA when >=512 MiB free VRAM is
                    # available, ~100 MiB peak temp and ~100x faster than CPU bitshifts for
                    # canonical_presplit; falls back to 32-expert CPU chunks when VRAM is tight).
                    w3_out = torch.empty((E, I_local, H // 2), dtype=torch.uint8)
                    w1_out = torch.empty((E, I_local, H // 2), dtype=torch.uint8)
                    w2_out = torch.empty((E, H, I_local // 2), dtype=torch.uint8)
                    use_gpu_chunk = (
                        w1.is_cuda
                        and w2.is_cuda
                        and torch.cuda.mem_get_info(w1.device)[0] >= (512 << 20)
                    )
                    chunk_e = 8 if use_gpu_chunk else 32
                    for e0 in range(0, E, chunk_e):
                        e1 = min(E, e0 + chunk_e)
                        if use_gpu_chunk:
                            w1_slice = w1[e0:e1].detach()
                            w2_slice = w2[e0:e1].detach()
                        else:
                            w1_slice = w1[e0:e1].detach().to(device="cpu")
                            w2_slice = w2[e0:e1].detach().to(device="cpu")
                        w3_c, w1_c, w2_c = unrepack_w4a8_to_logical(
                            w1_slice,
                            w2_slice,
                            hidden_size=H,
                            intermediate_size=I_local,
                            n64_repack=layout.n64_repack,
                            weight_pack=layout.weight_pack,
                        )
                        w3_out[e0:e1].copy_(w3_c.to(device="cpu") if w3_c.is_cuda else w3_c)
                        w1_out[e0:e1].copy_(w1_c.to(device="cpu") if w1_c.is_cuda else w1_c)
                        w2_out[e0:e1].copy_(w2_c.to(device="cpu") if w2_c.is_cuda else w2_c)
                        del w1_slice, w2_slice, w3_c, w1_c, w2_c
                    if use_gpu_chunk:
                        torch.cuda.empty_cache()
                    cached_logical = (w3_out, w1_out, w2_out)

        if cached_logical is not None:
            w3_cpu, w1_cpu, w2_cpu = cached_logical
            for c in atoms_to_write:
                j = c - first_atom
                atom_packed = torch.empty((E, atom_bytes), dtype=torch.uint8)
                atom_packed[:, 0:b_half_atom].copy_(
                    w3_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, b_half_atom : 2 * b_half_atom].copy_(
                    w1_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, 2 * b_half_atom : atom_bytes].copy_(
                    w2_cpu[:, :, j * (I_atom // 2) : (j + 1) * (I_atom // 2)].contiguous().reshape(E, b_w2_atom)
                )
                self._atom_layer_sha256[c].append(hashlib.sha256(memoryview(atom_packed.numpy())).hexdigest())
                self._atom_writers[c].write_records(
                    atom_packed,
                    recs_per_seg=self._atom_recs_per_seg,
                    seg_name_fn=lambda k, c=c: f"atom_{c:02d}_seg_{k:03d}.bin",
                )

            # Verify every expert in the layer (not just endpoints) against the persisted layer digest.
            for c in reused_atoms:
                j = c - first_atom
                atom_packed = torch.empty((E, atom_bytes), dtype=torch.uint8)
                atom_packed[:, 0:b_half_atom].copy_(
                    w3_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, b_half_atom : 2 * b_half_atom].copy_(
                    w1_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, 2 * b_half_atom : atom_bytes].copy_(
                    w2_cpu[:, :, j * (I_atom // 2) : (j + 1) * (I_atom // 2)].contiguous().reshape(E, b_w2_atom)
                )
                actual_layer_sha = hashlib.sha256(memoryview(atom_packed.numpy())).hexdigest()
                if actual_layer_sha != self._atom_layer_sha256[c][layer_idx]:
                    raise ValueError(
                        f"existing canonical atom {c} does not match resident weights at "
                        f"layer {layer_idx}; use a fresh --offload-extents-dir"
                    )

        b_w1s, b_w2s = layout.b_w1s, layout.b_w2s
        sfb_aligned = layout.sfb_aligned_bytes
        if not layout.csf_resident_scales and (not self._sfb_reuse or verify_existing):
            assert w1s is not None and w2s is not None
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            sfb_packed = torch.zeros((E, sfb_aligned), dtype=torch.uint8)
            sfb_packed[:, 0:b_w1s].copy_(w1s_cpu)
            sfb_packed[:, b_w1s : b_w1s + b_w2s].copy_(w2s_cpu)
            layer_sfb_sha = hashlib.sha256(memoryview(sfb_packed.numpy())).hexdigest()
            if not self._sfb_reuse:
                assert self._sfb_recs_per_seg is not None
                self._sfb_layer_sha256.append(layer_sfb_sha)
                self._sfb_writer.write_records(
                    sfb_packed,
                    recs_per_seg=self._sfb_recs_per_seg,
                    seg_name_fn=lambda k: f"sfb_seg_{k:03d}.bin",
                )
            elif layer_sfb_sha != self._sfb_layer_sha256[layer_idx]:
                raise ValueError(
                    f"existing canonical SFB segment does not match resident scales at "
                    f"layer {layer_idx}; use a fresh --offload-extents-dir"
                )

    def can_reuse_cached_scales(self, layer_idx: int) -> bool:
        """Return True when segments and layer scales are already verified on disk (layer_idx >= 1)."""
        return (
            layer_idx > 0
            and self._reuse_existing
            and self._cached_scales_cpu is not None
            and layer_idx < len(self._cached_scales_cpu)
            and self._cached_scales_cpu[layer_idx] is not None
            and self.layout is not None
        )

    def _scale_layout_metadata(
        self,
        impl: Any,
        w1s: torch.Tensor | None,
        w2s: torch.Tensor | None,
        *,
        csf_resident: bool,
        csf_destination: int = 0,
    ) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.dtype]:
        """Derive expanded block-scale shapes and dtypes for ExpertSlabLayout."""
        if csf_resident:
            src_w1s = getattr(impl, "w1_blockscale", None)
            src_w2s = getattr(impl, "w2_blockscale", None)
            if src_w1s is not None:
                w1s_shape = tuple(src_w1s.shape[1:])
            else:
                activation = str(getattr(getattr(impl, "plan", None), "activation", "silu"))
                w1_rows = require_nvfp4_w1_rows(activation, self.config.intermediate_size)
                if csf_destination == 1:
                    w1s_shape = (self.config.hidden_size // 16, w1_rows)
                else:
                    w1s_shape = (
                        ((w1_rows + 127) // 128) * 128,
                        ((self.config.hidden_size // 16 + 3) // 4) * 4,
                    )
            if src_w2s is not None:
                w2s_shape = tuple(src_w2s.shape[1:])
            elif csf_destination == 1:
                w2s_shape = (self.config.intermediate_size // 16, self.config.hidden_size)
            else:
                w2s_shape = (
                    ((self.config.hidden_size + 127) // 128) * 128,
                    ((self.config.intermediate_size // 16 + 3) // 4) * 4,
                )
            w1s_dtype = src_w1s.dtype if src_w1s is not None else torch.float8_e4m3fn
            w2s_dtype = src_w2s.dtype if src_w2s is not None else torch.float8_e4m3fn
            return w1s_shape, w2s_shape, w1s_dtype, w2s_dtype
        assert w1s is not None and w2s is not None
        return tuple(w1s.shape[1:]), tuple(w2s.shape[1:]), w1s.dtype, w2s.dtype

    def load_cached_layer(self, layer_idx: int, *, device: torch.device) -> OffloadedLayerScales:
        """Fast-path layer ingest when verified external extents and layer scales already exist."""
        if not self.can_reuse_cached_scales(layer_idx):
            raise RuntimeError(f"cached layer scales unavailable for layer {layer_idx}")
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        assert self._cached_scales_cpu is not None and self.layout is not None
        entry = self._cached_scales_cpu[layer_idx]
        if entry is None:
            raise RuntimeError(f"cached layer scales already released for layer {layer_idx}")
        num_experts = self.config.num_experts
        w1_csf = w2_csf = None
        if self.layout.csf_resident_scales:
            if "w1_csf" not in entry or "w2_csf" not in entry:
                raise RuntimeError(f"cached layer scales at layer {layer_idx} lack resident CSF planes")
            w1_csf = persistent_copy(entry["w1_csf"].to(device=device, dtype=torch.uint8).contiguous())
            w2_csf = persistent_copy(entry["w2_csf"].to(device=device, dtype=torch.uint8).contiguous())
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(entry["a1_gscale"], num_experts=num_experts, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(entry["w1_alphas"], num_experts=num_experts, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(entry["a2_gscale"], num_experts=num_experts, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(entry["w2_alphas"], num_experts=num_experts, device=device, name="w2_alphas"),
            num_experts=num_experts,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            layer=layer_idx,
            w1_csf=w1_csf,
            w2_csf=w2_csf,
        )
        # Release this layer's CPU scale copy once persistent GPU tensors are materialized.
        self._cached_scales_cpu[layer_idx] = None
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas, scales.w1_csf, scales.w2_csf):
            if t is not None:
                record_numeric_tensor(t)
        self.layer_scales.append(scales)
        return scales

    def load_or_ingest(
        self,
        layer_idx: int,
        load_fn: Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> OffloadedLayerScales:
        """Reuse verified cached scales or stream-load, pack, and release one MoE layer.

        When ``logical_loader`` is provided in canonical MXFP4 mode and any atom owned by
        this rank is not yet present on disk, ``logical_loader()`` supplies logical uint8
        ``(w3_u8, w1_u8, w2_u8)`` slices of shapes ``[E, I_local, H // 2]``,
        ``[E, I_local, H // 2]``, and ``[E, H, I_local // 2]`` directly, avoiding inverse
        W4A8 unrepacking.
        """
        if self.can_reuse_cached_scales(layer_idx):
            return self.load_cached_layer(layer_idx, device=device)
        with temporary_expert_loading():
            full_experts = load_fn()
        try:
            if logical_loader is None:
                return self.ingest_layer(layer_idx, full_experts, device=device)
            return self.ingest_layer(layer_idx, full_experts, device=device, logical_loader=logical_loader)
        finally:
            del full_experts
            torch.cuda.empty_cache()

    def _open_next_segment(self) -> None:
        if self._cur_seg_file is not None:
            self._cur_seg_file.close()
        self._cur_seg_idx += 1
        seg_path = self.extents_dir / f"seg_{self._cur_seg_idx:03d}.bin"
        self._seg_paths.append(seg_path)
        self._cur_seg_file = seg_path.open("wb")
        self._cur_seg_offset = 0

    def ingest_layer(
        self,
        layer_idx: int,
        prepared: fused_moe.PreparedExperts | Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> OffloadedLayerScales:
        """Extract resident scales, write packed 4 KiB-aligned extents for one layer, and let caller free GPU weights."""
        if callable(prepared):
            return self.load_or_ingest(layer_idx, prepared, device=device, logical_loader=logical_loader)
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        impl = prepared._impl
        csf_resident = getattr(impl, "nvfp4_csf", None) is not None
        if csf_resident and _is_mxfp4_layer(impl):
            raise ValueError("tiered MoE packer does not support MXFP4 CSF scales")
        layer_csf_destination = 0
        if csf_resident:
            layer_csf_destination = _validated_nvfp4_csf_destination(impl, owner="tiered MoE")

        rep_spec: _RepresentationSpec | None = None
        if impl.representation is not None:
            rep = impl.representation
            rep_val = getattr(rep, "value", None)
            field_names: tuple[str, str, str, str] | None = None
            for candidate in (("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"), ("w13", "w2", "w13_scale", "w2_scale")):
                if rep_val is not None and all(hasattr(rep_val, attr) for attr in candidate):
                    field_names = candidate
                    break
            if field_names is None:
                raise ValueError(
                    f"unsupported prepared expert representation {type(rep_val).__name__}; "
                    "expected 4-tensor repacked weights aliasing w1_fp4/w2_fp4/w1_blockscale/w2_blockscale"
                )
            if (
                impl.w1_blockscale is None
                or impl.w2_blockscale is None
                or getattr(rep_val, field_names[0]).data_ptr() != impl.w1_fp4.data_ptr()
                or getattr(rep_val, field_names[1]).data_ptr() != impl.w2_fp4.data_ptr()
                or getattr(rep_val, field_names[2]).data_ptr() != impl.w1_blockscale.data_ptr()
                or getattr(rep_val, field_names[3]).data_ptr() != impl.w2_blockscale.data_ptr()
            ):
                raise ValueError(
                    "repacked expert representation must alias w1_fp4, w2_fp4, w1_blockscale, and w2_blockscale"
                )
            has_global_scales = (
                hasattr(rep_val, "w13_global_scale")
                and hasattr(rep_val, "w2_global_scale")
                and isinstance(rep_val.w13_global_scale, torch.Tensor)
                and isinstance(rep_val.w2_global_scale, torch.Tensor)
            )
            ws = getattr(rep_val, "workspace", None)
            workspace_spec = (tuple(ws.shape), ws.dtype) if isinstance(ws, torch.Tensor) else None
            skip_fields = {*field_names, "num_experts", "w13_global_scale", "w2_global_scale", "workspace"}
            scalar_meta = {
                k: v for k, v in vars(rep_val).items()
                if k not in skip_fields and not isinstance(v, torch.Tensor)
            }
            rep_spec = _RepresentationSpec(
                rep_cls=type(rep),
                quant_mode=rep.quant_mode,
                layout=rep.layout,
                val_cls=type(rep_val),
                field_names=field_names,
                has_global_scales=has_global_scales,
                workspace_spec=workspace_spec,
                scalar_meta=scalar_meta,
            )

        w1 = impl.w1_fp4.contiguous()
        w2 = impl.w2_fp4.contiguous()
        w1s = None if csf_resident else impl.w1_blockscale.contiguous()
        w2s = None if csf_resident else impl.w2_blockscale.contiguous()
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = 0 if csf_resident else w1s[0].numel() * w1s.element_size()
        b_w2s = 0 if csf_resident else w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        layer_w13_normalized = bool(getattr(impl, "w13_normalized", False))
        layer_weight_pack = _layer_w4a8_weight_pack(impl)
        want_canonical = (
            not csf_resident
            and self.lcm_shards is not None
            and self.lcm_shards > 1
            and _is_w4a8_mxfp4_layer(impl)
        )
        if self.layout is None:
            if want_canonical:
                self.layout = self._init_canonical_layout(
                    prepared=prepared, impl=impl, w1=w1, w2=w2, w1s=w1s, w2s=w2s,
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, rep_spec=rep_spec,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                    template_w13_normalized=layer_w13_normalized,
                )
            else:
                w1s_shape, w2s_shape, w1s_dtype, w2s_dtype = self._scale_layout_metadata(
                    impl, w1s, w2s, csf_resident=csf_resident, csf_destination=layer_csf_destination
                )
                self.layout = ExpertSlabLayout(
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                    w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                    w1s_shape=w1s_shape, w2s_shape=w2s_shape,
                    w1_dtype=w1.dtype, w2_dtype=w2.dtype,
                    w1s_dtype=w1s_dtype, w2s_dtype=w2s_dtype,
                    template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                    template_rep_spec=rep_spec,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                    template_w13_normalized=layer_w13_normalized,
                    weight_pack=layer_weight_pack,
                    csf_resident_scales=csf_resident,
                    csf_destination=layer_csf_destination,
                )
                self._reuse_existing = self._check_existing(self.layout)
        elif want_canonical != self._canonical_mode:
            raise ValueError(f"layer {layer_idx} canonical MXFP4 mode ({want_canonical}) differs from layer 0 ({self._canonical_mode})")
        elif csf_resident != self.layout.csf_resident_scales:
            raise ValueError(
                f"layer {layer_idx} csf_resident_scales={csf_resident} differs from layer 0 ({self.layout.csf_resident_scales})"
            )
        elif layer_csf_destination != self.layout.csf_destination:
            raise ValueError(
                f"layer {layer_idx} csf_destination={layer_csf_destination} differs from layer 0 ({self.layout.csf_destination})"
            )
        elif (b_w1, b_w2, b_w1s, b_w2s, slab_bytes) != (
            self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes,
        ):
            raise ValueError(
                f"layer {layer_idx} slab geometry {(b_w1, b_w2, b_w1s, b_w2s, slab_bytes)} "
                f"differs from layer 0 {(self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes)}"
            )
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )
        elif layer_w13_normalized != self.layout.template_w13_normalized:
            raise ValueError(
                f"tiered MoE layer {layer_idx} w13_normalized={layer_w13_normalized} "
                f"differs from layer 0 ({self.layout.template_w13_normalized})"
            )
        elif layer_weight_pack != self.layout.weight_pack:
            raise ValueError(
                f"tiered MoE layer {layer_idx} weight_pack={layer_weight_pack!r} "
                f"differs from layer 0 ({self.layout.weight_pack!r})"
            )

        # Persist tiny FP32 per-expert scales (and optional resident NVFP4 CSF planes) in VRAM,
        # broadcasting shared 1-element calibration scales to (num_experts,).
        w1_csf = (
            persistent_copy(impl.nvfp4_csf.first.scales.storage.detach().to(device=device, dtype=torch.uint8).contiguous())
            if csf_resident
            else None
        )
        w2_csf = (
            persistent_copy(impl.nvfp4_csf.second.scales.storage.detach().to(device=device, dtype=torch.uint8).contiguous())
            if csf_resident
            else None
        )
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(impl.a1_gscale, num_experts=E, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(impl.w1_alphas, num_experts=E, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(impl.a2_gscale, num_experts=E, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(impl.w2_alphas, num_experts=E, device=device, name="w2_alphas"),
            num_experts=prepared.num_experts,
            hidden_size=prepared.hidden_size,
            intermediate_size=prepared.intermediate_size,
            layer=layer_idx,
            w1_csf=w1_csf,
            w2_csf=w2_csf,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas, scales.w1_csf, scales.w2_csf):
            if t is not None:
                record_numeric_tensor(t)
        self.layer_scales.append(scales)
        live_scales_cpu = {
            "a1_gscale": scales.a1_gscale.detach().cpu(),
            "w1_alphas": scales.w1_alphas.detach().cpu(),
            "a2_gscale": scales.a2_gscale.detach().cpu(),
            "w2_alphas": scales.w2_alphas.detach().cpu(),
        }
        if csf_resident:
            assert scales.w1_csf is not None and scales.w2_csf is not None
            live_scales_cpu["w1_csf"] = scales.w1_csf.detach().cpu()
            live_scales_cpu["w2_csf"] = scales.w2_csf.detach().cpu()
        if self._canonical_mode and layer_idx == 0 and self._cached_scales_cpu is not None:
            cached0 = self._cached_scales_cpu[0]
            if cached0 is None or any(
                not torch.equal(
                    live_scales_cpu[key],
                    _normalize_expert_scale_cpu(cached0[key], num_experts=E, name=key),
                )
                for key in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")
            ):
                # Layer 0 per-expert scales changed; reject cached scales and rebuild this rank generation.
                self._cached_scales_cpu = None
                self._reuse_existing = False
        if not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append(live_scales_cpu)

        if self._canonical_mode:
            if layer_idx == 0 or not self._reuse_existing:
                self._pack_canonical_layer(
                    layer_idx, w1, w2, w1s, w2s,
                    logical_loader=logical_loader,
                    verify_existing=True,
                    allow_logical_loader_for_verify=False,
                )
        elif not self._reuse_existing:
            if self._cur_seg_file is None or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0):
                self._open_next_segment()

            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            if not csf_resident:
                assert w1s is not None and w2s is not None
                w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
                w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
                packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
                packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)

            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((self._cur_seg_idx, self._cur_seg_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        return scales

    def _canonical_trellis_atom_manifest_path(self, atom_idx: int) -> Path:
        return self.canonical_trellis_dir / f"atom_{atom_idx:02d}.manifest.json"

    def _canonical_trellis_atom_seg_path(self, atom_idx: int, seg_idx: int) -> Path:
        return self.canonical_trellis_dir / f"atom_{atom_idx:02d}_seg_{seg_idx:03d}.bin"

    def _check_existing_trellis(
        self,
        rate_set: tuple[str, ...],
        rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        if (
            meta.get("format") != "trellismx_p8_rate_grouped"
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or tuple(meta.get("rate_set", ())) != rate_set
            or tuple(meta.get("rate_bytes", ())) != rate_bytes
        ):
            return False
        saved_sha = str(meta.get("sidecar_manifest_sha256", ""))
        if (manifest_sha256 or saved_sha) and saved_sha != manifest_sha256:
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * 24
        if self._dir_path.stat().st_size != expected_dir_bytes:
            return False
        self._seg_paths = segs
        raw_dir = self._dir_path.read_bytes()
        self._existing_dir_entries = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", raw_dir)
        ]
        return True

    def _check_existing_canonical_varrate_atom(
        self,
        *,
        atom_idx: int,
        manifest_path: Path,
        seg_path_fn: Callable[[int, int], Path],
        format_name: str,
        atom_inter: int,
        manifest_sha256: str,
        extra_check: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any] | None:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        if not manifest_path.exists():
            return None
        try:
            meta = json.loads(manifest_path.read_text())
        except Exception:
            return None
        global_inter = self.config.intermediate_size * self.config.world_size
        if (
            meta.get("format") != format_name
            or meta.get("model_tag") != self.config.model_tag
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("atom_index") != atom_idx
            or meta.get("lcm_shards") != self.lcm_shards
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("global_intermediate_size") != global_inter
            or meta.get("atom_intermediate_size") != atom_inter
            or meta.get("segment_max_bytes") != self._canonical_segment_max_bytes
            or not extra_check(meta)
        ):
            return None
        saved_sha = str(meta.get("sidecar_manifest_sha256", ""))
        if (manifest_sha256 or saved_sha) and saved_sha != manifest_sha256:
            return None
        segments = meta.get("segments")
        segment_bytes = meta.get("segment_bytes")
        layer_placements = meta.get("layer_placements")
        if (
            not isinstance(segments, list)
            or not isinstance(segment_bytes, list)
            or not isinstance(layer_placements, list)
            or not segments
            or len(segments) != len(segment_bytes)
            or len(layer_placements) != self.config.num_layers
        ):
            return None
        for k, (seg_name, expected_size) in enumerate(zip(segments, segment_bytes, strict=True)):
            expected_name = f"atom_{atom_idx:02d}_seg_{k:03d}.bin"
            seg_path = seg_path_fn(atom_idx, k)
            if seg_name != expected_name or not seg_path.exists() or seg_path.stat().st_size != int(expected_size):
                return None
        return meta

    def _check_existing_canonical_varrate_dir(
        self,
        *,
        format_name: str,
        manifest_sha256: str,
        extra_check: Callable[[dict[str, Any]], bool],
    ) -> bool:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        C = self.lcm_shards // self.config.world_size
        extents_per_expert = C if C > 1 else 1
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * extents_per_expert * 24
        saved_sha = str(meta.get("sidecar_manifest_sha256", ""))
        if (manifest_sha256 or saved_sha) and saved_sha != manifest_sha256:
            return False
        return (
            meta.get("format") == format_name
            and meta.get("num_layers") == self.config.num_layers
            and meta.get("num_experts") == self.config.num_experts
            and meta.get("hidden_size") == self.config.hidden_size
            and meta.get("intermediate_size") == self.config.intermediate_size
            and meta.get("rank") == self.config.rank
            and meta.get("world_size") == self.config.world_size
            and meta.get("lcm_shards") == self.lcm_shards
            and meta.get("atoms_per_expert") == C
            and extra_check(meta)
            and self._dir_path.stat().st_size == expected_dir_bytes
        )

    def _check_existing_trellis_atom(
        self,
        atom_idx: int,
        rate_set: tuple[str, ...],
        atom_rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> dict[str, Any] | None:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        atom_inter = (self.config.intermediate_size * self.config.world_size) // self.lcm_shards
        return self._check_existing_canonical_varrate_atom(
            atom_idx=atom_idx,
            manifest_path=self._canonical_trellis_atom_manifest_path(atom_idx),
            seg_path_fn=self._canonical_trellis_atom_seg_path,
            format_name="canonical_trellismx_atom_v1",
            atom_inter=atom_inter,
            manifest_sha256=manifest_sha256,
            extra_check=lambda m: (
                tuple(m.get("rate_set", ())) == rate_set
                and tuple(m.get("atom_rate_bytes", ())) == atom_rate_bytes
            ),
        )

    def _check_existing_canonical_trellis_dir(
        self,
        rate_set: tuple[str, ...],
        rate_bytes: tuple[int, ...],
        atom_rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> bool:
        return self._check_existing_canonical_varrate_dir(
            format_name="canonical_trellismx_v1",
            manifest_sha256=manifest_sha256,
            extra_check=lambda m: (
                tuple(m.get("rate_set", ())) == rate_set
                and tuple(m.get("rate_bytes", ())) == rate_bytes
                and tuple(m.get("atom_rate_bytes", ())) == atom_rate_bytes
            ),
        )

    def _init_trellis_mode(
        self,
        rate_set: tuple[str, ...],
        rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> None:
        self._trellis_rate_set = rate_set
        self._trellis_rate_bytes = rate_bytes
        self._trellis_manifest_sha256 = manifest_sha256
        if self.lcm_shards is not None and self.lcm_shards > 1:
            M = self.lcm_shards
            C = M // self.config.world_size
            first_atom = self.config.rank * C
            I_local = self.config.intermediate_size
            if I_local % C != 0:
                raise ValueError(
                    f"canonical TrellisMX packing requires intermediate_size ({I_local}) "
                    f"divisible by atoms_per_expert ({C})"
                )
            i_atom = I_local // C
            if (i_atom % 16) != 0:
                raise ValueError(
                    f"canonical TrellisMX packing requires atom intermediate_size ({i_atom}) divisible by 16"
                )
            atom_rate_bytes = tuple(rb // C for rb in rate_bytes)
            if any(ab * C != rb or (ab % ALIGN_4K) != 0 or (ab % 12) != 0 for ab, rb in zip(atom_rate_bytes, rate_bytes, strict=True)):
                raise ValueError(
                    f"canonical TrellisMX per-rate atom bytes must be exact 4 KiB- and 12B-aligned divisions "
                    f"(M={M}, C={C}): atom_rate_bytes={atom_rate_bytes}"
                )
            self._canonical_trellis_mode = True
            self._trellis_atom_rate_bytes = atom_rate_bytes
            my_atoms = range(first_atom, first_atom + C)
            for c in my_atoms:
                manifest = self._check_existing_trellis_atom(c, rate_set, atom_rate_bytes, manifest_sha256)
                if manifest is not None:
                    self._trellis_atom_reuse[c] = True
                    self._trellis_atom_manifests[c] = manifest
                else:
                    self._trellis_atom_reuse[c] = False
                    self._trellis_atom_writers[c] = _TrellisAtomWriterState()
            self._reuse_existing = (
                all(self._trellis_atom_reuse.values())
                and self._check_existing_canonical_trellis_dir(rate_set, rate_bytes, atom_rate_bytes, manifest_sha256)
            )
        else:
            if any((rb % ALIGN_4K) != 0 or (rb % 12) != 0 for rb in rate_bytes):
                raise ValueError(f"TrellisMX per-rate extent bytes must be 4 KiB- and 12B-aligned: {rate_bytes}")
            self._canonical_trellis_mode = False
            self._reuse_existing = self._check_existing_trellis(rate_set, rate_bytes, manifest_sha256)

    def _trellis_needs_weight_banks(self) -> bool:
        if self._canonical_trellis_mode:
            return not all(self._trellis_atom_reuse.values())
        return not self._reuse_existing

    def _register_trellis_geometry(
        self,
        layer_idx: int,
        rate_set: tuple[str, ...],
        manifest_sha256: str,
    ) -> tuple[int, ...]:
        H = self.config.hidden_size
        inter = self.config.intermediate_size
        if (H % 16) != 0 or (inter % 16) != 0:
            raise ValueError(f"TrellisMX requires H and I divisible by 16; got H={H}, I={inter}")
        rate_bytes = tuple(
            3 * (H // 16) * (inter // 16) * TRELLIS_RATE_TILE_U32[name] * 4 for name in rate_set
        )
        if layer_idx == 0:
            self._init_trellis_mode(rate_set, rate_bytes, manifest_sha256)
        elif rate_set != self._trellis_rate_set or rate_bytes != self._trellis_rate_bytes:
            raise ValueError(
                f"TrellisMX layer {layer_idx} rate_set {rate_set} differs from layer 0 {self._trellis_rate_set}"
            )
        return rate_bytes

    def ingest_trellismx_layer(
        self,
        layer_idx: int,
        layer_loader: Callable[[int, bool], tuple[dict[str, torch.Tensor], dict[str, str]]],
        *,
        global_intermediate_size: int,
        swiglu_limit: float,
        device: torch.device,
        manifest_sha256: str,
        options: Any = None,
    ) -> OffloadedTrellisLayer:
        """Stream variable-rate TrellisMX bitstreams to rate-grouped 4 KiB segments and persist CSF scales.

        In standalone mode (``lcm_shards`` unset or ``1``), writes one rate-grouped slab segment
        series under ``extents_dir``. In canonical multi-TP LCM mode (``lcm_shards > 1``), writes
        shared 4 KiB-aligned rate-grouped canonical atoms under ``canonical_trellismx_atoms/``
        (``shard-{c:02d}/extents-experts-seg-{k:03d}``) shared losslessly across TP=1/2/3/4/6
        resident and offloaded deployments.
        """
        from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource

        if layer_idx != len(self.trellis_layers):
            raise ValueError(
                f"TrellisMX layers must be ingested in order: expected {len(self.trellis_layers)}, got {layer_idx}"
            )
        H = self.config.hidden_size
        inter = self.config.intermediate_size
        E = self.config.num_experts

        w13_banks: dict[str, torch.Tensor] = {}
        w2_banks: dict[str, torch.Tensor] = {}
        scale_tensors: dict[str, torch.Tensor] = {}

        want_streams = layer_idx == 0 or self._trellis_needs_weight_banks()
        raw_tensors, metadata = layer_loader(layer_idx, want_streams)
        rate_set = normalize_trellis_rate_set(metadata["rate_set"])
        rate_bytes = self._register_trellis_geometry(layer_idx, rate_set, manifest_sha256)
        verify_reuse = (
            layer_idx == 0
            and self._canonical_trellis_mode
            and any(self._trellis_atom_reuse.values())
        )
        keep_weights = self._trellis_needs_weight_banks() or verify_reuse
        for k, v in raw_tensors.items():
            if k.startswith("w13_trellis_"):
                if keep_weights:
                    w13_banks[k[len("w13_trellis_"):]] = v
            elif k.startswith("w2_trellis_"):
                if keep_weights:
                    w2_banks[k[len("w2_trellis_"):]] = v
            elif k not in ("w13_trellis", "w2_trellis"):
                scale_tensors[k] = v
        del raw_tensors

        expert_rate_u8 = scale_tensors["expert_rate_u8"]
        expert_slot_u16 = scale_tensors["expert_slot_u16"]
        if int(expert_rate_u8.shape[0]) != E:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {E}, got {expert_rate_u8.shape[0]}")
        code_to_idx = {TRELLIS_RATE_CODE[name]: idx for idx, name in enumerate(rate_set)}
        local_rates = [code_to_idx[int(c)] for c in expert_rate_u8.tolist()]
        self.expert_rates_cpu.append(torch.tensor(local_rates, dtype=torch.int32))

        if self._canonical_trellis_mode:
            assert self.lcm_shards is not None and self._trellis_atom_rate_bytes is not None
            M = self.lcm_shards
            C = M // self.config.world_size
            first_atom = self.config.rank * C
            my_atoms = tuple(range(first_atom, first_atom + C))
            atom_rate_bytes = self._trellis_atom_rate_bytes
            rate_counts = [sum(1 for r in local_rates if r == r_idx) for r_idx in range(len(rate_set))]
            atoms_to_write = [c for c in my_atoms if not self._trellis_atom_reuse[c]]
            atoms_to_verify = [c for c in my_atoms if self._trellis_atom_reuse[c]] if layer_idx == 0 else []

            layer_seg_k: int | None = None
            layer_off: int | None = None
            shard_bytes: dict[int, torch.Tensor] | None = None
            if atoms_to_write or (atoms_to_verify and w13_banks):
                pack_tensors: dict[str, torch.Tensor] = dict(scale_tensors)
                for r_name, t13 in w13_banks.items():
                    pack_tensors[f"w13_trellis_{r_name}"] = t13
                for r_name, t2 in w2_banks.items():
                    pack_tensors[f"w2_trellis_{r_name}"] = t2
                pack_meta = dict(metadata)
                pack_meta["tp_size"] = str(self.config.world_size)
                pack_meta["world_size"] = str(self.config.world_size)
                pack_meta["rank"] = str(self.config.rank)
                pack_meta["hidden_size"] = str(H)
                pack_meta["local_intermediate_size"] = str(inter)
                pack_meta["rate_set"] = ",".join(rate_set)
                shard_bytes, _rate_layout = pack_trellismx_lcm_atoms(
                    pack_tensors, pack_meta, lcm_shards=M, align_bytes=ALIGN_4K,
                )
                del pack_tensors
                for c in atoms_to_write:
                    seg_k, off = self._trellis_atom_writers[c].write_layer(
                        shard_bytes[c],
                        rate_counts=rate_counts,
                        max_seg_bytes=self._canonical_segment_max_bytes,
                        seg_path_fn=lambda k, c=c: self._canonical_trellis_atom_seg_path(c, k),
                    )
                    if layer_seg_k is None:
                        layer_seg_k, layer_off = seg_k, off
                    elif (seg_k, off) != (layer_seg_k, layer_off):
                        raise RuntimeError(
                            f"canonical TrellisMX atom {c} placement {(seg_k, off)} diverged from {(layer_seg_k, layer_off)}"
                        )
            for c in my_atoms:
                if self._trellis_atom_reuse[c]:
                    pl = self._trellis_atom_manifests[c]["layer_placements"][layer_idx]
                    if list(pl["rate_counts"]) != rate_counts:
                        raise ValueError(
                            f"existing canonical TrellisMX atom {c} layer {layer_idx} rate_counts "
                            f"{pl['rate_counts']} != expected {rate_counts}"
                        )
                    seg_k, off = int(pl["seg_idx"]), int(pl["offset"])
                    if layer_seg_k is None:
                        layer_seg_k, layer_off = seg_k, off
                    elif (seg_k, off) != (layer_seg_k, layer_off):
                        raise ValueError(
                            f"existing canonical TrellisMX atom {c} layer {layer_idx} placement {(seg_k, off)} "
                            f"diverged from {(layer_seg_k, layer_off)}"
                        )
                    if shard_bytes is not None and c in atoms_to_verify:
                        expected_blob = shard_bytes[c]
                        blob_len = int(expected_blob.numel())
                        seg_path = self._canonical_trellis_atom_seg_path(c, seg_k)
                        check_len = min(ALIGN_4K, blob_len)
                        with seg_path.open("rb") as sf:
                            sf.seek(off)
                            head_disk = sf.read(check_len)
                            if len(head_disk) != check_len or head_disk != bytes(expected_blob[:check_len].numpy()):
                                raise ValueError(
                                    f"existing canonical TrellisMX atom {c} segment {seg_path} does not match "
                                    f"layer {layer_idx}; use a fresh --offload-extents-dir"
                                )
                            if blob_len > check_len:
                                tail_off = blob_len - check_len
                                sf.seek(off + tail_off)
                                tail_disk = sf.read(check_len)
                                if len(tail_disk) != check_len or tail_disk != bytes(expected_blob[tail_off:].numpy()):
                                    raise ValueError(
                                        f"existing canonical TrellisMX atom {c} segment {seg_path} does not match "
                                        f"layer {layer_idx} tail; use a fresh --offload-extents-dir"
                                    )
            if shard_bytes is not None:
                del shard_bytes
            assert layer_seg_k is not None and layer_off is not None
            layer_dir_entries: list[tuple[int, int, int] | None] = [None] * E
            cur_off = layer_off
            for r_idx in range(len(rate_set)):
                slots_for_rate = sorted(
                    (int(expert_slot_u16[e]), e) for e in range(E) if local_rates[e] == r_idx
                )
                if not slots_for_rate:
                    continue
                ab = atom_rate_bytes[r_idx]
                for slot, e in slots_for_rate:
                    layer_dir_entries[e] = (layer_seg_k, cur_off + slot * ab, ab)
                cur_off += len(slots_for_rate) * ab
            self._trellis_layer_dir_entries.append([entry for entry in layer_dir_entries if entry is not None])
            del w13_banks, w2_banks
        elif not self._reuse_existing:
            layer_bytes = sum(rate_bytes[r] for r in local_rates)
            if self._cur_seg_file is None or (
                self._cur_seg_offset + layer_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0
            ):
                self._open_next_segment()
            layer_dir_entries = [None] * E
            for r_idx, r_name in enumerate(rate_set):
                slots_for_rate = sorted(
                    (int(expert_slot_u16[e]), e) for e in range(E) if local_rates[e] == r_idx
                )
                if not slots_for_rate:
                    continue
                nb = rate_bytes[r_idx]
                w13_bank = w13_banks[r_name]
                w2_bank = w2_banks[r_name]
                for slot, e in slots_for_rate:
                    g_u8 = w13_bank[0, slot].contiguous().view(torch.uint8).reshape(-1)
                    u_u8 = w13_bank[1, slot].contiguous().view(torch.uint8).reshape(-1)
                    d_u8 = w2_bank[slot].contiguous().view(torch.uint8).reshape(-1)
                    if g_u8.numel() + u_u8.numel() + d_u8.numel() != nb:
                        raise RuntimeError(
                            f"TrellisMX extent size mismatch at L{layer_idx} E{e}: "
                            f"got {g_u8.numel() + u_u8.numel() + d_u8.numel()}, expected {nb}"
                        )
                    self._cur_seg_file.write(memoryview(g_u8.numpy()))
                    self._cur_seg_file.write(memoryview(u_u8.numpy()))
                    self._cur_seg_file.write(memoryview(d_u8.numpy()))
                    layer_dir_entries[e] = (self._cur_seg_idx, self._cur_seg_offset, nb)
                    self._cur_seg_offset += nb
            self._dir_entries.extend(entry for entry in layer_dir_entries if entry is not None)
            del w13_banks, w2_banks

        # Share one temporary placeholder external pool across all layers until TieredMoeRuntime binds device_pool.
        if self._trellis_dummy_pool is None:
            dummy_min_bytes = trellis_min_dummy_pool_bytes(E, H, inter)
            with retained_storage_context(), temporary_expert_loading():
                self._trellis_dummy_pool = torch.empty((dummy_min_bytes,), dtype=torch.uint8, device=device)
        eff_options = options
        if eff_options is not None and inter % 128 != 0:
            eff_options = replace(
                eff_options,
                csf_inline_scales=False,
                small_m_scheduler=False,
            )
        with layer_transient_scope():
            p8_rt = P8NativeTPMoE(
                P8TensorSource(scale_tensors, metadata),
                layer=layer_idx,
                tp_rank=self.config.rank,
                world_size=self.config.world_size,
                device=device,
                topk=self.config.top_k,
                hidden=H,
                intermediate=inter,
                swiglu_limit=float(swiglu_limit),
                options=eff_options,
                external_stream_pool=self._trellis_dummy_pool,
            )
            del scale_tensors
            persist_p8_runtime_fields(p8_rt, include_streams=False)

        layer_obj = OffloadedTrellisLayer(
            w13_sfb=p8_rt.w13_sfb,
            w2_sfb=p8_rt.w2_sfb,
            scale_component_packed=p8_rt.scale_component_packed,
            ones=p8_rt.ones,
            expert_rate=p8_rt.expert_rate,
            sentinel=p8_rt.sentinel,
            zero_lut=p8_rt.zero_lut,
            zero_rotation=p8_rt.zero_rotation,
            num_experts=E,
            hidden_size=H,
            intermediate_size=inter,
            global_intermediate_size=int(global_intermediate_size),
            top_k=self.config.top_k,
            swiglu_limit=float(swiglu_limit),
            layer=layer_idx,
        )
        layer_obj.bind_p8_runtime(p8_rt, metadata)
        self.trellis_layers.append(layer_obj)
        return layer_obj

    def _attach_resident_trellismx_layer(self, layer_idx: int, p8_rt: Any) -> tuple[int, int]:
        """Bind one resident TrellisMX P8 layer to rate-grouped 4 KiB segments (standalone or canonical LCM)."""
        if layer_idx != len(self._resident_trellis_layers):
            raise ValueError(
                f"resident TrellisMX layers must be attached in order: "
                f"expected {len(self._resident_trellis_layers)}, got {layer_idx}"
            )
        H = self.config.hidden_size
        inter = self.config.intermediate_size
        E = self.config.num_experts
        if int(p8_rt.hidden) != H or int(p8_rt.intermediate) != inter or int(p8_rt.experts) != E:
            raise ValueError(
                f"resident TrellisMX geometry mismatch at layer {layer_idx}: "
                f"got ({p8_rt.experts}, {p8_rt.hidden}, {p8_rt.intermediate}), expected ({E}, {H}, {inter})"
            )
        w13 = p8_rt.w13_stream
        w2 = p8_rt.w2_stream
        if not (w13.is_contiguous() and w2.is_contiguous()):
            raise ValueError(f"resident TrellisMX streams at layer {layer_idx} must be contiguous for strided init")
        rate_set = tuple(p8_rt.rate_set)
        manifest_sha = str(getattr(p8_rt, "sidecar_manifest_sha256", ""))
        rate_bytes = self._register_trellis_geometry(layer_idx, rate_set, manifest_sha)

        rates_cpu = p8_rt.expert_rate.detach().to(device="cpu", dtype=torch.int32).tolist()
        code_to_idx = {TRELLIS_RATE_CODE[name]: idx for idx, name in enumerate(rate_set)}
        local_rates = [code_to_idx[int(c)] for c in rates_cpu]
        self.expert_rates_cpu.append(torch.tensor(local_rates, dtype=torch.int32))

        w13_u8 = w13.detach().view(torch.uint8).reshape(-1).cpu()
        w2_u8 = w2.detach().view(torch.uint8).reshape(-1).cpu()

        # Reconstruct exact per-rate groups matching pack_per_expert_streams_cpu order.
        rate_groups: list[tuple[int, list[int], int, int, int]] = []  # (r_idx, experts, w13_off, w2_off, half_b)
        w13_off = 0
        w2_off = 0
        for r_idx, _r_name in enumerate(rate_set):
            experts_in_rate = [e for e in range(E) if local_rates[e] == r_idx]
            count = len(experts_in_rate)
            half_b = rate_bytes[r_idx] // 3
            if count > 0:
                rate_groups.append((r_idx, experts_in_rate, w13_off, w2_off, half_b))
            w13_off += 2 * count * half_b
            w2_off += count * half_b
        if w13_off != int(w13_u8.numel()) or w2_off != int(w2_u8.numel()):
            raise ValueError(
                f"resident TrellisMX stream byte size mismatch at layer {layer_idx}: "
                f"expected ({w13_off}, {w2_off}), got ({int(w13_u8.numel())}, {int(w2_u8.numel())})"
            )

        if self._canonical_trellis_mode:
            assert self.lcm_shards is not None and self._trellis_atom_rate_bytes is not None
            M = self.lcm_shards
            C = M // self.config.world_size
            first_atom = self.config.rank * C
            my_atoms = tuple(range(first_atom, first_atom + C))
            atom_rate_bytes = self._trellis_atom_rate_bytes
            k_tiles = H // 16
            rate_counts = [sum(1 for r in local_rates if r == r_idx) for r_idx in range(len(rate_set))]
            atoms_to_write = [c for c in my_atoms if not self._trellis_atom_reuse[c]]

            def _slice_atom_rate_group(
                j: int,
                count: int,
                r_w13_off: int,
                r_w2_off: int,
                half_local_b: int,
            ) -> torch.Tensor:
                half_atom_b = half_local_b // C
                row_bytes = half_atom_b // k_tiles
                g_view = w13_u8[r_w13_off : r_w13_off + count * half_local_b].reshape(count, k_tiles, C, row_bytes)
                u_view = w13_u8[
                    r_w13_off + count * half_local_b : r_w13_off + 2 * count * half_local_b
                ].reshape(count, k_tiles, C, row_bytes)
                d_view = w2_u8[r_w2_off : r_w2_off + count * half_local_b].reshape(count, C, half_atom_b)
                g_c = g_view[:, :, j, :].contiguous().reshape(count, half_atom_b)
                u_c = u_view[:, :, j, :].contiguous().reshape(count, half_atom_b)
                d_c = d_view[:, j, :].contiguous().reshape(count, half_atom_b)
                return torch.cat((g_c, u_c, d_c), dim=1).contiguous()

            layer_seg_k: int | None = None
            layer_off: int | None = None
            for c in atoms_to_write:
                j = c - first_atom
                parts = [
                    _slice_atom_rate_group(j, len(exps), r_w13_off, r_w2_off, half_local_b).reshape(-1)
                    for _r_idx, exps, r_w13_off, r_w2_off, half_local_b in rate_groups
                ]
                atom_layer_u8 = torch.cat(parts, dim=0).contiguous() if parts else torch.empty((0,), dtype=torch.uint8)
                seg_k, off = self._trellis_atom_writers[c].write_layer(
                    atom_layer_u8,
                    rate_counts=rate_counts,
                    max_seg_bytes=self._canonical_segment_max_bytes,
                    seg_path_fn=lambda k, c=c: self._canonical_trellis_atom_seg_path(c, k),
                )
                if layer_seg_k is None:
                    layer_seg_k, layer_off = seg_k, off
                elif (seg_k, off) != (layer_seg_k, layer_off):
                    raise RuntimeError(
                        f"canonical TrellisMX atom {c} placement {(seg_k, off)} diverged from {(layer_seg_k, layer_off)}"
                    )

            for c in my_atoms:
                if not self._trellis_atom_reuse[c]:
                    continue
                j = c - first_atom
                pl = self._trellis_atom_manifests[c]["layer_placements"][layer_idx]
                if list(pl["rate_counts"]) != rate_counts:
                    raise ValueError(
                        f"existing canonical TrellisMX atom {c} layer {layer_idx} rate_counts "
                        f"{pl['rate_counts']} != expected {rate_counts}"
                    )
                seg_k, off = int(pl["seg_idx"]), int(pl["offset"])
                if layer_seg_k is None:
                    layer_seg_k, layer_off = seg_k, off
                elif (seg_k, off) != (layer_seg_k, layer_off):
                    raise ValueError(
                        f"existing canonical TrellisMX atom {c} layer {layer_idx} placement {(seg_k, off)} "
                        f"diverged from {(layer_seg_k, layer_off)}"
                    )
                seg_path = self._canonical_trellis_atom_seg_path(c, seg_k)
                cur_chk_off = off
                with seg_path.open("rb") as sf:
                    for r_idx, exps, r_w13_off, r_w2_off, half_local_b in rate_groups:
                        count = len(exps)
                        ab = atom_rate_bytes[r_idx]
                        expected_group = _slice_atom_rate_group(j, count, r_w13_off, r_w2_off, half_local_b)
                        check_slots = (0, count - 1) if count > 1 else (0,)
                        for slot in check_slots:
                            sf.seek(cur_chk_off + slot * ab)
                            disk_atom = sf.read(ab)
                            if disk_atom != bytes(expected_group[slot].numpy()):
                                raise ValueError(
                                    f"existing canonical TrellisMX atom segment {seg_path} does not match resident "
                                    f"weights at layer {layer_idx} rate {rate_set[r_idx]} slot {slot}; "
                                    "use a fresh --offload-extents-dir"
                                )
                        cur_chk_off += count * ab

            assert layer_seg_k is not None and layer_off is not None
            rate_spans: list[tuple[int, int, int, int, int, int]] = []
            layer_dir_entries: list[tuple[int, int, int] | None] = [None] * E
            cur_off = layer_off
            for r_idx, experts_in_rate, r_w13_off, r_w2_off, half_local_b in rate_groups:
                count = len(experts_in_rate)
                ab = atom_rate_bytes[r_idx]
                rate_seg_off = cur_off
                for slot, e in enumerate(experts_in_rate):
                    layer_dir_entries[e] = (layer_seg_k, rate_seg_off + slot * ab, ab)
                rate_spans.append((r_idx, count, rate_seg_off, r_w13_off, r_w2_off, half_local_b))
                cur_off += count * ab
            self._trellis_layer_dir_entries.append([entry for entry in layer_dir_entries if entry is not None])
            self._resident_trellis_layers.append((p8_rt, layer_seg_k, tuple(rate_spans)))
            return layer_seg_k, layer_off

        rate_spans = []
        if self._reuse_existing:
            assert self._existing_dir_entries is not None
            base_idx = layer_idx * E
            first_e = rate_groups[0][1][0]
            seg_idx, base_offset, _ = self._existing_dir_entries[base_idx + first_e]
            if seg_idx >= len(self._seg_paths):
                raise ValueError(f"existing directory entry for layer {layer_idx} references missing segment {seg_idx}")
            seg_path = self._seg_paths[seg_idx]
            cur_off = base_offset
            with seg_path.open("rb") as sf:
                for r_idx, experts_in_rate, r_w13_off, r_w2_off, half_b in rate_groups:
                    count = len(experts_in_rate)
                    rb = 3 * half_b
                    rate_seg_off = cur_off
                    for slot, e in enumerate(experts_in_rate):
                        eseg, eoff, elen = self._existing_dir_entries[base_idx + e]
                        if eseg != seg_idx or eoff != rate_seg_off + slot * rb or elen != rb:
                            raise ValueError(
                                f"existing TrellisMX directory at L{layer_idx} E{e} is not rate-grouped in segment {seg_idx}"
                            )
                    check_slots = (0, count - 1) if count > 1 else (0,)
                    for slot in check_slots:
                        sf.seek(rate_seg_off + slot * rb)
                        disk_slab = sf.read(rb)
                        g = w13_u8[r_w13_off + slot * half_b : r_w13_off + (slot + 1) * half_b]
                        u = w13_u8[r_w13_off + (count + slot) * half_b : r_w13_off + (count + slot + 1) * half_b]
                        d = w2_u8[r_w2_off + slot * half_b : r_w2_off + (slot + 1) * half_b]
                        expected = bytes(g.numpy()) + bytes(u.numpy()) + bytes(d.numpy())
                        if disk_slab != expected:
                            raise ValueError(
                                f"existing TrellisMX slab segment {seg_path} does not match resident weights at "
                                f"layer {layer_idx} rate {rate_set[r_idx]} slot {slot}; use a fresh --offload-extents-dir"
                            )
                    rate_spans.append((r_idx, count, rate_seg_off, r_w13_off, r_w2_off, half_b))
                    cur_off += count * rb
        else:
            layer_bytes = sum(len(exps) * 3 * hb for _, exps, _, _, hb in rate_groups)
            if self._cur_seg_file is None or (
                self._cur_seg_offset + layer_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0
            ):
                self._open_next_segment()
            seg_idx = self._cur_seg_idx
            base_offset = self._cur_seg_offset
            layer_dir_entries = [None] * E
            for r_idx, experts_in_rate, r_w13_off, r_w2_off, half_b in rate_groups:
                count = len(experts_in_rate)
                rb = 3 * half_b
                rate_seg_off = self._cur_seg_offset
                g_all = w13_u8[r_w13_off : r_w13_off + count * half_b].reshape(count, half_b)
                u_all = w13_u8[r_w13_off + count * half_b : r_w13_off + 2 * count * half_b].reshape(count, half_b)
                d_all = w2_u8[r_w2_off : r_w2_off + count * half_b].reshape(count, half_b)
                for slot, e in enumerate(experts_in_rate):
                    self._cur_seg_file.write(memoryview(g_all[slot].numpy()))
                    self._cur_seg_file.write(memoryview(u_all[slot].numpy()))
                    self._cur_seg_file.write(memoryview(d_all[slot].numpy()))
                    layer_dir_entries[e] = (seg_idx, self._cur_seg_offset, rb)
                    self._cur_seg_offset += rb
                rate_spans.append((r_idx, count, rate_seg_off, r_w13_off, r_w2_off, half_b))
            self._dir_entries.extend(entry for entry in layer_dir_entries if entry is not None)

        self._resident_trellis_layers.append((p8_rt, seg_idx, tuple(rate_spans)))
        return seg_idx, base_offset


    def _canonical_bvt_atom_manifest_path(self, atom_idx: int) -> Path:
        return self.canonical_bvt_dir / f"atom_{atom_idx:02d}.manifest.json"

    def _canonical_bvt_atom_seg_path(self, atom_idx: int, seg_idx: int) -> Path:
        return self.canonical_bvt_dir / f"atom_{atom_idx:02d}_seg_{seg_idx:03d}.bin"

    def _check_existing_bvt(
        self,
        rate_classes: tuple[tuple[int, int], ...],
        rate_w1_bytes: tuple[int, ...],
        rate_atom_bytes: tuple[int, ...],
        rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        saved_classes = tuple((int(p[0]), int(p[1])) for p in meta.get("rate_classes", ()))
        if (
            meta.get("format") != "bvt_rate_grouped"
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or saved_classes != rate_classes
            or tuple(int(x) for x in meta.get("rate_w1_bytes", ())) != rate_w1_bytes
            or tuple(int(x) for x in meta.get("rate_atom_bytes", ())) != rate_atom_bytes
            or tuple(int(x) for x in meta.get("rate_bytes", ())) != rate_bytes
        ):
            return False
        saved_sha = str(meta.get("sidecar_manifest_sha256", ""))
        if (manifest_sha256 or saved_sha) and saved_sha != manifest_sha256:
            return False
        if self._dir_path.stat().st_size != self.config.num_layers * self.config.num_experts * 24:
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        self._seg_paths = segs
        dir_bytes = self._dir_path.read_bytes()
        self._existing_dir_entries = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", dir_bytes)
        ]
        return True

    def _check_existing_bvt_atom(
        self,
        atom_idx: int,
        rate_classes: tuple[tuple[int, int], ...],
        rate_w1_bytes: tuple[int, ...],
        rate_w2_bytes: tuple[int, ...],
        rate_atom_bytes: tuple[int, ...],
        atom_inter: int,
        manifest_sha256: str,
    ) -> dict[str, Any] | None:
        return self._check_existing_canonical_varrate_atom(
            atom_idx=atom_idx,
            manifest_path=self._canonical_bvt_atom_manifest_path(atom_idx),
            seg_path_fn=self._canonical_bvt_atom_seg_path,
            format_name="canonical_bvt_atom_v1",
            atom_inter=atom_inter,
            manifest_sha256=manifest_sha256,
            extra_check=lambda m: (
                tuple((int(p[0]), int(p[1])) for p in m.get("rate_classes", ())) == rate_classes
                and tuple(int(x) for x in m.get("rate_w1_bytes", ())) == rate_w1_bytes
                and tuple(int(x) for x in m.get("rate_w2_bytes", ())) == rate_w2_bytes
                and tuple(int(x) for x in m.get("rate_atom_bytes", ())) == rate_atom_bytes
            ),
        )

    def _check_existing_canonical_bvt_dir(
        self,
        rate_classes: tuple[tuple[int, int], ...],
        rate_w1_bytes: tuple[int, ...],
        rate_atom_bytes: tuple[int, ...],
        rate_bytes: tuple[int, ...],
        manifest_sha256: str,
    ) -> bool:
        return self._check_existing_canonical_varrate_dir(
            format_name="canonical_bvt_v1",
            manifest_sha256=manifest_sha256,
            extra_check=lambda m: (
                tuple((int(p[0]), int(p[1])) for p in m.get("rate_classes", ())) == rate_classes
                and tuple(int(x) for x in m.get("rate_w1_bytes", ())) == rate_w1_bytes
                and tuple(int(x) for x in m.get("rate_atom_bytes", ())) == rate_atom_bytes
                and tuple(int(x) for x in m.get("rate_bytes", ())) == rate_bytes
            ),
        )

    def _init_bvt_mode(
        self,
        rate_classes: tuple[tuple[int, int], ...],
        rate_w1_bytes: tuple[int, ...],
        rate_w2_bytes: tuple[int, ...],
        rate_atom_bytes: tuple[int, ...],
        atom_inter: int,
        manifest_sha256: str,
        tile_layout: str,
        sign_xor_mode: str,
    ) -> None:
        if len(rate_classes) > 16:
            raise ValueError(f"BVT tiered offload supports at most 16 rate classes, got {len(rate_classes)}")
        self._bvt_rate_classes = rate_classes
        self._bvt_rate_w1_bytes = rate_w1_bytes
        self._bvt_rate_w2_bytes = rate_w2_bytes
        self._bvt_rate_atom_bytes = rate_atom_bytes
        self._bvt_atom_inter = atom_inter
        self._bvt_tile_layout = tile_layout
        self._bvt_sign_xor_mode = sign_xor_mode
        self._bvt_manifest_sha256 = manifest_sha256
        if self.lcm_shards is not None and self.lcm_shards > 1:
            M = self.lcm_shards
            C = M // self.config.world_size
            first_atom = self.config.rank * C
            if self.config.intermediate_size != C * atom_inter:
                raise ValueError(
                    f"canonical BVT packing requires intermediate_size ({self.config.intermediate_size}) "
                    f"== atoms_per_expert ({C}) * atom_intermediate_size ({atom_inter})"
                )
            rate_bytes = tuple(ab * C for ab in rate_atom_bytes)
            self._bvt_rate_bytes = rate_bytes
            self._canonical_bvt_mode = True
            for c in range(first_atom, first_atom + C):
                manifest = self._check_existing_bvt_atom(
                    c, rate_classes, rate_w1_bytes, rate_w2_bytes, rate_atom_bytes, atom_inter, manifest_sha256
                )
                if manifest is not None:
                    self._bvt_atom_reuse[c] = True
                    self._bvt_atom_manifests[c] = manifest
                else:
                    self._bvt_atom_reuse[c] = False
                    self._bvt_atom_writers[c] = _TrellisAtomWriterState()
            self._reuse_existing = (
                all(self._bvt_atom_reuse.values())
                and self._check_existing_canonical_bvt_dir(
                    rate_classes, rate_w1_bytes, rate_atom_bytes, rate_bytes, manifest_sha256
                )
            )
        else:
            if self.config.intermediate_size != atom_inter:
                raise ValueError(
                    f"standalone BVT packing requires intermediate_size ({self.config.intermediate_size}) "
                    f"== atom_intermediate_size ({atom_inter})"
                )
            rate_bytes = rate_atom_bytes
            self._bvt_rate_bytes = rate_bytes
            self._canonical_bvt_mode = False
            self._reuse_existing = self._check_existing_bvt(
                rate_classes, rate_w1_bytes, rate_atom_bytes, rate_bytes, manifest_sha256
            )

    def _register_bvt_geometry(
        self,
        layer_idx: int,
        rate_classes: tuple[tuple[int, int], ...],
        *,
        atom_inter: int,
        gated: bool,
        tile_layout: str,
        sign_xor_mode: str,
        rate_ids: Sequence[int] | None,
        rate_k_step: Sequence[int] | None,
        manifest_sha256: str,
    ) -> tuple[tuple[int, int], ...]:
        H = self.config.hidden_size
        eff_classes = self._bvt_preset_rate_classes or rate_classes
        if layer_idx == 0:
            w1_list: list[int] = []
            w2_list: list[int] = []
            atom_list: list[int] = []
            for r1, r2 in eff_classes:
                w1_b, w2_b = bvt_rate_w1_w2_bytes(
                    H,
                    atom_inter,
                    r1,
                    r2,
                    gated=gated,
                    tile_layout=tile_layout,
                    rate_ids=rate_ids,
                    rate_k_step=rate_k_step,
                )
                w1_list.append(w1_b)
                w2_list.append(w2_b)
                atom_list.append(w1_b + w2_b)
            self._init_bvt_mode(
                eff_classes,
                tuple(w1_list),
                tuple(w2_list),
                tuple(atom_list),
                atom_inter,
                manifest_sha256,
                tile_layout,
                sign_xor_mode,
            )
        else:
            assert self._bvt_rate_classes is not None
            unknown = [p for p in rate_classes if p not in self._bvt_rate_classes]
            if unknown:
                raise ValueError(
                    f"BVT layer {layer_idx} contains rate classes {unknown} absent from "
                    f"registered model rate_classes {self._bvt_rate_classes}; pass bvt_rate_classes upfront"
                )
        assert self._bvt_rate_classes is not None
        return self._bvt_rate_classes

    @staticmethod
    def _extract_bvt_expert_slices(
        w1_codes: torch.Tensor,
        w1_offsets: torch.Tensor,
        w2_codes: torch.Tensor,
        w2_offsets: torch.Tensor,
        local_cls: list[int],
        rate_classes: tuple[tuple[int, int], ...],
        rate_w1_bytes: tuple[int, ...],
        rate_w2_bytes: tuple[int, ...],
        *,
        layer_idx: int,
    ) -> list[tuple[int, list[int], torch.Tensor]]:
        """Pack one atom's experts grouped by rate class as contiguous ``[w1 | w2]`` uint8 blocks."""
        w1_u8 = w1_codes.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).contiguous()
        w2_u8 = w2_codes.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).contiguous()
        w1_off = [int(x) for x in w1_offsets.detach().to(device="cpu", dtype=torch.int64).tolist()]
        w2_off = [int(x) for x in w2_offsets.detach().to(device="cpu", dtype=torch.int64).tolist()]
        E = len(local_cls)
        if len(w1_off) != E or len(w2_off) != E:
            raise ValueError(
                f"BVT layer {layer_idx} offset lengths {(len(w1_off), len(w2_off))} != num_experts {E}"
            )
        w1_total = int(w1_u8.numel())
        w2_total = int(w2_u8.numel())
        groups: list[tuple[int, list[int], torch.Tensor]] = []
        for cls_idx in range(len(rate_classes)):
            experts_in_cls = [e for e in range(E) if local_cls[e] == cls_idx]
            if not experts_in_cls:
                continue
            w1_b = rate_w1_bytes[cls_idx]
            w2_b = rate_w2_bytes[cls_idx]
            atom_b = w1_b + w2_b
            buf = torch.empty((len(experts_in_cls), atom_b), dtype=torch.uint8)
            for slot, e in enumerate(experts_in_cls):
                o1 = w1_off[e]
                o2 = w2_off[e]
                if o1 < 0 or o1 + w1_b > w1_total or o2 < 0 or o2 + w2_b > w2_total:
                    raise ValueError(
                        f"BVT layer {layer_idx} expert {e} slice out of bounds: "
                        f"w1=[{o1}, {o1 + w1_b})/{w1_total}, w2=[{o2}, {o2 + w2_b})/{w2_total}"
                    )
                buf[slot, :w1_b].copy_(w1_u8[o1 : o1 + w1_b])
                buf[slot, w1_b:].copy_(w2_u8[o2 : o2 + w2_b])
            groups.append((cls_idx, experts_in_cls, buf))
        return groups

    def ingest_bvt_layer(
        self,
        layer_idx: int,
        atom_loader: Callable[[int, int, bool], tuple[dict[str, torch.Tensor], dict[str, Any]]],
        *,
        global_intermediate_size: int,
        swiglu_limit: float,
        device: torch.device,
        manifest_sha256: str,
        rate_classes: Sequence[tuple[int, int]] | None = None,
        routed_scaling_factor: float = 1.0,
    ) -> OffloadedBvtLayer:
        """Stream one BVT HYB-E4M3 layer into shared 4 KiB-aligned canonical ``LCM`` atoms.

        Each atom ``a`` stores contiguous ``[w1_codes_a | w2_codes_a]`` records grouped by
        ``(r1, r2)`` rate class with 0 padding bytes so ``TP=2 resident``, ``TP=2 pool``
        (``C=1``), and ``TP=1 pool`` (``C=2``) share the exact same canonical segments with
        zero weight duplication and zero runtime unpack kernel.
        """
        if layer_idx != len(self.bvt_layers):
            raise ValueError(
                f"BVT layers must be ingested in order: expected {len(self.bvt_layers)}, got {layer_idx}"
            )
        if rate_classes is not None and self._bvt_preset_rate_classes is None:
            self._bvt_preset_rate_classes = tuple(sorted({(int(r1), int(r2)) for r1, r2 in rate_classes}))
        E = self.config.num_experts
        H = self.config.hidden_size
        inter = self.config.intermediate_size
        W = self.config.world_size
        rank = self.config.rank
        if self.lcm_shards is not None and self.lcm_shards > 1:
            M = self.lcm_shards
            C = M // W
            first_atom = rank * C
            my_atoms = tuple(range(first_atom, first_atom + C))
            atom_inter = int(global_intermediate_size) // M
        else:
            M = W
            C = 1
            first_atom = rank
            my_atoms = (rank,)
            atom_inter = inter
        if inter != C * atom_inter:
            raise ValueError(
                f"BVT layer {layer_idx}: intermediate_size ({inter}) != C ({C}) * atom_inter ({atom_inter})"
            )

        if layer_idx == 0 and self._bvt_preset_rate_classes is not None:
            probe_tensors, probe_meta = atom_loader(layer_idx, my_atoms[0], False)
            gated_probe = bool(
                probe_meta.get("gated", str(probe_meta.get("activation", "silu")).lower() != "clamped_relu2")
            )
            tile_layout_probe = str(probe_meta.get("tile_layout", "hyb_n32k64")).strip()
            p_base, p_w1, p_w2 = _resolve_matrix_sign_xor_modes(dict(probe_meta))
            sign_xor_probe = p_base or p_w1 or p_w2 or "hash_msb_d2"
            self._register_bvt_geometry(
                layer_idx,
                self._bvt_preset_rate_classes,
                atom_inter=atom_inter,
                gated=gated_probe,
                tile_layout=tile_layout_probe,
                sign_xor_mode=sign_xor_probe,
                rate_ids=probe_meta.get("rate_ids"),
                rate_k_step=probe_meta.get("rate_k_step"),
                manifest_sha256=manifest_sha256,
            )
            del probe_tensors, probe_meta

        atom_payloads: dict[int, tuple[dict[str, torch.Tensor], dict[str, Any]]] = {}
        for c in my_atoms:
            if layer_idx == 0 and self._bvt_rate_classes is None:
                need_w = True
            elif self._canonical_bvt_mode:
                need_w = not self._bvt_atom_reuse[c]
            else:
                need_w = not self._reuse_existing
            atom_payloads[c] = atom_loader(layer_idx, c, need_w)

        def _extract_validated_luts(
            tensors_map: Mapping[str, torch.Tensor],
            meta_map: Mapping[str, Any],
            *,
            atom_id: int,
        ) -> tuple[torch.Tensor, int, torch.Tensor | None, int]:
            lut_meta = dict(meta_map["lut"]) if isinstance(meta_map.get("lut"), Mapping) else None
            w2_lut_meta = dict(meta_map["w2_lut"]) if isinstance(meta_map.get("w2_lut"), Mapping) else None
            lut_key = _resolve_lut_key(
                tensors_map.keys(),
                lut_meta,
                _ALLOWED_LUT_TENSOR_KEYS,
                require_declared=bool(lut_meta),
                label="lut",
            )
            if lut_key is None:
                raise ValueError(
                    f"BVT layer {layer_idx} atom {atom_id} is missing codebook LUT tensor "
                    f"(expected one of {_ALLOWED_LUT_TENSOR_KEYS})"
                )
            u16_2d, num_luts, lut_entries = _validate_lut_tensor(
                tensors_map[lut_key], lut_meta=lut_meta, label=lut_key
            )
            w1_lut_t = u16_2d.reshape(-1) if num_luts == 1 else u16_2d

            has_w2_lut_meta = bool(w2_lut_meta)
            w2_lut_key = _resolve_lut_key(
                tensors_map.keys(),
                w2_lut_meta,
                _ALLOWED_W2_LUT_TENSOR_KEYS,
                require_declared=has_w2_lut_meta,
                label="w2_lut",
            )
            if w2_lut_key is None:
                if has_w2_lut_meta:
                    raise ValueError(
                        f"BVT layer {layer_idx} atom {atom_id} declares w2_lut metadata "
                        f"without a W2 LUT tensor (expected one of {_ALLOWED_W2_LUT_TENSOR_KEYS})"
                    )
                return w1_lut_t, lut_entries, None, lut_entries
            w2_u16_2d, w2_num_luts, w2_lut_entries = _validate_lut_tensor(
                tensors_map[w2_lut_key], lut_meta=w2_lut_meta, label=w2_lut_key
            )
            w2_lut_t = w2_u16_2d.reshape(-1) if w2_num_luts == 1 else w2_u16_2d
            return w1_lut_t, lut_entries, w2_lut_t, w2_lut_entries

        ref_tensors, ref_meta = atom_payloads[my_atoms[0]]
        w1_rates_cpu = ref_tensors["w1_expert_rates"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
        w2_rates_cpu = ref_tensors["w2_expert_rates"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
        if tuple(w1_rates_cpu.shape) != (E,) or tuple(w2_rates_cpu.shape) != (E,):
            raise ValueError(
                f"BVT layer {layer_idx} rate shapes {(tuple(w1_rates_cpu.shape), tuple(w2_rates_cpu.shape))} != ({E},)"
            )
        lut_raw, w1_lut_entries, w2_lut_raw, w2_lut_entries = _extract_validated_luts(
            ref_tensors, ref_meta, atom_id=my_atoms[0]
        )

        ref_base_mode, ref_w1_mode, ref_w2_mode = _resolve_matrix_sign_xor_modes(dict(ref_meta))
        sign_xor_mode = ref_base_mode or ref_w1_mode or ref_w2_mode or "hash_msb_d2"
        eff_w1_mode = ref_w1_mode or sign_xor_mode
        eff_w2_mode = ref_w2_mode or sign_xor_mode

        for c in my_atoms[1:]:
            ct, cm = atom_payloads[c]
            ow1_r = ct["w1_expert_rates"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
            ow2_r = ct["w2_expert_rates"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
            if not (torch.equal(w1_rates_cpu, ow1_r) and torch.equal(w2_rates_cpu, ow2_r)):
                raise ValueError(
                    f"BVT layer {layer_idx} atom {c} expert rates differ from atom {my_atoms[0]}"
                )
            c_base, c_w1, c_w2 = _resolve_matrix_sign_xor_modes(dict(cm))
            c_sign = c_base or c_w1 or c_w2 or "hash_msb_d2"
            c_eff_w1 = c_w1 or c_sign
            c_eff_w2 = c_w2 or c_sign
            if (c_sign, c_eff_w1, c_eff_w2) != (sign_xor_mode, eff_w1_mode, eff_w2_mode):
                raise ValueError(
                    f"BVT layer {layer_idx} atom {c} sign_xor_mode {(c_sign, c_eff_w1, c_eff_w2)} "
                    f"!= atom {my_atoms[0]} {(sign_xor_mode, eff_w1_mode, eff_w2_mode)}"
                )
            olut, _, ow2_lut, _ = _extract_validated_luts(ct, cm, atom_id=c)
            if not torch.equal(lut_raw, olut):
                raise ValueError(f"BVT layer {layer_idx} atom {c} LUT differs from atom {my_atoms[0]}")
            if (w2_lut_raw is None) != (ow2_lut is None) or (
                w2_lut_raw is not None and ow2_lut is not None and not torch.equal(w2_lut_raw, ow2_lut)
            ):
                raise ValueError(f"BVT layer {layer_idx} atom {c} W2 LUT differs from atom {my_atoms[0]}")

        layer_pairs = tuple(sorted(set(zip(w1_rates_cpu.tolist(), w2_rates_cpu.tolist(), strict=True))))
        activation = str(ref_meta.get("activation", "silu")).strip().lower()
        gated = bool(ref_meta.get("gated", activation != "clamped_relu2"))
        tile_layout = str(ref_meta.get("tile_layout", "hyb_n32k64")).strip()

        # Dual-plane Vernier {8, 9, 10, 12} validation parity with bvt_moe.py.
        w1_rates_set = {int(r1) for r1, _ in layer_pairs}
        w2_rates_set = {int(r2) for _, r2 in layer_pairs}
        if w1_rates_set & _N32K64_DUAL2_RATE_IDS:
            if eff_w1_mode != "pair_msb_swap":
                raise ValueError(
                    f"BVT layer {layer_idx} W1 uses dual-plane rates "
                    f"{sorted(w1_rates_set & _N32K64_DUAL2_RATE_IDS)} which require "
                    f"w1_sign_xor_mode='pair_msb_swap'; got {eff_w1_mode!r}"
                )
            if w1_lut_entries < 4096:
                raise ValueError(
                    f"BVT layer {layer_idx} W1 dual-plane rates require lut_entries >= 4096; "
                    f"got {w1_lut_entries}"
                )
        if w2_rates_set & _N32K64_DUAL2_RATE_IDS:
            if eff_w2_mode != "pair_msb_swap":
                raise ValueError(
                    f"BVT layer {layer_idx} W2 uses dual-plane rates "
                    f"{sorted(w2_rates_set & _N32K64_DUAL2_RATE_IDS)} which require "
                    f"w2_sign_xor_mode='pair_msb_swap'; got {eff_w2_mode!r}"
                )
            if w2_lut_entries < 4096:
                raise ValueError(
                    f"BVT layer {layer_idx} W2 dual-plane rates require w2 lut_entries >= 4096; "
                    f"got {w2_lut_entries}"
                )
        delta3_used = (w1_rates_set | w2_rates_set) & _N32K64_DUAL2_DELTA3_RATE_IDS
        if delta3_used:
            rt_dual2 = _runtime_supported_dual2_rates()
            if not delta3_used.issubset(rt_dual2):
                raise ValueError(
                    f"BVT layer {layer_idx} uses dual-plane Vernier delta=3 rate_id(s) "
                    f"{sorted(delta3_used)}, but installed b12x only declares dual2 rate_id(s) "
                    f"{sorted(rt_dual2)}"
                )

        if self._bvt_rate_classes is None or layer_idx > 0:
            eff_classes = self._register_bvt_geometry(
                layer_idx,
                layer_pairs,
                atom_inter=atom_inter,
                gated=gated,
                tile_layout=tile_layout,
                sign_xor_mode=sign_xor_mode,
                rate_ids=ref_meta.get("rate_ids"),
                rate_k_step=ref_meta.get("rate_k_step"),
                manifest_sha256=manifest_sha256,
            )
        else:
            eff_classes = self._bvt_rate_classes
            unknown = [p for p in layer_pairs if p not in eff_classes]
            if unknown:
                raise ValueError(
                    f"BVT layer {layer_idx} contains rate classes {unknown} absent from {eff_classes}"
                )

        assert (
            self._bvt_rate_w1_bytes is not None
            and self._bvt_rate_w2_bytes is not None
            and self._bvt_rate_atom_bytes is not None
            and self._bvt_rate_bytes is not None
        )
        cls_to_idx = {pair: idx for idx, pair in enumerate(eff_classes)}
        local_cls = [
            cls_to_idx[(int(r1), int(r2))]
            for r1, r2 in zip(w1_rates_cpu.tolist(), w2_rates_cpu.tolist(), strict=True)
        ]
        expert_cls_cpu = torch.tensor(local_cls, dtype=torch.int32)
        self.expert_rates_cpu.append(expert_cls_cpu)
        rate_counts = [sum(1 for r in local_cls if r == cls_idx) for cls_idx in range(len(eff_classes))]

        if self._canonical_bvt_mode:
            layer_seg_k: int | None = None
            layer_off: int | None = None
            for c in my_atoms:
                if self._bvt_atom_reuse[c]:
                    pl = self._bvt_atom_manifests[c]["layer_placements"][layer_idx]
                    if list(pl["rate_counts"]) != rate_counts:
                        raise ValueError(
                            f"existing canonical BVT atom {c} layer {layer_idx} rate_counts "
                            f"{pl['rate_counts']} != expected {rate_counts}"
                        )
                    seg_k, off = int(pl["seg_idx"]), int(pl["offset"])
                else:
                    ct, _cm = atom_payloads[c]
                    groups = self._extract_bvt_expert_slices(
                        ct["w1_codes"],
                        ct["w1_expert_offsets"],
                        ct["w2_codes"],
                        ct["w2_expert_offsets"],
                        local_cls,
                        eff_classes,
                        self._bvt_rate_w1_bytes,
                        self._bvt_rate_w2_bytes,
                        layer_idx=layer_idx,
                    )
                    parts = [buf.reshape(-1) for _cls_idx, _exps, buf in groups]
                    atom_layer_u8 = (
                        torch.cat(parts, dim=0).contiguous() if parts else torch.empty((0,), dtype=torch.uint8)
                    )
                    seg_k, off = self._bvt_atom_writers[c].write_layer(
                        atom_layer_u8,
                        rate_counts=rate_counts,
                        max_seg_bytes=self._canonical_segment_max_bytes,
                        seg_path_fn=lambda k, c=c: self._canonical_bvt_atom_seg_path(c, k),
                    )
                    del groups, parts, atom_layer_u8
                if layer_seg_k is None:
                    layer_seg_k, layer_off = seg_k, off
                elif (seg_k, off) != (layer_seg_k, layer_off):
                    raise RuntimeError(
                        f"canonical BVT atom {c} layer {layer_idx} placement {(seg_k, off)} "
                        f"diverged from {(layer_seg_k, layer_off)}"
                    )
            assert layer_seg_k is not None and layer_off is not None
            layer_dir_entries: list[tuple[int, int, int] | None] = [None] * E
            cur_off = layer_off
            for cls_idx in range(len(eff_classes)):
                experts_in_cls = [e for e in range(E) if local_cls[e] == cls_idx]
                if not experts_in_cls:
                    continue
                ab = self._bvt_rate_atom_bytes[cls_idx]
                for slot, e in enumerate(experts_in_cls):
                    layer_dir_entries[e] = (layer_seg_k, cur_off + slot * ab, ab)
                cur_off += len(experts_in_cls) * ab
            self._bvt_layer_dir_entries.append([entry for entry in layer_dir_entries if entry is not None])
        elif not self._reuse_existing:
            ct, _cm = atom_payloads[my_atoms[0]]
            groups = self._extract_bvt_expert_slices(
                ct["w1_codes"],
                ct["w1_expert_offsets"],
                ct["w2_codes"],
                ct["w2_expert_offsets"],
                local_cls,
                eff_classes,
                self._bvt_rate_w1_bytes,
                self._bvt_rate_w2_bytes,
                layer_idx=layer_idx,
            )
            layer_bytes = sum(int(buf.numel()) for _, _, buf in groups)
            if self._cur_seg_file is None or (
                self._cur_seg_offset + layer_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0
            ):
                self._open_next_segment()
            assert self._cur_seg_file is not None
            layer_dir_entries = [None] * E
            for cls_idx, experts_in_cls, buf in groups:
                ab = self._bvt_rate_atom_bytes[cls_idx]
                for slot, e in enumerate(experts_in_cls):
                    self._cur_seg_file.write(memoryview(buf[slot].numpy()))
                    layer_dir_entries[e] = (self._cur_seg_idx, self._cur_seg_offset, ab)
                    self._cur_seg_offset += ab
            self._dir_entries.extend(entry for entry in layer_dir_entries if entry is not None)
            del groups

        dev = torch.device(device)
        w1_scales_atoms: list[torch.Tensor] = []
        w2_scales_atoms: list[torch.Tensor] = []
        for c in my_atoms:
            ct, _cm = atom_payloads[c]
            w1s_cpu = ct["w1_row_scales"].detach().to(device="cpu", dtype=torch.float16).contiguous()
            w2s_cpu = ct["w2_row_scales"].detach().to(device="cpu", dtype=torch.float16).contiguous()
            expected_w1_rows = 2 * atom_inter if gated else atom_inter
            if tuple(w1s_cpu.shape) != (E, expected_w1_rows) or tuple(w2s_cpu.shape) != (E, H):
                raise ValueError(
                    f"BVT layer {layer_idx} atom {c} row scale shapes "
                    f"{(tuple(w1s_cpu.shape), tuple(w2s_cpu.shape))} != {((E, expected_w1_rows), (E, H))}"
                )
            if dev.type == "cuda":
                w1s_t = persistent_copy(w1s_cpu.to(device=dev))
                w2s_t = persistent_copy(w2s_cpu.to(device=dev))
                record_numeric_tensor(w1s_t)
                record_numeric_tensor(w2s_t)
            else:
                w1s_t = w1s_cpu.to(device=dev)
                w2s_t = w2s_cpu.to(device=dev)
            w1_scales_atoms.append(w1s_t)
            w2_scales_atoms.append(w2s_t)

        if dev.type == "cuda":
            w1_r_t = persistent_copy(w1_rates_cpu.to(device=dev))
            w2_r_t = persistent_copy(w2_rates_cpu.to(device=dev))
            cls_t = persistent_copy(expert_cls_cpu.to(device=dev))
            lut_t = persistent_copy(lut_raw.to(device=dev))
            w2_lut_t = None if w2_lut_raw is None else persistent_copy(w2_lut_raw.to(device=dev))
            for t in (w1_r_t, w2_r_t, cls_t, lut_t):
                record_numeric_tensor(t)
            if w2_lut_t is not None:
                record_numeric_tensor(w2_lut_t)
        else:
            w1_r_t = w1_rates_cpu.to(device=dev)
            w2_r_t = w2_rates_cpu.to(device=dev)
            cls_t = expert_cls_cpu.to(device=dev)
            lut_t = lut_raw.to(device=dev)
            w2_lut_t = None if w2_lut_raw is None else w2_lut_raw.to(device=dev)

        bvt_meta: dict[str, Any] = {
            "codec_contract": str(ref_meta.get("codec_contract", "bvt_pair_e4m3_v1")),
            "tile_layout": tile_layout,
            "sign_xor_mode": sign_xor_mode,
            "w1_sign_xor_mode": eff_w1_mode,
            "w2_sign_xor_mode": eff_w2_mode,
            "activation": activation,
            "gated": gated,
            "apply_h128_in": bool(ref_meta.get("apply_h128_in", True)),
            "apply_h128_mid": bool(ref_meta.get("apply_h128_mid", True)),
            "w2_output_h512_fused": bool(ref_meta.get("w2_output_h512_fused", False)),
            "rate_ids": list(ref_meta.get("rate_ids", BVT_N32K64_RATE_IDS)),
            "rate_k_step": list(ref_meta.get("rate_k_step", BVT_N32K64_RATE_K_STEP)),
            "rate_s_bits": list(ref_meta.get("rate_s_bits", BVT_N32K64_RATE_S_BITS)),
            "inter_local": int(atom_inter),
            "hidden_size": int(H),
            "num_experts": int(E),
            "sidecar_manifest_sha256": str(manifest_sha256),
        }
        if isinstance(ref_meta.get("lut"), Mapping):
            bvt_meta["lut"] = dict(ref_meta["lut"])
        if isinstance(ref_meta.get("w2_lut"), Mapping):
            bvt_meta["w2_lut"] = dict(ref_meta["w2_lut"])

        atom_payloads.clear()
        layer_obj = OffloadedBvtLayer(
            w1_expert_rates=w1_r_t,
            w2_expert_rates=w2_r_t,
            expert_rate_cls=cls_t,
            w1_row_scales_atoms=tuple(w1_scales_atoms),
            w2_row_scales_atoms=tuple(w2_scales_atoms),
            lut_u16=lut_t,
            w2_lut_u16=w2_lut_t,
            rate_classes=eff_classes,
            rate_w1_bytes=self._bvt_rate_w1_bytes,
            rate_atom_bytes=self._bvt_rate_atom_bytes,
            bvt_meta=bvt_meta,
            atoms_per_expert=C,
            num_experts=E,
            hidden_size=H,
            intermediate_size=inter,
            global_intermediate_size=int(global_intermediate_size),
            top_k=self.config.top_k,
            swiglu_limit=float(swiglu_limit),
            routed_scaling_factor=float(routed_scaling_factor),
            layer=layer_idx,
        )
        self.bvt_layers.append(layer_obj)
        return layer_obj

    def _attach_resident_bvt_layer(self, layer_idx: int, bvt_rt: Any) -> tuple[int, int]:
        """Bind one resident BVT layer to shared 4 KiB-aligned canonical atoms (zero weight duplication)."""
        if layer_idx != len(self._resident_bvt_layers):
            raise ValueError(
                f"resident BVT layers must be attached in order: "
                f"expected {len(self._resident_bvt_layers)}, got {layer_idx}"
            )
        H = self.config.hidden_size
        inter = self.config.intermediate_size
        E = self.config.num_experts
        if int(bvt_rt.hidden) != H or int(bvt_rt.intermediate) != inter or int(bvt_rt.experts) != E:
            raise ValueError(
                f"resident BVT geometry mismatch at layer {layer_idx}: "
                f"got ({bvt_rt.experts}, {bvt_rt.hidden}, {bvt_rt.intermediate}), expected ({E}, {H}, {inter})"
            )
        if not (bvt_rt.w1_codes.is_contiguous() and bvt_rt.w2_codes.is_contiguous()):
            raise ValueError(f"resident BVT code banks at layer {layer_idx} must be contiguous for strided init")
        if self.lcm_shards is not None and self.lcm_shards > 1 and self.lcm_shards != self.config.world_size:
            raise ValueError(
                f"resident BVT canonical attachment requires world_size ({self.config.world_size}) "
                f"== lcm_shards ({self.lcm_shards})"
            )

        w1_rates_cpu = bvt_rt.w1_expert_rates.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        w2_rates_cpu = bvt_rt.w2_expert_rates.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        layer_pairs = tuple(sorted(set(zip(w1_rates_cpu.tolist(), w2_rates_cpu.tolist(), strict=True))))
        gated = bool(getattr(bvt_rt, "gated", True))
        tile_layout = str(getattr(bvt_rt, "tile_layout", "hyb_n32k64")).strip()
        sign_xor_mode = str(getattr(bvt_rt, "sign_xor_mode", "hash_msb_d2")).strip().lower()
        manifest_sha = str(getattr(bvt_rt, "sidecar_manifest_sha256", ""))
        rate_ids = getattr(bvt_rt, "rate_ids", BVT_N32K64_RATE_IDS)
        rate_k_step = getattr(bvt_rt, "rate_k_step", BVT_N32K64_RATE_K_STEP)

        eff_classes = self._register_bvt_geometry(
            layer_idx,
            layer_pairs,
            atom_inter=inter,
            gated=gated,
            tile_layout=tile_layout,
            sign_xor_mode=sign_xor_mode,
            rate_ids=rate_ids,
            rate_k_step=rate_k_step,
            manifest_sha256=manifest_sha,
        )
        assert (
            self._bvt_rate_w1_bytes is not None
            and self._bvt_rate_w2_bytes is not None
            and self._bvt_rate_atom_bytes is not None
        )
        cls_to_idx = {pair: idx for idx, pair in enumerate(eff_classes)}
        local_cls = [
            cls_to_idx[(int(r1), int(r2))]
            for r1, r2 in zip(w1_rates_cpu.tolist(), w2_rates_cpu.tolist(), strict=True)
        ]
        self.expert_rates_cpu.append(torch.tensor(local_cls, dtype=torch.int32))
        rate_counts = [sum(1 for r in local_cls if r == cls_idx) for cls_idx in range(len(eff_classes))]

        groups = self._extract_bvt_expert_slices(
            bvt_rt.w1_codes,
            bvt_rt.w1_expert_offsets,
            bvt_rt.w2_codes,
            bvt_rt.w2_expert_offsets,
            local_cls,
            eff_classes,
            self._bvt_rate_w1_bytes,
            self._bvt_rate_w2_bytes,
            layer_idx=layer_idx,
        )

        new_w1_off = [0] * E
        new_w2_off = [0] * E
        w1_parts: list[torch.Tensor] = []
        w2_parts: list[torch.Tensor] = []
        w1_cls_offs: dict[int, int] = {}
        w2_cls_offs: dict[int, int] = {}
        w1_cur = 0
        w2_cur = 0
        for cls_idx, experts_in_cls, buf in groups:
            w1_b = self._bvt_rate_w1_bytes[cls_idx]
            w2_b = self._bvt_rate_w2_bytes[cls_idx]
            w1_cls_offs[cls_idx] = w1_cur
            w2_cls_offs[cls_idx] = w2_cur
            for slot, e in enumerate(experts_in_cls):
                new_w1_off[e] = w1_cur + slot * w1_b
                new_w2_off[e] = w2_cur + slot * w2_b
            w1_parts.append(buf[:, :w1_b].contiguous().reshape(-1))
            w2_parts.append(buf[:, w1_b:].contiguous().reshape(-1))
            w1_cur += len(experts_in_cls) * w1_b
            w2_cur += len(experts_in_cls) * w2_b

        if w1_cur != int(bvt_rt.w1_codes.numel()) or w2_cur != int(bvt_rt.w2_codes.numel()):
            raise ValueError(
                f"resident BVT code byte size mismatch at layer {layer_idx}: "
                f"expected ({w1_cur}, {w2_cur}), got ({int(bvt_rt.w1_codes.numel())}, {int(bvt_rt.w2_codes.numel())})"
            )
        reordered_w1 = torch.cat(w1_parts, dim=0) if w1_parts else torch.empty((0,), dtype=torch.uint8)
        reordered_w2 = torch.cat(w2_parts, dim=0) if w2_parts else torch.empty((0,), dtype=torch.uint8)
        # Direct H2D copy avoids allocating ~2.1 GiB GPU temporaries in PyTorch caching allocator on tight 96 GiB TP=2 ranks.
        bvt_rt.w1_codes.copy_(reordered_w1)
        bvt_rt.w2_codes.copy_(reordered_w2)
        bvt_rt.w1_expert_offsets.copy_(torch.tensor(new_w1_off, dtype=torch.int64))
        bvt_rt.w2_expert_offsets.copy_(torch.tensor(new_w2_off, dtype=torch.int64))
        del w1_parts, w2_parts, reordered_w1, reordered_w2
        if bvt_rt.w1_codes.is_cuda:
            torch.cuda.empty_cache()

        if self._canonical_bvt_mode:
            atom_id = self.config.rank
            if self._bvt_atom_reuse[atom_id]:
                pl = self._bvt_atom_manifests[atom_id]["layer_placements"][layer_idx]
                if list(pl["rate_counts"]) != rate_counts:
                    raise ValueError(
                        f"existing canonical BVT atom {atom_id} layer {layer_idx} rate_counts "
                        f"{pl['rate_counts']} != expected {rate_counts}"
                    )
                seg_k, layer_off = int(pl["seg_idx"]), int(pl["offset"])
                seg_path = self._canonical_bvt_atom_seg_path(atom_id, seg_k)
                cur_chk_off = layer_off
                with seg_path.open("rb") as sf:
                    for cls_idx, experts_in_cls, buf in groups:
                        count = len(experts_in_cls)
                        ab = self._bvt_rate_atom_bytes[cls_idx]
                        check_slots = (0, count - 1) if count > 1 else (0,)
                        for slot in check_slots:
                            sf.seek(cur_chk_off + slot * ab)
                            disk_atom = sf.read(ab)
                            if disk_atom != bytes(buf[slot].numpy()):
                                raise ValueError(
                                    f"existing canonical BVT atom segment {seg_path} does not match resident "
                                    f"weights at layer {layer_idx} class {eff_classes[cls_idx]} slot {slot}; "
                                    "use a fresh --offload-extents-dir"
                                )
                        cur_chk_off += count * ab
            else:
                parts = [buf.reshape(-1) for _cls_idx, _exps, buf in groups]
                atom_layer_u8 = (
                    torch.cat(parts, dim=0).contiguous() if parts else torch.empty((0,), dtype=torch.uint8)
                )
                seg_k, layer_off = self._bvt_atom_writers[atom_id].write_layer(
                    atom_layer_u8,
                    rate_counts=rate_counts,
                    max_seg_bytes=self._canonical_segment_max_bytes,
                    seg_path_fn=lambda k, c=atom_id: self._canonical_bvt_atom_seg_path(c, k),
                )
                del parts, atom_layer_u8

            rate_spans: list[tuple[int, int, int, int, int, int, int]] = []
            layer_dir_entries: list[tuple[int, int, int] | None] = [None] * E
            cur_off = layer_off
            for cls_idx, experts_in_cls, _buf in groups:
                count = len(experts_in_cls)
                w1_b = self._bvt_rate_w1_bytes[cls_idx]
                w2_b = self._bvt_rate_w2_bytes[cls_idx]
                ab = w1_b + w2_b
                for slot, e in enumerate(experts_in_cls):
                    layer_dir_entries[e] = (seg_k, cur_off + slot * ab, ab)
                rate_spans.append((cls_idx, count, cur_off, w1_cls_offs[cls_idx], w2_cls_offs[cls_idx], w1_b, w2_b))
                cur_off += count * ab
            self._bvt_layer_dir_entries.append([entry for entry in layer_dir_entries if entry is not None])
            self._resident_bvt_layers.append((bvt_rt, seg_k, tuple(rate_spans)))
            del groups
            return seg_k, layer_off

        rate_spans = []
        if self._reuse_existing:
            assert self._existing_dir_entries is not None
            base_idx = layer_idx * E
            first_e = groups[0][1][0]
            seg_idx, base_offset, _ = self._existing_dir_entries[base_idx + first_e]
            if seg_idx >= len(self._seg_paths):
                raise ValueError(f"existing directory entry for layer {layer_idx} references missing segment {seg_idx}")
            seg_path = self._seg_paths[seg_idx]
            cur_off = base_offset
            with seg_path.open("rb") as sf:
                for cls_idx, experts_in_cls, buf in groups:
                    count = len(experts_in_cls)
                    w1_b = self._bvt_rate_w1_bytes[cls_idx]
                    w2_b = self._bvt_rate_w2_bytes[cls_idx]
                    ab = w1_b + w2_b
                    for slot, e in enumerate(experts_in_cls):
                        eseg, eoff, elen = self._existing_dir_entries[base_idx + e]
                        if eseg != seg_idx or eoff != cur_off + slot * ab or elen != ab:
                            raise ValueError(
                                f"existing BVT directory at L{layer_idx} E{e} is not rate-grouped in segment {seg_idx}"
                            )
                    check_slots = (0, count - 1) if count > 1 else (0,)
                    for slot in check_slots:
                        sf.seek(cur_off + slot * ab)
                        if sf.read(ab) != bytes(buf[slot].numpy()):
                            raise ValueError(
                                f"existing BVT slab segment {seg_path} does not match resident weights at "
                                f"layer {layer_idx} class {eff_classes[cls_idx]} slot {slot}"
                            )
                    rate_spans.append((cls_idx, count, cur_off, w1_cls_offs[cls_idx], w2_cls_offs[cls_idx], w1_b, w2_b))
                    cur_off += count * ab
        else:
            layer_bytes = sum(int(buf.numel()) for _, _, buf in groups)
            if self._cur_seg_file is None or (
                self._cur_seg_offset + layer_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0
            ):
                self._open_next_segment()
            assert self._cur_seg_file is not None
            seg_idx = self._cur_seg_idx
            base_offset = self._cur_seg_offset
            layer_dir_entries = [None] * E
            for cls_idx, experts_in_cls, buf in groups:
                count = len(experts_in_cls)
                w1_b = self._bvt_rate_w1_bytes[cls_idx]
                w2_b = self._bvt_rate_w2_bytes[cls_idx]
                ab = w1_b + w2_b
                rate_seg_off = self._cur_seg_offset
                for slot, e in enumerate(experts_in_cls):
                    self._cur_seg_file.write(memoryview(buf[slot].numpy()))
                    layer_dir_entries[e] = (seg_idx, self._cur_seg_offset, ab)
                    self._cur_seg_offset += ab
                rate_spans.append((cls_idx, count, rate_seg_off, w1_cls_offs[cls_idx], w2_cls_offs[cls_idx], w1_b, w2_b))
            self._dir_entries.extend(entry for entry in layer_dir_entries if entry is not None)
        self._resident_bvt_layers.append((bvt_rt, seg_idx, tuple(rate_spans)))
        del groups
        return seg_idx, base_offset

    def attach_resident_layer(
        self,
        layer_idx: int,
        prepared: fused_moe.PreparedExperts,
        *,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[int, int]:
        """Bind one resident MoE layer to 4 KiB-aligned extent segments for strided initialization.

        Reuses and spot-verifies existing segments when manifests match; otherwise packs the
        resident layer into the same format produced by :meth:`ingest_layer` / :meth:`ingest_trellismx_layer`
        so resident and offloaded exports share one set of weight payloads.
        """
        bvt_rt = _bvt_runtime(prepared)
        if bvt_rt is not None:
            return self._attach_resident_bvt_layer(layer_idx, bvt_rt)
        p8_rt = _trellismx_p8_runtime(prepared)
        if p8_rt is not None:
            return self._attach_resident_trellismx_layer(layer_idx, p8_rt)
        if layer_idx != len(self._resident_layers):
            raise ValueError(
                f"resident layers must be attached in order: expected {len(self._resident_layers)}, got {layer_idx}"
            )
        impl = prepared._impl
        csf_resident = getattr(impl, "nvfp4_csf", None) is not None
        is_mxfp4 = _is_mxfp4_layer(impl)
        is_w4a8_mxfp4 = _is_w4a8_mxfp4_layer(impl, allow_missing_sfb=csf_resident)
        want_canonical = (
            self.lcm_shards is not None
            and self.lcm_shards > 1
            and is_w4a8_mxfp4
        )
        layer_csf_destination = 0
        if csf_resident:
            if want_canonical:
                if bool(getattr(impl, "a4_prefill_scales", False)):
                    raise ValueError(
                        "canonical shared slab extents with resident MXFP4 CSF scales "
                        "do not support a4_prefill_scales"
                    )
            elif is_mxfp4:
                raise ValueError("shared slab extents do not support MXFP4 CSF scales")
            else:
                layer_csf_destination = _validated_nvfp4_csf_destination(impl, owner="shared slab extents")

        w1 = impl.w1_fp4
        w2 = impl.w2_fp4
        w1s = None if csf_resident else impl.w1_blockscale
        w2s = None if csf_resident else impl.w2_blockscale
        if not (w1.is_contiguous() and w2.is_contiguous()) or (
            not csf_resident and not (w1s.is_contiguous() and w2s.is_contiguous())
        ):
            raise ValueError(f"resident routed expert tensors at layer {layer_idx} must be contiguous for strided init")
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = 0 if csf_resident else w1s[0].numel() * w1s.element_size()
        b_w2s = 0 if csf_resident else w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        layer_w13_normalized = bool(getattr(impl, "w13_normalized", False))
        layer_weight_pack = _layer_w4a8_weight_pack(impl)
        if self.layout is None:
            if want_canonical:
                self.layout = self._init_canonical_layout(
                    prepared=prepared, impl=impl, w1=w1, w2=w2, w1s=w1s, w2s=w2s,
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, rep_spec=None,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                    template_w13_normalized=layer_w13_normalized,
                    csf_resident=csf_resident,
                )
            else:
                w1s_shape, w2s_shape, w1s_dtype, w2s_dtype = self._scale_layout_metadata(
                    impl, w1s, w2s, csf_resident=csf_resident, csf_destination=layer_csf_destination
                )
                self.layout = ExpertSlabLayout(
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                    w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                    w1s_shape=w1s_shape, w2s_shape=w2s_shape,
                    w1_dtype=w1.dtype, w2_dtype=w2.dtype,
                    w1s_dtype=w1s_dtype, w2s_dtype=w2s_dtype,
                    template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                    template_w13_normalized=layer_w13_normalized,
                    weight_pack=layer_weight_pack,
                    csf_resident_scales=csf_resident,
                    csf_destination=layer_csf_destination,
                )
                self._reuse_existing = self._check_existing(self.layout)
        elif want_canonical != self._canonical_mode:
            raise ValueError(f"layer {layer_idx} canonical MXFP4 mode ({want_canonical}) differs from layer 0 ({self._canonical_mode})")
        elif csf_resident != self.layout.csf_resident_scales:
            raise ValueError(
                f"layer {layer_idx} csf_resident_scales={csf_resident} differs from layer 0 ({self.layout.csf_resident_scales})"
            )
        elif layer_csf_destination != self.layout.csf_destination:
            raise ValueError(
                f"layer {layer_idx} csf_destination={layer_csf_destination} differs from layer 0 ({self.layout.csf_destination})"
            )
        elif (b_w1, b_w2, b_w1s, b_w2s, slab_bytes) != (
            self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes,
        ):
            raise ValueError(
                f"layer {layer_idx} slab geometry {(b_w1, b_w2, b_w1s, b_w2s, slab_bytes)} "
                f"differs from layer 0 {(self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes)}"
            )
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )
        elif layer_w13_normalized != self.layout.template_w13_normalized:
            raise ValueError(
                f"tiered MoE layer {layer_idx} w13_normalized={layer_w13_normalized} "
                f"differs from layer 0 ({self.layout.template_w13_normalized})"
            )
        elif layer_weight_pack != self.layout.weight_pack:
            raise ValueError(
                f"tiered MoE layer {layer_idx} weight_pack={layer_weight_pack!r} "
                f"differs from layer 0 ({self.layout.weight_pack!r})"
            )

        if not (self._canonical_mode and csf_resident):
            live_scales_cpu = {
                "a1_gscale": _normalize_expert_scale_cpu(impl.a1_gscale, num_experts=E, name="a1_gscale"),
                "w1_alphas": _normalize_expert_scale_cpu(impl.w1_alphas, num_experts=E, name="w1_alphas"),
                "a2_gscale": _normalize_expert_scale_cpu(impl.a2_gscale, num_experts=E, name="a2_gscale"),
                "w2_alphas": _normalize_expert_scale_cpu(impl.w2_alphas, num_experts=E, name="w2_alphas"),
            }
            if csf_resident:
                live_scales_cpu["w1_csf"] = impl.nvfp4_csf.first.scales.storage.detach().to(device="cpu", dtype=torch.uint8).contiguous()
                live_scales_cpu["w2_csf"] = impl.nvfp4_csf.second.scales.storage.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            if self._canonical_mode and self._cached_scales_cpu is not None:
                cached_l = self._cached_scales_cpu[layer_idx]
                if cached_l is None or any(
                    not torch.equal(
                        live_scales_cpu[key],
                        _normalize_expert_scale_cpu(cached_l[key], num_experts=E, name=key),
                    )
                    for key in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")
                ):
                    self._cached_scales_cpu = None
                    self._reuse_existing = False
            if self._canonical_mode or not self._reuse_existing or self._cached_scales_cpu is None:
                self._scales_to_save.append(live_scales_cpu)

        if self._canonical_mode:
            self._pack_canonical_layer(
                layer_idx, w1, w2, w1s, w2s, logical_loader=logical_loader, verify_existing=True,
            )
            global_rec = layer_idx * E
            seg_idx = global_rec // self._atom_recs_per_seg
            base_offset = (global_rec % self._atom_recs_per_seg) * self.layout.atom_bytes
            self._resident_layers.append((prepared, seg_idx, base_offset))
            return seg_idx, base_offset

        if self._reuse_existing:
            assert self._existing_dir_entries is not None
            base_idx = layer_idx * E
            seg_idx, base_offset, first_nbytes = self._existing_dir_entries[base_idx]
            if first_nbytes != slab_bytes or seg_idx >= len(self._seg_paths):
                raise ValueError(f"existing directory entry for layer {layer_idx} has incompatible slab size or segment")
            for e in range(E):
                entry_seg, entry_off, entry_len = self._existing_dir_entries[base_idx + e]
                if entry_seg != seg_idx or entry_off != base_offset + e * slab_bytes or entry_len != slab_bytes:
                    raise ValueError(
                        f"existing slab directory at layer {layer_idx} expert {e} is not contiguous in segment {seg_idx}"
                    )
            seg_path = self._seg_paths[seg_idx]
            with seg_path.open("rb") as sf:
                sf.seek(base_offset)
                disk_layer = sf.read(E * slab_bytes)
            if len(disk_layer) != E * slab_bytes:
                raise ValueError(
                    f"existing slab segment {seg_path} truncated at layer {layer_idx}"
                )
            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            expected_layer = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            expected_layer[:, 0:b_w1].copy_(w1_cpu)
            expected_layer[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            if not csf_resident:
                assert w1s is not None and w2s is not None
                w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
                w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
                expected_layer[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
                expected_layer[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)
            if bytes(expected_layer.numpy()) != disk_layer:
                raise ValueError(
                    f"existing slab segment {seg_path} does not match resident weights at "
                    f"layer {layer_idx}; use a fresh --offload-extents-dir"
                )
        else:
            if (
                self._cur_seg_file is None
                or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0)
            ):
                self._open_next_segment()
            seg_idx = self._cur_seg_idx
            base_offset = self._cur_seg_offset
            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            if not csf_resident:
                assert w1s is not None and w2s is not None
                w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
                w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
                packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
                packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)
            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((seg_idx, base_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        self._resident_layers.append((prepared, seg_idx, base_offset))
        return seg_idx, base_offset

    def build_strided_initializers(
        self,
        *,
        channel_name: str = "tiered_moe",
        repack_flag: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Build StridedInitializerSpec entries for all attached resident layers."""
        from ignition.preparation.execution import StridedFieldSpec, StridedInitializerSpec

        if self._resident_bvt_layers:
            _dir_path, seg_paths, _layout = self.finalize()
            specs: list[StridedInitializerSpec] = []
            for layer_idx, (bvt_rt, seg_k, rate_spans) in enumerate(self._resident_bvt_layers):
                w1 = bvt_rt.w1_codes
                w2 = bvt_rt.w2_codes
                if not (w1.is_contiguous() and w2.is_contiguous()):
                    raise ValueError(
                        f"resident BVT layer {layer_idx} code banks became non-contiguous before export"
                    )
                w1_ptr = int(w1.data_ptr())
                w2_ptr = int(w2.data_ptr())
                if self._canonical_bvt_mode:
                    sid = self.config.rank
                    seg_str = str(self._canonical_bvt_atom_seg_path(sid, seg_k).resolve())
                    payload_name = f"shard-{sid:02d}/extents-experts-seg-{seg_k:03d}"
                else:
                    seg_str = str(seg_paths[seg_k].resolve())
                    payload_name = f"extents-{channel_name}-seg-{seg_k}"
                for _cls_idx, count, rate_seg_off, w1_cls_off, w2_cls_off, w1_b, w2_b in rate_spans:
                    fields = (
                        StridedFieldSpec(
                            address=w1_ptr + w1_cls_off,
                            destination_stride=w1_b,
                            source_offset=0,
                            nbytes=w1_b,
                        ),
                        StridedFieldSpec(
                            address=w2_ptr + w2_cls_off,
                            destination_stride=w2_b,
                            source_offset=w1_b,
                            nbytes=w2_b,
                        ),
                    )
                    specs.append(
                        StridedInitializerSpec(
                            source_path=seg_str,
                            source_offset=rate_seg_off,
                            record_stride=w1_b + w2_b,
                            record_count=count,
                            fields=fields,
                            payload_name=payload_name,
                        )
                    )
            return tuple(specs)

        if self._resident_trellis_layers:
            _dir_path, seg_paths, _layout = self.finalize()
            specs: list[StridedInitializerSpec] = []
            if self._canonical_trellis_mode:
                assert self.lcm_shards is not None and self._trellis_atom_rate_bytes is not None
                H = self.config.hidden_size
                W = self.config.world_size
                rank = self.config.rank
                M = self.lcm_shards
                C = M // W
                first_atom = rank * C
                k_tiles = H // 16
                atom_rate_bytes = self._trellis_atom_rate_bytes
                for layer_idx, (p8_rt, seg_k, rate_spans) in enumerate(self._resident_trellis_layers):
                    w13 = p8_rt.w13_stream
                    w2 = p8_rt.w2_stream
                    if not (w13.is_contiguous() and w2.is_contiguous()):
                        raise ValueError(
                            f"resident TrellisMX layer {layer_idx} streams became non-contiguous before export"
                        )
                    w13_ptr = int(w13.data_ptr())
                    w2_ptr = int(w2.data_ptr())
                    for r_idx, count, rate_seg_off, w13_off, w2_off, half_local_b in rate_spans:
                        atom_bytes = atom_rate_bytes[r_idx]
                        half_atom_b = atom_bytes // 3
                        row_bytes = half_atom_b // k_tiles
                        gate_base = w13_ptr + w13_off
                        up_base = gate_base + count * half_local_b
                        w2_base = w2_ptr + w2_off
                        for j in range(C):
                            sid = first_atom + j
                            seg_path = self._canonical_trellis_atom_seg_path(sid, seg_k)
                            if C == 1:
                                gate_field = StridedFieldSpec(
                                    address=gate_base,
                                    destination_stride=half_local_b,
                                    source_offset=0,
                                    nbytes=half_atom_b,
                                )
                                up_field = StridedFieldSpec(
                                    address=up_base,
                                    destination_stride=half_local_b,
                                    source_offset=half_atom_b,
                                    nbytes=half_atom_b,
                                )
                            else:
                                gate_field = StridedFieldSpec(
                                    address=gate_base + j * row_bytes,
                                    destination_stride=half_local_b,
                                    source_offset=0,
                                    nbytes=row_bytes,
                                    inner_count=k_tiles,
                                    inner_source_stride=row_bytes,
                                    inner_destination_stride=C * row_bytes,
                                )
                                up_field = StridedFieldSpec(
                                    address=up_base + j * row_bytes,
                                    destination_stride=half_local_b,
                                    source_offset=half_atom_b,
                                    nbytes=row_bytes,
                                    inner_count=k_tiles,
                                    inner_source_stride=row_bytes,
                                    inner_destination_stride=C * row_bytes,
                                )
                            down_field = StridedFieldSpec(
                                address=w2_base + j * half_atom_b,
                                destination_stride=half_local_b,
                                source_offset=2 * half_atom_b,
                                nbytes=half_atom_b,
                            )
                            specs.append(
                                StridedInitializerSpec(
                                    source_path=str(seg_path.resolve()),
                                    source_offset=rate_seg_off,
                                    record_stride=atom_bytes,
                                    record_count=count,
                                    fields=(gate_field, up_field, down_field),
                                    payload_name=f"shard-{sid:02d}/extents-experts-seg-{seg_k:03d}",
                                )
                            )
                return tuple(specs)

            for layer_idx, (p8_rt, seg_idx, rate_spans) in enumerate(self._resident_trellis_layers):
                w13 = p8_rt.w13_stream
                w2 = p8_rt.w2_stream
                if not (w13.is_contiguous() and w2.is_contiguous()):
                    raise ValueError(
                        f"resident TrellisMX layer {layer_idx} streams became non-contiguous before export"
                    )
                w13_ptr = int(w13.data_ptr())
                w2_ptr = int(w2.data_ptr())
                seg_str = str(seg_paths[seg_idx].resolve())
                payload_name = f"extents-{channel_name}-seg-{seg_idx}"
                for _r_idx, count, rate_seg_off, w13_off, w2_off, half_b in rate_spans:
                    fields = (
                        StridedFieldSpec(
                            address=w13_ptr + w13_off,
                            destination_stride=half_b,
                            source_offset=0,
                            nbytes=half_b,
                        ),
                        StridedFieldSpec(
                            address=w13_ptr + w13_off + count * half_b,
                            destination_stride=half_b,
                            source_offset=half_b,
                            nbytes=half_b,
                        ),
                        StridedFieldSpec(
                            address=w2_ptr + w2_off,
                            destination_stride=half_b,
                            source_offset=2 * half_b,
                            nbytes=half_b,
                        ),
                    )
                    specs.append(
                        StridedInitializerSpec(
                            source_path=seg_str,
                            source_offset=rate_seg_off,
                            record_stride=3 * half_b,
                            record_count=count,
                            fields=fields,
                            payload_name=payload_name,
                        )
                    )
            return tuple(specs)

        if not self._resident_layers:
            return ()
        _dir_path, seg_paths, layout = self.finalize()
        assert isinstance(layout, ExpertSlabLayout)
        E = self.config.num_experts
        b_w1, b_w2, b_w1s, b_w2s = layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s
        specs = []

        if self._canonical_mode:
            csf_resident = bool(layout.csf_resident_scales)
            C = layout.atoms_per_expert
            first_atom = layout.first_atom
            H = self.config.hidden_size
            I_atom = layout.i_atom
            b_half_atom = I_atom * (H // 2)
            b_w2_atom = H * (I_atom // 2)
            atom_bytes = layout.atom_bytes
            sfb_aligned = layout.sfb_aligned_bytes
            W = self.config.world_size
            rank = self.config.rank

            for layer_idx, (prepared, _, _) in enumerate(self._resident_layers):
                impl = prepared._impl
                w1, w2 = impl.w1_fp4, impl.w2_fp4
                w1s = None if csf_resident else impl.w1_blockscale
                w2s = None if csf_resident else impl.w2_blockscale
                if not (w1.is_contiguous() and w2.is_contiguous()) or (
                    not csf_resident and not (w1s.is_contiguous() and w2s.is_contiguous())
                ):
                    raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
                if (
                    int(w1.shape[0]) != E
                    or w1[0].numel() * w1.element_size() != b_w1
                    or w2[0].numel() * w2.element_size() != b_w2
                    or (
                        not csf_resident
                        and (
                            w1s[0].numel() * w1s.element_size() != b_w1s
                            or w2s[0].numel() * w2s.element_size() != b_w2s
                        )
                    )
                ):
                    raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")

                atom_slices = _segment_slices_for_layer(layer_idx, E, self._atom_recs_per_seg)
                if C == 1:
                    c = first_atom
                    for seg_k, rec_in_seg, e_start, count in atom_slices:
                        seg_path = self._canonical_atom_seg_path(c, seg_k)
                        fields = (
                            StridedFieldSpec(
                                address=int(w1.data_ptr()) + e_start * b_w1,
                                destination_stride=b_w1,
                                source_offset=0,
                                nbytes=2 * b_half_atom,
                            ),
                            StridedFieldSpec(
                                address=int(w2.data_ptr()) + e_start * b_w2,
                                destination_stride=b_w2,
                                source_offset=2 * b_half_atom,
                                nbytes=b_w2_atom,
                            ),
                        )
                        specs.append(
                            StridedInitializerSpec(
                                source_path=str(seg_path.resolve()),
                                source_offset=rec_in_seg * atom_bytes,
                                record_stride=atom_bytes,
                                record_count=count,
                                fields=fields,
                                payload_name=f"shard-{c:02d}/extents-experts-seg-{seg_k:03d}",
                            )
                        )
                else:
                    row_bytes_atom = I_atom // 2
                    row_bytes_local = C * row_bytes_atom
                    for j in range(C):
                        c = first_atom + j
                        for seg_k, rec_in_seg, e_start, count in atom_slices:
                            seg_path = self._canonical_atom_seg_path(c, seg_k)
                            fields = (
                                StridedFieldSpec(
                                    address=int(w1.data_ptr()) + e_start * b_w1 + j * b_half_atom,
                                    destination_stride=b_w1,
                                    source_offset=0,
                                    nbytes=b_half_atom,
                                ),
                                StridedFieldSpec(
                                    address=int(w1.data_ptr()) + e_start * b_w1 + (C + j) * b_half_atom,
                                    destination_stride=b_w1,
                                    source_offset=b_half_atom,
                                    nbytes=b_half_atom,
                                ),
                                StridedFieldSpec(
                                    address=int(w2.data_ptr()) + e_start * b_w2 + j * row_bytes_atom,
                                    destination_stride=b_w2,
                                    source_offset=2 * b_half_atom,
                                    nbytes=row_bytes_atom,
                                    inner_count=H,
                                    inner_source_stride=row_bytes_atom,
                                    inner_destination_stride=row_bytes_local,
                                ),
                            )
                            specs.append(
                                StridedInitializerSpec(
                                    source_path=str(seg_path.resolve()),
                                    source_offset=rec_in_seg * atom_bytes,
                                    record_stride=atom_bytes,
                                    record_count=count,
                                    fields=fields,
                                    payload_name=f"shard-{c:02d}/extents-experts-seg-{seg_k:03d}",
                                )
                            )

                if not csf_resident:
                    assert w1s is not None and w2s is not None and self._sfb_recs_per_seg is not None
                    sfb_slices = _segment_slices_for_layer(layer_idx, E, self._sfb_recs_per_seg)
                    for seg_k, rec_in_seg, e_start, count in sfb_slices:
                        seg_path = self._sfb_seg_path(seg_k)
                        fields = (
                            StridedFieldSpec(
                                address=int(w1s.data_ptr()) + e_start * b_w1s,
                                destination_stride=b_w1s,
                                source_offset=0,
                                nbytes=b_w1s,
                            ),
                            StridedFieldSpec(
                                address=int(w2s.data_ptr()) + e_start * b_w2s,
                                destination_stride=b_w2s,
                                source_offset=b_w1s,
                                nbytes=b_w2s,
                            ),
                        )
                        specs.append(
                            StridedInitializerSpec(
                                source_path=str(seg_path.resolve()),
                                source_offset=rec_in_seg * sfb_aligned,
                                record_stride=sfb_aligned,
                                record_count=count,
                                fields=fields,
                                payload_name=f"tp{W}/rank-{rank}/extents-experts-sfb-{seg_k:03d}",
                            )
                        )
            if repack_flag is not None:
                if (
                    repack_flag.dtype != torch.int32
                    or repack_flag.numel() != 1
                    or not repack_flag.is_contiguous()
                ):
                    raise ValueError(
                        "repack_flag must be a contiguous 1-element int32 tensor"
                    )
                flag_bytes = struct.pack("<I", 1)
                flag_path = self.shared_base_dir / "w4a8_repack_flag.bin"
                if not flag_path.exists() or flag_path.read_bytes() != flag_bytes:
                    _write_bytes_atomic(flag_path, flag_bytes)
                specs.append(
                    StridedInitializerSpec(
                        source_path=str(flag_path.resolve()),
                        source_offset=0,
                        record_stride=4,
                        record_count=1,
                        fields=(
                            StridedFieldSpec(
                                address=int(repack_flag.data_ptr()),
                                destination_stride=4,
                                source_offset=0,
                                nbytes=4,
                            ),
                        ),
                        payload_name="shared/w4a8-repack-flag",
                    )
                )
            return tuple(specs)

        csf_resident = bool(layout.csf_resident_scales)
        for layer_idx, (prepared, seg_idx, base_offset) in enumerate(self._resident_layers):
            impl = prepared._impl
            w1, w2, w1s, w2s = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
            if not (w1.is_contiguous() and w2.is_contiguous()) or (
                not csf_resident and not (w1s.is_contiguous() and w2s.is_contiguous())
            ):
                raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
            if (
                int(w1.shape[0]) != E
                or w1[0].numel() * w1.element_size() != b_w1
                or w2[0].numel() * w2.element_size() != b_w2
                or (
                    not csf_resident
                    and (
                        w1s[0].numel() * w1s.element_size() != b_w1s
                        or w2s[0].numel() * w2s.element_size() != b_w2s
                    )
                )
            ):
                raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")
            fields: tuple[Any, ...] = (
                StridedFieldSpec(address=int(w1.data_ptr()), destination_stride=b_w1, source_offset=0, nbytes=b_w1),
                StridedFieldSpec(address=int(w2.data_ptr()), destination_stride=b_w2, source_offset=b_w1, nbytes=b_w2),
            )
            if not csf_resident:
                fields = (
                    *fields,
                    StridedFieldSpec(
                        address=int(w1s.data_ptr()),
                        destination_stride=b_w1s,
                        source_offset=b_w1 + b_w2,
                        nbytes=b_w1s,
                    ),
                    StridedFieldSpec(
                        address=int(w2s.data_ptr()),
                        destination_stride=b_w2s,
                        source_offset=b_w1 + b_w2 + b_w1s,
                        nbytes=b_w2s,
                    ),
                )
            specs.append(
                StridedInitializerSpec(
                    source_path=str(seg_paths[seg_idx].resolve()),
                    source_offset=base_offset,
                    record_stride=layout.slab_bytes,
                    record_count=E,
                    fields=fields,
                    payload_name=f"extents-{channel_name}-seg-{seg_idx}",
                )
            )
        return tuple(specs)

    def _finalize_canonical(self) -> tuple[Path | None, tuple[Path, ...], ExpertSlabLayout]:
        """Publish canonical atom/SFB segments and rank directory (returning ``None`` dir when CSF-resident)."""
        assert self.layout is not None
        layout = self.layout
        L, E = self.config.num_layers, self.config.num_experts
        total_recs = L * E
        C = layout.atoms_per_expert
        first_atom = layout.first_atom
        my_atoms = tuple(range(first_atom, first_atom + C))
        has_sfb = not layout.csf_resident_scales
        atom_counts = self._expected_segment_record_counts(self._atom_recs_per_seg)
        if has_sfb:
            assert self._sfb_recs_per_seg is not None
            sfb_counts = self._expected_segment_record_counts(self._sfb_recs_per_seg)
        else:
            sfb_counts = []
        num_atom_segs = len(atom_counts)
        num_sfb_segs = len(sfb_counts)

        # 1. Close and verify all newly written canonical atom and SFB writers before publishing anything.
        pending_atom_pubs: list[tuple[int, Path, str, Path]] = []
        for c in my_atoms:
            if not self._atom_reuse[c]:
                writer = self._atom_writers[c]
                writer.close()
                if writer.total_recs != total_recs or len(writer.segment_digests) != num_atom_segs:
                    raise RuntimeError(
                        f"canonical atom {c} wrote {writer.total_recs} records across "
                        f"{len(writer.segment_digests)} segments, expected {total_recs} across {num_atom_segs}"
                    )
                if len(self._atom_layer_sha256[c]) != L:
                    raise RuntimeError(
                        f"canonical atom {c} recorded {len(self._atom_layer_sha256[c])} layer digests, expected {L}"
                    )
                assert writer.staging_dir is not None
                for k, rec_count in enumerate(atom_counts):
                    staged_seg = writer.staging_dir / f"atom_{c:02d}_seg_{k:03d}.bin"
                    if not staged_seg.is_file() or staged_seg.stat().st_size != rec_count * layout.atom_bytes:
                        raise RuntimeError(f"staged canonical atom segment {staged_seg} has unexpected size")
                pub_dir_name = f"atom_{c:02d}_{self._gen_id}"
                pending_atom_pubs.append((c, writer.staging_dir, pub_dir_name, self.canonical_dir / pub_dir_name))

        pending_sfb_pub: tuple[Path, str, Path] | None = None
        if has_sfb and not self._sfb_reuse:
            self._sfb_writer.close()
            if self._sfb_writer.total_recs != total_recs or len(self._sfb_writer.segment_digests) != num_sfb_segs:
                raise RuntimeError(
                    f"canonical SFB wrote {self._sfb_writer.total_recs} records across "
                    f"{len(self._sfb_writer.segment_digests)} segments, expected {total_recs} across {num_sfb_segs}"
                )
            if len(self._sfb_layer_sha256) != L:
                raise RuntimeError(
                    f"canonical SFB recorded {len(self._sfb_layer_sha256)} layer digests, expected {L}"
                )
            assert self._sfb_writer.staging_dir is not None
            for k, rec_count in enumerate(sfb_counts):
                staged_seg = self._sfb_writer.staging_dir / f"sfb_seg_{k:03d}.bin"
                if not staged_seg.is_file() or staged_seg.stat().st_size != rec_count * layout.sfb_aligned_bytes:
                    raise RuntimeError(f"staged canonical SFB segment {staged_seg} has unexpected size")
            pub_sfb_name = f"sfb_{self._gen_id}"
            pending_sfb_pub = (self._sfb_writer.staging_dir, pub_sfb_name, self.sfb_dir / pub_sfb_name)

        # 2. Build and stage directory.bin + layer_scales.pt into an isolated rank staging directory
        #    before replacing any live manifest so an error leaves every previous generation untouched.
        #    Canonical resident MXFP4 CSF (has_sfb=False) never uses offload rank artifacts and must
        #    not touch tp{W}_rank{r}/extents_manifest.json, directory.bin, or layer_scales.pt.
        need_rank_publish = has_sfb and (
            (not self._reuse_existing)
            or (len(self._scales_to_save) == L and self._cached_scales_cpu is None)
        )
        rank_staging_dir: Path | None = None
        dir_sha: str | None = None
        scales_sha: str | None = None
        if need_rank_publish:
            assert self._sfb_recs_per_seg is not None
            dir_buf = bytearray(total_recs * (C + 1) * 24)
            pos = 0
            atom_bytes = layout.atom_bytes
            sfb_bytes = layout.sfb_aligned_bytes
            sfb_seg_base = C * num_atom_segs
            for idx in range(total_recs):
                ak = idx // self._atom_recs_per_seg
                a_off = (idx % self._atom_recs_per_seg) * atom_bytes
                for j in range(C):
                    struct.pack_into("<IIQQ", dir_buf, pos, j * num_atom_segs + ak, 0, a_off, atom_bytes)
                    pos += 24
                sk = idx // self._sfb_recs_per_seg
                s_off = (idx % self._sfb_recs_per_seg) * sfb_bytes
                struct.pack_into("<IIQQ", dir_buf, pos, sfb_seg_base + sk, 0, s_off, sfb_bytes)
                pos += 24
            dir_bytes = bytes(dir_buf)
            dir_sha = hashlib.sha256(dir_bytes).hexdigest()

            rank_staging_dir = self.extents_dir / f".staging_{self._gen_id}"
            self._rank_staging_dir = rank_staging_dir
            rank_staging_dir.mkdir(parents=True, exist_ok=True)
            _write_bytes_atomic(rank_staging_dir / "directory.bin", dir_bytes)

            scales_layers = (
                self._scales_to_save
                if len(self._scales_to_save) == L
                else self._cached_scales_cpu
            )
            if scales_layers is not None and len(scales_layers) == L:
                scales_sha = _save_torch_atomic(
                    rank_staging_dir / "layer_scales.pt",
                    {
                        "version": SCALES_CACHE_VERSION,
                        "generation": self._gen_id,
                        "checkpoint_key": self.config.checkpoint_key,
                        "a4_prefill_scales": layout.template_a4_prefill_scales,
                        "w13_normalized": bool(layout.template_w13_normalized),
                        "csf_resident_scales": bool(layout.csf_resident_scales),
                        "num_experts": self.config.num_experts,
                        "layers": scales_layers,
                    },
                )

        # 3. Promote staged generation directories to immutable paths, then atomically swap manifests.
        old_dirs_to_cleanup: list[tuple[Path, Path]] = []
        for c, staged_dir, pub_dir_name, pub_dir in pending_atom_pubs:
            staged_dir.replace(pub_dir)
            self._atom_writers[c].staging_dir = None
            self._atom_seg_dirs[c] = pub_dir
            self._atom_generations[c] = self._gen_id
            self._atom_seg_sha256[c] = list(self._atom_writers[c].segment_digests)
            _write_json_atomic(
                self._canonical_atom_manifest_path(c),
                {
                    "format": CANONICAL_ATOM_FORMAT,
                    "generation": self._gen_id,
                    "segments_dir": pub_dir_name,
                    "model_tag": self.config.model_tag,
                    "checkpoint_key": self.config.checkpoint_key,
                    "atom_index": c,
                    "lcm_shards": layout.lcm_shards,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "i_atom": layout.i_atom,
                    "atom_bytes": layout.atom_bytes,
                    "records_per_segment": self._atom_recs_per_seg,
                    "segments": [f"atom_{c:02d}_seg_{k:03d}.bin" for k in range(num_atom_segs)],
                    "segment_sha256": self._atom_seg_sha256[c],
                    "layer_sha256": self._atom_layer_sha256[c],
                },
            )
            old_dir = self._atom_old_seg_dirs.get(c)
            if old_dir is not None:
                old_dirs_to_cleanup.append((old_dir, pub_dir))

        if pending_sfb_pub is not None:
            staged_sfb_dir, pub_sfb_name, pub_sfb_dir = pending_sfb_pub
            staged_sfb_dir.replace(pub_sfb_dir)
            self._sfb_writer.staging_dir = None
            self._sfb_seg_dir = pub_sfb_dir
            self._sfb_generation = self._gen_id
            self._sfb_seg_sha256 = list(self._sfb_writer.segment_digests)
            _write_json_atomic(
                self._sfb_manifest_path(),
                {
                    "format": CANONICAL_SFB_FORMAT,
                    "generation": self._gen_id,
                    "segments_dir": pub_sfb_name,
                    "model_tag": self.config.model_tag,
                    "checkpoint_key": self.config.checkpoint_key,
                    "world_size": self.config.world_size,
                    "rank": self.config.rank,
                    "lcm_shards": layout.lcm_shards,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "intermediate_size": self.config.intermediate_size,
                    "b_w1s": layout.b_w1s,
                    "b_w2s": layout.b_w2s,
                    "sfb_aligned_bytes": layout.sfb_aligned_bytes,
                    "n64_repack": layout.n64_repack,
                    "records_per_segment": self._sfb_recs_per_seg,
                    "segments": [f"sfb_seg_{k:03d}.bin" for k in range(num_sfb_segs)],
                    "segment_sha256": self._sfb_seg_sha256,
                    "layer_sha256": self._sfb_layer_sha256,
                },
            )
            if self._sfb_old_seg_dir is not None:
                old_dirs_to_cleanup.append((self._sfb_old_seg_dir, pub_sfb_dir))

        seg_paths: list[Path] = []
        seg_names: list[str] = []
        for c in my_atoms:
            for k in range(num_atom_segs):
                seg_paths.append(self._canonical_atom_seg_path(c, k))
                seg_names.append(f"shard-{c:02d}/extents-experts-seg-{k:03d}")
        for k in range(num_sfb_segs):
            seg_paths.append(self._sfb_seg_path(k))
            seg_names.append(
                f"tp{self.config.world_size}/rank-{self.config.rank}/extents-experts-sfb-{k:03d}"
            )
        self._seg_paths = seg_paths
        self._seg_names = seg_names

        if need_rank_publish:
            assert rank_staging_dir is not None and dir_sha is not None
            pub_rank_dir = self.extents_dir / self._gen_id
            rank_staging_dir.replace(pub_rank_dir)
            self._rank_staging_dir = None
            self._dir_path = pub_rank_dir / "directory.bin"
            _write_json_atomic(
                self._manifest_path,
                {
                    "format": CANONICAL_DIR_FORMAT,
                    "generation": self._gen_id,
                    "generation_dir": self._gen_id,
                    "checkpoint_key": self.config.checkpoint_key,
                    "num_layers": L,
                    "num_experts": E,
                    "intermediate_size": self.config.intermediate_size,
                    "rank": self.config.rank,
                    "world_size": self.config.world_size,
                    "lcm_shards": layout.lcm_shards,
                    "atoms_per_expert": C,
                    "atom_bytes": layout.atom_bytes,
                    "sfb_aligned_bytes": layout.sfb_aligned_bytes,
                    "slab_bytes": layout.slab_bytes,
                    "b_w1": layout.b_w1,
                    "b_w2": layout.b_w2,
                    "b_w1s": layout.b_w1s,
                    "b_w2s": layout.b_w2s,
                    "scales_version": SCALES_CACHE_VERSION,
                    "a4_prefill_scales": layout.template_a4_prefill_scales,
                    "w13_normalized": bool(layout.template_w13_normalized),
                    "csf_resident_scales": bool(layout.csf_resident_scales),
                    "dir_sha256": dir_sha,
                    "scales_sha256": scales_sha,
                    "atom_generations": {str(c): self._atom_generations[c] for c in my_atoms},
                    "atom_segment_sha256": {str(c): self._atom_seg_sha256[c] for c in my_atoms},
                    "sfb_generation": self._sfb_generation,
                    "sfb_segment_sha256": self._sfb_seg_sha256,
                    "segment_names": seg_names,
                },
            )
            if self._rank_old_gen_dir is not None:
                old_dirs_to_cleanup.append((self._rank_old_gen_dir, pub_rank_dir))

        # 4. Retire superseded generation directories only after every manifest points to the new generation.
        for old_dir, pub_dir in old_dirs_to_cleanup:
            if old_dir != pub_dir and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

        self._scales_to_save.clear()
        self._cached_scales_cpu = None
        self._finalized = True
        return (self._dir_path if has_sfb else None), tuple(self._seg_paths), layout

    def _publish_canonical_varrate_atoms_and_dir(
        self,
        *,
        label: str,
        atom_format: str,
        dir_format: str,
        atom_inter: int,
        manifest_sha256: str,
        atom_reuse: dict[int, bool],
        atom_writers: dict[int, _TrellisAtomWriterState],
        atom_manifests: dict[int, dict[str, Any]],
        atom_manifest_path_fn: Callable[[int], Path],
        atom_seg_path_fn: Callable[[int, int], Path],
        layer_dir_entries: list[list[tuple[int, int, int]]],
        rate_bytes: tuple[int, ...],
        atom_extra_fields: dict[str, Any],
        dir_extra_fields: dict[str, Any],
    ) -> tuple[int, int, int]:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        L, E = self.config.num_layers, self.config.num_experts
        M = self.lcm_shards
        C = M // self.config.world_size
        first_atom = self.config.rank * C
        my_atoms = tuple(range(first_atom, first_atom + C))
        global_inter = self.config.intermediate_size * self.config.world_size

        num_atom_segs: int | None = None
        for c in my_atoms:
            if not atom_reuse[c]:
                writer = atom_writers[c]
                writer.close()
                if len(writer.layer_placements) != L:
                    raise RuntimeError(
                        f"canonical {label} atom {c} wrote {len(writer.layer_placements)} layers, expected {L}"
                    )
                n_segs = len(writer.segment_bytes)
                if num_atom_segs is None:
                    num_atom_segs = n_segs
                elif n_segs != num_atom_segs:
                    raise RuntimeError(
                        f"canonical {label} atom {c} produced {n_segs} segments, expected {num_atom_segs}"
                    )
                manifest_payload = {
                    "format": atom_format,
                    "model_tag": self.config.model_tag,
                    "checkpoint_key": self.config.checkpoint_key,
                    "sidecar_manifest_sha256": manifest_sha256,
                    "atom_index": c,
                    "lcm_shards": M,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "global_intermediate_size": global_inter,
                    "atom_intermediate_size": atom_inter,
                    **atom_extra_fields,
                    "segment_max_bytes": self._canonical_segment_max_bytes,
                    "segments": [atom_seg_path_fn(c, k).name for k in range(n_segs)],
                    "segment_bytes": list(writer.segment_bytes),
                    "layer_placements": list(writer.layer_placements),
                }
                _write_json_atomic(atom_manifest_path_fn(c), manifest_payload)
                atom_manifests[c] = manifest_payload
            else:
                n_segs = len(atom_manifests[c]["segments"])
                if num_atom_segs is None:
                    num_atom_segs = n_segs
                elif n_segs != num_atom_segs:
                    raise RuntimeError(
                        f"existing canonical {label} atom {c} has {n_segs} segments, expected {num_atom_segs}"
                    )
        assert num_atom_segs is not None and num_atom_segs > 0

        total_model_bytes = sum(
            rate_bytes[r]
            for lr in self.expert_rates_cpu
            for r in lr.tolist()
        )
        seg_paths: list[Path] = []
        seg_names: list[str] = []
        for c in my_atoms:
            for k in range(num_atom_segs):
                seg_paths.append(atom_seg_path_fn(c, k))
                seg_names.append(f"shard-{c:02d}/extents-experts-seg-{k:03d}")
        self._seg_paths = seg_paths
        self._seg_names = seg_names

        if not self._reuse_existing:
            extents_per_expert = C if C > 1 else 1
            dir_buf = bytearray(L * E * extents_per_expert * 24)
            pos = 0
            for layer_entries in layer_dir_entries:
                if len(layer_entries) != E:
                    raise RuntimeError(
                        f"canonical {label} layer directory has {len(layer_entries)} entries, expected {E}"
                    )
                for ak, a_off, a_len in layer_entries:
                    if C == 1:
                        struct.pack_into("<IIQQ", dir_buf, pos, ak, 0, a_off, a_len)
                        pos += 24
                    else:
                        for j in range(C):
                            struct.pack_into("<IIQQ", dir_buf, pos, j * num_atom_segs + ak, 0, a_off, a_len)
                            pos += 24
            _write_bytes_atomic(self._dir_path, bytes(dir_buf))
            _write_json_atomic(
                self._manifest_path,
                {
                    "format": dir_format,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "intermediate_size": self.config.intermediate_size,
                    "rank": self.config.rank,
                    "world_size": self.config.world_size,
                    "lcm_shards": M,
                    "atoms_per_expert": C,
                    **dir_extra_fields,
                    "max_slab_bytes": max(rate_bytes),
                    "total_model_bytes": total_model_bytes,
                    "sidecar_manifest_sha256": manifest_sha256,
                    "segment_names": seg_names,
                },
            )
        return C, first_atom, total_model_bytes

    def _finalize_canonical_trellis(self) -> tuple[Path, tuple[Path, ...], TrellisSlabLayout]:
        assert (
            self.lcm_shards is not None
            and self._trellis_rate_set is not None
            and self._trellis_rate_bytes is not None
            and self._trellis_atom_rate_bytes is not None
        )
        atom_inter = (self.config.intermediate_size * self.config.world_size) // self.lcm_shards
        C, first_atom, total_model_bytes = self._publish_canonical_varrate_atoms_and_dir(
            label="TrellisMX",
            atom_format="canonical_trellismx_atom_v1",
            dir_format="canonical_trellismx_v1",
            atom_inter=atom_inter,
            manifest_sha256=self._trellis_manifest_sha256,
            atom_reuse=self._trellis_atom_reuse,
            atom_writers=self._trellis_atom_writers,
            atom_manifests=self._trellis_atom_manifests,
            atom_manifest_path_fn=self._canonical_trellis_atom_manifest_path,
            atom_seg_path_fn=self._canonical_trellis_atom_seg_path,
            layer_dir_entries=self._trellis_layer_dir_entries,
            rate_bytes=self._trellis_rate_bytes,
            atom_extra_fields={
                "rate_set": list(self._trellis_rate_set),
                "atom_rate_bytes": list(self._trellis_atom_rate_bytes),
            },
            dir_extra_fields={
                "rate_set": list(self._trellis_rate_set),
                "rate_bytes": list(self._trellis_rate_bytes),
                "atom_rate_bytes": list(self._trellis_atom_rate_bytes),
            },
        )
        self.trellis_layout = TrellisSlabLayout(
            rate_bytes=self._trellis_rate_bytes,
            max_slab_bytes=max(self._trellis_rate_bytes),
            total_model_bytes=total_model_bytes,
            atoms_per_expert=C,
            first_atom=first_atom,
            lcm_shards=self.lcm_shards,
            rate_set=self._trellis_rate_set,
            atom_rate_bytes=self._trellis_atom_rate_bytes,
        )
        self._trellis_dummy_pool = None
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.trellis_layout

    def _finalize_canonical_bvt(self) -> tuple[Path, tuple[Path, ...], BvtSlabLayout]:
        """Publish canonical ``LCM`` BVT atom manifests + deployment ``directory.bin``."""
        assert (
            self.lcm_shards is not None
            and self.lcm_shards > 1
            and self._bvt_rate_classes is not None
            and self._bvt_rate_w1_bytes is not None
            and self._bvt_rate_w2_bytes is not None
            and self._bvt_rate_atom_bytes is not None
            and self._bvt_rate_bytes is not None
        )
        rate_meta = {
            "rate_classes": [list(p) for p in self._bvt_rate_classes],
            "rate_w1_bytes": list(self._bvt_rate_w1_bytes),
            "rate_w2_bytes": list(self._bvt_rate_w2_bytes),
            "rate_atom_bytes": list(self._bvt_rate_atom_bytes),
            "tile_layout": self._bvt_tile_layout,
            "sign_xor_mode": self._bvt_sign_xor_mode,
        }
        C, first_atom, total_model_bytes = self._publish_canonical_varrate_atoms_and_dir(
            label="BVT",
            atom_format="canonical_bvt_atom_v1",
            dir_format="canonical_bvt_v1",
            atom_inter=self._bvt_atom_inter,
            manifest_sha256=self._bvt_manifest_sha256,
            atom_reuse=self._bvt_atom_reuse,
            atom_writers=self._bvt_atom_writers,
            atom_manifests=self._bvt_atom_manifests,
            atom_manifest_path_fn=self._canonical_bvt_atom_manifest_path,
            atom_seg_path_fn=self._canonical_bvt_atom_seg_path,
            layer_dir_entries=self._bvt_layer_dir_entries,
            rate_bytes=self._bvt_rate_bytes,
            atom_extra_fields=rate_meta,
            dir_extra_fields={
                "atom_intermediate_size": self._bvt_atom_inter,
                **rate_meta,
                "rate_bytes": list(self._bvt_rate_bytes),
            },
        )
        self.bvt_layout = BvtSlabLayout(
            rate_classes=self._bvt_rate_classes,
            rate_w1_bytes=self._bvt_rate_w1_bytes,
            rate_w2_bytes=self._bvt_rate_w2_bytes,
            rate_atom_bytes=self._bvt_rate_atom_bytes,
            rate_bytes=self._bvt_rate_bytes,
            max_slab_bytes=max(self._bvt_rate_bytes),
            total_model_bytes=total_model_bytes,
            atoms_per_expert=C,
            first_atom=first_atom,
            lcm_shards=self.lcm_shards,
            atom_intermediate_size=self._bvt_atom_inter,
            tile_layout=self._bvt_tile_layout,
            sign_xor_mode=self._bvt_sign_xor_mode,
        )
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.bvt_layout

    def finalize(self) -> tuple[Path | None, tuple[Path, ...], ExpertSlabLayout | TrellisSlabLayout | BvtSlabLayout]:
        """Flush segment files and write the packed 24-byte little-endian directory.

        Returns ``(dir_path, seg_paths, layout)``. For canonical resident MXFP4 CSF
        (``_canonical_mode`` with ``layout.csf_resident_scales=True``), only
        ``canonical_mxfp4_atoms/`` is published and ``directory.bin`` is intentionally
        omitted, so ``dir_path`` is ``None``.
        """
        if self._finalized:
            layout = (
                self.bvt_layout
                if self.bvt_layout is not None
                else (self.trellis_layout if self.trellis_layout is not None else self.layout)
            )
            assert layout is not None
            dir_path = (
                None
                if (self._canonical_mode and self.layout is not None and self.layout.csf_resident_scales)
                else self._dir_path
            )
            return dir_path, tuple(self._seg_paths), layout
        bvt_attached = max(len(self.bvt_layers), len(self._resident_bvt_layers))
        if bvt_attached > 0:
            if bvt_attached != self.config.num_layers:
                raise RuntimeError(
                    f"expected {self.config.num_layers} BVT layers, found {bvt_attached}"
                )
            if self._canonical_bvt_mode:
                return self._finalize_canonical_bvt()
            assert (
                self._bvt_rate_classes is not None
                and self._bvt_rate_w1_bytes is not None
                and self._bvt_rate_w2_bytes is not None
                and self._bvt_rate_atom_bytes is not None
                and self._bvt_rate_bytes is not None
            )
            total_model_bytes = sum(
                self._bvt_rate_bytes[r]
                for lr in self.expert_rates_cpu
                for r in lr.tolist()
            )
            self.bvt_layout = BvtSlabLayout(
                rate_classes=self._bvt_rate_classes,
                rate_w1_bytes=self._bvt_rate_w1_bytes,
                rate_w2_bytes=self._bvt_rate_w2_bytes,
                rate_atom_bytes=self._bvt_rate_atom_bytes,
                rate_bytes=self._bvt_rate_bytes,
                max_slab_bytes=max(self._bvt_rate_bytes),
                total_model_bytes=total_model_bytes,
                atoms_per_expert=1,
                first_atom=self.config.rank,
                lcm_shards=self.config.world_size,
                atom_intermediate_size=self._bvt_atom_inter,
                tile_layout=self._bvt_tile_layout,
                sign_xor_mode=self._bvt_sign_xor_mode,
            )
            if not self._reuse_existing:
                if self._cur_seg_file is not None:
                    self._cur_seg_file.flush()
                    self._cur_seg_file.close()
                    self._cur_seg_file = None
                with self._dir_path.open("wb") as df:
                    for seg_idx, rel_off, nbytes in self._dir_entries:
                        df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
                self._manifest_path.write_text(json.dumps({
                    "format": "bvt_rate_grouped",
                    "num_layers": self.config.num_layers,
                    "num_experts": self.config.num_experts,
                    "hidden_size": self.config.hidden_size,
                    "intermediate_size": self.config.intermediate_size,
                    "atom_intermediate_size": self._bvt_atom_inter,
                    "rank": self.config.rank,
                    "world_size": self.config.world_size,
                    "rate_classes": [list(p) for p in self._bvt_rate_classes],
                    "rate_w1_bytes": list(self._bvt_rate_w1_bytes),
                    "rate_w2_bytes": list(self._bvt_rate_w2_bytes),
                    "rate_atom_bytes": list(self._bvt_rate_atom_bytes),
                    "rate_bytes": list(self._bvt_rate_bytes),
                    "max_slab_bytes": self.bvt_layout.max_slab_bytes,
                    "total_model_bytes": total_model_bytes,
                    "tile_layout": self._bvt_tile_layout,
                    "sign_xor_mode": self._bvt_sign_xor_mode,
                    "sidecar_manifest_sha256": self._bvt_manifest_sha256,
                    "segments": [p.name for p in self._seg_paths],
                }, indent=2))
            self._finalized = True
            return self._dir_path, tuple(self._seg_paths), self.bvt_layout
        trellis_attached = max(len(self.trellis_layers), len(self._resident_trellis_layers))
        if trellis_attached > 0:
            if trellis_attached != self.config.num_layers:
                raise RuntimeError(
                    f"expected {self.config.num_layers} TrellisMX layers, found {trellis_attached}"
                )
            if self._canonical_trellis_mode:
                return self._finalize_canonical_trellis()
            assert self._trellis_rate_set is not None and self._trellis_rate_bytes is not None
            total_model_bytes = sum(
                self._trellis_rate_bytes[r]
                for lr in self.expert_rates_cpu
                for r in lr.tolist()
            )
            self.trellis_layout = TrellisSlabLayout(
                rate_bytes=self._trellis_rate_bytes,
                max_slab_bytes=max(self._trellis_rate_bytes),
                total_model_bytes=total_model_bytes,
                rate_set=self._trellis_rate_set,
            )
            if not self._reuse_existing:
                if self._cur_seg_file is not None:
                    self._cur_seg_file.flush()
                    self._cur_seg_file.close()
                    self._cur_seg_file = None
                with self._dir_path.open("wb") as df:
                    for seg_idx, rel_off, nbytes in self._dir_entries:
                        df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
                self._manifest_path.write_text(json.dumps({
                    "format": "trellismx_p8_rate_grouped",
                    "num_layers": self.config.num_layers,
                    "num_experts": self.config.num_experts,
                    "hidden_size": self.config.hidden_size,
                    "intermediate_size": self.config.intermediate_size,
                    "rank": self.config.rank,
                    "world_size": self.config.world_size,
                    "rate_set": list(self._trellis_rate_set),
                    "rate_bytes": list(self._trellis_rate_bytes),
                    "max_slab_bytes": self.trellis_layout.max_slab_bytes,
                    "total_model_bytes": total_model_bytes,
                    "sidecar_manifest_sha256": self._trellis_manifest_sha256,
                    "segments": [p.name for p in self._seg_paths],
                }, indent=2))
            self._trellis_dummy_pool = None
            self._finalized = True
            return self._dir_path, tuple(self._seg_paths), self.trellis_layout
        attached = max(len(self.layer_scales), len(self._resident_layers))
        if self.layout is None or attached != self.config.num_layers:
            raise RuntimeError(f"expected {self.config.num_layers} ingested layers, found {attached}")
        if self._canonical_mode:
            return self._finalize_canonical()
        manifest_data = {
            "num_layers": self.config.num_layers,
            "num_experts": self.config.num_experts,
            "intermediate_size": self.config.intermediate_size,
            "rank": self.config.rank,
            "world_size": self.config.world_size,
            "slab_bytes": self.layout.slab_bytes,
            "b_w1": self.layout.b_w1,
            "b_w2": self.layout.b_w2,
            "b_w1s": self.layout.b_w1s,
            "b_w2s": self.layout.b_w2s,
            "scales_version": SCALES_CACHE_VERSION,
            "a4_prefill_scales": self.layout.template_a4_prefill_scales,
            "csf_resident_scales": bool(self.layout.csf_resident_scales),
            "csf_destination": int(self.layout.csf_destination),
            "w13_normalized": bool(self.layout.template_w13_normalized),
            "segments": [p.name for p in self._seg_paths],
        }
        if self.layout.weight_pack != "standard":
            manifest_data["weight_pack"] = self.layout.weight_pack
        if not self._reuse_existing:
            if self._cur_seg_file is not None:
                self._cur_seg_file.flush()
                self._cur_seg_file.close()
                self._cur_seg_file = None
            with self._dir_path.open("wb") as df:
                for seg_idx, rel_off, nbytes in self._dir_entries:
                    df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
            self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        if len(self._scales_to_save) == self.config.num_layers:
            torch.save(
                {
                    "version": SCALES_CACHE_VERSION,
                    "a4_prefill_scales": self.layout.template_a4_prefill_scales,
                    "csf_resident_scales": bool(self.layout.csf_resident_scales),
                    "csf_destination": int(self.layout.csf_destination),
                    "w13_normalized": bool(self.layout.template_w13_normalized),
                    "num_experts": self.config.num_experts,
                    "layers": self._scales_to_save,
                },
                self._scales_path,
            )
            if self._reuse_existing:
                self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        self._scales_to_save.clear()
        self._cached_scales_cpu = None
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.layout

    def close(self) -> None:
        """Close any open segment files and discard unpublished staging directories on early failure."""
        if self._cur_seg_file is not None:
            try:
                self._cur_seg_file.close()
            finally:
                self._cur_seg_file = None
        for writer in self._atom_writers.values():
            writer.cleanup()
        for writer in self._trellis_atom_writers.values():
            writer.close()
        for writer in self._bvt_atom_writers.values():
            writer.close()
        self._sfb_writer.cleanup()
        if self._rank_staging_dir is not None and self._rank_staging_dir.exists():
            shutil.rmtree(self._rank_staging_dir, ignore_errors=True)
            self._rank_staging_dir = None
        self._scales_to_save.clear()
        self._cached_scales_cpu = None
        self._trellis_dummy_pool = None
