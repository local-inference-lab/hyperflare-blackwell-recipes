# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for BVT v4 hyb_n32k64 online TP-splitting and dual-plane Vernier support."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hyperflare_recipes.components.bvt_moe import (
    _N32K64_DUAL2_RATE_IDS,
    _N32K64_RATE_SB_BYTES,
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
    load_bvt_pair8k_layer,
    slice_bvt_n32k64_shard,
)

# ---------------------------------------------------------------------------
# Bit-exact standalone BVT v4 hyb_n32k64 packer & unpacker reference
# covering all 10 canonical bitrates:
#   single-plane: 0 (R150), 1 (R200), 3 (R250), 5 (R300), 6 (R350), 7 (R400)
#   dual-plane delta=2 (sfb=125): 12 (R450_DUAL2), 8 (R500_DUAL2)
#   dual-plane delta=3 (sfb=124): 9 (R550_DUAL2), 10 (R600_DUAL2)
# ---------------------------------------------------------------------------

_RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
_RATE_SBITS_FLAGSHIP = {0: 11, 1: 11, 3: 11, 5: 10, 6: 9, 7: 8}
# Dual-plane (r_hi, r_lo, delta): each superblock concatenates Plane 1 (r_hi) and Plane 2 (r_lo).
_DUAL2_SPEC: dict[int, tuple[int, int, int]] = {
    12: (3, 1, 2),  # R450_DUAL2: R250 (640 B) + R200 (512 B) = 1152 B, delta=2
    8: (3, 3, 2),   # R500_DUAL2: R250 (640 B) + R250 (640 B) = 1280 B, delta=2
    9: (5, 3, 3),   # R550_DUAL2: R300 (768 B) + R250 (640 B) = 1408 B, delta=3
    10: (5, 5, 3),  # R600_DUAL2: R300 (768 B) + R300 (768 B) = 1536 B, delta=3
}
_HYB_HMUL = 0x61C86A4D
_HYB_HADD = 0x85EBCA6B


def _build_e4m3_f32_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sgn * (man / 8.0) * (2.0**-6)
        else:
            lut[b] = sgn * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_F32 = _build_e4m3_f32_table()

_K32_PERM_LIST: list[int] = []
for _t4 in range(4):
    _K32_PERM_LIST.extend(list(range(_t4 * 4, _t4 * 4 + 4)))
    _K32_PERM_LIST.extend(list(range(16 + _t4 * 4, 16 + _t4 * 4 + 4)))
_K32_INV_ARR = np.argsort(np.asarray(_K32_PERM_LIST, dtype=np.int64))


def _build_k32_perm_128_idx() -> list[int]:
    idx = [0] * 128
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            vals = (src_lo * 4 + 0, src_lo * 4 + 1, src_hi * 4 + 0, src_hi * 4 + 1)
        else:
            vals = (src_lo * 4 + 2, src_lo * 4 + 3, src_hi * 4 + 2, src_hi * 4 + 3)
        for j, s_i in enumerate(vals):
            idx[lane * 4 + j] = s_i
    return idx


_K32_PERM_128 = torch.tensor(_build_k32_perm_128_idx(), dtype=torch.long)


def _get_h128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).contiguous()


_H128 = _get_h128()


def _fwht128_k32perm(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    y = (x.float().reshape(-1, 128) @ _H128)[:, _K32_PERM_128]
    return y.reshape(orig)


def _make_deterministic_lut_u16(n_entries: int = 4096, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Valid non-NaN E4M3 magnitude bytes in [0, 126] (excludes 0x7F NaN) + random sign bit.
    b0 = rng.integers(0, 127, size=n_entries, dtype=np.uint16) | (
        rng.integers(0, 2, size=n_entries, dtype=np.uint16) << np.uint16(7)
    )
    b1 = rng.integers(0, 127, size=n_entries, dtype=np.uint16) | (
        rng.integers(0, 2, size=n_entries, dtype=np.uint16) << np.uint16(7)
    )
    return (b0 | (b1 << np.uint16(8))).astype(np.uint16)


def _lut_sha256(lut_u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(lut_u16, dtype=np.uint16).tobytes()).hexdigest()


def _pack_vsteps_n32k64(v_blocks: np.ndarray, rate_id: int) -> np.ndarray:
    ks = _RATE_KSTEP[int(rate_id)]
    sb = _RATE_SBITS_FLAGSHIP[int(rate_id)]
    n_n32, n_k32, r8, d_pairs = v_blocks.shape
    assert r8 == 8 and d_pairs == 64 and n_k32 % 2 == 0
    n_k64 = n_k32 // 2
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * ks
    n_u16 = 4 * ks
    n_u64 = (ring_bits + 63) // 64
    v_flat = v_blocks.reshape(n_rings, 64).astype(np.uint64) & np.uint64((1 << ks) - 1)
    words = np.zeros((n_rings, n_u64), dtype=np.uint64)
    for p in range(64):
        b_dst = (p * ks + sb) % ring_bits
        vp = v_flat[:, p]
        if b_dst + ks <= ring_bits:
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= vp << np.uint64(sh)
            if sh + ks > 64:
                words[:, w_idx + 1] |= vp >> np.uint64(64 - sh)
        else:
            lo_bits = ring_bits - b_dst
            vp_lo = vp & np.uint64((1 << lo_bits) - 1)
            vp_hi = vp >> np.uint64(lo_bits)
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= vp_lo << np.uint64(sh)
            if sh + lo_bits > 64:
                words[:, w_idx + 1] |= vp_lo >> np.uint64(64 - sh)
            words[:, 0] |= vp_hi

    u16_all = words.view(np.uint16)[:, :n_u16]
    u16_ab = u16_all.reshape(n_n32, n_k64, 2, 8, 4, ks)
    lane_u16 = u16_ab.transpose(0, 1, 3, 4, 2, 5).reshape(n_n32, n_k64, 32, 2 * ks)
    lane_w = lane_u16[..., 0::2].astype(np.uint32) | (
        lane_u16[..., 1::2].astype(np.uint32) << np.uint32(16)
    )
    out_u32 = np.empty((n_n32, n_k64, 32 * ks), dtype=np.uint32)
    if ks == 3:
        out_u32[:, :, 0:64] = lane_w[:, :, :, 0:2].reshape(n_n32, n_k64, 64)
        out_u32[:, :, 64:96] = lane_w[:, :, :, 2]
    elif ks == 4:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
    elif ks == 5:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:160] = lane_w[:, :, :, 4]
    elif ks == 6:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:192] = lane_w[:, :, :, 4:6].reshape(n_n32, n_k64, 64)
    elif ks == 7:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:192] = lane_w[:, :, :, 4:6].reshape(n_n32, n_k64, 64)
        out_u32[:, :, 192:224] = lane_w[:, :, :, 6]
    elif ks == 8:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:256] = lane_w[:, :, :, 4:8].reshape(n_n32, n_k64, 128)
    else:
        raise ValueError(ks)
    return np.ascontiguousarray(out_u32.view(np.uint8))


def _unpack_single_plane_n32k64(
    codes_3d: np.ndarray,
    rate_id: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    ks = _RATE_KSTEP[int(rate_id)]
    sb = _RATE_SBITS_FLAGSHIP[int(rate_id)]
    n_n32, n_k64, sb_bytes = codes_3d.shape
    assert sb_bytes == 128 * ks
    out_u32 = np.ascontiguousarray(codes_3d, dtype=np.uint8).view(np.uint32)
    lane_w = np.empty((n_n32, n_k64, 32, ks), dtype=np.uint32)
    if ks == 3:
        lane_w[:, :, :, 0:2] = out_u32[:, :, 0:64].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 2] = out_u32[:, :, 64:96]
    elif ks == 4:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
    elif ks == 5:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4] = out_u32[:, :, 128:160]
    elif ks == 6:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = out_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
    elif ks == 7:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = out_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 6] = out_u32[:, :, 192:224]
    elif ks == 8:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:8] = out_u32[:, :, 128:256].reshape(n_n32, n_k64, 32, 4)
    else:
        raise ValueError(ks)

    lane_u16 = np.empty((n_n32, n_k64, 32, 2 * ks), dtype=np.uint16)
    lane_u16[..., 0::2] = (lane_w & np.uint32(0xFFFF)).astype(np.uint16)
    lane_u16[..., 1::2] = (lane_w >> np.uint32(16)).astype(np.uint16)
    u16_ab = lane_u16.reshape(n_n32, n_k64, 8, 4, 2, ks).transpose(0, 1, 4, 2, 3, 5)
    n_k32 = n_k64 * 2
    u16_rings = np.ascontiguousarray(u16_ab.reshape(n_n32, n_k32, 8, 4 * ks))
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * ks
    win_len = sb + ks
    win_mask = np.uint32((1 << win_len) - 1)
    n_u64 = (ring_bits + 63) // 64
    u16_pad = np.zeros((n_rings, n_u64 * 4), dtype=np.uint16)
    u16_pad[:, : 4 * ks] = u16_rings.reshape(n_rings, 4 * ks)
    words = u16_pad.view(np.uint64)

    q_ring = np.empty((n_rings, 128), dtype=np.float32)
    for p in range(64):
        b0 = p * ks
        if b0 + win_len <= ring_bits:
            w_idx = b0 >> 6
            sh = b0 & 63
            lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + win_len > 64:
                win = (lo | (words[:, w_idx + 1] << np.uint64(64 - sh))).astype(np.uint32) & win_mask
            else:
                win = lo.astype(np.uint32) & win_mask
        else:
            lo_bits = ring_bits - b0
            w_idx = b0 >> 6
            sh = b0 & 63
            part_lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + lo_bits > 64:
                part_lo |= words[:, w_idx + 1] << np.uint64(64 - sh)
            part_lo &= np.uint64((1 << lo_bits) - 1)
            win = (part_lo | (words[:, 0] << np.uint64(lo_bits))).astype(np.uint32) & win_mask

        h = (win.astype(np.uint64) * np.uint64(_HYB_HMUL) + np.uint64(_HYB_HADD)).astype(np.uint32)
        if sign_xor_mode == "hash_msb_d2":
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0xFFF)]
            b_lo = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b_hi = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        else:
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0x7FF)]
            b0_r = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b1_r = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
            swap = (h & np.uint32(0x20000000)) != 0
            b_lo = np.where(swap, b1_r, b0_r)
            b_hi = np.where(swap, b0_r, b1_r)
        s0 = ((h >> np.uint32(23)) & np.uint32(0x80)).astype(np.uint8)
        s1 = ((h >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
        q_ring[:, 2 * p] = _E4M3_F32[b_lo ^ s0]
        q_ring[:, 2 * p + 1] = _E4M3_F32[b_hi ^ s1]

    blocks = (
        q_ring.reshape(n_n32, n_k32, 8, 4, 4, 8)
        .transpose(0, 4, 2, 1, 3, 5)
        .reshape(n_n32 * 32, n_k32, 32)[:, :, _K32_INV_ARR]
        .reshape(n_n32 * 32, n_k32 * 32)
    )
    return np.ascontiguousarray(blocks, dtype=np.float32)


def _unpack_expert_matrix(
    codes_1d: torch.Tensor,
    offset: int,
    rate_id: int,
    row_scales: torch.Tensor,
    n_rows: int,
    k_cols: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> torch.Tensor:
    """Unpack one expert matrix into transform-domain [N, K] float32 (scaled by FP16 row_scales)."""
    rid = int(rate_id)
    sb_bytes = _N32K64_RATE_SB_BYTES[rid]
    n_n32 = n_rows // 32
    n_k64 = k_cols // 64
    nbytes = n_n32 * n_k64 * sb_bytes
    raw = codes_1d[offset : offset + nbytes].numpy().reshape(n_n32, n_k64, sb_bytes)
    if rid in _DUAL2_SPEC:
        r_hi, r_lo, delta = _DUAL2_SPEC[rid]
        sb_hi = _N32K64_RATE_SB_BYTES[r_hi]
        q1 = _unpack_single_plane_n32k64(raw[:, :, :sb_hi], r_hi, lut_u16[:2048], "pair_msb_swap")
        q2 = _unpack_single_plane_n32k64(raw[:, :, sb_hi:], r_lo, lut_u16[2048:], "pair_msb_swap")
        q_raw = q1 + (2.0 ** (-delta)) * q2
    else:
        q_raw = _unpack_single_plane_n32k64(raw, rid, lut_u16, sign_xor_mode)
    return torch.from_numpy(q_raw) * row_scales.float()[:, None]


def _pack_expert_codes(
    rng: np.random.Generator,
    *,
    n_rows: int,
    k_cols: int,
    rate_id: int,
) -> np.ndarray:
    rid = int(rate_id)
    if rid in _DUAL2_SPEC:
        r_hi, r_lo, _delta = _DUAL2_SPEC[rid]
        v_hi = rng.integers(
            0, 1 << _RATE_KSTEP[r_hi], size=(n_rows // 32, k_cols // 32, 8, 64), dtype=np.uint8
        )
        v_lo = rng.integers(
            0, 1 << _RATE_KSTEP[r_lo], size=(n_rows // 32, k_cols // 32, 8, 64), dtype=np.uint8
        )
        return np.ascontiguousarray(
            np.concatenate(
                [_pack_vsteps_n32k64(v_hi, r_hi), _pack_vsteps_n32k64(v_lo, r_lo)], axis=-1
            )
        ).reshape(-1)
    v = rng.integers(
        0, 1 << _RATE_KSTEP[rid], size=(n_rows // 32, k_cols // 32, 8, 64), dtype=np.uint8
    )
    return _pack_vsteps_n32k64(v, rid).reshape(-1)


def _build_synthetic_n32k64_shard(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate: int,
    gated: bool,
    w1_rates: list[int],
    w2_rates: list[int],
    separate_w2_lut: bool = False,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    w1_lut_u16 = _make_deterministic_lut_u16(4096, seed=seed + 7)
    w2_lut_u16 = _make_deterministic_lut_u16(4096, seed=seed + 29) if separate_w2_lut else None
    fc1_out = (2 if gated else 1) * intermediate

    w1_chunks: list[torch.Tensor] = []
    w1_offs: list[int] = []
    w2_chunks: list[torch.Tensor] = []
    w2_offs: list[int] = []
    cur1, cur2 = 0, 0
    for e in range(num_experts):
        b1 = _pack_expert_codes(rng, n_rows=fc1_out, k_cols=hidden_size, rate_id=w1_rates[e])
        w1_offs.append(cur1)
        w1_chunks.append(torch.from_numpy(b1.copy()))
        cur1 += int(b1.size)

        b2 = _pack_expert_codes(rng, n_rows=hidden_size, k_cols=intermediate, rate_id=w2_rates[e])
        w2_offs.append(cur2)
        w2_chunks.append(torch.from_numpy(b2.copy()))
        cur2 += int(b2.size)

    # Inhomogeneous per-row FP16 scales matching production range (including folded beta_e on W2).
    w1_rs = torch.from_numpy(rng.uniform(0.02, 2.50, size=(num_experts, fc1_out)).astype(np.float16))
    beta_e = rng.uniform(0.95, 1.05, size=(num_experts, 1)).astype(np.float32)
    w2_rs = torch.from_numpy(
        (rng.uniform(0.01, 0.25, size=(num_experts, hidden_size)).astype(np.float32) * beta_e).astype(np.float16)
    )
    tensors: dict[str, torch.Tensor] = {
        "w1_codes": torch.cat(w1_chunks).contiguous(),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(w1_rates, dtype=torch.uint8),
        "w1_row_scales": w1_rs.contiguous(),
        "w2_codes": torch.cat(w2_chunks).contiguous(),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(w2_rates, dtype=torch.uint8),
        "w2_row_scales": w2_rs.contiguous(),
        "codebook_lut_u16": torch.from_numpy(w1_lut_u16.view(np.int16).copy()).view(torch.uint16),
    }
    if w2_lut_u16 is not None:
        tensors["w2_codebook_lut_u16"] = torch.from_numpy(
            w2_lut_u16.view(np.int16).copy()
        ).view(torch.uint16)
    return tensors, w1_lut_u16, w2_lut_u16


def _moe_shard_forward_fp32(
    x: torch.Tensor,
    shard: dict[str, torch.Tensor],
    *,
    expert_id: int,
    hidden_size: int,
    intermediate: int,
    gated: bool,
    activation: str,
    clamp_scale: float,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    w1_lut_u16: np.ndarray,
    w1_sign_xor_mode: str,
    w2_lut_u16: np.ndarray | None = None,
    w2_sign_xor_mode: str | None = None,
) -> torch.Tensor:
    """Reference forward matching bvt runtime arithmetic for one shard and expert."""
    fc1_out = (2 if gated else 1) * intermediate
    eff_w2_lut = w1_lut_u16 if w2_lut_u16 is None else w2_lut_u16
    eff_w2_mode = w1_sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode
    w1_h = _unpack_expert_matrix(
        shard["w1_codes"],
        int(shard["w1_expert_offsets"][expert_id]),
        int(shard["w1_expert_rates"][expert_id]),
        shard["w1_row_scales"][expert_id],
        fc1_out,
        hidden_size,
        w1_lut_u16,
        w1_sign_xor_mode,
    )
    w2_h = _unpack_expert_matrix(
        shard["w2_codes"],
        int(shard["w2_expert_offsets"][expert_id]),
        int(shard["w2_expert_rates"][expert_id]),
        shard["w2_row_scales"][expert_id],
        hidden_size,
        intermediate,
        eff_w2_lut,
        eff_w2_mode,
    )
    x_in = _fwht128_k32perm(x) if apply_h128_in else x.float()
    fc1 = x_in @ w1_h.t()
    if gated:
        gate = fc1[:, :intermediate]
        up = fc1[:, intermediate:]
        if clamp_scale > 0.0:
            gate = gate.clamp(max=clamp_scale)
            up = up.clamp(-clamp_scale, clamp_scale)
        mid = F.silu(gate) * up
    else:
        assert activation == "clamped_relu2"
        mid = F.relu(fc1).pow(2)
        if clamp_scale > 0.0:
            mid = clamp_scale * torch.tanh(mid / clamp_scale)
    mid_in = _fwht128_k32perm(mid) if apply_h128_mid else mid
    return mid_in @ w2_h.t()


def _write_manifest_checkpoint(
    root: Path,
    *,
    tp_degree: int,
    layers: tuple[int, ...] = (3,),
    num_experts: int = 4,
    hidden_in: int = 256,
    intermediate: int = 512,
    gated: bool = True,
    activation: str = "silu",
    clamp_scale: float = 0.0,
    apply_h128_mid: bool = True,
    tile_layout: str | None = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    w1_lut_sha256: str = "",
    w2_lut_meta: dict[str, Any] | None = None,
    w2_output_h512_fused: bool = False,
    extra_key_mapping: dict[str, str] | None = None,
    real_shards: dict[tuple[int, int], dict[str, torch.Tensor]] | None = None,
    byte_ledger: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lut_cfg: dict[str, Any] = {
        "tensor_name": "codebook_lut_u16",
        "lut_entries": 4096,
        "num_luts": 1,
        "sign_xor_mode": sign_xor_mode,
    }
    if w1_lut_sha256:
        lut_cfg["sha256"] = w1_lut_sha256
    qcfg: dict[str, Any] = {
        "quant_method": "bvt",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "hyb_e4m3",
        "tp_degree": tp_degree,
        "bvt_manifest": "bvt_manifest.json",
        "lut": lut_cfg,
    }
    if tile_layout is not None:
        qcfg["tile_layout"] = tile_layout
    if w1_sign_xor_mode is not None:
        qcfg["w1_sign_xor_mode"] = w1_sign_xor_mode
    if w2_sign_xor_mode is not None:
        qcfg["w2_sign_xor_mode"] = w2_sign_xor_mode
    if w2_lut_meta is not None:
        qcfg["w2_lut"] = dict(w2_lut_meta)
    (root / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "quantization_config": qcfg}),
        encoding="utf-8",
    )

    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            prefix = f"model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            base_keys = [
                "w1_codes",
                "w1_expert_offsets",
                "w1_expert_rates",
                "w1_row_scales",
                "w2_codes",
                "w2_expert_offsets",
                "w2_expert_rates",
                "w2_row_scales",
                "codebook_lut_u16",
            ]
            if w2_lut_meta is not None:
                w2_tname = str(w2_lut_meta.get("tensor_name") or "w2_codebook_lut_u16")
                if w2_tname not in base_keys:
                    base_keys.append(w2_tname)
            elif real_shards is not None and (li, rk) in real_shards:
                for extra_k in ("w2_codebook_lut_u16", "w2_codebook_lut_u8"):
                    if extra_k in real_shards[(li, rk)] and extra_k not in base_keys:
                        base_keys.append(extra_k)
            km = {k: f"{prefix}.{k}" for k in base_keys}
            if extra_key_mapping:
                km.update(extra_key_mapping)
            if real_shards is not None and (li, rk) in real_shards:
                save_file(
                    {km[raw_k]: tensor for raw_k, tensor in real_shards[(li, rk)].items()},
                    str(root / fname),
                )
            else:
                (root / fname).write_bytes(b"\x00" * 4096)
            meta: dict[str, Any] = {
                "num_experts": num_experts,
                "hidden_in": hidden_in,
                "intermediate": intermediate,
                "gated": gated,
                "activation": activation,
                "clamp_scale": clamp_scale,
                "apply_h128_in": True,
                "apply_h128_mid": apply_h128_mid,
                "w2_output_h512_fused": w2_output_h512_fused,
                "sign_xor_mode": sign_xor_mode,
                "rate_ids": [0, 1, 3, 5, 6, 7],
                "rate_k_step": [3, 4, 5, 6, 7, 8],
                "rate_s_bits": [11, 11, 11, 10, 9, 8],
                "lut": lut_cfg,
            }
            if tile_layout is not None:
                meta["tile_layout"] = tile_layout
            if w1_sign_xor_mode is not None:
                meta["w1_sign_xor_mode"] = w1_sign_xor_mode
            if w2_sign_xor_mode is not None:
                meta["w2_sign_xor_mode"] = w2_sign_xor_mode
            if w2_lut_meta is not None:
                meta["w2_lut"] = dict(w2_lut_meta)
            if byte_ledger is not None:
                meta["byte_ledger"] = dict(byte_ledger)
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": km,
                    "meta": meta,
                }
            )

    manifest: dict[str, Any] = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "hyb_e4m3",
        "tp_degree": tp_degree,
        "layers": list(layers),
        "ranks": list(range(tp_degree)),
        "sign_xor_mode": sign_xor_mode,
        "lut": lut_cfg,
        "shards": shards,
    }
    if tile_layout is not None:
        manifest["tile_layout"] = tile_layout
    if w1_sign_xor_mode is not None:
        manifest["w1_sign_xor_mode"] = w1_sign_xor_mode
    if w2_sign_xor_mode is not None:
        manifest["w2_sign_xor_mode"] = w2_sign_xor_mode
    if w2_lut_meta is not None:
        manifest["w2_lut"] = dict(w2_lut_meta)
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _install_fake_b12x_loader_modules(
    monkeypatch: pytest.MonkeyPatch,
    runtime_cls: type,
    captured: list[dict[str, Any]],
    *,
    dual2_rate_ids: frozenset[int] = frozenset({8, 9, 10, 12}),
) -> None:
    def _fake_prepare(runtime, meta_str, *, top_k, global_intermediate_size):
        captured.append(
            {
                "runtime": runtime,
                "meta_str": dict(meta_str),
                "top_k": top_k,
                "global_intermediate_size": global_intermediate_size,
            }
        )
        return types.SimpleNamespace(_impl=types.SimpleNamespace(representation=None))

    @contextmanager
    def _fake_transient_scope():
        yield

    b12x_lut_mod = types.ModuleType("b12x.moe._shared.p8.bvt.lut")
    b12x_lut_mod.PAIR8K_DUAL2_RATE_IDS = dual2_rate_ids  # type: ignore[attr-defined]
    b12x_rt_mod = types.ModuleType("b12x.moe._shared.p8.bvt.runtime")
    b12x_rt_mod.BvtNativeTPMoE = runtime_cls  # type: ignore[attr-defined]
    b12x_prep_mod = types.ModuleType("b12x.moe.fused_moe.trellismx_p8")
    b12x_prep_mod.prepare_trellismx_bvt32_experts = _fake_prepare  # type: ignore[attr-defined]
    packer_mod = types.ModuleType("hyperflare_recipes.components.tiered_moe.packer")
    packer_mod.layer_transient_scope = _fake_transient_scope  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("b12x", types.ModuleType("b12x")),
        ("b12x.moe", types.ModuleType("b12x.moe")),
        ("b12x.moe._shared", types.ModuleType("b12x.moe._shared")),
        ("b12x.moe._shared.p8", types.ModuleType("b12x.moe._shared.p8")),
        ("b12x.moe._shared.p8.bvt", types.ModuleType("b12x.moe._shared.p8.bvt")),
        ("b12x.moe._shared.p8.bvt.lut", b12x_lut_mod),
        ("b12x.moe._shared.p8.bvt.runtime", b12x_rt_mod),
        ("b12x.moe.fused_moe", types.ModuleType("b12x.moe.fused_moe")),
        ("b12x.moe.fused_moe.trellismx_p8", b12x_prep_mod),
        ("hyperflare_recipes.components.tiered_moe", types.ModuleType("hyperflare_recipes.components.tiered_moe")),
        ("hyperflare_recipes.components.tiered_moe.packer", packer_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)


# ---------------------------------------------------------------------------
# 1. Bit-exact unpack (0.0e+00) + forward parity across ALL 10 canonical rates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src_tp,target_tp,src_inter,gated",
    [
        (1, 2, 1024, True),
        (1, 4, 1024, True),
        (1, 8, 1024, True),
        (2, 6, 1152, True),   # DeepSeek-V4.1 TP=2 (I=1152) -> TP=6 (I=384)
        (1, 2, 1024, False),  # Ungated clamped_relu2 TP=1 -> TP=2
        (2, 4, 1024, False),  # Ungated clamped_relu2 TP=2 -> TP=4
    ],
)
def test_all_10_canonical_rates_bit_exact_unpack_and_forward_parity(
    src_tp: int, target_tp: int, src_inter: int, gated: bool
) -> None:
    """Verify bit-exact (0.0e+00) slicing across all 10 hyb_n32k64 rates {0,1,3,5,6,7,8,9,10,12}."""
    split_factor = target_tp // src_tp
    sub_inter = src_inter // split_factor
    all_10_rates = [0, 1, 3, 5, 6, 7, 12, 8, 9, 10]
    w1_rates = list(all_10_rates)
    w2_rates = list(reversed(all_10_rates))
    num_experts = len(all_10_rates)
    hidden_size = 256

    assert set(all_10_rates) == set(_N32K64_RATE_SB_BYTES.keys())
    assert _N32K64_DUAL2_RATE_IDS == frozenset({8, 9, 10, 12})

    src_shard, lut_u16, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=gated,
        w1_rates=w1_rates,
        w2_rates=w2_rates,
        seed=100 + target_tp + (10 if gated else 0),
    )
    torch.manual_seed(777)
    x = torch.randn((4, hidden_size), dtype=torch.float32) * 0.5

    sub_shards = [
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=gated,
            apply_h128_mid=True,
            sign_xor_mode="pair_msb_swap",
        )
        for sub_idx in range(split_factor)
    ]

    activation = "silu" if gated else "clamped_relu2"
    clamp_scale = 0.0 if gated else 16.0
    fc1_src = (2 if gated else 1) * src_inter
    fc1_sub = (2 if gated else 1) * sub_inter

    for e in range(num_experts):
        w1_full = _unpack_expert_matrix(
            src_shard["w1_codes"],
            int(src_shard["w1_expert_offsets"][e]),
            int(src_shard["w1_expert_rates"][e]),
            src_shard["w1_row_scales"][e],
            fc1_src,
            hidden_size,
            lut_u16,
            "pair_msb_swap",
        )
        w2_full = _unpack_expert_matrix(
            src_shard["w2_codes"],
            int(src_shard["w2_expert_offsets"][e]),
            int(src_shard["w2_expert_rates"][e]),
            src_shard["w2_row_scales"][e],
            hidden_size,
            src_inter,
            lut_u16,
            "pair_msb_swap",
        )
        y_ref = _moe_shard_forward_fp32(
            x,
            src_shard,
            expert_id=e,
            hidden_size=hidden_size,
            intermediate=src_inter,
            gated=gated,
            activation=activation,
            clamp_scale=clamp_scale,
            apply_h128_in=True,
            apply_h128_mid=True,
            w1_lut_u16=lut_u16,
            w1_sign_xor_mode="pair_msb_swap",
        )
        y_sum = torch.zeros_like(y_ref)
        for sub_idx, sub in enumerate(sub_shards):
            s0, s1 = sub_idx * sub_inter, (sub_idx + 1) * sub_inter
            w1_sub = _unpack_expert_matrix(
                sub["w1_codes"],
                int(sub["w1_expert_offsets"][e]),
                int(sub["w1_expert_rates"][e]),
                sub["w1_row_scales"][e],
                fc1_sub,
                hidden_size,
                lut_u16,
                "pair_msb_swap",
            )
            w2_sub = _unpack_expert_matrix(
                sub["w2_codes"],
                int(sub["w2_expert_offsets"][e]),
                int(sub["w2_expert_rates"][e]),
                sub["w2_row_scales"][e],
                hidden_size,
                sub_inter,
                lut_u16,
                "pair_msb_swap",
            )
            w1_expected = (
                torch.cat([w1_full[s0:s1], w1_full[src_inter + s0 : src_inter + s1]], dim=0)
                if gated
                else w1_full[s0:s1]
            )
            assert float((w1_sub - w1_expected).abs().max().item()) == 0.0
            assert float((w2_sub - w2_full[:, s0:s1]).abs().max().item()) == 0.0
            assert int(sub["w1_expert_offsets"][e]) % 128 == 0
            assert int(sub["w2_expert_offsets"][e]) % 128 == 0
            assert torch.equal(sub["w2_row_scales"], src_shard["w2_row_scales"])

            y_sum += _moe_shard_forward_fp32(
                x,
                sub,
                expert_id=e,
                hidden_size=hidden_size,
                intermediate=sub_inter,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                apply_h128_in=True,
                apply_h128_mid=True,
                w1_lut_u16=lut_u16,
                w1_sign_xor_mode="pair_msb_swap",
            )
        rel_err = float((y_sum - y_ref).abs().max().item()) / max(
            float(y_ref.abs().max().item()), 1e-6
        )
        assert rel_err < 1e-5, f"expert={e} rel_err={rel_err}"


# ---------------------------------------------------------------------------
# 2. Mixed per-matrix modes (W1 hash_msb_d2 + W2 pair_msb_swap) & separate w2_lut
# ---------------------------------------------------------------------------


def test_mixed_w1_w2_modes_and_separate_w2_lut_tp_split_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the asymmetric W1 single-plane + W2 dual-plane Vernier profile end-to-end."""
    num_experts = 6
    hidden_size = 256
    src_inter = 512
    w1_rates = [0, 1, 3, 5, 6, 7]     # W1: single-plane R150..R400 under hash_msb_d2
    w2_rates = [7, 12, 8, 9, 10, 12]  # W2: R400 + all 4 dual-plane rates under pair_msb_swap

    src_shard, w1_lut, w2_lut = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=w1_rates,
        w2_rates=w2_rates,
        separate_w2_lut=True,
        seed=909,
    )
    assert w2_lut is not None
    w1_sha = _lut_sha256(w1_lut)
    w2_sha = _lut_sha256(w2_lut)
    w2_lut_meta = {
        "tensor_name": "w2_codebook_lut_u16",
        "lut_entries": 4096,
        "num_luts": 1,
        "sign_xor_mode": "pair_msb_swap",
        "sha256": w2_sha,
    }

    # 1. Bit-exact CPU slicing and forward parity with distinct W1/W2 modes and LUTs.
    torch.manual_seed(321)
    x = torch.randn((4, hidden_size), dtype=torch.float32) * 0.5
    sub_shards = [
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=2,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=True,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
        )
        for sub_idx in range(2)
    ]
    for sub in sub_shards:
        assert torch.equal(sub["codebook_lut_u16"], src_shard["codebook_lut_u16"])
        assert torch.equal(sub["w2_codebook_lut_u16"], src_shard["w2_codebook_lut_u16"])

    for e in range(num_experts):
        y_ref = _moe_shard_forward_fp32(
            x,
            src_shard,
            expert_id=e,
            hidden_size=hidden_size,
            intermediate=src_inter,
            gated=True,
            activation="silu",
            clamp_scale=0.0,
            apply_h128_in=True,
            apply_h128_mid=True,
            w1_lut_u16=w1_lut,
            w1_sign_xor_mode="hash_msb_d2",
            w2_lut_u16=w2_lut,
            w2_sign_xor_mode="pair_msb_swap",
        )
        y_sum = sum(
            _moe_shard_forward_fp32(
                x,
                sub,
                expert_id=e,
                hidden_size=hidden_size,
                intermediate=src_inter // 2,
                gated=True,
                activation="silu",
                clamp_scale=0.0,
                apply_h128_in=True,
                apply_h128_mid=True,
                w1_lut_u16=w1_lut,
                w1_sign_xor_mode="hash_msb_d2",
                w2_lut_u16=w2_lut,
                w2_sign_xor_mode="pair_msb_swap",
            )
            for sub in sub_shards
        )
        rel_err = float((y_sum - y_ref).abs().max().item()) / max(
            float(y_ref.abs().max().item()), 1e-6
        )
        assert rel_err < 1e-5, f"mixed expert={e} rel_err={rel_err}"

    # 2. Manifest detection + exact safetensors byte sizing (includes un-divided w2_codebook_lut_u16).
    ckpt_dir = _write_manifest_checkpoint(
        tmp_path / "mixed_vernier",
        tp_degree=1,
        layers=(3,),
        num_experts=num_experts,
        hidden_in=hidden_size,
        intermediate=src_inter,
        gated=True,
        sign_xor_mode="hash_msb_d2",
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_sha256=w1_sha,
        w2_lut_meta=w2_lut_meta,
        real_shards={(3, 0): src_shard},
    )
    src = detect_bvt_checkpoint(ckpt_dir, expected_layers=(3,), world_size=2)
    assert src is not None
    expected_tp2_bytes = sum(t.numel() * t.element_size() for t in sub_shards[0].values())
    assert estimate_bvt_rank_bytes(src, rank=0, world_size=2) == expected_tp2_bytes
    expected_tp1_bytes = sum(t.numel() * t.element_size() for t in src_shard.values())
    assert estimate_bvt_rank_bytes(src, rank=0, world_size=1) == expected_tp1_bytes

    # 3. Streaming load_bvt_pair8k_layer passes w1_sign_xor_mode, w2_sign_xor_mode, and w2_codebook_lut_u16
    #    when the runtime signature supports them.
    captured: list[dict[str, Any]] = []

    class _UpgradedRuntime:
        persistent_tensors = ("w1_codes", "w2_codes", "w2_codebook_lut_u16")

        def __init__(
            self,
            tensors,
            metadata,
            *,
            layer,
            tp_rank,
            world_size,
            device,
            topk,
            hidden,
            intermediate,
            gated,
            activation,
            swiglu_limit,
            w1_sign_xor_mode=None,
            w2_sign_xor_mode=None,
            w2_codebook_lut_u16=None,
        ):
            self.tensors = dict(tensors)
            self.metadata = dict(metadata)
            self.w1_sign_xor_mode = w1_sign_xor_mode
            self.w2_sign_xor_mode = w2_sign_xor_mode
            self.w2_codebook_lut_u16 = w2_codebook_lut_u16
            self.intermediate = intermediate
            self.sidecar_manifest_sha256 = ""

    _install_fake_b12x_loader_modules(
        monkeypatch, _UpgradedRuntime, captured, dual2_rate_ids=frozenset({8, 9, 10, 12})
    )
    load_bvt_pair8k_layer(
        src,
        layer=3,
        tp_rank=1,
        world_size=2,
        device=torch.device("cpu"),
        num_experts=num_experts,
        top_k=2,
        hidden_size=hidden_size,
        local_intermediate_size=src_inter // 2,
        global_intermediate_size=src_inter,
    )
    assert len(captured) == 1
    rt = captured[0]["runtime"]
    assert rt.w1_sign_xor_mode == "hash_msb_d2"
    assert rt.w2_sign_xor_mode == "pair_msb_swap"
    assert rt.w2_codebook_lut_u16 is not None
    assert torch.equal(rt.w2_codebook_lut_u16, src_shard["w2_codebook_lut_u16"])
    assert captured[0]["meta_str"]["w1_sign_xor_mode"] == "hash_msb_d2"
    assert captured[0]["meta_str"]["w2_sign_xor_mode"] == "pair_msb_swap"
    assert "w2_lut" in captured[0]["meta_str"]
    for k, exp_t in sub_shards[1].items():
        assert torch.equal(rt.tensors[k], exp_t), f"mismatch on {k}"

    # 4. Fail closed when installed runtime lacks w1/w2 modes or w2_codebook_lut_u16 or delta=3 rates.
    class _LegacyRuntime:
        persistent_tensors = ()

        def __init__(
            self,
            tensors,
            metadata,
            *,
            layer,
            tp_rank,
            world_size,
            device,
            topk,
            hidden,
            intermediate,
            gated,
            activation,
            swiglu_limit,
        ):
            self.tensors = dict(tensors)
            self.metadata = dict(metadata)
            self.sidecar_manifest_sha256 = ""

    _install_fake_b12x_loader_modules(
        monkeypatch, _LegacyRuntime, captured, dual2_rate_ids=frozenset({8, 12})
    )
    with pytest.raises(ValueError, match="distinct w1_sign_xor_mode"):
        load_bvt_pair8k_layer(
            src,
            layer=3,
            tp_rank=0,
            world_size=2,
            device=torch.device("cpu"),
            num_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            local_intermediate_size=src_inter // 2,
            global_intermediate_size=src_inter,
        )

    # Upgraded signature but older b12x lut without delta=3 rates {9, 10} also fails closed.
    _install_fake_b12x_loader_modules(
        monkeypatch, _UpgradedRuntime, captured, dual2_rate_ids=frozenset({8, 12})
    )
    with pytest.raises(ValueError, match="delta=3 rate_id"):
        load_bvt_pair8k_layer(
            src,
            layer=3,
            tp_rank=0,
            world_size=2,
            device=torch.device("cpu"),
            num_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            local_intermediate_size=src_inter // 2,
            global_intermediate_size=src_inter,
        )

    # Single-mode single-LUT checkpoint loads cleanly on the older _LegacyRuntime without extra kwargs.
    single_shard, s_lut, _ = _build_synthetic_n32k64_shard(
        num_experts=4,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[0, 3, 5, 7],
        w2_rates=[1, 5, 6, 7],
        separate_w2_lut=False,
        seed=555,
    )
    single_dir = _write_manifest_checkpoint(
        tmp_path / "single_mode_legacy_rt",
        tp_degree=1,
        layers=(3,),
        num_experts=4,
        hidden_in=hidden_size,
        intermediate=src_inter,
        gated=True,
        sign_xor_mode="hash_msb_d2",
        w1_lut_sha256=_lut_sha256(s_lut),
        real_shards={(3, 0): single_shard},
    )
    single_src = detect_bvt_checkpoint(single_dir, expected_layers=(3,), world_size=2)
    assert single_src is not None
    captured.clear()
    _install_fake_b12x_loader_modules(
        monkeypatch, _LegacyRuntime, captured, dual2_rate_ids=frozenset({8, 12})
    )
    load_bvt_pair8k_layer(
        single_src,
        layer=3,
        tp_rank=0,
        world_size=2,
        device=torch.device("cpu"),
        num_experts=4,
        top_k=2,
        hidden_size=hidden_size,
        local_intermediate_size=src_inter // 2,
        global_intermediate_size=src_inter,
    )
    assert len(captured) == 1


# ---------------------------------------------------------------------------
# 3. Fail-closed negative tests (rates, LUTs, modes, alignment, geometry)
# ---------------------------------------------------------------------------


def test_fail_closed_dual_plane_modes_luts_and_reserved_rates(tmp_path: Path) -> None:
    shard_dual, _, _ = _build_synthetic_n32k64_shard(
        num_experts=4,
        hidden_size=256,
        intermediate=256,
        gated=True,
        w1_rates=[3, 5, 6, 7],
        w2_rates=[8, 9, 10, 12],
        separate_w2_lut=True,
        seed=808,
    )

    # 1. Reserved rate IDs {2, 4, 11} rejected fail-closed for both W1 and W2.
    for reserved in (2, 4, 11):
        bad_w1 = dict(shard_dual)
        bad_w1["w1_expert_rates"] = torch.tensor([reserved, 5, 6, 7], dtype=torch.uint8)
        with pytest.raises(ValueError, match=f"rate_id={reserved}"):
            slice_bvt_n32k64_shard(
                bad_w1,
                split_factor=2,
                sub_idx=0,
                num_experts=4,
                hidden_size=256,
                src_intermediate=256,
                gated=True,
                w1_sign_xor_mode="hash_msb_d2",
                w2_sign_xor_mode="pair_msb_swap",
            )
        bad_w2 = dict(shard_dual)
        bad_w2["w2_expert_rates"] = torch.tensor([8, reserved, 10, 12], dtype=torch.uint8)
        with pytest.raises(ValueError, match=f"rate_id={reserved}"):
            slice_bvt_n32k64_shard(
                bad_w2,
                split_factor=2,
                sub_idx=0,
                num_experts=4,
                hidden_size=256,
                src_intermediate=256,
                gated=True,
                w1_sign_xor_mode="hash_msb_d2",
                w2_sign_xor_mode="pair_msb_swap",
            )

    # 2. Dual2 rate in W2 paired with w2_sign_xor_mode='hash_msb_d2' fails closed.
    with pytest.raises(ValueError, match="w2_sign_xor_mode='pair_msb_swap'"):
        slice_bvt_n32k64_shard(
            shard_dual,
            split_factor=2,
            sub_idx=0,
            num_experts=4,
            hidden_size=256,
            src_intermediate=256,
            gated=True,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="hash_msb_d2",
        )

    # 3. Dual2 rate in W2 paired with 2048-entry w2_codebook_lut_u16 (missing Plane 2) fails closed.
    short_w2_lut = dict(shard_dual)
    short_w2_lut["w2_codebook_lut_u16"] = shard_dual["w2_codebook_lut_u16"][:2048].contiguous()
    with pytest.raises(ValueError, match="at least 4096 LUT entries"):
        slice_bvt_n32k64_shard(
            short_w2_lut,
            split_factor=2,
            sub_idx=0,
            num_experts=4,
            hidden_size=256,
            src_intermediate=256,
            gated=True,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
        )

    # 4. E4M3 NaN byte (0x7F) inside w2_codebook_lut_u16 fails closed.
    nan_w2_lut = dict(shard_dual)
    bad_lut = shard_dual["w2_codebook_lut_u16"].clone()
    bad_lut[0] = 0x007F
    nan_w2_lut["w2_codebook_lut_u16"] = bad_lut
    with pytest.raises(ValueError, match="E4M3 NaN/Inf"):
        slice_bvt_n32k64_shard(
            nan_w2_lut,
            split_factor=2,
            sub_idx=0,
            num_experts=4,
            hidden_size=256,
            src_intermediate=256,
            gated=True,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
        )

    # 5. Invalid w2_sign_xor_mode in manifest fails closed at detect_bvt_checkpoint.
    d_bad_mode = _write_manifest_checkpoint(
        tmp_path / "bad_w2_mode",
        tp_degree=1,
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb",  # Forbidden on hyb_n32k64.
    )
    with pytest.raises(ValueError, match="w2_sign_xor_mode"):
        detect_bvt_checkpoint(d_bad_mode, world_size=1)

    # 6. Declared w2_lut.tensor_name missing from key_mapping fails closed at detect_bvt_checkpoint.
    d_missing_w2 = _write_manifest_checkpoint(
        tmp_path / "missing_w2_lut",
        tp_degree=1,
        w2_lut_meta={"tensor_name": "w2_codebook_lut_u16", "lut_entries": 4096, "num_luts": 1},
    )
    m_path = d_missing_w2 / "bvt_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["shards"][0]["key_mapping"].pop("w2_codebook_lut_u16")
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="w2_lut.tensor_name"):
        detect_bvt_checkpoint(d_missing_w2, world_size=1)


def test_fail_closed_tp_split_geometry_and_alignment(tmp_path: Path) -> None:
    # 1. world_size < tp_degree fails closed (cannot merge distinct w2_row_scales).
    d_tp4 = _write_manifest_checkpoint(tmp_path / "tp4", tp_degree=4, intermediate=576)
    # Exact match S=1 for pre-sharded TP=4 DS-4.1 (I_local=576) is always allowed.
    src_tp4 = detect_bvt_checkpoint(d_tp4, world_size=4)
    assert src_tp4 is not None
    assert src_tp4.split_factor_for(4) == 1
    with pytest.raises(ValueError, match="cannot be merged"):
        detect_bvt_checkpoint(d_tp4, world_size=2)
    with pytest.raises(ValueError, match="does not evenly divide"):
        detect_bvt_checkpoint(d_tp4, world_size=6)

    # 2. Universal TP=1 DeepSeek-V4.1 (I=2304, apply_h128_mid=True):
    #    allows TP={1, 2, 3, 6} and fails closed on TP={4, 8} (I_sub=576, 288 not % 128).
    d_ds41 = _write_manifest_checkpoint(
        tmp_path / "ds41_tp1",
        tp_degree=1,
        num_experts=384,
        hidden_in=5120,
        intermediate=2304,
        apply_h128_mid=True,
    )
    ds_src = detect_bvt_checkpoint(d_ds41, world_size=1)
    assert ds_src is not None
    assert ds_src.compatible_world_sizes((1, 2, 3, 4, 6, 8)) == (1, 2, 3, 6)
    for bad_ws in (4, 8):
        with pytest.raises(ValueError, match="violating alignment"):
            detect_bvt_checkpoint(d_ds41, world_size=bad_ws)

    # 3. Legacy tile layouts fail closed when S > 1 while remaining accepted at S == 1.
    for legacy_layout in ("n16k128", "hyb_4x32", None):
        d_leg = _write_manifest_checkpoint(
            tmp_path / f"legacy_{legacy_layout}",
            tp_degree=2,
            intermediate=512,
            tile_layout=legacy_layout,
            sign_xor_mode="pair_msb",
        )
        assert detect_bvt_checkpoint(d_leg, world_size=2) is not None
        with pytest.raises(ValueError, match="hyb_n32k64"):
            detect_bvt_checkpoint(d_leg, world_size=4)

    # 4. Unexpected extra tensor keys and w2_output_h512_fused=True fail closed when S > 1.
    d_extra = _write_manifest_checkpoint(
        tmp_path / "extra_key",
        tp_degree=1,
        intermediate=512,
        extra_key_mapping={"extra_bias": "model.layers.3.extra_bias"},
    )
    assert detect_bvt_checkpoint(d_extra, world_size=1) is not None
    with pytest.raises(ValueError, match="unexpected tensor keys"):
        detect_bvt_checkpoint(d_extra, world_size=2)

    d_h512 = _write_manifest_checkpoint(
        tmp_path / "h512", tp_degree=1, intermediate=512, w2_output_h512_fused=True
    )
    with pytest.raises(ValueError, match="w2_output_h512_fused"):
        detect_bvt_checkpoint(d_h512, world_size=2)


def test_apply_h128_mid_false_permits_64_aligned_split() -> None:
    """When apply_h128_mid=False, I_sub=192 (%64==0, %128!=0) splits bit-exactly."""
    num_experts = 2
    hidden_size = 256
    src_inter = 384
    src_shard, lut_u16, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[3, 5],
        w2_rates=[5, 6],
        seed=404,
    )
    with pytest.raises(ValueError, match="I_sub % 128 == 0"):
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=2,
            sub_idx=0,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=True,
        )
    x = torch.randn((3, hidden_size), dtype=torch.float32)
    y_ref = _moe_shard_forward_fp32(
        x,
        src_shard,
        expert_id=0,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        activation="silu",
        clamp_scale=0.0,
        apply_h128_in=True,
        apply_h128_mid=False,
        w1_lut_u16=lut_u16,
        w1_sign_xor_mode="hash_msb_d2",
    )
    y_sum = torch.zeros_like(y_ref)
    for sub_idx in range(2):
        sub = slice_bvt_n32k64_shard(
            src_shard,
            split_factor=2,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=False,
        )
        y_sum += _moe_shard_forward_fp32(
            x,
            sub,
            expert_id=0,
            hidden_size=hidden_size,
            intermediate=src_inter // 2,
            gated=True,
            activation="silu",
            clamp_scale=0.0,
            apply_h128_in=True,
            apply_h128_mid=False,
            w1_lut_u16=lut_u16,
            w1_sign_xor_mode="hash_msb_d2",
        )
    rel_err = float((y_sum - y_ref).abs().max().item()) / max(float(y_ref.abs().max().item()), 1e-6)
    assert rel_err < 1e-5


def test_byte_ledger_with_separate_w2_lut_and_online_split(tmp_path: Path) -> None:
    """Verify byte_ledger sizing accounts for un-divided w2_lut_bytes alongside w2_row_scales."""
    ledger = {
        "total_resident_bytes": 1_000_000,
        "w2_row_scales_bytes": 200_000,
        "metadata_bytes": 4_000,
        "lut_bytes": 8192,
        "w2_lut_bytes": 8192,
    }
    ckpt_dir = _write_manifest_checkpoint(
        tmp_path / "ledger_w2_lut",
        tp_degree=1,
        layers=(3, 4),
        num_experts=256,
        hidden_in=5120,
        intermediate=2304,
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w2_lut_meta={"tensor_name": "w2_codebook_lut_u16", "lut_entries": 4096, "num_luts": 1},
        byte_ledger=ledger,
    )
    src = detect_bvt_checkpoint(ckpt_dir, expected_layers=(3, 4), world_size=3)
    assert src is not None
    sharded_per_layer = 1_000_000 - 204_000
    replicated_per_layer = 204_000 + 8192 + 8192
    for ws in (1, 2, 3, 6):
        expected = 2 * ((sharded_per_layer + ws - 1) // ws + replicated_per_layer)
        assert estimate_bvt_rank_bytes(src, rank=ws - 1, world_size=ws) == expected


def test_runtime_supported_dual2_rates_fails_closed_on_missing_module(monkeypatch) -> None:
    """_runtime_supported_dual2_rates returns empty frozenset and _build_runtime_extra_kwargs fails closed."""
    from hyperflare_recipes.components import bvt_moe as bvt_moe_mod

    class _FakeRuntime:
        def __init__(self, *, w1_sign_xor_mode=None, w2_sign_xor_mode=None, w2_codebook_lut_u16=None):
            pass

    monkeypatch.setattr(bvt_moe_mod, "_runtime_supported_dual2_rates", lambda: frozenset())
    with pytest.raises(ValueError, match="delta=3"):
        bvt_moe_mod._build_runtime_extra_kwargs(
            _FakeRuntime,
            raw_meta={},
            eff_w1_mode="pair_msb_swap",
            eff_w2_mode="pair_msb_swap",
            w2_lut_u16=None,
            active_w1_rates={9},
            active_w2_rates={7},
        )


def test_load_bvt_pair8k_layer_emits_resolved_base_mode_when_top_level_sign_xor_null(
    tmp_path: Path, monkeypatch
) -> None:
    """When manifest sign_xor_mode is None and lut.sign_xor_mode is set, meta_str gets resolved base_mode."""
    hidden, inter, E = 256, 128, 2
    shard_tensors, _, _ = _build_synthetic_n32k64_shard(
        num_experts=E,
        hidden_size=hidden,
        intermediate=inter,
        gated=True,
        w1_rates=[5, 6],
        w2_rates=[5, 6],
        seed=41,
    )
    ckpt = _write_manifest_checkpoint(
        tmp_path / "null_sign_xor",
        tp_degree=1,
        layers=(3,),
        num_experts=E,
        hidden_in=hidden,
        intermediate=inter,
        sign_xor_mode="pair_msb_swap",
        real_shards={(3, 0): shard_tensors},
    )
    manifest_path = ckpt / "bvt_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sign_xor_mode"] = None
    manifest["shards"][0]["meta"]["sign_xor_mode"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    src = detect_bvt_checkpoint(ckpt, expected_layers=(3,), world_size=1)
    assert src is not None

    captured: list[dict[str, Any]] = []

    class _FakeBvtRuntime:
        persistent_tensors = ()

        def __init__(
            self,
            tensors,
            metadata,
            *,
            layer,
            tp_rank,
            world_size,
            device,
            topk,
            hidden,
            intermediate,
            gated,
            activation,
            swiglu_limit,
            w1_sign_xor_mode=None,
            w2_sign_xor_mode=None,
            w2_codebook_lut_u16=None,
        ):
            self.tensors = dict(tensors)
            self.metadata = dict(metadata)
            self.sidecar_manifest_sha256 = ""

    _install_fake_b12x_loader_modules(
        monkeypatch, _FakeBvtRuntime, captured, dual2_rate_ids=frozenset({8, 9, 10, 12})
    )
    load_bvt_pair8k_layer(
        src,
        layer=3,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        num_experts=E,
        top_k=2,
        hidden_size=hidden,
        local_intermediate_size=inter,
        global_intermediate_size=inter,
    )
    assert len(captured) == 1
    assert captured[0]["meta_str"]["sign_xor_mode"] == "pair_msb_swap"


def test_slice_bvt_n32k64_shard_split_factor_1_validates_w2_row_scales_and_contiguity() -> None:
    """split_factor=1 validates w2_row_scales shape and returns contiguous tensors."""
    E, hidden, inter = 2, 256, 128
    shard, _lut1, _lut2 = _build_synthetic_n32k64_shard(
        num_experts=E,
        hidden_size=hidden,
        intermediate=inter,
        gated=True,
        w1_rates=[5, 6],
        w2_rates=[5, 6],
        seed=53,
    )
    bad = dict(shard)
    bad["w2_row_scales"] = torch.ones((E, hidden // 2), dtype=torch.float16)
    with pytest.raises(ValueError, match="w2_row_scales shape"):
        slice_bvt_n32k64_shard(
            bad,
            split_factor=1,
            sub_idx=0,
            num_experts=E,
            hidden_size=hidden,
            src_intermediate=inter,
            gated=True,
        )

    non_contig = dict(shard)
    non_contig["w2_row_scales"] = shard["w2_row_scales"].t().contiguous().t()
    assert not non_contig["w2_row_scales"].is_contiguous()
    out = slice_bvt_n32k64_shard(
        non_contig,
        split_factor=1,
        sub_idx=0,
        num_experts=E,
        hidden_size=hidden,
        src_intermediate=inter,
        gated=True,
    )
    assert out["w2_row_scales"].is_contiguous()
    assert torch.equal(out["w2_row_scales"], shard["w2_row_scales"])
