# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity, roundtrip decode, and boundary checks for 1-bit native CSF scale packing."""

from __future__ import annotations

import numpy as np
import pytest

from hyperflare_recipes.components.megamoe_weights import (
    _pack_1bit_csf_native_matrix_numpy,
    pack_mxfp4_csf_native_numpy,
)


def _reference_pack_1bit_csf_native_matrix(scales_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct brute-force reference matching the canonical 1-bit CSF wire layout."""
    arr = np.ascontiguousarray(scales_u8, dtype=np.uint8)
    experts, shape_n, k32 = arr.shape
    k_tiles = k32 // 4
    n_tiles = shape_n // 128
    total_ntiles = experts * n_tiles
    hdr_off = 128 + k_tiles * 64
    inline_cap = 64
    pkt_bytes = hdr_off + 16 + inline_cap * 4
    pkts = np.zeros((total_ntiles, pkt_bytes), dtype=np.uint8)

    nt_chunks, kb_chunks, rec_chunks = [], [], []
    for e in range(experts):
        sub = arr[e]
        min_v = int(sub.min())
        max_v = int(sub.max())
        best_cov = np.full((shape_n,), -1, dtype=np.int32)
        best_base = np.zeros((shape_n,), dtype=np.uint8)
        for b in range(min_v, max_v + 1):
            if b < 255:
                cov = ((sub == np.uint8(b)) | (sub == np.uint8(b + 1))).sum(axis=-1, dtype=np.int32)
            else:
                cov = (sub == np.uint8(255)).sum(axis=-1, dtype=np.int32)
            better = cov > best_cov
            best_cov = np.where(better, cov, best_cov)
            best_base = np.where(better, np.uint8(b), best_base)

        base_col = best_base[:, None]
        is_base = sub == base_col
        is_plus1 = (base_col < np.uint8(255)) & (sub == (base_col + np.uint8(1)))
        sel_bit = is_plus1.astype(np.uint8)
        is_exc = ~(is_base | is_plus1)

        nt_start = e * n_tiles
        nt_stop = nt_start + n_tiles
        pkts[nt_start:nt_stop, :128] = (
            best_base.reshape(n_tiles, 4, 32).transpose(0, 2, 1).reshape(n_tiles, 128)
        )
        sel_kb = sel_bit.reshape(n_tiles, 4, 32, k_tiles, 4).astype(np.uint16)
        nibs = (
            sel_kb[..., 0]
            | (sel_kb[..., 1] << np.uint16(1))
            | (sel_kb[..., 2] << np.uint16(2))
            | (sel_kb[..., 3] << np.uint16(3))
        )
        bits16 = (
            nibs[:, 0]
            | (nibs[:, 1] << np.uint16(4))
            | (nibs[:, 2] << np.uint16(8))
            | (nibs[:, 3] << np.uint16(12))
        )
        pkts[nt_start:nt_stop, 128:hdr_off] = (
            np.ascontiguousarray(bits16.transpose(0, 2, 1)).view(np.uint8).reshape(n_tiles, k_tiles * 64)
        )
        exc_row, exc_col = np.nonzero(is_exc)
        if exc_row.size > 0:
            ntile = nt_start + (exc_row // 128)
            kb = exc_col // 4
            local = ((exc_row & 31) << 4) | (((exc_row & 127) >> 5) << 2) | (exc_col & 3)
            vals = sub[exc_row, exc_col].astype(np.uint32)
            rec = (kb.astype(np.uint32) << np.uint32(24)) | (vals << np.uint32(16)) | local.astype(np.uint32)
            nt_chunks.append(ntile)
            kb_chunks.append(kb)
            rec_chunks.append(rec)

    if not rec_chunks:
        return pkts, np.zeros(4, dtype=np.uint32)

    all_nt = np.concatenate(nt_chunks).astype(np.int64)
    all_kb = np.concatenate(kb_chunks).astype(np.int64)
    all_rec = np.concatenate(rec_chunks).astype(np.uint32)
    sort_key = all_nt * k_tiles + all_kb
    order = np.argsort(sort_key, kind="stable")
    all_nt = all_nt[order]
    all_rec = all_rec[order]
    sort_key = sort_key[order]

    nt_counts = np.bincount(all_nt, minlength=total_ntiles)
    nt_starts = np.empty(total_ntiles + 1, dtype=np.int64)
    nt_starts[0] = 0
    np.cumsum(nt_counts, out=nt_starts[1:])

    tile_kb_counts = np.bincount(sort_key, minlength=total_ntiles * k_tiles)
    nz = (tile_kb_counts.reshape(total_ntiles, k_tiles) > 0).astype(np.uint64)
    exc_mask = (nz << np.arange(k_tiles, dtype=np.uint64)).sum(axis=-1, dtype=np.uint64)

    ovf_chunks = []
    ovf_cursor = 0
    ovf_offs = np.zeros(total_ntiles, dtype=np.uint32)
    inline_view = pkts[:, hdr_off + 16 : pkt_bytes].view(np.uint32)
    for nt in np.flatnonzero(nt_counts):
        s = int(nt_starts[nt])
        c = int(nt_counts[nt])
        n_in = min(c, inline_cap)
        inline_view[nt, :n_in] = all_rec[s : s + n_in]
        if c > inline_cap:
            ovf_offs[nt] = ovf_cursor
            rem = all_rec[s + inline_cap : s + c]
            pad = (-rem.size) & 3
            if pad:
                rem = np.pad(rem, (0, pad), mode="constant")
            ovf_chunks.append(rem)
            ovf_cursor += int(rem.size)

    hdr_view = pkts[:, hdr_off : hdr_off + 16].view(np.uint32)
    hdr_view[:, 0] = (exc_mask & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hdr_view[:, 1] = (exc_mask >> np.uint64(32)).astype(np.uint32)
    hdr_view[:, 2] = nt_counts.astype(np.uint32)
    hdr_view[:, 3] = ovf_offs

    overflow = (
        np.ascontiguousarray(np.concatenate(ovf_chunks), dtype=np.uint32)
        if ovf_chunks
        else np.zeros(4, dtype=np.uint32)
    )
    return pkts, overflow


def _decode_1bit_csf_packets(
    pkts: np.ndarray, overflow: np.ndarray, *, experts: int, shape_n: int, k32: int
) -> np.ndarray:
    """Decode packed 1-bit CSF packets + overflow back to [E, N, K // 32] uint8 scales."""
    n_tiles = shape_n // 128
    k_tiles = k32 // 4
    hdr_off = 128 + k_tiles * 64
    out = np.zeros((experts, shape_n, k32), dtype=np.uint8)
    for e in range(experts):
        for nb in range(n_tiles):
            nt = e * n_tiles + nb
            pkt = pkts[nt]
            bases = pkt[:128].reshape(32, 4).transpose(1, 0).reshape(128)
            bits_u16 = pkt[128:hdr_off].view(np.uint16).reshape(k_tiles, 32)
            hdr = pkt[hdr_off : hdr_off + 16].view(np.uint32)
            mask64 = int(hdr[0]) | (int(hdr[1]) << 32)
            exc_cnt = int(hdr[2])
            ovf_off = int(hdr[3])
            inline_exc = pkt[hdr_off + 16 : hdr_off + 16 + 64 * 4].view(np.uint32)

            for kb in range(k_tiles):
                for lane in range(32):
                    b16 = int(bits_u16[kb, lane])
                    for grp in range(4):
                        row = nb * 128 + grp * 32 + lane
                        base = int(bases[grp * 32 + lane])
                        nib = (b16 >> (grp * 4)) & 0xF
                        for c in range(4):
                            out[e, row, kb * 4 + c] = base + ((nib >> c) & 1)

            seen_kbs = 0
            for idx in range(exc_cnt):
                rec = int(inline_exc[idx]) if idx < 64 else int(overflow[ovf_off + (idx - 64)])
                kb = (rec >> 24) & 0xFF
                val = (rec >> 16) & 0xFF
                local = rec & 0x3FF
                lane = (local >> 4) & 31
                grp = (local >> 2) & 3
                sub_c = local & 3
                out[e, nb * 128 + grp * 32 + lane, kb * 4 + sub_c] = val
                seen_kbs |= 1 << kb
            assert seen_kbs == mask64
    return out


def _edge_case_matrices() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(2026)
    ties_high = np.concatenate(
        [np.full((1, 64, 16), 10, dtype=np.uint8), np.full((1, 64, 16), 20, dtype=np.uint8)],
        axis=1,
    )
    ties_255 = np.concatenate(
        [np.full((1, 64, 16), 250, dtype=np.uint8), np.full((1, 64, 16), 255, dtype=np.uint8)],
        axis=1,
    )
    realistic_base = rng.integers(118, 126, size=(4, 256, 1), dtype=np.uint8)
    realistic_delta = rng.choice([0, 1, 2, 255], size=(4, 256, 32), p=[0.48, 0.48, 0.02, 0.02]).astype(np.uint8)
    realistic = (realistic_base + realistic_delta).astype(np.uint8)
    realistic[:, 0, 0] = 60
    realistic[:, 1, 0] = 190
    return [
        ("const_0", np.zeros((2, 128, 16), dtype=np.uint8)),
        ("const_255", np.full((2, 128, 16), 255, dtype=np.uint8)),
        ("const_127", np.full((2, 128, 16), 127, dtype=np.uint8)),
        ("two_vals_254_255", rng.choice([254, 255], size=(2, 128, 32)).astype(np.uint8)),
        ("only_0_and_255", rng.choice([0, 255], size=(2, 128, 32)).astype(np.uint8)),
        ("full_span_0_255_overflow", rng.integers(0, 256, size=(2, 128, 32), dtype=np.uint8)),
        ("ties_high_rows", ties_high),
        ("ties_255_row", ties_255),
        ("max_k_tiles_64", rng.integers(100, 140, size=(2, 128, 256), dtype=np.uint8)),
        ("realistic_with_outliers", realistic),
    ]


_EDGE_CASES = _edge_case_matrices()


@pytest.mark.parametrize(
    ("case_name", "scales"),
    _EDGE_CASES,
    ids=[name for name, _ in _EDGE_CASES],
)
def test_pack_1bit_csf_native_matrix_bit_exact_and_roundtrips(case_name, scales):
    del case_name
    pkts, ovf = _pack_1bit_csf_native_matrix_numpy(scales)
    ref_pkts, ref_ovf = _reference_pack_1bit_csf_native_matrix(scales)
    assert np.array_equal(pkts, ref_pkts)
    assert np.array_equal(ovf, ref_ovf)
    assert pkts.shape[1] % 16 == 0
    assert ovf.size % 4 == 0

    decoded = _decode_1bit_csf_packets(
        pkts, ovf, experts=scales.shape[0], shape_n=scales.shape[1], k32=scales.shape[2]
    )
    assert np.array_equal(decoded, scales)


@pytest.mark.parametrize("gated", [False, True])
def test_pack_mxfp4_csf_native_numpy_roundtrip_and_validation(gated):
    rng = np.random.default_rng(99 + int(gated))
    experts, hidden, inter = 2, 256, 128
    l1_n = 2 * inter if gated else inter
    l1 = rng.integers(115, 130, size=(experts, l1_n, hidden // 32), dtype=np.uint8)
    l2 = rng.integers(115, 130, size=(experts, hidden, inter // 32), dtype=np.uint8)

    l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_native_numpy(
        l1, l2, hidden_size=hidden, intermediate_size=inter, gated=gated
    )
    assert np.array_equal(
        _decode_1bit_csf_packets(l1_pkt, l1_ovf, experts=experts, shape_n=l1_n, k32=hidden // 32), l1
    )
    assert np.array_equal(
        _decode_1bit_csf_packets(l2_pkt, l2_ovf, experts=experts, shape_n=hidden, k32=inter // 32), l2
    )

    with pytest.raises(ValueError, match="3D"):
        _pack_1bit_csf_native_matrix_numpy(l1[0])
    with pytest.raises(ValueError, match="128-aligned"):
        _pack_1bit_csf_native_matrix_numpy(np.zeros((1, 64, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="K/128 <= 64"):
        _pack_1bit_csf_native_matrix_numpy(np.zeros((1, 128, 260), dtype=np.uint8))
