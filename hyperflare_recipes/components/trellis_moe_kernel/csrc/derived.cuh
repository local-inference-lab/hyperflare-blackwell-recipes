// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode.cuh"
#include "derived_launch.cuh"

namespace trellis {
template <class T> struct Derived {
    const u8 *data;
    u32 count;
    FI Derived(const u8 *p, i64 bytes) : data(p) {
        if (bytes < T::entries)
            __trap();
        const i64 n = *reinterpret_cast<const i64 *>(p);
        if (n < 0 || n > (bytes - T::entries) / 2 || n > T::size * T::cols)
            __trap();
        count = u32(n);
    }
    FI u32 boundary(int section, int g) const {
        const u32 base = reinterpret_cast<const u32 *>(data + T::dpage)[section * T::pages + g / 32];
        const u32 off = reinterpret_cast<const u16 *>(data + T::doff)[section * T::pre + g + g / 32];
        if (base > count || off > count - base)
            __trap();
        return base + off;
    }
    FI u32 row(int section, int r) const {
        return reinterpret_cast<const u16 *>(data + 1024)[section * T::rows + r];
    }
    FI u32 entry(u32 i) const { return reinterpret_cast<const u16 *>(data + T::entries)[i]; }
    // The dictionary holds residual bytes modulo 256. A residual of -1
    // predicts a zero scale when the magnitude bit is set.
    FI u32 residual(u32 entry) const { return data[16 + (entry >> 9)]; }
};

// One warp owns 32 outputs. Four lanes of each group need sums for the
// four sets of eight outputs. A matrix of ones selects the first or second
// 16-row tile; the low lane bit selects one of its two accumulator rows.
template <int R> FI float magnitude(const u32 (&b)[2][2][2], int lane) {
    float sum[4] = {};
    constexpr u32 mask = R == 3 ? 0x7f7f7f7fu : 0x1c1c1c1cu;
    cfor<2>([&]<int h>() {
        u32 one = (lane >> 4) == h ? 0x38383838u : 0;
        mmaw<R == 3, 0, 0, 0>(sum, b[h][0][0] & mask, b[h][1][0] & mask, b[h][0][1] & mask, b[h][1][1] & mask,
                              one, one, 0x7f7f7f7fu, 0x7f7f7f7fu);
    });
    return lane & 1 ? sum[2] : sum[0];
}

template <int KS, class T>
FI float residual_words(const Derived<T> &cs, int section, int c, int k0, u32 (*sh)[4], u32 lane, u32 *out) {
    const int first = (c / 4) * T::cg + k0;
    const int row = 32 * c + 8 * (lane & 3) + (lane >> 2);
    const u32 bt = cs.row(section, row);
    const u32 idx = cs.boundary(section, first + min(int(lane), KS));
    u32 bound[KS + 1];
    cfor<KS + 1>([&]<int k>() { bound[k] = __shfl_sync(0xffffffff, idx, k); });
    cfor<KS>([&]<int k>() {
        if (bound[k + 1] < bound[k])
            __trap();
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    });
    const u32 fill = (bt & 255u) * 0x01010101u;
    *reinterpret_cast<uint4 *>(sh[lane]) = make_uint4(fill, fill, fill, fill);
    __syncwarp();
#else
        sh[lane][k] = (bt & 255) * 0x01010101u;
    });
    __syncwarp();
#endif
    for (u32 i = bound[0] + lane; i < bound[KS]; i += 32) {
        const u32 e = cs.entry(i), d = ((e & 511) >> 2) - 32 * (c & 3);
        if (d < 32) {
            int k = 0;
            cfor<KS - 1>([&]<int j>() { k += i >= bound[j + 1]; });
            reinterpret_cast<u8 *>(&sh[4 * (d & 7) + (d >> 3)][k])[e & 3] = cs.residual(e);
        }
    }
    __syncwarp();
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    const uint4 r = *reinterpret_cast<const uint4 *>(sh[lane]);
    if constexpr (KS > 0) out[0] = r.x;
    if constexpr (KS > 1) out[1] = r.y;
    if constexpr (KS > 2) out[2] = r.z;
    if constexpr (KS > 3) out[3] = r.w;
#else
    cfor<KS>([&]<int k>() { out[k] = sh[lane][k]; });
#endif
    return float(bt >> 8) * 0.5f;
}
} // namespace trellis
