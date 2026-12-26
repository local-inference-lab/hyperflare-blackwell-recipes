// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace trellis {
typedef uint32_t u32;
typedef int32_t i32;
typedef uint64_t u64;
typedef int64_t i64;
typedef uint8_t u8;
typedef uint16_t u16;
typedef int16_t i16;
#define FI __device__ __forceinline__
template <int N, int I = 0, class F> FI void cfor(F &&f) {
    if constexpr (I < N) {
        f.template operator()<I>();
        cfor<N, I + 1>(f);
    }
}
template <int R> constexpr int TWR = R == 0 ? 16 : R == 1 ? 20 : R == 2 ? 24 : 32; // words per tile
template <int R> constexpr int NW = R == 0 ? 2 : 3; // words a lane reads per 16 weights
template <int R> constexpr int BITS16 = R == 0 ? 32 : R == 1 ? 40 : R == 2 ? 48 : 64;

FI u32 zlo(u32 a) {
    u32 r;
    asm("min.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x0000ffffu));
    return r;
} // low half, zero extended; runs on either pipe
FI u32 zmid(u32 a) {
    u32 r;
    asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(a));
    return r;
} // bytes 1 and 2, zero extended
FI u32 fun(u32 hi, u32 lo, u32 s) {
    u32 r;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s));
    return r;
} // low word of (hi:lo) >> s, s < 32
FI u32 law(u32 s) {
    u32 w = s * 0xCBAC1FEDu, r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(r) : "r"(w), "r"(0x8FFF8FFFu), "r"(0x3B603B60u));
    return r;
}
// Trellis decode of 16 neighbouring weights of one 16 x 16 tile per lane, and the matrix instruction, shared
// by both expert kernels. Lane l of a warp: q = l >> 2 output row inside a block of 8, r = l & 3. Tile r >> 1
// of the pair (k16 = 2b, 2b + 1), windows 2 (r & 1) and 2 (r & 1) + 1 of quad q, that is the group i = 2 q +
// (r & 1) of 16 consecutive weights: the first 4 of each window belong to row q, the other 4 to row q + 8.
struct Lc {
    int oa, ob;
    u32 s0, s1;
    bool early;
}; // word offsets of a lane inside a tile, shifts
template <int R> FI Lc lane_const(int lane) {
    const int i = 2 * (lane >> 2) + (lane & 1);
    Lc c;
    const int bit = BITS16<R> * i;
    c.ob = bit >> 5;
    c.oa = c.ob ? c.ob - 1 : TWR<R> - 1;
    c.s0 = c.s1 = 0;
    c.early = false;
    if constexpr (R == 1) {
        const int m = i & 3;
        c.s0 = 24 - 8 * m;
        c.early = m < 2;
        c.s1 = m < 2 ? 12 - 8 * m : 44 - 8 * m;
    }
    if constexpr (R == 2) {
        c.s0 = (i & 1) ? 0 : 16;
        c.s1 = c.s0 + 18;
    }
    return c;
}
template <int R> struct Raw {
    u32 w[NW<R>];
};
#if FLARE_TRELLIS_INTERMEDIATE == 2304
template <int R> constexpr int NW_PF = R == 0 ? 1 : R == 3 ? 2 : 3;
template <int R> struct PrefetchRaw {
    u32 w[NW_PF<R>];
};
template <int R> FI void expand_raw(const PrefetchRaw<R> &src_raw, u32 lane, Raw<R> &dst) {
    if constexpr (R == 0) {
        const u32 src = (lane & 1u) ? (lane - 1u) : ((lane - 3u) & 31u);
        dst.w[0] = __shfl_sync(0xffffffffu, src_raw.w[0], src);
        dst.w[1] = src_raw.w[0];
    } else if constexpr (R == 3) {
        const u32 src = (lane & 1u) ? (lane - 1u) : ((lane - 3u) & 31u);
        dst.w[0] = __shfl_sync(0xffffffffu, src_raw.w[1], src);
        dst.w[1] = src_raw.w[0];
        dst.w[2] = src_raw.w[1];
    } else {
        dst.w[0] = src_raw.w[0];
        dst.w[1] = src_raw.w[1];
        dst.w[2] = src_raw.w[2];
    }
}
#endif
// sums of two states' halves with a constant added to the bits of both
template <u32 A> FI u32 sum2c(u32 wa, u32 wb) {
    u32 r;
    asm("{ .reg .b16 l, h; .reg .b32 d, u, v; mov.b32 {l, h}, %1; mov.b32 d, {h, h}; fma.rn.f16x2 u, d, %3, "
        "%1; mov.b32 {l, h}, %2; mov.b32 d, {l, l}; fma.rn.f16x2 v, d, %4, %2; add.u32 u, u, v; add.u32 %0, "
        "u, %5; }"
        : "=r"(r)
        : "r"(wa), "r"(wb), "r"(0xbc003c00u), "r"(0x3c00bc00u), "n"(A));
    return r;
}
// The factor before the conversion is 1.39993: 1.25 and 2.5 must fall just below a border, 0.89307 just above
// one, which no single multiplication does. With 3 units of the last place taken off the sum one does; the
// doubling keeps a sum of zero harmless.
FI u32 e2m1s(u32 h0, u32 h1, u32 h2, u32 h3) {
    u32 r;
    asm("{ .reg .b8 q0, q1, q2, q3; .reg .b32 g; fma.rn.f16x2 g, %1, %5, %1; cvt.rn.satfinite.e2m1x2.f16x2 "
        "q0, g; fma.rn.f16x2 g, %2, %5, %2; cvt.rn.satfinite.e2m1x2.f16x2 q1, g; "
        "fma.rn.f16x2 g, %3, %5, %3; cvt.rn.satfinite.e2m1x2.f16x2 q2, g; fma.rn.f16x2 g, %4, %5, %4; "
        "cvt.rn.satfinite.e2m1x2.f16x2 q3, g; mov.b32 %0, {q0, q1, q2, q3}; }"
        : "=r"(r)
        : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(0xb4c7b4c7u));
    return r;
}
FI u32 e4m3s(u32 h0, u32 h1) {
    u32 r;
    asm("{ .reg .b16 e0, e1; cvt.rn.satfinite.e4m3x2.f16x2 e0, %1; cvt.rn.satfinite.e4m3x2.f16x2 e1, %2; "
        "mov.b32 %0, {e0, e1}; }"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
}
constexpr u32 SC2 = 0x03fd03fdu, SC4 = 0x04000400u;
// b[g][h]: register h (k 0..15 / 16..31 of the instruction) for output rows q + 8 g
template <int R> FI void decode16s(const Raw<R> &v, const Lc &c, u32 (&b)[2][2]) {
    u32 s[16];
    if constexpr (R == 0) {
        const u32 w[2] = {fun(v.w[0], v.w[1], 16), v.w[1]};
        cfor<2>([&]<int j>() {
            cfor<4>([&]<int m>() {
                const u32 y = w[j] >> (2 * m);
                s[8 * j + 7 - m] = zlo(y);
                s[8 * j + 3 - m] = zmid(y);
            });
        });
    }
    if constexpr (R == 1) {
        const u32 w1 = fun(v.w[1], v.w[2], c.s0),
                  w0 = fun(c.early ? v.w[0] : v.w[1], c.early ? v.w[1] : v.w[2], c.s1);
        cfor<8>([&]<int p>() {
            const u32 st = zlo((p < 4 ? w0 : w1) >> (5 * (3 - (p & 3))));
            s[2 * p] = st;
            s[2 * p + 1] = zlo(st * 1664525u + 1013904223u);
        });
    }
    if constexpr (R == 2) {
        const u32 w2 = fun(v.w[1], v.w[2], c.s0), w1 = (u32)((((u64)v.w[1] << 32) | v.w[2]) >> c.s1),
                  w0 = fun(v.w[0], v.w[1], c.s0 + 1);
        cfor<16>([&]<int t>() {
            constexpr int k = 15 - t;
            s[t] = zlo(k < 6 ? w2 >> (3 * k) : k < 11 ? w1 >> (3 * (k - 6)) : w0 >> (3 * (k - 11)));
        });
    }
    if constexpr (R == 3) {
        const u32 w[4] = {fun(v.w[0], v.w[1], 16), v.w[1], fun(v.w[1], v.w[2], 16), v.w[2]};
        cfor<4>([&]<int j>() {
            cfor<2>([&]<int m>() {
                const u32 y = w[j] >> (4 * m);
                s[4 * j + 3 - m] = zlo(y);
                s[4 * j + 1 - m] = zmid(y);
            });
        });
    }
    u32 x[16];
    cfor<16>([&]<int t>() { x[t] = law(s[t]); });
    cfor<2>([&]<int h>() {
        const u32 *y = x + 8 * h;
        if constexpr (R == 3) {
            b[0][h] = e4m3s(sum2c<SC4>(y[0], y[1]), sum2c<SC4>(y[2], y[3]));
            b[1][h] = e4m3s(sum2c<SC4>(y[4], y[5]), sum2c<SC4>(y[6], y[7]));
        } else {
            const u32 p = e2m1s(sum2c<SC2>(y[0], y[4]), sum2c<SC2>(y[1], y[5]), sum2c<SC2>(y[2], y[6]),
                                sum2c<SC2>(y[3], y[7]));
            b[0][h] = (p << 2) & 0x3c3c3c3cu;
            b[1][h] = (p >> 2) & 0x3c3c3c3cu;
        }
    });
}

// The read-only projection stream has little reuse outside this group of tokens.
FI u64 evict_first() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
#if FLARE_TRELLIS_INTERMEDIATE == 2304
FI void acquire_compiler_fence() {
    asm volatile("" ::: "memory");
}
#endif
template <bool Arriving> FI u32 lgw(const u32 *p, u64 pol) {
    u32 r;
    // A command can complete while the kernel runs. Do not use the
    // noncoherent read-only path for memory written during this launch.
    if constexpr (Arriving)
        asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol) : "memory");
    else
        asm volatile("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    return r;
}
// Coherent pipelined weight load with compile-time byte offset. Callers must
// establish an acquire edge (plus acquire_compiler_fence) before issuing loads
// for a newly arrived expert.
template <bool Arriving, int OFF> FI u32 lgw_off(const u32 *p, u64 pol) {
    u32 r;
    if constexpr (Arriving)
        asm volatile("ld.global.L2::cache_hint.b32 %0, [%1+%3], %2;" : "=r"(r) : "l"(p), "l"(pol), "n"(OFF));
    else
        asm volatile("ld.global.nc.L2::cache_hint.b32 %0, [%1+%3], %2;" : "=r"(r) : "l"(p), "l"(pol), "n"(OFF));
    return r;
}
// Coherent L1-bypassing streaming weight loads for rates whose 16x16 tiles are
// covered without per-lane duplication via warp shuffle at consume time.
template <bool Arriving, int OFF> FI u32 lgw_off_l1no(const u32 *p, u64 pol) {
    u32 r;
    if constexpr (Arriving)
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1+%3], %2;"
                     : "=r"(r)
                     : "l"(p), "l"(pol), "n"(OFF));
    else
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1+%3], %2;"
                     : "=r"(r)
                     : "l"(p), "l"(pol), "n"(OFF));
    return r;
}
template <bool Arriving, int OFF> FI uint2 lgw_off_v2_l1no(const u32 *p, u64 pol) {
    u32 r0, r1;
    if constexpr (Arriving)
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [%2+%4], %3;"
                     : "=r"(r0), "=r"(r1)
                     : "l"(p), "l"(pol), "n"(OFF));
    else
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [%2+%4], %3;"
                     : "=r"(r0), "=r"(r1)
                     : "l"(p), "l"(pol), "n"(OFF));
    return make_uint2(r0, r1);
}
template <int OFF> FI u32 lgx_off(const u32 *p) {
    u32 r;
    asm volatile("ld.global.b32 %0, [%1+%2];" : "=r"(r) : "l"(p), "n"(OFF));
#endif
    return r;
}
// c += weights (16 outputs) x inputs (4 rows x 2 planes); BID: scale byte = block of 32 inputs, H: which 16
// of the 32 outputs, SET: rows 0..3 or 4..7
template <bool E4, int BID, int H, int SET>
FI void mmaw(float *c, u32 a0, u32 a1, u32 a2, u32 a3, u32 x0, u32 x1, u32 sw, u32 sx) {
    if constexpr (E4)
        asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32."
            "ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%13}, %11, {%12,%14};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x0), "r"(x1), "r"(sw), "r"(sx), "n"(BID), "n"(H),
              "n"(SET));
    else
        asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32."
            "ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%13}, %11, {%12,%14};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x0), "r"(x1), "r"(sw), "r"(sx), "n"(BID), "n"(H),
              "n"(SET));
}

// compact block scales: one base byte per output row, one bit per row and block of 32 inputs, and a list of
// exceptions per 128 rows x 4 blocks
struct Csf {
    const u8 *base, *code, *val;
    const u32 *page;
    const u16 *off, *pos;
    u32 count;
};
#define al16(x) (((i64)(x) + 15) & ~15ll)
template <int ROWS, int COLS, int L> FI Csf csf(const u8 *p, i64 bytes) {
    constexpr i64 cg = COLS / 4, rg = ROWS / 128, G = cg * rg, pages = (G + 31) / 32, pre = G + pages,
                  code = al16(1024 + (i64)L * ROWS), page = al16(code + (i64)L * ROWS * COLS / 8),
                  off = al16(page + (i64)L * pages * 4), pos = al16(off + (i64)L * pre * 2);
    const i64 val = *reinterpret_cast<const i64 *>(p);
    if (val < pos || val > bytes || (val - pos) % 2 || (val - pos) / 2 > bytes - val)
        __trap();
    Csf c;
    c.base = p + 1024;
    c.code = p + code;
    c.page = (const u32 *)(p + page);
    c.off = (const u16 *)(p + off);
    c.pos = (const u16 *)(p + pos);
    c.val = p + val;
    c.count = (val - pos) / 2;
    return c;
}

// Lane 4*q+i owns output 8*i+q in this warp. A K128 slice uses four scale
// bytes there. A three-slice task can cross a page; use the absolute
// exception index for each boundary, including the closing sentinel.
template <int ROWS, int COLS, int KS>
FI void scale_words(const Csf &cs, int L, int c, int k0, u32 (*sh)[4], u32 lane, u32 *out) {
    constexpr int cg = COLS / 4, groups = ROWS / 128 * cg, pages = (groups + 31) / 32, pre = groups + pages;
    static_assert((groups == 720 || groups == 360) && groups % 32 != 0);
    const int rgi = c >> 2, i32_ = c & 3, n = 32 * i32_ + 8 * (lane & 3) + (lane >> 2), g0 = rgi * cg + k0;
    const u32 b = cs.base[(i64)L * ROWS + rgi * 128 + n] * 0x01010101u;
    const u8 *cd = cs.code + (i64)L * (ROWS * COLS / 8) + g0 * 64 + (n >> 1);
    const u32 sf = 4 * (n & 1);

    const int g = g0 + min(int(lane), KS), page = g / 32;
    const u32 base = cs.page[L * pages + page], idx = base + cs.off[L * pre + g + page];
    if (idx < base || idx > cs.count)
        __trap();
    u32 bound[KS + 1];
    cfor<KS + 1>([&]<int k>() { bound[k] = __shfl_sync(0xffffffff, idx, k); });
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    uint4 init = make_uint4(0, 0, 0, 0);
    cfor<KS>([&]<int k>() {
        if (bound[k + 1] < bound[k])
            __trap();
        u32 bits = (cd[64 * k] >> sf) & 15u;
        u32 val = b + ((bits * 0x204081u) & 0x01010101u);
        if constexpr (k == 0) init.x = val;
        if constexpr (k == 1) init.y = val;
        if constexpr (k == 2) init.z = val;
        if constexpr (k == 3) init.w = val;
    });
    *reinterpret_cast<uint4 *>(sh[lane]) = init;
    __syncwarp();
    for (u32 j = bound[0] + lane; j < bound[KS]; j += 32) {
        u32 pos = cs.pos[j], d = (pos >> 2) - 32 * i32_;
        if (d < 32) {
            int slice = 0;
            cfor<KS - 1>([&]<int k>() { slice += j >= bound[k + 1]; });
            reinterpret_cast<u8 *>(&sh[4 * (d & 7) + (d >> 3)][slice])[pos & 3] = cs.val[j];
        }
    }
    __syncwarp();
    const uint4 r = *reinterpret_cast<const uint4 *>(sh[lane]);
    if constexpr (KS > 0) out[0] = r.x;
    if constexpr (KS > 1) out[1] = r.y;
    if constexpr (KS > 2) out[2] = r.z;
    if constexpr (KS > 3) out[3] = r.w;
#else
    cfor<KS>([&]<int k>() {
        if (bound[k + 1] < bound[k])
            __trap();
        u32 bits = (cd[64 * k] >> sf) & 15u;
        sh[lane][k] = b + ((bits * 0x204081u) & 0x01010101u);
    });
    __syncwarp();
    for (u32 j = bound[0] + lane; j < bound[KS]; j += 32) {
        u32 pos = cs.pos[j], d = (pos >> 2) - 32 * i32_;
        if (d < 32) {
            int slice = 0;
            cfor<KS - 1>([&]<int k>() { slice += j >= bound[k + 1]; });
            reinterpret_cast<u8 *>(&sh[4 * (d & 7) + (d >> 3)][slice])[pos & 3] = cs.val[j];
        }
    }
    __syncwarp();
    cfor<KS>([&]<int k>() { out[k] = sh[lane][k]; });
#endif
}
#undef al16
} // namespace trellis
