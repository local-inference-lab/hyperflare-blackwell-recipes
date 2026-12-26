// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// Decoder and projection, bounded exception reads, and the encoder,
// validation, tensor bindings and tests.
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <optional>
#include <torch/library.h>
#include <type_traits>

namespace {
// Each vocabulary row has 5120 byte deltas, 320 exclusive counts and
// up to 160 verbatim BF16 exceptions. Difference 255 selects an exception.
// A matching NVFP4 draft supplies the signs and predicts the magnitudes.
// Interpret each scale byte as a table index, including exponent 0 and 15.
namespace hres {

typedef uint32_t u32;
constexpr int V = 129280, K = 5120, P = 320, ROW = 5760, OC = 5120, OE = 5440, NE = 160;
struct alignas(16) Tab {
    u32 t[128][4];
}; // per scale byte: low bytes of T[0..3], of T[4..7], high bytes of T[0..3], of T[4..7] (2 KB of shared
   // memory)
struct HeadRes {
    const uint8_t *r, *c, *s;
    const Tab *t;
};
__device__ __forceinline__ u32 f2u(float f) { return __float_as_uint(f); }
__device__ __forceinline__ u32
edge(int mant, int m, float g) { // T[m] for a scale with exponent field 0 read as a normal number
    const float b = m <= 1   ? .25f
                    : m == 2 ? .75f
                    : m == 3 ? 1.25f
                    : m == 4 ? 1.75f
                    : m == 5 ? 2.5f
                    : m == 6 ? 3.5f
                             : 5.f;
    const float s = (1.f + mant * .125f) * 0.0078125f * g;
    const u32 u = f2u(b * s);
    const u32 e = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return m ? e - 2 : e - 252;
}
__device__ __forceinline__ uint64_t scale_at(int token, int p) {
    return (uint64_t)(token >> 7) * 40960 + (p >> 2) * 512 + (token & 31) * 16 + ((token >> 5) & 3) * 4 +
           (p & 3);
}

__device__ __forceinline__ void tab(Tab &q, float g, int t, int n) {
    for (int x = t; x < 512; x += n) {
        const int a = x >> 2, i = x & 3;
        u32 v = 0;
        for (int j = 0; j < 4; j++)
            v |= (((edge(a & 7, (i & 1) * 4 + j, g) + (a >> 3) * 128) >> (i & 2 ? 8 : 0)) & 255) << (8 * j);
        q.t[a][i] = v;
    }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
    u32 r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint4 ldtab(const Tab *t, u32 sb) {
    uint4 r;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"((u32)__cvta_generic_to_shared(t) + sb * 16));
    return r;
}
// four weights: d = their 4 bytes, c = their codes in bits 0..15 (the rest is ignored). a = weights 0 and 2,
// b = weights 1 and 3 (bf16, low half first)
__device__ __forceinline__ void four(u32 d, u32 c, const uint4 &t, u32 &a, u32 &b) {
    const u32 s = c & 0x7777u, l = prmt(t.x, t.y, s), h = prmt(t.z, t.w, s), q = prmt(c, c, 0x1100u);
    a = prmt(l, h, 0x6240u) + (d & 0x00ff00ffu);
    b = prmt(l, h, 0x7351u) + prmt(d, 0, 0x4341u);
    a |= (q << 4) & 0x80008000u;
    b |= q & 0x80008000u;
}
__device__ __forceinline__ u32 flags(u32 d) {
    return ((d & 0x7f7f7f7fu) + 0x01010101u) & d & 0x80808080u;
} // bit 7 of every byte that is 255
__device__ __forceinline__ void put(u32 z, u32 e, u32 &a, u32 &b) {
    const u32 m = prmt(z, z, 0xaa88u), n = prmt(z, z, 0xbb99u);
    a = (a & ~m) | (e & m);
    b = (b & ~n) | (e & n);
} // exception e (in both halves) into all flagged places; the loop takes the lowest flag away and goes on
  // with the next exception
// The 16 weights of one piece as they lie in the plain matrix: 8 words with two bf16 each, even weight in the
// low half
__device__ __forceinline__ void hrow16(const HeadRes &h, u32 token, int piece, u32 w[8]) {
    const uint8_t *r = h.r + (uint64_t)token * ROW;
    const uint4 d = *(const uint4 *)(r + piece * 16);
    const uint2 c = *(const uint2 *)(h.c + (uint64_t)token * 2560 + piece * 8);
    const u32 sb = h.s[scale_at(token, piece)] & 127;
    const uint4 t = ldtab(h.t, sb);
    const u32 dd[4] = {d.x, d.y, d.z, d.w}, cc[2] = {c.x, c.y};
    int e = -1;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        u32 a, b;
        four(dd[q], q & 1 ? cc[q >> 1] >> 16 : cc[q >> 1], t, a, b);
        u32 z = flags(dd[q]);
        if (z) {
            if (e < 0)
                e = r[OC + piece];
            do {
                const u32 x = ((const uint16_t *)(r + OE))[min(e++, NE - 1)] * 0x10001u;
                put(z, x, a, b);
                z &= z - 1;
            } while (z);
        }
        w[2 * q] = prmt(a, b, 0x5410u);
        w[2 * q + 1] = prmt(a, b, 0x7632u);
    }
}

} // namespace hres

// One block per SM. Each warp decodes 512 weights of eight tokens and
// sums its part of all 16 dot products. Adjacent token pairs spaced by
// 32 share the physical scale sectors. The activation fragments carry
// the same even/odd permutation as the reconstructed weights.
// Clamp every exception read to its own row, even without a sentinel:
// the branchless read may otherwise advance past a full list.
namespace hf {

using hres::u32;
constexpr int V = hres::V, ROW = hres::ROW, SharedFragments = 11,
              ProjectTailExceptions = 128, ProjectTailBytes = 320 + 2 * ProjectTailExceptions;
typedef unsigned long long u64;
__device__ __forceinline__ float add_(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ u64 pol() {
    u64 r;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r));
    return r;
}
__device__ __forceinline__ uint4 ld4(const uint8_t *p, u64 c) {
    uint4 r;
    asm("ld.global.nc.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(c));
    return r;
}
__device__ __forceinline__ uint4 ld4_na(const uint8_t *p, u64 c) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(c));
    return r;
}
__device__ __forceinline__ void ld8_na(const uint8_t *p, u64 c, uint4 &a, uint4 &b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    (void)c;
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(p));
#else
    a = ld4_na(p, c);
    b = ld4_na(p + 16, c);
#endif
}
__device__ __forceinline__ u32 ld1(const uint8_t *p, u64 c) {
    u32 r;
    asm("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(c));
    return r;
}
__device__ __forceinline__ u32 ld1_na(const uint8_t *p, u64 c) {
    u32 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(c));
    return r;
}
__device__ __forceinline__ u32 ldg_u16(const uint8_t *p) {
    u32 r;
    asm("ld.global.nc.u16 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 lx4(const uint8_t *p) {
    uint4 r;
    asm("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ u32 lds8(u32 a) {
    u32 r;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ u32 lds16(u32 a) {
    u32 r;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ void fix(u32 z, u32 &e, u32 last, u32 &a, u32 &b) {
    u32 x = lds16(min(e, last));
    hres::put(z, hres::prmt(x, x, 0x1010u), a, b);
    u32 y = z & (z - 1), f = e;
    e += 2 * __popc(z);
    while (y) {
        f += 2;
        x = lds16(min(f, last));
        hres::put(y, hres::prmt(x, x, 0x1010u), a, b);
        y &= y - 1;
    }
}
__device__ __forceinline__ void fix_hybrid(u32 z, u32 &idx, u32 oe_smem, const uint8_t *r_row, u32 &a,
                                           u32 &b) {
    u32 x = lds16(oe_smem + 2 * min(idx, static_cast<u32>(ProjectTailExceptions - 1)));
    if (__builtin_expect(z != 0u && idx >= static_cast<u32>(ProjectTailExceptions), 0))
        x = ldg_u16(r_row + hres::OE + 2 * min(idx, static_cast<u32>(hres::NE - 1)));
    hres::put(z, hres::prmt(x, x, 0x1010u), a, b);
    u32 y = z & (z - 1), f = idx;
    idx += __popc(z);
    while (y) {
        f++;
        const u32 cur = min(f, static_cast<u32>(hres::NE - 1));
        x = (cur < static_cast<u32>(ProjectTailExceptions)) ? lds16(oe_smem + 2 * cur)
                                                            : ldg_u16(r_row + hres::OE + 2 * cur);
        hres::put(y, hres::prmt(x, x, 0x1010u), a, b);
        y &= y - 1;
    }
}
struct Q {
    uint4 d0, d1, c;
}; // 32 weights
} // namespace hf
__global__ void clear_ticket(hres::u32 *ticket) { *ticket = 0u; }

template <typename OutT, bool Aligned32, bool Dynamic>
__global__ __launch_bounds__(320, 1) void project(const uint8_t *x, const uint8_t *R, const uint8_t *C,
                                                  const uint8_t *S, const float *gain, OutT *out, int rows,
                                                  long long xs, long long os, hres::u32 *ticket) {
    using namespace hf;
    constexpr int TU4 = ProjectTailBytes / 16; // 36 (320 B counts + 256 B first 128 exceptions)
    const int s = threadIdx.x, wp = s >> 5, ln = s & 31, g = ln >> 2, j = ln & 3;
    const u32 GT = static_cast<u32>(os / 8);
    __shared__ u32 q_shared[2];
    if constexpr (Dynamic) {
        if (s == 0)
            q_shared[0] = atomicAdd(ticket, 3u);
        __syncthreads();
    }
    const u32 q0 = Dynamic ? q_shared[0] : blockIdx.x;
    if (q0 >= GT)
        return;
    const u64 po = pol();
    __shared__ hres::Tab tb;
    __shared__ float red[2][10][128];
    __shared__ __align__(16) uint8_t tail[2][8][ProjectTailBytes];
    hres::tab(tb, *gain, s, 320);
    const u32 ta = (u32)__cvta_generic_to_shared(&tail[0][0][0]), tt = (u32)__cvta_generic_to_shared(&tb);
    const int c0 = wp * 512 + j * 128;
    u32 X[32][4]; // per 4 weights: row g weights 0 2, row g + 8 weights 0 2, row g weights 1 3, row g + 8
                  // weights 1 3
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = g + 8 * h;
#pragma unroll
        for (int q = 0; q < 16; q++) {
            uint4 v = {0, 0, 0, 0};
            if (r < rows)
                v = lx4(x + r * xs * 2 + (c0 + q * 8) * 2);
            X[2 * q][h] = hres::prmt(v.x, v.y, 0x5410u);
            X[2 * q][h + 2] = hres::prmt(v.x, v.y, 0x7632u);
            X[2 * q + 1][h] = hres::prmt(v.z, v.w, 0x5410u);
            X[2 * q + 1][h + 2] = hres::prmt(v.z, v.w, 0x7632u);
        }
    }
    // Keep the first fragments in shared memory to bound register use.
    extern __shared__ __align__(16) uint4 shared_x[];
#pragma unroll
    for (int i = 0; i < SharedFragments; i++)
        shared_x[320 * i + s] = make_uint4(X[i][0], X[i][1], X[i][2], X[i][3]);
    // A sharded vocabulary walks blockIdx.x + n * gridDim.x. Clamp
    // speculative reads to the last group assigned to this CTA.
    const u32 stride = Dynamic ? 1u : gridDim.x;
    const u32 last = Dynamic ? GT - 1u : q0 + (GT - 1u - q0) / stride * stride;
    auto tok = [&](u32 q, int i) -> long long {
        const u32 qc = q < GT ? q : last;
        return static_cast<long long>((qc >> 4) * 128u + (qc & 15u) * 2u +
                                      static_cast<u32>((i & 1) + (i >> 1) * 32));
    };
    auto rd = [&](u32 q, int h, Q &u) {
        const long long t = tok(q, g);
        const uint8_t *p = R + t * ROW + c0 + h * 32;
        if constexpr (Aligned32) {
            ld8_na(p, po, u.d0, u.d1);
        } else {
            u.d0 = ld4_na(p, po);
            u.d1 = ld4_na(p + 16, po);
        }
        u.c = ld4_na(C + t * 2560 + (c0 >> 1) + h * 16, po);
    };
    auto rs = [&](u32 q, u32 &a, u32 &b) {
        const long long t = tok(q, g);
        const uint8_t *p = S + (t >> 7) * 40960 + (t & 31) * 16 + ((t >> 5) & 3) * 4 + (c0 >> 6) * 512;
        a = ld1_na(p, po);
        b = ld1_na(p + 512, po);
    };
    const int ti = s / TU4, tj = s % TU4;
    auto rt = [&](u32 q) -> uint4 {
        if (ti < 8)
            return ld4_na(R + tok(q, ti) * ROW + 5120 + tj * 16, po);
        return make_uint4(0, 0, 0, 0);
    };
    auto wt = [&](int buf, uint4 v) {
        if (ti < 8)
            *reinterpret_cast<uint4 *>(&tail[buf & 1][ti][tj * 16]) = v;
    };
    u32 cq0 = q0, cq1 = q0 + stride, cq2 = q0 + 2 * stride;
    Q A, B;
    u32 sa0, sa1, sb0, sb1;
    rd(cq0, 0, A);
    rd(cq0, 1, B);
    rs(cq0, sa0, sa1);
    rs(cq1, sb0, sb1);
    uint4 tp = rt(cq0);
    wt(0, tp);
    tp = rt(cq1);
    __syncthreads();
    auto step = [&](int iter, u32 cur, u32 nxt, u32 nxt2, u32 &z0, u32 &z1) {
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        const uint8_t *r_row = R + tok(cur, g) * ROW;
        const u32 tl = ta + ((iter & 1) * 8 + g) * ProjectTailBytes;
        u32 idx_e = lds8(tl + (c0 >> 4));
#pragma unroll
        for (int h = 0; h < 4; h++) {
            Q &u = h & 1 ? B : A;
            const u32 dd[8] = {u.d0.x, u.d0.y, u.d0.z, u.d0.w, u.d1.x, u.d1.y, u.d1.z, u.d1.w},
                      cc[4] = {u.c.x, u.c.y, u.c.z, u.c.w};
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const u32 sb = ((h < 2 ? z0 : z1) >> (8 * ((h & 1) * 2 + p))) & 127;
                uint4 t;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w)
                             : "r"(tt + sb * 16));
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    u32 a, b;
                    const int i = p * 4 + q;
                    hres::four(dd[i], i & 1 ? cc[i >> 1] >> 16 : cc[i >> 1], t, a, b);
                    fix_hybrid(hres::flags(dd[i]), idx_e, tl + 320, r_row, a, b);
                    const int f = h * 8 + i;
                    const uint4 xx = f < SharedFragments
                                         ? shared_x[320 * f + s]
                                         : make_uint4(X[f][0], X[f][1], X[f][2], X[f][3]);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                        "{%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(m0), "+f"(m1), "+f"(m2), "+f"(m3)
                        : "r"(xx.x), "r"(xx.y), "r"(xx.z), "r"(xx.w), "r"(a), "r"(b));
                }
            }
            if (h < 2)
                rd(cur, h + 2, u);
            else
                rd(nxt, h - 2, u);
        } // the next 32 weights into the registers that have just become free
        rs(nxt2, z0, z1);
        float *o = red[iter & 1][wp];
        o[g * 8 + 2 * j] = m0;
        o[g * 8 + 2 * j + 1] = m1;
        o[(g + 8) * 8 + 2 * j] = m2;
        o[(g + 8) * 8 + 2 * j + 1] = m3; // [row][token of the eight]
        wt(iter + 1, tp);
        tp = rt(nxt2);
        // Each CTA runs independently with no inter-block barrier, so any resident
        // block count (>= 1) completes the full vocabulary partition without deadlock.
        if constexpr (Dynamic) {
            if (s == 0)
                q_shared[(iter + 1) & 1] = (nxt2 < GT) ? atomicAdd(ticket, 1u) : GT;
        }
        __syncthreads();
        if (s >= 64 && s < 192) {
            const int i = s - 64, r = i >> 3;
            if (r < rows) {
                float v = 0;
#pragma unroll
                for (int q = 0; q < 10; q++)
                    v = add_(v, red[iter & 1][q][i]);
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                    out[r * os + tok(cur, i & 7)] = __float2bfloat16_rn(v);
                else
                    out[r * os + tok(cur, i & 7)] = v;
            }
        }
    };
    int iter = 0;
#pragma unroll 1
    while (cq0 < GT) {
        step(iter, cq0, cq1, cq2, sa0, sa1);
        const u32 cq3 = Dynamic ? q_shared[(iter + 1) & 1] : cq2 + stride;
        cq0 = cq1;
        cq1 = cq2;
        cq2 = cq3;
        u32 u = sa0, v = sa1;
        sa0 = sb0;
        sa1 = sb1;
        sb0 = u;
        sb1 = v;
        iter++;
    }
}

// A warp owns eight tokens across the full dot product. Share 16 KiB
// of permuted activations across the eight warps and decode each weight
// once for all rows. Restart each FP32 sum at the same 512-column boundary
// as the ten warps in project.
template <int H, typename OutT>
__global__ __launch_bounds__(256) void project_wide(const uint8_t *x, const uint8_t *R, const uint8_t *C,
                                                   const uint8_t *S, const float *gain, OutT *out, int rows,
                                                   long long xs) {
    using namespace hf;
    constexpr int W = 8, D = 4 / H, M = H * 16, T = W * 32, K = D * 128;
    const int s = threadIdx.x, wp = s >> 5, ln = s & 31, g = ln >> 2, j = ln & 3;
    extern __shared__ __align__(128) uint8_t buffer[];
    auto &tb = *reinterpret_cast<hres::Tab *>(buffer);
    auto *tail = buffer + sizeof(tb);
    auto *sx = reinterpret_cast<uint4 *>(tail + W * 8 * 640);
    const u64 po = pol();
    auto tok = [&](int w, int i) {
        const int q = (int)blockIdx.x * W + w;
        return (q >> 4) * 128 + (q & 15) * 2 + (i & 1) + (i >> 1) * 32;
    };
    const int r = tok(wp, g);
    const uint8_t *rp = R + (u64)r * ROW, *cp = C + (u64)r * 2560;
    const uint8_t *sp = S + hres::scale_at(r, j * 8);
    auto rd = [&](int k, Q &q) {
        const int c = k + j * 128;
        q.d0 = ld4(rp + c, po);
        q.d1 = ld4(rp + c + 16, po);
        q.c = ld4(cp + c / 2, po);
    };
    Q a[D];
#pragma unroll
    for (int i = 0; i < D; i++) rd(32 * i, a[i]);
    u32 scales = ld1(sp, po);
    static_assert((V / 2) % 128 == 0 && (D == 1 || D == 2));
    hres::tab(tb, *gain, s, T);
#pragma unroll
    for (int l = 0; l < 10; l++) {
        const int i = s + T * l;
        const int token = tok(i / 320, i / 40 % 8);
        reinterpret_cast<uint4 *>(tail)[i] = ld4(R + (u64)token * ROW + 5120 + i % 40 * 16, po);
    }
    const u32 tl = (u32)__cvta_generic_to_shared(tail + (wp * 8 + g) * 640);
    float sum[H][4] = {}, c[H][4] = {};
    u32 e = 0;
    auto offset = [](int i) { return i / (4 / D) * 512 + i % (4 / D) * D * 32; };
    auto step = [&](int u, bool last) {
        const int k = offset(u);
        Q b[D];
        u32 sn = scales;
        if (!last) {
            const int nk = offset(u + 1);
#pragma unroll
            for (int i = 0; i < D; i++) rd(nk + 32 * i, b[i]);
            if (nk % 64 == 0) sn = ld1(sp + (nk / 64) * 512, po);
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < M * (K / 8); l += T) {
            const int i = s + l;
            if (i < M * (K / 8)) {
                const int col = i / (K / 8), q = (i % (K / 8)) / (4 * D), v = i % (4 * D);
                const uint4 x4 = lx4(x + 2 * (min(col, rows - 1) * xs + k + q * 128 + v * 8));
                sx[(v * M + col) * 4 + q] =
                    make_uint4(hres::prmt(x4.x, x4.y, 0x5410), hres::prmt(x4.x, x4.y, 0x7632),
                               hres::prmt(x4.z, x4.w, 0x5410), hres::prmt(x4.z, x4.w, 0x7632));
            }
        }
        __syncthreads();
        if (u % (4 / D) == 0) e = tl + 320 + 2 * lds8(tl + ((k + j * 128) >> 4));
#pragma unroll
        for (int i = 0; i < D; i++) {
            const Q &v = a[i];
            const u32 dd[] = {v.d0.x, v.d0.y, v.d0.z, v.d0.w, v.d1.x, v.d1.y, v.d1.z, v.d1.w};
            const u32 cc[] = {v.c.x, v.c.y, v.c.z, v.c.w};
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const u32 sc = (scales >> (8 * ((k >> 4 & 2) + 2 * i + p))) & 127;
                const uint4 t = hres::ldtab(&tb, sc);
#pragma unroll
                for (int z = 0; z < 2; z++) {
                    const int idx = p * 4 + z * 2;
                    const u32 code = cc[idx >> 1];
                    u32 w[4];
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        hres::four(dd[idx + l], code >> (l * 16), t, w[2 * l], w[2 * l + 1]);
                        fix(hres::flags(dd[idx + l]), e, tl + 638, w[2 * l], w[2 * l + 1]);
                    }
#pragma unroll
                    for (int h = 0; h < H; h++) {
                        const int pos = ((i * 4 + idx / 2) * M + h * 16 + g) * 4 + j;
                        const uint4 x0 = sx[pos], x1 = sx[pos + 32];
                        auto dot = [&](u32 r0, u32 r1, u32 r2, u32 r3, u32 a0, u32 a1) {
                            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(c[h][0]), "+f"(c[h][1]), "+f"(c[h][2]), "+f"(c[h][3])
                                : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(a0), "r"(a1));
                        };
                        dot(x0.x, x1.x, x0.y, x1.y, w[0], w[1]);
                        dot(x0.z, x1.z, x0.w, x1.w, w[2], w[3]);
                    }
                }
            }
            if (!last) a[i] = b[i];
        }
        scales = sn;
        if (u % (4 / D) == 4 / D - 1) {
#pragma unroll
            for (int h = 0; h < H; h++)
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    sum[h][l] = add_(sum[h][l], c[h][l]);
                    c[h][l] = 0.f;
                }
        }
    };
    constexpr int steps = hres::K / K;
#pragma unroll 1
    for (int u = 0; u < steps - 1; u++) step(u, false);
    step(steps - 1, true);
#pragma unroll
    for (int h = 0; h < H; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int col = 16 * h + g + (i / 2) * 8;
            if (col >= rows) continue;
            auto &dst = out[(u64)col * gridDim.x * W * 8 + tok(wp, 2 * j + (i & 1))];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                dst = __float2bfloat16_rn(sum[h][i]);
            else
                dst = sum[h][i];
        }
}

namespace hres {
// One thread per group of 16 weights. Prefixes count exceptions across
// groups, so the first column of a group never depends on a previous warp.
__global__ __launch_bounds__(P) void encode(const uint16_t *w, const uint8_t *codes, const uint8_t *scales,
                                            const float *gain, uint8_t *stored, int *counts) {
    const int row = blockIdx.x, t = threadIdx.x;
    __shared__ Tab table;
    __shared__ int offsets[P];
    tab(table, *gain, t, P);
    __syncthreads();
    auto r = stored + row * ROW;
    auto piece = w + row * K + 16 * t;
    const auto *pred = table.t[scales[scale_at(row, t)] & 127];
    int count = 0;
    uint16_t words[16];
    for (int i = 0; i < 16; ++i) {
        const int code = (codes[row * (K / 2) + 8 * t + i / 2] >> (4 * (i % 2))) & 15;
        const int col = (code & 7) / 4;
        const int shift = 8 * (code % 4);
        const int base = ((pred[col] >> shift) & 255) | (((pred[col + 2] >> shift) & 255) << 8);
        const int word = piece[i];
        const int delta = (word & 32767) - base;
        const bool fits = ((word >> 15) == (code >> 3)) && delta >= 0 && delta < 255;
        r[16 * t + i] = fits ? delta : 255;
        if (!fits)
            words[count++] = word;
    }
    offsets[t] = count;
    __syncthreads();
    if (!t) {
        int total = 0;
        for (int i = 0; i < P; ++i) {
            int amount = offsets[i];
            offsets[i] = total;
            total += amount;
        }
        counts[row] = total;
    }
    __syncthreads();
    r[OC + t] = min(NE, offsets[t]);
    auto exceptions = reinterpret_cast<uint16_t *>(r + OE);
    for (int i = 0; i < count && offsets[t] + i < NE; ++i)
        exceptions[offsets[t] + i] = words[i];
}

// Negative counts indicate a decoding mismatch. Overflow rows are not
// decoded; their original BF16 values stay available to the caller.
__global__ __launch_bounds__(P) void check(const uint16_t *reference, const uint8_t *stored,
                                           const uint8_t *codes, const uint8_t *scales, const float *gain,
                                           int *counts) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (counts[row] > NE)
        return;
    __shared__ Tab table;
    tab(table, *gain, t, P);
    __syncthreads();
    u32 actual[8];
    hrow16({stored, codes, scales, &table}, row, t, actual);
    bool bad = false;
    for (int i = 0; i < 8; ++i)
        bad |= actual[i] != reinterpret_cast<const u32 *>(reference + row * K)[8 * t + i];
    if (__syncthreads_or(bad) && t == 0)
        counts[row] = -1;
}
} // namespace hres

using namespace hres;
using at::Tensor;
int validate(const Tensor &codes, const Tensor &scales, const Tensor &gain) {
    TORCH_CHECK(codes.dim() == 2 && (codes.size(0) == hres::V || codes.size(0) == hres::V / 2),
                "expected a TP1 or TP2 vocabulary shard");
    const int V = codes.size(0);
    TORCH_CHECK(codes.is_cuda() && scales.device() == codes.device() && gain.device() == codes.device() &&
                    codes.is_contiguous() && scales.is_contiguous() && gain.is_contiguous() &&
                    codes.scalar_type() == at::kByte && scales.scalar_type() == at::kByte &&
                    gain.scalar_type() == at::kFloat && gain.numel() == 1 &&
                    codes.sizes() == at::IntArrayRef({V, K / 2}) && scales.numel() == V * P &&
                    (uintptr_t)codes.data_ptr() % 16 == 0 && (uintptr_t)scales.data_ptr() % 4 == 0,
                "invalid NVFP4 draft storage for BF16 vocabulary projection");
    auto props = at::cuda::getDeviceProperties(codes.get_device());
    TORCH_CHECK(props->major == 12 && props->minor <= 1, "expected SM120 or SM121");
    return V;
}

std::tuple<Tensor, Tensor> pack(const Tensor &target, const Tensor &codes, const Tensor &scales,
                                const Tensor &gain) {
    c10::cuda::CUDAGuard guard(codes.device());
    const int V = validate(codes, scales, gain);
    TORCH_CHECK(target.device() == codes.device() && target.is_contiguous() &&
                    target.scalar_type() == at::kBFloat16 && target.sizes() == at::IntArrayRef({V, K}) &&
                    (uintptr_t)target.data_ptr() % 4 == 0,
                "expected contiguous BF16 vocabulary rows");
    auto stored = at::zeros({V, ROW}, codes.options());
    auto counts = at::empty({V}, codes.options().dtype(at::kInt));
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto w = reinterpret_cast<const uint16_t *>(target.data_ptr());
    encode<<<V, P, 0, stream>>>(w, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                                gain.data_ptr<float>(), stored.data_ptr<uint8_t>(), counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    check<<<V, P, 0, stream>>>(w, stored.data_ptr<uint8_t>(), codes.data_ptr<uint8_t>(),
                               scales.data_ptr<uint8_t>(), gain.data_ptr<float>(), counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {stored, counts};
}

// The source may have padding between rows. A general overlap check can
// return TooHard for such a view. The writer occupies one contiguous span.
bool overlaps_source(const Tensor &writer, const Tensor &source) {
    const auto dst = reinterpret_cast<uintptr_t>(writer.data_ptr());
    const auto src = reinterpret_cast<uintptr_t>(source.data_ptr());
    if (dst <= src)
        return src - dst < writer.nbytes();
    const auto stride = uintptr_t(source.stride(0)) * sizeof(uint16_t);
    const auto row = (dst - src) / stride;
    const auto rows = uintptr_t(source.size(0));
    if (row >= rows)
        return false;
    const auto offset = (dst - src) % stride;
    return offset < K * sizeof(uint16_t) || (row + 1 < rows && writer.nbytes() > stride - offset);
}

void run(const Tensor &source, const Tensor &stored, const Tensor &codes, const Tensor &scales,
         const Tensor &gain, Tensor out, const std::optional<Tensor> &ticket = std::nullopt) {
    c10::cuda::CUDAGuard guard(codes.device());
    const int V = validate(codes, scales, gain);
    TORCH_CHECK(stored.device() == codes.device() && stored.is_contiguous() &&
                    stored.scalar_type() == at::kByte && stored.sizes() == at::IntArrayRef({V, ROW}) &&
                    (uintptr_t)stored.data_ptr() % 16 == 0,
                "invalid residual storage");
    TORCH_CHECK(source.device() == codes.device() && source.scalar_type() == at::kBFloat16 &&
                    source.dim() == 2 && source.size(0) > 0 && source.size(1) == K && source.stride(1) == 1 &&
                    source.stride(0) >= K && source.stride(0) % 8 == 0 &&
                    (uintptr_t)source.data_ptr() % 16 == 0,
                "expected 16-byte aligned BF16 rows of width 5120");
    TORCH_CHECK(out.device() == codes.device() &&
                    (out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16) &&
                    out.is_contiguous() && out.sizes() == at::IntArrayRef({source.size(0), V}),
                "expected contiguous FP32 or BF16 logits");
    TORCH_CHECK(!overlaps_source(out, source), "logits overlap the source");
    for (const Tensor *input : {&stored, &codes, &scales, &gain})
        at::assert_no_overlap(out, *input);
    if (ticket.has_value()) {
        const Tensor &tk = *ticket;
        TORCH_CHECK(tk.device() == codes.device() && tk.is_contiguous() && tk.scalar_type() == at::kInt &&
                        tk.numel() == 1 && (uintptr_t)tk.data_ptr() % 4 == 0,
                    "expected a contiguous 4-byte aligned int32 ticket scalar");
        at::assert_no_overlap(out, tk);
        TORCH_CHECK(!overlaps_source(tk, source), "ticket overlaps the source");
        for (const Tensor *input : {&stored, &codes, &scales, &gain})
            at::assert_no_overlap(tk, *input);
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int blocks = std::min(at::cuda::getDeviceProperties(codes.get_device())->multiProcessorCount, V / 8);
    Tensor fallback_ticket;
    for (int64_t first = 0; first < source.size(0); first += 64) {
        int rows = std::min<int64_t>(64, source.size(0) - first);
        const auto *src = reinterpret_cast<const uint8_t *>(source.data_ptr()) + first * source.stride(0) * 2;
        auto launch = [&](auto *dst) {
            const auto *r = stored.data_ptr<uint8_t>(), *c = codes.data_ptr<uint8_t>(),
                       *s = scales.data_ptr<uint8_t>();
            const auto *g = gain.data_ptr<float>();
            if (rows <= 16) {
                constexpr int smem = hf::SharedFragments * P * sizeof(uint4);
                using OutT = std::remove_pointer_t<decltype(dst)>;
                auto launch_small = [&]<bool Dynamic>() {
                    auto kernel = ((uintptr_t)r % 32 == 0) ? project<OutT, true, Dynamic>
                                                           : project<OutT, false, Dynamic>;
                    C10_CUDA_CHECK(
                        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
                    hres::u32 *tk = nullptr;
                    if constexpr (Dynamic) {
                        if (!ticket.has_value() && !fallback_ticket.defined())
                            fallback_ticket = at::empty({1}, codes.options().dtype(at::kInt));
                        tk = reinterpret_cast<hres::u32 *>(
                            (ticket.has_value() ? *ticket : fallback_ticket).data_ptr<int>());
                        clear_ticket<<<1, 1, 0, stream>>>(tk);
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    }
                    kernel<<<blocks, P, smem, stream>>>(src, r, c, s, g, dst, rows, source.stride(0), V, tk);
                };
                if (V == hres::V)
                    launch_small.template operator()<true>();
                else
                    launch_small.template operator()<false>();
            } else {
                constexpr int smem = sizeof(Tab) + 64 * (ROW - K) + 16 * 1024;
                using OutT = std::remove_pointer_t<decltype(dst)>;
                auto kernel = rows <= 32 ? project_wide<2, OutT> : project_wide<4, OutT>;
                C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
                kernel<<<V / 64, 256, smem, stream>>>(src, r, c, s, g, dst, rows, source.stride(0));
            }
        };
        if (out.scalar_type() == at::kBFloat16)
            launch(reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()) + first * V);
        else
            launch(out.data_ptr<float>() + first * V);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
} // namespace
TORCH_LIBRARY_FRAGMENT(flare, m) {
    m.def("pack_head(Tensor target, Tensor codes, Tensor scales, Tensor gain) -> (Tensor,Tensor)");
    m.def("residual_logits(Tensor source, Tensor stored, Tensor codes, Tensor scales, Tensor gain, "
          "Tensor(a!) out, Tensor(b!)? ticket=None) -> ()");
}
TORCH_LIBRARY_IMPL(flare, CUDA, m) {
    m.impl("pack_head", pack);
    m.impl("residual_logits", run);
}
