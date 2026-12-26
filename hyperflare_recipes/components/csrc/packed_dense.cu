// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// Non-finite rejection, explicit storage, bindings and tests.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

// Each block covers 16 outputs and L inputs. A warp visits 128 inputs
// per stage. Lane 4g+q handles groups q of rows g and g+8. Each group
// shifts its E4M3 exponent up and its scale down by the same amount.
// Store seven words per group: bit 6 of each byte carries a bit of word
// eight. Restore the missing bits with a list of byte distances; 255
// advances the cursor without toggling a bit. Scales use four bits.
// All payloads precede all lists, then all scales. Blocks are row-major.
#define PKI static __host__ __device__ __forceinline__
namespace pkf {

typedef unsigned long long u64;
typedef uint32_t u32;
constexpr int SB = 107;
constexpr u32 B6 = 0x40404040u;
template <int K_, int N_, int L_, int LB_, bool ROW_, int Groups = 1>
struct Fmt {
    static constexpr int GROUPS = Groups;
    static constexpr int K = K_, N = N_, L = L_, LB = LB_, ST = L_ / 128, NSEG = K_ / L_,
                         NB = N_ / 16 * (K_ / L_), WD = 14 * ST, NV = WD / 8, R = WD % 8;
    static constexpr bool ROW = ROW_;
    static constexpr u64 MAIN = (u64)ST * 1792, LIST = 32 * LB_, SCAL = ST * 32, OL = MAIN * NB,
                         OS = OL + LIST * NB, BYTES = OS + SCAL * NB;
    static_assert(L_ % 128 == 0 && (R == 0 || R == 4 || R == 6) && (LB_ == 8 || LB_ == 12), "");
};
typedef Fmt<5120, 1792, 1024, 8, true> D;
typedef Fmt<1280, 32768, 1280, 12, true> Q;
typedef Fmt<4096, 8192, 512, 8, false, 8> A;
typedef Fmt<8192, 5120, 1024, 8, false> O;
typedef Fmt<5120, 4608, 640, 8, false> S;
typedef Fmt<1280, 16384, 1280, 12, true> Q2;
typedef Fmt<4096, 4096, 512, 8, false, 4> A2;
typedef Fmt<4096, 5120, 512, 8, false> O2;
typedef Fmt<5120, 2304, 640, 8, false> S2;
template <class F>
PKI u32 place(int w, int lane) {
    return w < F::NV * 8       ? (w >> 3) * 1024 + lane * 32 + (w & 7) * 4
           : w < F::NV * 8 + 4 ? F::NV * 1024 + lane * 16 + (w & 3) * 4
                               : F::NV * 1024 + 512 + lane * 8 + (w & 1) * 4;
}
PKI u32 lplace(int n, int lb) {
    const int l = n / lb, j = n % lb;
    return j < 8 ? l * 8 + j : 256 + l * 4 + (j - 8);
}  // byte n of a list
PKI u64 scale_at(int K, int row, int k32) {
    return (u64)((row >> 7) * (K >> 7) + (k32 >> 2)) * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 +
           (k32 & 3);
}  // scale of the group (row, input k32 * 32) in the package's tiles
PKI int e4(uint8_t b) { return (b >> 3) & 15; }
PKI uint8_t twice(uint8_t b) {
    return e4(b) ? (uint8_t)(b + 8) : (uint8_t)((b & 0x80) | ((b & 7) << 1));
}  // exponent 0: a mantissa >= 4 becomes exponent 1 by itself
PKI int shift_of(const uint8_t* b, int s) {  // how often the group can be doubled
    int top = 0;
    for (int i = 0; i < 32; i++)
        if (e4(b[i]) > top) top = e4(b[i]);
    int d = 15 - top;
    if (d > 0)
        for (int i = 0; i < 32; i++)
            if (e4(b[i]) == top && (b[i] & 7) == 7) {
                d--;
                break;
            }
    if (top == 0) d = 0;
    if (d > s - SB) d = s - SB;
    return d < 0 ? 0 : d;
}
template <class F>
PKI void nib(int stage, int r16, int q, u32& at,
             int& sh) {  // scale of (stage, row in 16, group q): byte and shift inside the block's scale part
    if (F::ROW) {
        const int n = stage * 4 + q;
        at = n < 32 ? r16 * 16 + (n >> 1) : 256 + r16 * 4 + ((n - 32) >> 1);
        sh = (n & 1) * 4;
    } else {
        const int lane = (r16 & 7) * 4 + q;
        at = F::ST == 4   ? lane * 4 + stage
             : F::ST == 5 ? (stage < 4 ? lane * 4 + stage : 128 + lane)
                          : (stage < 8 ? lane * 8 + stage : 256 + lane);
        sh = (r16 >> 3) * 4;
    }
}
}  // namespace pkf

#undef PKI
namespace gq {
struct W8 {
    uint32_t v[8];
};

static __device__ __forceinline__ void ldw8(uint32_t* v, const uint8_t* p) {
    asm volatile("ld.global.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
                   "=r"(v[7])
                 : "l"(p));
}
static __device__ __forceinline__ void ldw4(uint32_t* v, const uint8_t* p) {
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "l"(p));
}
static __device__ __forceinline__ void ldw2(uint32_t* v, const uint8_t* p) {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(p));
}
static __device__ __forceinline__ void ldw1(uint32_t* v, const uint8_t* p) {
    asm volatile("ld.global.b32 %0,[%1];" : "=r"(v[0]) : "l"(p));
}
static __device__ __forceinline__ void stg256(uint8_t* p, const W8& r) {
    asm volatile("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p), "r"(r.v[0]), "r"(r.v[1]),
                 "r"(r.v[2]), "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
                 : "memory");
}
}  // namespace gq
namespace pkf {
static __device__ __forceinline__ void unpack7(
    uint32_t (&w)[8], const uint32_t* t,
    uint32_t xm) {  // 7 stored words and the mask of the exceptions -> 8 words
#pragma unroll
    for (int i = 0; i < 7; i++) w[i] = (t[i] & ~B6) | (B6 & ~(xm << (6 - i)));
    uint32_t g = t[0] & B6;
#pragma unroll
    for (int i = 1; i < 6; i++) g = (g >> 1) | (t[i] & B6);
    w[7] = (g >> 1) | ((t[6] << 1) & 0x80808080u) | (B6 & ~(xm >> 1));
}
template <class F, int NBK, int DEEP, int PRE>
struct Feed {
    static constexpr int STU = NBK * F::ST, NVB = F::NV + (F::R > 0 ? 1 : 0), LW = F::LB / 4,
                         SW = F::ROW ? (F::ST <= 8 ? 4 : 5) : (F::ST + 3) / 4,
                         MB = STU * 64;  // MB: mask words of the unit in shared memory
    static __device__ __forceinline__ constexpr int nv(int s) {
        return s >= STU ? NBK * NVB : (s / F::ST) * NVB + (14 * (s % F::ST) + 7) / 8;
    }  // vectors that hold the first s stages
    const uint8_t *m[NBK], *l[NBK], *c[NBK];
    int lane;
    uint32_t v[NBK * NVB * 8], ls[NBK][LW], sc[NBK][SW];
    __device__ __forceinline__ void init(const uint8_t* P, int rg, int s0, int s1, int lane_) {
        lane = lane_;
#pragma unroll
        for (int b = 0; b < NBK; b++) {
            const u64 bl = (u64)rg * F::NSEG + (b ? s1 : s0);
            m[b] = P + bl * F::MAIN;
            l[b] = P + F::OL + bl * F::LIST;
            c[b] = P + F::OS + bl * F::SCAL;
        }
    }
    __device__ __forceinline__ void load(int j) {
        const int b = j / NVB, i = j % NVB;
        if (i < F::NV)
            gq::ldw8(v + 8 * j, m[b] + i * 1024 + lane * 32);
        else {
            gq::ldw4(v + 8 * j, m[b] + F::NV * 1024 + lane * 16);
            if (F::R == 6) gq::ldw2(v + 8 * j + 4, m[b] + F::NV * 1024 + 512 + lane * 8);
        }
    }
    __device__ __forceinline__ void head() {
#pragma unroll
        for (int j = 0; j < nv(PRE); j++) load(j);
#pragma unroll
        for (int b = 0; b < NBK; b++) {
            gq::ldw2(ls[b], l[b] + lane * 8);
            if (LW == 3) gq::ldw1(ls[b] + LW - 1, l[b] + 256 + lane * 4);
            if (F::ROW) {
                const int r16 = (lane >> 2) + (lane & 1) * 8;
                gq::ldw4(sc[b], c[b] + r16 * 16);
                if (F::ST > 8) gq::ldw1(sc[b] + SW - 1, c[b] + 256 + r16 * 4);
            } else if (F::ST == 4 || F::ST == 5) {
                gq::ldw1(sc[b], c[b] + lane * 4);
                if (F::ST == 5) {
                    uint32_t r;
                    asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(c[b] + 128 + lane));
                    sc[b][SW - 1] = r;
                }
            } else {
                gq::ldw2(sc[b], c[b] + lane * 8);
                if (F::ST == 9) {
                    uint32_t r;
                    asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(c[b] + 256 + lane));
                    sc[b][SW - 1] = r;
                }
            }
        }
    }
    __device__ __forceinline__ void more() {
#pragma unroll
        for (int j = nv(PRE); j < nv(DEEP); j++) load(j);
    }
    __device__ __forceinline__ void next(int s) {  // after the words of stage s are used
#pragma unroll
        for (int j = 0; j < 2; j++)
            if (nv(s + DEEP) + j < nv(s + DEEP + 1)) load(nv(s + DEEP) + j);
    }
    __device__ __forceinline__ void masks(
        uint32_t xpb) {  // lists -> one mask word per group of 32 weights at xpb (STU * 256 bytes)
#pragma unroll
        for (int i = 0; i < STU / 2; i++)
            asm volatile("st.shared.v4.b32 [%0],{0,0,0,0};" ::"r"(xpb + i * 512 + lane * 16));
        if (STU & 1) asm volatile("st.shared.v2.b32 [%0],{0,0};" ::"r"(xpb + (STU / 2) * 512 + lane * 8));
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#pragma unroll
        for (int b = 0; b < NBK; b++) {
            uint32_t p = 0;
#pragma unroll
            for (int i = 0; i < LW; i++) {
                const uint32_t y = (ls[b][i] & 0x00ff00ffu) + ((ls[b][i] >> 8) & 0x00ff00ffu);
                p += (y & 0xffffu) + (y >> 16);
            }
            const uint32_t own_ = p;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, p, d);
                if (lane >= d) p += y;
            }
            p -= own_;
#pragma unroll
            for (int i = 0; i < F::LB; i++) {
                const uint32_t y = (ls[b][i >> 2] >> (8 * (i & 3))) & 255u;
                p += y;
                if (y != 255u && p < F::ST * 2048)
                    asm volatile(
                        "red.shared.xor.b32 [%0],%1;" ::"r"(xpb + b * F::ST * 256 + ((p >> 3) & ~3u)),
                        "r"(1u << (p & 31u))
                        : "memory");
            }
        }
    }
    __device__ __forceinline__ void get(int s, uint32_t xpb, gq::W8& a, gq::W8& b) {
        uint32_t m0, m1;
        asm volatile("ld.shared.v2.b32 {%0,%1},[%2];" : "=r"(m0), "=r"(m1) : "r"(xpb + s * 256 + lane * 8));
        const uint32_t* u = v + (s / F::ST) * NVB * 8 + (s % F::ST) * 14;
        unpack7(a.v, u, m0);
        unpack7(b.v, u + 7, m1);
    }
    __device__ __forceinline__ uint32_t e8(int s, int h) const {
        const int b = s / F::ST, i = s % F::ST;
        return ((sc[b][i >> 2] >> (8 * (i & 3) + 4 * h)) & 15u) + SB;
    }  // not ROW: scale of the lane's group of half h
    __device__ __forceinline__ uint32_t four(int s) const {
        uint32_t x = (sc[0][s >> 1] >> (16 * (s & 1))) & 0xffffu;
        x = (x | x << 8) & 0x00ff00ffu;
        x = (x | x << 4) & 0x0f0f0f0fu;
        return x + SB * 0x01010101u;
    }  // ROW: the four scales of row (lane / 4) + 8 (lane & 1)
    __device__ __forceinline__ uint32_t
    own(int s, int h) const {  // scale of the lane's own group of half h, for both layouts
        if (!F::ROW) return e8(s, h);
        const uint32_t x = four(s), y = __shfl_xor_sync(0xffffffffu, x, 1);
        return ((((lane & 1) == h) ? x : y) >> (8 * (lane & 3))) & 255u;
    }
};
}  // namespace pkf

namespace pkf {
// Stats: mismatches, overflowing lists, unrepresentable groups, peak list
// bytes, total list bytes, blocks packed and blocks independently decoded.
template <class F>
static __global__ __launch_bounds__(32) void pack(const uint8_t* W, const uint8_t* S, uint8_t* P,
                                                  u64* stats) {
    const int bl = blockIdx.x;
    if (bl >= F::NB) return;
    const int t = threadIdx.x, rg = bl / F::NSEG, seg = bl % F::NSEG, k0 = seg * F::L, g = t >> 2, q = t & 3;
    __shared__ __align__(16) uint8_t ls[32 * 12], sc[320];
    static_assert(F::SCAL <= 320 && F::LB <= 12, "");
    __shared__ u32 xm[32][2];
    __shared__ int n, last, bad;
    for (int i = t; i < 32 * F::LB; i += 32) ls[i] = 255;
    for (int i = t; i < (int)F::SCAL; i += 32) sc[i] = 0;
    if (t == 0) {
        n = 0;
        last = 0;
        bad = 0;
    }
    __syncthreads();
    for (int s = 0; s < F::ST; s++) {
        for (int h = 0; h < 2; h++) {
            const int row = rg * 16 + g + 8 * h;
            const uint8_t* p = W + (u64)row * F::K + k0 + s * 128 + q * 32;
            uint8_t b[32];
            for (int i = 0; i < 32; i++) {
                b[i] = p[i];
                if ((b[i] & 127) == 127) atomicAdd(&bad, 1);
            }
            const int s0 = S[scale_at(F::K, row, (k0 >> 5) + s * 4 + q)], d = shift_of(b, s0),
                      z = s0 - d - SB;
            for (int c = 0; c < d; c++)
                for (int i = 0; i < 32; i++) b[i] = twice(b[i]);
            if (z < 0 || z > 15) atomicAdd(&bad, 1);
            u32 at;
            int sh;
            nib<F>(s, g + 8 * h, q, at, sh);
            atomicOr(reinterpret_cast<u32*>(sc + (at & ~3u)), (u32)(z & 15) << (sh + 8 * (at & 3)));
            u32 v[8], m = 0;
            for (int a = 0; a < 8; a++) {
                v[a] = (u32)b[4 * a] | (u32)b[4 * a + 1] << 8 | (u32)b[4 * a + 2] << 16 |
                       (u32)b[4 * a + 3] << 24;
                for (int j = 0; j < 4; j++)
                    if (!(v[a] >> (8 * j + 6) & 1)) m |= 1u << (8 * j + a);
            }
            xm[t][h] = m;
            for (int a = 0; a < 7; a++)
                *(u32*)(P + (u64)bl * F::MAIN + place<F>(s * 14 + h * 7 + a, t)) =
                    (v[a] & ~B6) | (((v[7] >> (a < 6 ? a : 7)) & 0x01010101u) << 6);
        }
        __syncthreads();
        if (t == 0)
            for (int l = 0; l < 32; l++)
                for (int h = 0; h < 2; h++) {
                    u32 m = xm[l][h];
                    while (m) {
                        const int b = __ffs(m) - 1;
                        m &= m - 1;
                        const int p = ((s * 64 + l * 2 + h) << 5) | b;
                        int d = p - last;
                        last = p;
                        for (; d >= 255; d -= 255) {
                            if (n < 32 * F::LB) ls[lplace(n, F::LB)] = 255;
                            n++;
                        }
                        if (n < 32 * F::LB) ls[lplace(n, F::LB)] = (uint8_t)d;
                        n++;
                    }
                }
        __syncthreads();
    }
    if (t == 0) {
        atomicMax(&stats[3], (u64)n);
        atomicAdd(&stats[4], (u64)n);
        if (n > 32 * F::LB) atomicAdd(&stats[1], 1ull);
        if (bad) atomicAdd(&stats[2], (u64)bad);
        atomicAdd(&stats[5], 1ull);
    }
    uint8_t* q1 = P + F::OL + (u64)bl * F::LIST;
    for (int i = t * 4; i < 32 * F::LB; i += 128) *(u32*)(q1 + i) = *(u32*)(ls + i);
    q1 = P + F::OS + (u64)bl * F::SCAL;
    for (int i = t * 4; i < (int)F::SCAL; i += 128) *(u32*)(q1 + i) = *(u32*)(sc + i);
}

template <class F, bool CMP>
static __device__ __forceinline__ void unpack_block(const uint8_t* W, const uint8_t* S, const uint8_t* P,
                                                    int bl, u32 xpb, u64* stats) {  // one warp
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, rg = bl / F::NSEG, seg = bl % F::NSEG;
    Feed<F, 1, F::ST, 1> fd;
    fd.init(P, rg, seg, seg, lane);
    fd.head();
    fd.more();
    fd.masks(xpb);
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    u32 bad = 0;
#pragma unroll
    for (int s = 0; s < F::ST; s++) {
        gq::W8 a[2];
        fd.get(s, xpb, a[0], a[1]);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r16 = g + 8 * h, row = rg * 16 + r16;
            uint8_t* w = (uint8_t*)W + (u64)row * F::K + seg * F::L + s * 128 + q * 32;
            uint8_t* sp = (uint8_t*)S + scale_at(F::K, row, (seg * F::L >> 5) + s * 4 + q);
            const u32 e = fd.own(s, h);
            if constexpr (!CMP) {
                gq::stg256(w, a[h]);
                *sp = (uint8_t)e;
            } else {
                const int d = (int)*sp - (int)e;
                if (d < 0 || d > 15)
                    bad += 32;
                else
#pragma unroll 1
                    for (int i = 0; i < 32; i++) {
                        uint8_t x = w[i];
                        for (int c = 0; c < d; c++) x = twice(x);
                        if (x != (uint8_t)(a[h].v[i >> 2] >> (8 * (i & 3)))) bad++;
                    }
            }
        }
    }
    if (CMP && bad) atomicAdd(&stats[0], (u64)bad);
    if (CMP && lane == 0) atomicAdd(&stats[6], 1ull);
}

template <class F, bool Check>
__global__ __launch_bounds__(256) void expand(uint8_t* values, uint8_t* scales, const uint8_t* bytes,
                                              u64* stats) {
    static_assert(F::ST <= 10);
    __shared__ __align__(16) u32 masks[8][F::ST * 64];
    int warp = threadIdx.x / 32;
    int bl = blockIdx.x * 8 + warp;
    if (bl < F::NB) {
        unpack_block<F, Check>(values, scales, bytes, bl, (u32)__cvta_generic_to_shared(&masks[warp][0]),
                               stats);
    }
}
}  // namespace pkf

#include <ATen/MemoryOverlap.h>

#include "packed_query.cuh"
#include "packed_bf16.cuh"

namespace {
using Pair = std::tuple<at::Tensor, at::Tensor>;
template <class Op>
auto dispatch(const at::Tensor& input, int64_t kind, Op op) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == at::kByte,
                "expected a contiguous CUDA byte tensor");
    c10::cuda::CUDAGuard guard(input.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    switch (kind) {
        case 0:
            return op(pkf::D{}, stream);
        case 1:
            return op(pkf::Q{}, stream);
        case 2:
            return op(pkf::A{}, stream);
        case 3:
            return op(pkf::O{}, stream);
        case 4:
            return op(pkf::S{}, stream);
        case 5:
            return op(pkf::Q2{}, stream);
        case 6:
            return op(pkf::A2{}, stream);
        case 7:
            return op(pkf::O2{}, stream);
        case 8:
            return op(pkf::S2{}, stream);
        default:
            TORCH_CHECK(false, "unknown dense projection");
    }
}

Pair encode(const at::Tensor& values, const at::Tensor& scales, int64_t kind) {
    return dispatch(values, kind, [&](auto fmt, cudaStream_t stream) -> Pair {
        using F = decltype(fmt);
        TORCH_CHECK(scales.device() == values.device() && scales.is_contiguous() &&
                        scales.scalar_type() == at::kByte && values.numel() == F::K * F::N &&
                        scales.numel() == values.numel() / 32,
                    "unexpected dense planes");
        auto stored = at::empty({static_cast<int64_t>(F::BYTES)}, values.options());
        auto metrics = at::zeros({7}, values.options().dtype(at::kLong));
        auto stats = reinterpret_cast<pkf::u64*>(metrics.data_ptr<int64_t>());
        auto v = values.data_ptr<uint8_t>();
        auto s = scales.data_ptr<uint8_t>();
        auto p = stored.data_ptr<uint8_t>();
        pkf::pack<F><<<F::NB, 32, 0, stream>>>(v, s, p, stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        pkf::expand<F, true><<<(F::NB + 7) / 8, 256, 0, stream>>>(v, s, p, stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {stored, metrics};
    });
}

void decode_into(const at::Tensor& stored, int64_t kind, at::Tensor& values, at::Tensor& scales) {
    dispatch(stored, kind, [&](auto fmt, cudaStream_t stream) {
        using F = decltype(fmt);
        auto p = stored.data_ptr<uint8_t>();
        TORCH_CHECK(stored.numel() == F::BYTES && reinterpret_cast<uintptr_t>(p) % 32 == 0,
                    "unexpected packed size or alignment");
        for (const auto* plane : {&values, &scales}) {
            TORCH_CHECK(plane->device() == stored.device() && plane->scalar_type() == at::kByte &&
                            plane->is_contiguous() && reinterpret_cast<uintptr_t>(plane->data_ptr()) % 16 == 0,
                        "expected aligned byte planes on the packed weight device");
            at::assert_no_overlap(stored, *plane);
        }
        at::assert_no_overlap(values, scales);
        TORCH_CHECK(values.numel() == F::N * F::K && scales.numel() == F::N * F::K / 32,
                    "wrong expansion workspace size");
        pkf::expand<F, false><<<(F::NB + 7) / 8, 256, 0, stream>>>(values.data_ptr<uint8_t>(),
                                                                   scales.data_ptr<uint8_t>(), p, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
Pair decode(const at::Tensor& stored, int64_t kind) {
    return dispatch(stored, kind, [&](auto fmt, cudaStream_t) -> Pair {
        using F = decltype(fmt);
        auto values = at::empty({F::N, F::K}, stored.options());
        auto scales = at::empty({F::N * F::K / 32}, stored.options());
        decode_into(stored, kind, values, scales);
        return {values, scales};
    });
}
template <class F>
void query(const at::Tensor& values, const at::Tensor& scales, const at::Tensor& stored,
           const std::optional<at::Tensor>& angles, at::Tensor& output, bool short_rows) {
    TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.size(1) == F::K && values.size(0) > 0 &&
                    values.scalar_type() == at::kFloat8_e4m3fn,
                "expected nonempty E4M3FN rows of width ", F::K);
    const int64_t rows = values.size(0);
    c10::cuda::CUDAGuard guard(values.device());
    auto check = [&](const at::Tensor& t, int alignment) {
        TORCH_CHECK(t.device() == values.device() && t.is_contiguous() &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                    "invalid packed query device, stride or alignment");
        at::assert_no_overlap(output, t);
    };
    TORCH_CHECK(output.device() == values.device() && output.is_contiguous(), "invalid projection output");
    if constexpr (F::NSEG == 5) {
        TORCH_CHECK(output.scalar_type() == at::kFloat &&
                        output.sizes() == at::IntArrayRef({5, rows, F::N}), "invalid Q/KV partials");
    } else {
        TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.sizes() == at::IntArrayRef({rows, F::N}),
                    "invalid query output");
    }
    TORCH_CHECK(scales.scalar_type() == at::kByte &&
                    scales.sizes() == at::IntArrayRef({1, (rows + 127) / 128, F::K / 128, 32, 4, 4}) &&
                    stored.scalar_type() == at::kByte && stored.dim() == 1 && stored.numel() == F::BYTES,
                "expected F8_128x4 activation scales and a packed query weight");
    check(values, 32);
    check(scales, 4);
    check(stored, 32);
    const float* rot = nullptr;
    if (angles) {
        check(*angles, 4);
        TORCH_CHECK(angles->scalar_type() == at::kFloat && angles->sizes() == at::IntArrayRef({rows, 64}),
                    "expected 32 cosines and 32 sines per row");
        rot = angles->data_ptr<float>();
    }
    auto x = reinterpret_cast<const uint8_t*>(values.data_ptr());
    auto s = scales.data_ptr<uint8_t>();
    auto p = stored.data_ptr<uint8_t>();
    constexpr bool partials = F::NSEG == 5;
    using Value = std::conditional_t<partials, float, uint16_t>;
    auto out = static_cast<Value*>(output.data_ptr());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (int64_t first = 0; first < rows; first += 64) {
        int count = std::min<int64_t>(64, rows - first);
        auto tile = x + first * F::K;
        auto scale = s + (first / 128) * (F::K / 128) * 512 + (first % 128) / 32 * 4;
        auto angle = rot ? rot + first * 64 : nullptr;
        auto dst = out + first * F::N;
        if (short_rows && rows <= 16 && !std::is_same_v<F, pkf::Q2>) {
            auto launch = [&]<int groups>() {
                if constexpr (partials) {
                    gq::launch_pdl(dim3((F::NSEG * (F::N / 16) + 2) / 3), dim3(96), 0, stream,
                                   gq::project_flat<3, groups, F, 4, 2, true>,
                                   tile, scale, p, dst, count, rows);
                } else if constexpr (std::is_same_v<F, pkf::Q>) {
                    constexpr int bytes = 11 * 16 * gq::RS;
                    auto kernel = gq::project<11, groups, F, 3, 1, true>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
                    gq::launch_pdl(dim3((F::N / 16 + 10) / 11), dim3(352), bytes, stream,
                                   kernel, tile, scale, p, angle, dst, count, rows);
                }
            };
            if (count <= 8)
                launch.template operator()<1>();
            else
                launch.template operator()<2>();
        } else if (count <= 8) {
            constexpr int w = partials ? 2 : 7;
            gq::project<w, 1, F><<<dim3((F::N / 16 + w - 1) / w, F::NSEG), w * 32, 0, stream>>>(
                tile, scale, p, angle, dst, count, rows);
        } else if (count <= 16)
            gq::project<5, 2, F><<<dim3((F::N / 16 + 4) / 5, F::NSEG), 160, 0, stream>>>(
                tile, scale, p, angle, dst, count, rows);
        else if (count <= 32)
            gq::launch_wide<F, 4, partials ? 3 : 6, partials ? 3 : 4, 4>(
                tile, scale, p, angle, dst, count, rows, stream);
        else
            gq::launch_wide<F, 8, partials ? 4 : 12, partials ? 4 : 3, partials ? 4 : 3>(
                tile, scale, p, angle, dst, count, rows, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
void query_out(const at::Tensor& values, const at::Tensor& scales, const at::Tensor& stored,
               const std::optional<at::Tensor>& angles, at::Tensor& output, bool short_rows) {
    if (output.size(1) == pkf::Q2::N)
        query<pkf::Q2>(values, scales, stored, angles, output, short_rows);
    else
        query<pkf::Q>(values, scales, stored, angles, output, short_rows);
}
void qkv(const at::Tensor& values, const at::Tensor& scales, const at::Tensor& stored,
         at::Tensor& partials, bool short_rows) {
    query<pkf::D>(values, scales, stored, std::nullopt, partials, short_rows);
}
void bf16(const at::Tensor& values, const at::Tensor& stored, int64_t kind,
          const std::optional<at::Tensor>& angles, at::Tensor& scratch, at::Tensor& output,
          bool short_rows, const std::optional<at::Tensor>& positions,
          const std::optional<at::Tensor>& counts) {
    TORCH_CHECK(values.is_cuda() && values.scalar_type() == at::kBFloat16 && values.dim() == 2 &&
                    values.size(0) > 0,
                "expected nonempty BF16 rows");
    const int64_t rows = values.size(0);
    c10::cuda::CUDAGuard guard(values.device());
    auto check = [&](const at::Tensor& t, int alignment) {
        TORCH_CHECK(t.device() == values.device() && t.is_contiguous() &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                    "invalid BF16 projection device, stride or alignment");
    };
    check(output, 2);
    check(scratch, 16);
    at::assert_no_overlap(output, scratch);
    auto input = [&](const at::Tensor& t) {
        check(t, 32);
        at::assert_no_overlap(output, t);
        at::assert_no_overlap(scratch, t);
    };
    input(values);
    input(stored);
    const int64_t* pos64 = nullptr;
    const int32_t* pos32 = nullptr;
    if (positions) {
        TORCH_CHECK(angles.has_value(), "positions require an angle table");
        TORCH_CHECK(positions->dim() == 1 && positions->size(0) >= rows &&
                        (positions->scalar_type() == at::kLong || positions->scalar_type() == at::kInt),
                    "expected contiguous 1D int32 or int64 token positions");
        const int align = positions->scalar_type() == at::kLong ? 8 : 4;
        check(*positions, align);
        at::assert_no_overlap(output, *positions);
        at::assert_no_overlap(scratch, *positions);
        if (positions->scalar_type() == at::kLong)
            pos64 = positions->data_ptr<int64_t>();
        else
            pos32 = positions->data_ptr<int32_t>();
    }
    const float* rot = nullptr;
    if (angles) {
        input(*angles);
        if (positions) {
            TORCH_CHECK(angles->scalar_type() == at::kFloat && angles->dim() == 2 &&
                            angles->size(0) > 0 && angles->size(1) == 64,
                        "expected [max_positions, 64] cosine and sine table");
        } else {
            TORCH_CHECK(angles->scalar_type() == at::kFloat && angles->sizes() == at::IntArrayRef({rows, 64}),
                        "expected indexed cosine and sine pairs in separate halves");
        }
        rot = angles->data_ptr<float>();
    }
    auto run = [&](auto format) {
        using F = decltype(format);
        TORCH_CHECK((F::GROUPS > 1) == angles.has_value() && values.size(1) == F::GROUPS * F::K &&
                        stored.scalar_type() == at::kByte && stored.dim() == 1 && stored.numel() == F::BYTES,
                    "invalid packed BF16 projection inputs");
        TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.sizes() == at::IntArrayRef({rows, F::N}),
                    "invalid BF16 projection output");
        TORCH_CHECK(scratch.scalar_type() == at::kFloat &&
                        scratch.numel() >= (F::N / 16) * (1 + 128 * (rows <= 8 ? 4 : 14)),
                    "insufficient BF16 projection scratch");
        uint32_t* ext_counts = nullptr;
        if (counts) {
            TORCH_CHECK(counts->dim() == 1 && counts->numel() == F::N / 16 &&
                            (counts->scalar_type() == at::kInt || counts->scalar_type() == at::kUInt32),
                        "expected contiguous 1D int32/uint32 per-tile counter buffer of length ", F::N / 16);
            check(*counts, 4);
            at::assert_no_overlap(output, *counts);
            at::assert_no_overlap(scratch, *counts);
            at::assert_no_overlap(values, *counts);
            at::assert_no_overlap(stored, *counts);
            if (angles) at::assert_no_overlap(*angles, *counts);
            if (positions) at::assert_no_overlap(*positions, *counts);
            ext_counts = reinterpret_cast<uint32_t*>(counts->data_ptr());
        }
        auto stream = c10::cuda::getCurrentCUDAStream();
        auto x = reinterpret_cast<const uint8_t*>(values.data_ptr());
        auto p = stored.data_ptr<uint8_t>();
        auto out = reinterpret_cast<uint16_t*>(output.data_ptr());
        auto tmp = scratch.data_ptr<float>();
        auto launch_seg = [&]<int Warps, int Groups, int Depth = 4, int Lead = 2, bool Pdl = false>(
                              const uint8_t* tile, const float* angle, sg::RotaryRows rotary,
                              uint16_t* dst, int count) {
            if (ext_counts)
                sg::launch<F, Warps, Groups, Depth, Lead, true, Pdl>(tile, angle, rotary, p, dst, count,
                                                                     stream, tmp, ext_counts);
            else
                sg::launch<F, Warps, Groups, Depth, Lead, false, Pdl>(tile, angle, rotary, p, dst, count,
                                                                      stream, tmp, nullptr);
        };
        for (int64_t first = 0; first < rows; first += 64) {
            int count = std::min<int64_t>(64, rows - first);
            auto tile = x + first * values.size(1) * 2;
            auto angle = rot ? (positions ? rot : rot + first * 64) : nullptr;
            sg::RotaryRows rotary{pos64 ? pos64 + first : nullptr, pos32 ? pos32 + first : nullptr,
                                  angles ? angles->size(0) : 0};
            auto dst = out + first * F::N;
            if (short_rows && rows <= 16 && (std::is_same_v<F, pkf::A> || std::is_same_v<F, pkf::O> ||
                                              std::is_same_v<F, pkf::S>)) {
                if constexpr (std::is_same_v<F, pkf::A>) {
                    if (count <= 8)
                        launch_seg.template operator()<11, 1, 4, 2, true>(tile, angle, rotary, dst, count);
                    else
                        launch_seg.template operator()<11, 2, 3, 1, true>(tile, angle, rotary, dst, count);
                } else if constexpr (std::is_same_v<F, pkf::O> || std::is_same_v<F, pkf::S>) {
                    if (count <= 8)
                        launch_seg.template operator()<7, 1, 5, 2, true>(tile, angle, rotary, dst, count);
                    else
                        launch_seg.template operator()<7, 2, 5, 2, true>(tile, angle, rotary, dst, count);
                }
            } else if (count <= 8) {
                if constexpr (F::K == 5120)
                    launch_seg.template operator()<6, 1>(tile, angle, rotary, dst, count);
                else
                    sg::launch_wide<F, 1, 1>(tile, angle, rotary, p, dst, count, stream, tmp);
            } else if (count <= 16) {
                if constexpr (F::K == 5120)
                    launch_seg.template operator()<6, 2>(tile, angle, rotary, dst, count);
                else
                    sg::launch_wide<F, 2, 1>(tile, angle, rotary, p, dst, count, stream, tmp);
            } else if (count <= 32)
                sg::launch_wide<F, 4, 2>(tile, angle, rotary, p, dst, count, stream, tmp);
            else
                sg::launch_wide<F, 8, 2>(tile, angle, rotary, p, dst, count, stream, tmp);
        }
    };
    switch (kind) {
        case 2: return run(pkf::A{});
        case 3: return run(pkf::O{});
        case 4: return run(pkf::S{});
        case 6: return run(pkf::A2{});
        case 7: return run(pkf::O2{});
        case 8: return run(pkf::S2{});
        default: TORCH_CHECK(false, "unknown BF16 projection");
    }
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(flare, m) {
    m.def("packed_bf16_out(Tensor values, Tensor stored, int kind, Tensor? angles, "
          "Tensor(a!) scratch, Tensor(b!) output, bool short_rows=False, Tensor? positions=None, "
          "Tensor(c!)? counts=None) -> ()");
    m.def("dense_encode(Tensor values, Tensor scales, int kind) -> (Tensor, Tensor)");
    m.def("dense_decode(Tensor stored, int kind) -> (Tensor, Tensor)");
    m.def("dense_decode_into(Tensor stored, int kind, Tensor(a!) values, Tensor(b!) scales) -> ()");
    m.def("packed_qkv_out(Tensor values, Tensor scales, Tensor stored, Tensor(a!) partials, "
          "bool short_rows=False) -> ()");
    m.def(
        "packed_query_out(Tensor values, Tensor scales, Tensor stored, Tensor? angles, Tensor(a!) output, "
        "bool short_rows=False) -> ()");
}
TORCH_LIBRARY_IMPL(flare, CUDA, m) {
    m.impl("packed_bf16_out", bf16);
    m.impl("dense_encode", encode);
    m.impl("dense_decode", decode);
    m.impl("dense_decode_into", decode_into);
    m.impl("packed_query_out", query_out);
    m.impl("packed_qkv_out", qkv);
}
