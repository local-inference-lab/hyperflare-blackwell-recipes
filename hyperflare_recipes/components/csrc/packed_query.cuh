// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// Shares the one- and two-group paths and makes rotation optional.
#pragma once
#include <cuda_runtime.h>
namespace gq {
template <typename Kernel, typename... Args>
inline void launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Kernel kernel, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}
typedef unsigned long long u64;
// Pad each row by 16 bytes to place the eight ldmatrix rows in distinct bank groups.
constexpr int RS = 144;
static __device__ __forceinline__ void ldx(W8& r, const uint8_t* p) {
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]),
                   "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(p));
}
static __device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    uint32_t r;
    asm volatile("ld.global.b32 %0,[%1];" : "=r"(r) : "l"(p));
    return r;
}
static __device__ __forceinline__ void st128(uint32_t a, const uint32_t* v) {
    asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};" ::"r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
}
static __device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
static __device__ __forceinline__ void ldm2(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
template <int I>
static __device__ __forceinline__ void qmma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                            uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,0},%11,{%12,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(I));
}
static __device__ __forceinline__ uint16_t to_bf(float f) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(f));
    return r;
}
static __device__ __forceinline__ float from_bf(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
static __device__ __forceinline__ float mul(float a, float b) {
    float r;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float fma3(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
template <int Groups, class F>
static __device__ __forceinline__ void store(const float (&c)[Groups][4], const float* rot, void* output,
                                             int rows, int64_t stride, int r, int lane) {
    constexpr int M = F::N;
    const int slice = blockIdx.y, q = lane & 3, row = r * 16 + (lane >> 2);
    if constexpr (F::NSEG == 5) {
        auto out = static_cast<float*>(output) + slice * stride * M;
#pragma unroll
        for (int z = 0; z < Groups; z++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = 8 * z + 2 * q + (i & 1);
                if (col < rows) out[col * M + row + (i >> 1) * 8] = c[z][i];
            }
        }
        return;
    }
    auto out = static_cast<uint16_t*>(output);
#pragma unroll
    for (int z = 0; z < Groups; z++) {
        uint16_t h[4];
#pragma unroll
        for (int i = 0; i < 4; i++) h[i] = to_bf(c[z][i]);
        if (rot && (r & 31) >= 28) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int m = row + (i >> 1) * 8, col = 8 * z + 2 * q + (i & 1), p = (m & 63) >> 1;
                const float v = from_bf(h[i]), u = __shfl_xor_sync(0xffffffffu, v, 4);
                if (col >= rows) continue;
                const float t0 = rot[col * 64 + p], t1 = rot[col * 64 + 32 + p];
                h[i] = to_bf((m & 1) ? fma3(t1, u, mul(t0, v)) : fma3(t0, v, -mul(t1, u)));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int col = 8 * z + 2 * q + (i & 1);
            if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = h[i];
        }
    }
}

// One warp decodes 16 consecutive output rows. The two row groups
// share each decoded fragment. The down projection produces five FP32
// slices for the b12x reducer. Only the up projection rounds before RoPE.
template <int WPB, int Groups, class F, int Depth = 3, int Lead = 1, bool Pdl = false>
__global__ __launch_bounds__(WPB * 32) void project(const uint8_t* x, const uint8_t* xs, const uint8_t* W,
                                                    const float* rot, void* output, int rows, int64_t stride) {
    using FD = pkf::Feed<F, 1, Depth, Lead>;
    constexpr int K = F::L, M = F::N, KT = F::ST;
    const int slice = blockIdx.y;
    __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    // Eleven warps need an opt-in allocation for the ldmatrix exchange.
    extern __shared__ __align__(128) uint8_t exchange[];
    __shared__ __align__(128) uint8_t fixed_exchange[WPB == 11 ? 1 : WPB * 16 * RS];
    __shared__ __align__(128) uint8_t sx[Groups * 8][K + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3,
              r = blockIdx.x * WPB + w;
    const bool live = r < M / 16;
    FD fd;
    if (live) fd.init(W, r, slice, slice, lane);
    const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]);
    uint32_t sb[Groups][KT];
    if (live) fd.head();
    if constexpr (Pdl) cudaGridDependencySynchronize();

    constexpr int NX = (Groups * 8 * (K / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) ldx(xv[j], x + (i / (K / 32)) * F::K + slice * K + (i % (K / 32)) * 32);
    }
    if (live) {
        const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) {
            const uint8_t* scales = xs + (slice * KT + s) * 512;
            sb[0][s] = ld32(scales + c0 * 16);
            if constexpr (Groups == 2) sb[1][s] = ld32(scales + c1 * 16);
        }
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[0][0]) + (i / (K / 32)) * (K + 16) +
                               (i % (K / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    if (live) fd.masks(xpb);
    __syncthreads();
    if (!live) {
        if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const uint8_t* tile = WPB == 11 ? exchange + w * 16 * RS : fixed_exchange + w * 16 * RS;
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(tile),
                   xb = (uint32_t)__cvta_generic_to_shared(&sx[0][0]);
    const int mt = lane >> 3, mr = lane & 7;
    // Duplicate row zero for inactive columns of the short-row MMA.
    const int source_row = (WPB == 3 || WPB == 11) && mr >= rows ? 0 : mr;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1),
                   boff = xb + source_row * (K + 16) + 16 * (mt & 1);
    const uint32_t second = (WPB == 3 || WPB == 11) && mr + 8 >= rows
                                ? xb + 16 * (mt & 1)
                                : boff + 8 * (K + 16);
    float c[Groups][4] = {};
#pragma unroll
    for (int s = 0; s < KT; s++) {
        W8 A, B;
        fd.get(s, xpb, A, B);
        const uint32_t bs = buf, o = bs + g * RS + q * 32;
        const uint32_t za = fd.four(s), zb = sb[0][s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v);
        st128(o + 16, A.v + 4);
        st128(o + 8 * RS, B.v);
        st128(o + 8 * RS + 16, B.v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        fd.next(s);
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff);
        ldm2(e, boff + s * 128);
        qmma<0>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128);
            qmma<0>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 32);
        ldm2(e, boff + s * 128 + 32);
        qmma<1>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 32);
            qmma<1>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 64);
        ldm2(e, boff + s * 128 + 64);
        qmma<2>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 64);
            qmma<2>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 96);
        ldm2(e, boff + s * 128 + 96);
        qmma<3>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 96);
            qmma<3>(c[1], f, h, za, sb[1][s]);
        }
    }
    store<Groups, F>(c, rot, output, rows, stride, r, lane);
    if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
}

// Flatten (slice, output tile) for the 5-slice Q/KV down projection so all 560 warps
// fit in 187 blocks (one single wave on 188 SM120 SMs). Blocks crossing a slice boundary
// stage both adjacent activation slices in shared memory.
template <int WPB, int Groups, class F, int Depth = 4, int Lead = 2, bool Pdl = true>
__global__ __launch_bounds__(WPB * 32) void project_flat(const uint8_t* x, const uint8_t* xs, const uint8_t* W,
                                                         void* output, int rows, int64_t stride) {
    static_assert(F::NSEG == 5);
    using FD = pkf::Feed<F, 1, Depth, Lead>;
    constexpr int K = F::L, M = F::N, KT = F::ST, R16 = M / 16;
    __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sw[WPB][16 * RS];
    __shared__ __align__(128) uint8_t sx[2][Groups * 8][K + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3;
    const int first = blockIdx.x * WPB, u = first + w;
    const int sl0 = first / R16, slice = u / R16, r = u % R16;
    const bool live = u < F::NSEG * R16;
    const int ns = (first + WPB - 1) / R16 > sl0 && sl0 + 1 < F::NSEG ? 2 : 1;
    FD fd;
    if (live) fd.init(W, r, slice, slice, lane);
    const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]);
    uint32_t sb[Groups][KT];
    if (live) fd.head();
    if constexpr (Pdl) cudaGridDependencySynchronize();

    constexpr int NX = (2 * Groups * 8 * (K / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nr = rows * (K / 32), nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const int z = i >= nr, e = z ? i - nr : i;
            ldx(xv[j], x + (u64)(e / (K / 32)) * F::K + (sl0 + z) * K + (e % (K / 32)) * 32);
        }
    }
    if (live) {
        const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) {
            const uint8_t* scales = xs + (slice * KT + s) * 512;
            sb[0][s] = ld32(scales + c0 * 16);
            if constexpr (Groups == 2) sb[1][s] = ld32(scales + c1 * 16);
        }
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const int z = i >= nr, e = z ? i - nr : i;
            const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]) +
                               (e / (K / 32)) * (K + 16) + (e % (K / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    if (live) fd.masks(xpb);
    __syncthreads();
    if (!live) {
        if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int z = slice - sl0;
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0]),
                   xb = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]);
    const int mt = lane >> 3, mr = lane & 7;
    const int source_row = mr >= rows ? 0 : mr;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1),
                   boff = xb + source_row * (K + 16) + 16 * (mt & 1);
    const uint32_t second = mr + 8 >= rows ? xb + 16 * (mt & 1) : boff + 8 * (K + 16);
    float c[Groups][4] = {};
#pragma unroll
    for (int s = 0; s < KT; s++) {
        W8 A, B;
        fd.get(s, xpb, A, B);
        const uint32_t bs = buf, o = bs + g * RS + q * 32;
        const uint32_t za = fd.four(s), zb = sb[0][s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v);
        st128(o + 16, A.v + 4);
        st128(o + 8 * RS, B.v);
        st128(o + 8 * RS + 16, B.v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        fd.next(s);
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff);
        ldm2(e, boff + s * 128);
        qmma<0>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128);
            qmma<0>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 32);
        ldm2(e, boff + s * 128 + 32);
        qmma<1>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 32);
            qmma<1>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 64);
        ldm2(e, boff + s * 128 + 64);
        qmma<2>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 64);
            qmma<2>(c[1], f, h, za, sb[1][s]);
        }
        ldm4(f, bs + aoff + 96);
        ldm2(e, boff + s * 128 + 96);
        qmma<3>(c[0], f, e, za, zb);
        if constexpr (Groups == 2) {
            ldm2(h, second + s * 128 + 96);
            qmma<3>(c[1], f, h, za, sb[1][s]);
        }
    }
    const int row = r * 16 + g;
    auto out = static_cast<float*>(output) + (u64)slice * stride * M;
#pragma unroll
    for (int grp = 0; grp < Groups; grp++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int col = 8 * grp + 2 * q + (i & 1);
            if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = c[grp][i];
        }
    }
    if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
}

// Stage 128 input columns at a time. After the block barrier all warps
// have consumed the previous slice, so the producer can reuse its slot.
// The high bits of a row select a 4-byte scale group inside the 128-row tile.
template <int WPB, int Groups, class F, int Depth, int Lead>
__global__ __launch_bounds__(WPB * 32) void project_wide(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const float* rot, void* output, int rows,
    int64_t stride) {
    using FD = pkf::Feed<F, 1, Lead, 1>;
    constexpr int K = F::L, M = F::N, KT = F::ST, T = 32 * WPB;
    constexpr int XB = Groups * 8 * RS;
    const int slice = blockIdx.y;
    extern __shared__ __align__(128) uint8_t buffer[];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3,
              r = blockIdx.x * WPB + w;
    const bool live = r < M / 16;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(buffer);
    const uint32_t xpb = base + w * FD::MB * 4;
    const uint32_t buf = base + WPB * FD::MB * 4 + w * 16 * RS;
    const uint32_t xb = base + WPB * (FD::MB * 4 + 16 * RS);
    FD fd;
    if (live) {
        fd.init(W, r, slice, slice, lane);
        fd.head();
    }
    auto load_x = [&](int stage) {
        if (stage < KT) {
#pragma unroll
            for (int j = 0; j < Groups * 64; j += T) {
                const int i = t + j;
                if (i < Groups * 64) {
                    const int col = min(i / 8, rows - 1);
                    const auto* src = x + col * F::K + slice * K + stage * 128 + (i % 8) * 16;
                    const auto dst = xb + stage % Depth * XB + (i / 8) * RS + (i % 8) * 16;
                    asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst), "l"(src) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int i = 0; i < Depth - 1; i++) load_x(i);
    if (live) {
        fd.more();
        fd.masks(xpb);
    }
    const int mt = lane >> 3, mr = lane & 7;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1),
                   boff = xb + mr * RS + 16 * (mt & 1);
    constexpr uint32_t H = 8 * RS;
    float c[Groups][4] = {};
#pragma unroll
    for (int s = 0; s < KT; s++) {
        uint32_t sb[Groups];
#pragma unroll
        for (int z = 0; z < Groups; z++) {
            const int col = min(g + z * 8, rows - 1);
            sb[z] = ld32(xs + (slice * KT + s) * 512 + (col & 31) * 16 + (col >> 5) * 4);
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(Depth - 2) : "memory");
        __syncthreads();
        load_x(s + Depth - 1);
        if (live) {
            W8 A, B;
            fd.get(s, xpb, A, B);
            const uint32_t o = buf + g * RS + q * 32;
            const uint32_t za = fd.four(s);
            st128(o, A.v);
            st128(o + 16, A.v + 4);
            st128(o + 8 * RS, B.v);
            st128(o + 8 * RS + 16, B.v + 4);
            asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
            fd.next(s);
            auto dot = [&](auto index) {
                constexpr int i = decltype(index)::value;
                uint32_t f[4];
                ldm4(f, buf + aoff + i * 32);
#pragma unroll
                for (int z = 0; z < Groups; z += 2) {
                    uint32_t e[4];
                    ldm4(e, boff + (s % Depth) * XB + (z + (mt >> 1)) * H + i * 32);
                    const uint32_t a[2] = {e[0], e[1]}, b[2] = {e[2], e[3]};
                    qmma<i>(c[z], f, a, za, sb[z]);
                    qmma<i>(c[z + 1], f, b, za, sb[z + 1]);
                }
            };
            dot(std::integral_constant<int, 0>{});
            dot(std::integral_constant<int, 1>{});
            dot(std::integral_constant<int, 2>{});
            dot(std::integral_constant<int, 3>{});
        }
    }
    if (!live) return;
    store<Groups, F>(c, rot, output, rows, stride, r, lane);
}

template <class F, int Groups, int Warps, int Depth, int Lead>
void launch_wide(const uint8_t* x, const uint8_t* xs, const uint8_t* weights, const float* rot, void* output,
                 int rows, int64_t stride, cudaStream_t stream) {
    constexpr int smem = Warps * (F::ST * 256 + 16 * RS) + Depth * Groups * 8 * RS;
    auto kernel = project_wide<Warps, Groups, F, Depth, Lead>;
    if constexpr (smem > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<dim3((F::N / 16 + Warps - 1) / Warps, F::NSEG), Warps * 32, smem, stream>>>(
        x, xs, weights, rot, output, rows, stride);
}
}  // namespace gq
