// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sg {
// A direct gather must reject invalid rows before computing the address.
// An absent position vector means that the caller already selected the angles.
struct RotaryRows {
    const int64_t* i64;
    const int32_t* i32;
    int64_t capacity;

    __device__ __forceinline__ int64_t lookup(int row) const {
        if (!i64 && !i32) return row;
        const int64_t value = i64 ? i64[row] : i32[row];
        if (static_cast<uint64_t>(value) >= static_cast<uint64_t>(capacity)) __trap();
        return value;
    }
};

static __global__ void clear_counts(uint32_t* counts, int tiles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tiles) counts[i] = 0;
}

using gq::fma3;
using gq::ldx;
using gq::mul;
using gq::st128;
using gq::to_bf;
using gq::u64;
using gq::W8;
static __device__ __forceinline__ uint32_t up_lo(uint32_t w, uint16_t s) {
    uint32_t r;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)w), "h"(s));
    return r;
}
static __device__ __forceinline__ uint32_t up_hi(uint32_t w, uint16_t s) {
    uint32_t r;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)(w >> 16)), "h"(s));
    return r;
}
static __device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t to_bf2(float hi, float lo) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
static __device__ __forceinline__ uint32_t unrot(uint32_t v, float co, float si) {
    const float ev = __uint_as_float(v << 16), od = __uint_as_float(v & 0xffff0000u);
    return to_bf2(fma3(si, -ev, mul(co, od)), fma3(si, od, mul(co, ev)));
}
static __device__ __forceinline__ void put4(float* p, const float (&c)[4]) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(p), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
                 : "memory");
}
static __device__ __forceinline__ void get4(float (&c)[4], const float* p) {
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3},[%4];"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                 : "l"(p)
                 : "memory");
}

// One warp computes 16 outputs over a quarter of K. Four warps in
// different blocks publish their sums; only the last one reduces them.
// The eleven-warp WO-A schedule spans at most two activation groups.
// Flatten (K quarter, output tile) so even a boundary between quarters
// can share one block. Each group occupies its own shared-memory plane.
template <class F, int WPB, int HV, int Depth, int Lead, bool SelfReset = false, bool Pdl = false>
__device__ __forceinline__ void project_tiles(const uint8_t* x, const float* angles,
                                             RotaryRows positions,
                                             const uint8_t* weights, uint16_t* out, int rows,
                                             float* part, uint32_t* cnt) {
    constexpr bool grouped = F::GROUPS > 1;
    constexpr int NR = F::N / 16, ST = 2 * F::ST, SC = F::ST, L = ST * 128, PR = L / 16, T = WPB * 32,
                  MR = 8 * HV, NX = ((grouped ? 2 : 1) * MR * PR + T - 1) / T, RSX = L * 2 + 16;
    static_assert(F::NSEG == 8 && (!grouped || (F::GROUPS == 8 && NR == 512 && HV <= 2 && WPB <= 64)));
    using FD = pkf::Feed<F, 2, Depth, Lead>;
    extern __shared__ __align__(128) uint8_t buffer[];
    uint8_t* sx = buffer + WPB * FD::MB * 4;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, q = lane & 3, g = lane >> 2;
    const int first = blockIdx.x * WPB, tile = first + w;
    const int cls = grouped ? tile / NR : blockIdx.y;
    const int rho = grouped ? tile % NR : tile, row = rho * 16 + g;
    const bool live = tile < (grouped ? 4 : 1) * NR;
    const int base = first / 64;
    const int planes = grouped ? min(first + WPB - 1, 4 * NR - 1) / 64 - base + 1 : 1;
    FD fd;
    const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(buffer + w * FD::MB * 4);
    if (live) {
        fd.init(weights, rho, HV == 2 ? 2 * cls : cls, HV == 2 ? 2 * cls + 1 : cls + 4, lane);
        fd.head();
    }
    if constexpr (Pdl) cudaGridDependencySynchronize();

    W8 xv[NX];
    const int nr = rows * PR, pieces = planes * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * T;
        if (i < pieces) {
            const int plane = grouped && i >= nr;
            const int quarter = grouped ? (base + plane) / 8 : cls;
            const int group = grouped ? (base + plane) % 8 : 0;
            const int k = i % PR, row_index = (i - plane * nr) / PR;
            const int segment = HV == 2 ? 2 * quarter + k / (PR / 2) : quarter + 4 * (k / (PR / 2));
            const int offset = segment * F::L + k % (PR / 2) * 16;
            constexpr int stride = F::GROUPS * F::K;
            ldx(xv[j], x + 2 * (row_index * stride + group * F::K + offset));
        }
    }
    if (live) fd.more();
    if constexpr (grouped) {
        // Rotate the final 64 coordinates of each 512-wide head using either pre-indexed
        // angles or the full angle table indexed by token position. Touch one word of each
        // cosine/sine pair first so all table lines arrive in L1 in one round trip.
        if (lane >= 28) {
            auto tab = [&](int i) {
                const int row_index = (i >= nr ? i - nr : i) / PR;
                const int64_t p = positions.lookup(row_index);
                return reinterpret_cast<const uint8_t*>(angles + p * 64 + (lane - 28) * 8);
            };
            uint32_t zz = 0, tc[2 * NX];
#pragma unroll
            for (int j = 0; j < NX; j++) {
                const int i = t + j * T;
                tc[2 * j] = tc[2 * j + 1] = 0;
                if (i < pieces) {
                    const uint32_t* rp = reinterpret_cast<const uint32_t*>(tab(i));
                    tc[2 * j] = rp[0];
                    tc[2 * j + 1] = rp[32];
                }
            }
#pragma unroll
            for (int j = 0; j < 2 * NX; j++) zz |= tc[j];
            asm volatile("" : "+r"(zz));
#pragma unroll
            for (int j = 0; j < NX; j++) {
                const int i = t + j * T;
                if (i < pieces) {
                    W8 co, si;
                    const uint8_t* rp = tab(i);
                    ldx(co, rp);
                    ldx(si, rp + 128);
#pragma unroll
                    for (int e = 0; e < 8; e++)
                        xv[j].v[e] = unrot(xv[j].v[e], __uint_as_float(co.v[e]), __uint_as_float(si.v[e]));
                }
            }
        }
    }
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sx);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * T;
        if (i < pieces) {
            const int plane = grouped && i >= nr;
            const int row_index = (i - plane * nr) / PR;
            const uint32_t dst = sb + (plane * MR + row_index) * RSX + (i % PR) * 32;
            st128(dst, xv[j].v);
            st128(dst + 16, xv[j].v + 4);
        }
    }
    if (live) fd.masks(xpb);
    __syncthreads();
    if (!live) {
        if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    float c[HV][4], c0[HV][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) c[h][i] = 0.f;
    const uint8_t* xp[HV];
#pragma unroll
    for (int h = 0; h < HV; h++) {
        const int col = g + 8 * h < rows ? g + 8 * h : rows - 1;
        const int plane = grouped ? tile / 64 - base : 0;
        xp[h] = sx + (plane * MR + col) * RSX + q * 64;
    }
#pragma unroll
    for (int s = 0; s < ST; s++) {
        const uint16_t e0 = (uint16_t)(fd.e8(s, 0) * 0x101u), e1 = (uint16_t)(fd.e8(s, 1) * 0x101u);
        if (s == SC) {
#pragma unroll
            for (int h = 0; h < HV; h++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    c0[h][i] = c[h][i];
                    c[h][i] = 0.f;
                }
        }
        W8 A, B;
        fd.get(s, xpb, A, B);
        fd.next(s);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const uint32_t a0 = up_lo(A.v[j], e0), a1 = up_lo(B.v[j], e1), a2 = up_hi(A.v[j], e0),
                           a3 = up_hi(B.v[j], e1), b0 = up_lo(A.v[j + 1], e0), b1 = up_lo(B.v[j + 1], e1),
                           b2 = up_hi(A.v[j + 1], e0), b3 = up_hi(B.v[j + 1], e1);
#pragma unroll
            for (int h = 0; h < HV; h++) {
                const uint4 v = *(const uint4*)(xp[h] + s * 256 + j * 8);
                mma(c[h], a0, a1, a2, a3, v.x, v.y);
                mma(c[h], b0, b1, b2, b3, v.z, v.w);
            }
        }
    }
    if (HV == 1 || cls == 0) {
#pragma unroll
        for (int h = 0; h < HV; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[h][i] = c0[h][i] + c[h][i];
    }
    auto pp = [&](int cl, int h) { return part + ((((u64)cl * NR + rho) * HV + h) * 32 + lane) * 4; };
    constexpr int SL = HV == 2 ? 7 : 4; // At 9–16 rows, sum all eight segments in order.
#pragma unroll
    for (int h = 0; h < HV; h++) {
        if (HV == 1)
            put4(pp(cls, h), c[h]);
        else if (cls == 0)
            put4(pp(0, h), c[h]);
        else {
            put4(pp(2 * cls - 1, h), c0[h]);
            put4(pp(2 * cls, h), c[h]);
        }
    }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    uint32_t n = 0;
    if (lane == 0) {
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;" : "=r"(n) : "l"(cnt + rho) : "memory");
        if constexpr (SelfReset) {
            if (n == 3u) asm volatile("st.release.gpu.global.u32 [%0],0;" ::"l"(cnt + rho) : "memory");
        }
    }
    n = __shfl_sync(0xffffffffu, n, 0);
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    if (n != 3u) {
        if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
        return;
    } // the barrier orders the reads of all lanes behind the atom of lane 0
    float p[HV][SL][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int k = 0; k < SL; k++) get4(p[h][k], pp(k, h));
#pragma unroll
    for (int h = 0; h < HV; h++) {
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (HV == 2) {
                r[i] = p[h][0][i];
#pragma unroll
                for (int k = 1; k < SL; k++) r[i] += p[h][k][i];
            } else
                r[i] = ((p[h][0][i] + p[h][1][i]) + p[h][2][i]) + p[h][3][i];
        }
        const int c2 = 8 * h + 2 * q;
        if (c2 < rows) {
            out[(u64)c2 * F::N + row] = to_bf(r[0]);
            out[(u64)c2 * F::N + row + 8] = to_bf(r[2]);
        }
        if (c2 + 1 < rows) {
            out[(u64)(c2 + 1) * F::N + row] = to_bf(r[1]);
            out[(u64)(c2 + 1) * F::N + row + 8] = to_bf(r[3]);
        }
    }
    if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
}

template <class F, int WPB, int HV, int Depth, int Lead, bool SelfReset = false, bool Pdl = false>
__global__ __launch_bounds__(WPB * 32) void project(const uint8_t* x, const float* angles,
                                                    RotaryRows positions,
                                                    const uint8_t* weights, uint16_t* out, int rows,
                                                    float* part, uint32_t* cnt) {
    project_tiles<F, WPB, HV, Depth, Lead, SelfReset, Pdl>(x, angles, positions, weights, out, rows, part, cnt);
}

// With 11 warps, a partition can hold three WO-A warps and a preload warp.
// Cap the 9–16 row projection at 152 registers so the three warps leave
// 1,792 of the 16,384 registers for preload on SM120.
template <bool SelfReset = false, bool Pdl = false>
static __global__ __maxnreg__(152) void project_grouped_16(
    const uint8_t* x, const float* angles, RotaryRows positions,
    const uint8_t* weights, uint16_t* out, int rows, float* part, uint32_t* cnt) {
    project_tiles<pkf::A, 11, 2, 3, 1, SelfReset, Pdl>(x, angles, positions, weights, out, rows, part, cnt);
}

template <class F, int Warps, int Groups, int Depth = 4, int Lead = 2, bool SelfReset = false, bool Pdl = false>
void launch(const uint8_t* input, const float* angles, RotaryRows positions,
            const uint8_t* stored, uint16_t* output, int rows, cudaStream_t stream, float* scratch,
            uint32_t* ext_counts = nullptr) {
    constexpr int tiles = F::N / 16, sums = Groups == 1 ? 4 : 7;
    constexpr bool grouped = F::GROUPS > 1;
    constexpr int smem = Warps * pkf::Feed<F, 2, Depth, Lead>::MB * 4 +
                         (grouped ? 2 : 1) * 8 * Groups * (4 * F::L + 16);
    constexpr auto kernel = [] {
        if constexpr (std::is_same_v<F, pkf::A> && Warps == 11 && Groups == 2 && Depth == 3 && Lead == 1)
            return project_grouped_16<SelfReset, Pdl>;
        else
            return project<F, Warps, Groups, Depth, Lead, SelfReset, Pdl>;
    }();
    uint32_t* counts = nullptr;
    if constexpr (SelfReset) {
        counts = ext_counts;
    } else {
        counts = reinterpret_cast<uint32_t*>(scratch + sums * tiles * Groups * 128);
        clear_counts<<<(tiles + 127) / 128, 128, 0, stream>>>(counts, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if constexpr (smem > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    const dim3 grid = grouped ? dim3((4 * tiles + Warps - 1) / Warps) : dim3((tiles + Warps - 1) / Warps, 4);
    if constexpr (Pdl) {
        gq::launch_pdl(grid, dim3(Warps * 32), smem, stream, kernel,
                       input, angles, positions, stored, output, rows, scratch, counts);
    } else {
        kernel<<<grid, Warps * 32, smem, stream>>>(input, angles, positions, stored, output, rows, scratch, counts);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// Stage the 64 rotary coordinates once per attention head in projection scratch.

template <int Heads>
__global__ void project_rotary(const uint8_t* x, const float* angles, RotaryRows positions, uint8_t* tails) {
    const int row = blockIdx.x, head = threadIdx.x / 4, part = threadIdx.x % 4;
    W8 v, co, si;
    ldx(v, x + ((row * Heads + head) * 512 + 448 + 16 * part) * 2);
    const int64_t p = positions.lookup(row);
    const auto* rot = angles + p * 64 + part * 8;
    ldx(co, reinterpret_cast<const uint8_t*>(rot));
    ldx(si, reinterpret_cast<const uint8_t*>(rot + 32));
#pragma unroll
    for (int i = 0; i < 8; i++)
        v.v[i] = unrot(v.v[i], __uint_as_float(co.v[i]), __uint_as_float(si.v[i]));
    gq::stg256(tails + row * Heads * 128 + threadIdx.x * 32, v);
}

// Each warp owns the same K segment of N adjacent output tiles and
// reuses its activation fragments across all of them.
template <class F, int H, int N>
__global__ __launch_bounds__(256) void project_wide(const uint8_t* x, const uint8_t* tails,
                                                    const uint8_t* weights, uint16_t* out, int rows) {
    constexpr bool grouped = F::GROUPS > 1;
    static_assert(F::NSEG == 8 && 64 % N == 0);
    using FD = pkf::Feed<F, 1, 1, 1>;
    extern __shared__ __align__(128) uint8_t buffer[];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = lane & 3, g = lane >> 2;
    const int rho = blockIdx.x * N;
    const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(buffer) + w * FD::MB * 4;
    FD fd[N];
#pragma unroll
    for (int n = 0; n < N; n++) {
        fd[n].init(weights, rho + n, w, w, lane);
        fd[n].head();
    }
    const int group = grouped ? rho / 64 : 0;
    constexpr int stride = F::GROUPS * F::K;
    const uint8_t* xp[H];
#pragma unroll
    for (int h = 0; h < H; h++) {
        const int col = min(g + 8 * h, rows - 1);
        xp[h] = x + 2 * (col * stride + group * F::K + w * F::L + 32 * q);
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
        fd[n].more();
        fd[n].masks(xpb + n * 8 * FD::MB * 4);
    }
    __syncwarp();
    float c[N][H][4] = {};
#pragma unroll
    for (int s = 0; s < F::ST; s++) {
        W8 A[N], B[N];
#pragma unroll
        for (int n = 0; n < N; n++) {
            fd[n].get(s, xpb + n * 8 * FD::MB * 4, A[n], B[n]);
            fd[n].next(s);
        }
#pragma unroll
        for (int z = 0; z < 2; z++) {
            uint32_t a[N][4][4];
#pragma unroll
            for (int n = 0; n < N; n++) {
                const uint16_t e0 = fd[n].e8(s, 0) * 0x101u, e1 = fd[n].e8(s, 1) * 0x101u;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int u = z * 4 + j;
                    a[n][j][0] = up_lo(A[n].v[u], e0);
                    a[n][j][1] = up_lo(B[n].v[u], e1);
                    a[n][j][2] = up_hi(A[n].v[u], e0);
                    a[n][j][3] = up_hi(B[n].v[u], e1);
                }
            }
#pragma unroll
            for (int h = 0; h < H; h++) {
                W8 v;
                const auto* src = xp[h] + s * 256 + z * 32;
                if (grouped && s == 3 && q >= 2)
                    src = tails + (min(g + 8 * h, rows - 1) * F::GROUPS * 8 + group * 8 + w) * 128
                          + (q - 2) * 64 + z * 32;
                ldx(v, src);
#pragma unroll
                for (int n = 0; n < N; n++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const auto& u = a[n][j];
                        mma(c[n][h], u[0], u[1], u[2], u[3], v.v[2 * j], v.v[2 * j + 1]);
                    }
            }
        }
    }
    // Reuse the exception mask storage for the eight partial sums.
    __syncthreads();
    auto* p = reinterpret_cast<float4*>(buffer);
#pragma unroll
    for (int n = 0; n < N; n++)
#pragma unroll
        for (int h = 0; h < H; h++)
            p[((n * H + h) * 8 + w) * 32 + lane] =
                make_float4(c[n][h][0], c[n][h][1], c[n][h][2], c[n][h][3]);
    __syncthreads();
    if (w >= H) return;
#pragma unroll
    for (int n = 0; n < N; n++) {
        const int row = 16 * (rho + n) + g;
        // Match each 16-row call, including its final group of at most eight rows.
        const bool small = (w / 2) * 16 + 8 >= rows;
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j++)
                v[j] = reinterpret_cast<float*>(&p[((n * H + w) * 8 + j) * 32 + lane])[i];
            float sum = v[0];
#pragma unroll
            for (int j = 1; j < 8; j++) sum += v[j];
            if (small) sum = (((v[0] + v[4]) + (v[1] + v[5])) + (v[2] + v[6])) + (v[3] + v[7]);
            r[i] = sum;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int col = 8 * w + 2 * q + (i & 1);
            if (col < rows) out[col * F::N + row + (i / 2) * 8] = to_bf(r[i]);
        }
    }
}

template <class F, int H, int N>
void launch_wide(const uint8_t* x, const float* angles, RotaryRows positions,
                 const uint8_t* weights, uint16_t* out, int rows, cudaStream_t stream, float* scratch) {
    constexpr int masks = F::ST * 256 * 8, sums = H * 32 * sizeof(float4) * 8;
    constexpr int smem = N * (sums > masks ? sums : masks);
    auto kernel = project_wide<F, H, N>;
    if constexpr (smem > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    uint8_t* tails = nullptr;
    if constexpr (F::GROUPS > 1) {
        constexpr int heads = F::GROUPS * 8;
        static_assert(H * 8 * heads * 128 + 16 <= (F::N / 16) * 4 * 128 * sizeof(float));
        tails = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(scratch) + 31) & ~uintptr_t(31));
        project_rotary<heads><<<rows, heads * 4, 0, stream>>>(x, angles, positions, tails);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    kernel<<<F::N / 16 / N, 256, smem, stream>>>(x, tails, weights, out, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace sg
