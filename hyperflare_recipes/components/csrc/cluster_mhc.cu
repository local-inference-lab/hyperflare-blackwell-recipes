// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// Five blocks exchange row sums in cluster memory. Arithmetic order and rounding
// are explicit, including the BF16 boundaries between the two mixing operations.
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <optional>

namespace {
static __device__ __forceinline__ float hc_fm(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
static __device__ __forceinline__ float hc_ml(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float hc_ad(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float hc_sb(float a, float b) {
    float r;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float hc_dv(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float hc_rq(float a) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
static __device__ __forceinline__ float hc_ez(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
static __device__ __forceinline__ float hc_rc(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
static __device__ __forceinline__ float hc_rr(float a) {
    float r;
    asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
static __device__ __forceinline__ uint32_t hc_pk(float hi, float lo) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
static __device__ __forceinline__ uint32_t hc_tf(float a) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}
static __device__ __forceinline__ float hc_lo(uint32_t v) { return __uint_as_float(v << 16); }
static __device__ __forceinline__ float hc_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
template <int D>
static __device__ __forceinline__ float hc_bf(float a) {
    return __shfl_xor_sync(0xffffffffu, a, D);
}
struct Hc4 {
    uint32_t v[4];
};
struct Hf4 {
    float v[4];
};
static __device__ __forceinline__ Hc4 hc_ld(const void* p) {
    const uint4 x = *static_cast<const uint4*>(p);
    return {{x.x, x.y, x.z, x.w}};
}
static __device__ __forceinline__ Hf4 hc_lf(const float* p) {
    const float4 x = *reinterpret_cast<const float4*>(p);
    return {{x.x, x.y, x.z, x.w}};
}

constexpr int HC_CL = 5, HC_COL = 4, kHcS = 32, kHcQ = 8, kHcT = 256, kHcW = 2;

template <typename Kernel, typename... Args>
inline void launch_cluster_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                               Kernel kernel, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim = {HC_CL, 1u, 1u};
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}
struct alignas(8) HcW {
    uint32_t v[2];
};
static __device__ __forceinline__ HcW hc_lw(const uint16_t* p) {
    uint2 x = *reinterpret_cast<const uint2*>(p);
    return {{x.x, x.y}};
}
static __device__ __forceinline__ void hc_sw(uint16_t* p, const HcW& x) {
    *reinterpret_cast<uint2*>(p) = make_uint2(x.v[0], x.v[1]);
}
template <typename F>
static __device__ __forceinline__ float hc_split(float s, F f) {
    s = f(s, hc_bf<1>(s));
    s = f(s, hc_bf<2>(s));
    s = f(s, hc_bf<4>(s));
    return s;
}

static __device__ __forceinline__ uint32_t hc_e4(float hi, float lo) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// Encode the rounded BF16 result. Eight adjacent lanes share one scale.
// Each warp owns an entire 128-column tile for its row, including its share
// of the unused rows in the physical MMA scale buffer.
static __device__ __forceinline__ void encode_row(const HcW& v, int row, int col, int rows,
                                                 uint8_t* values, uint8_t* compact, uint8_t* mma) {
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < kHcW; ++h)
        m = fmaxf(m, fmaxf(fabsf(hc_lo(v.v[h])), fabsf(hc_hi(v.v[h]))));
    m = hc_split(m, [](float a, float b) { return fmaxf(a, b); });
    uint32_t u = __float_as_uint(hc_ml(fmaxf(m, 1e-4f), 0.0022321429569274187088f));
    if (u & 0x7fffffu) u = (u + 0x800000u) & 0x7f800000u;
    const uint32_t k = (u >> 23) & 255u;
    float inv;
    asm("ex2.approx.f32 %0, %1;" : "=f"(inv) : "f"(float(127 - int(k))));
    uint32_t f[kHcW];
#pragma unroll
    for (int h = 0; h < kHcW; ++h)
        f[h] = hc_e4(hc_ml(inv, hc_hi(v.v[h])), hc_ml(inv, hc_lo(v.v[h])));
    *reinterpret_cast<uint32_t*>(values + row * 5120 + col) = f[0] | (f[1] << 16);

    const int lane = threadIdx.x & 31;
    uint32_t scales = k | (__shfl_sync(0xffffffffu, k, 8) << 8) |
                      (__shfl_sync(0xffffffffu, k, 16) << 16) | (__shfl_sync(0xffffffffu, k, 24) << 24);
    constexpr uint32_t pad = 0x7f7f7f7fu;
    auto tile = reinterpret_cast<uint4*>(mma) + (col / 128) * 32;
    if (!lane) {
        *reinterpret_cast<uint32_t*>(compact + row * 160 + col / 32) = scales;
        tile[row] = make_uint4(scales, pad, pad, pad);
    }
    const int i = rows + row + rows * lane;
    if (i < 32) tile[i] = make_uint4(pad, pad, pad, pad);
}

template <bool Encode>
__global__ __launch_bounds__(256)
    __cluster_dims__(5) void post_norm(const uint16_t* a, const uint16_t* res, const float* post,
                                       const float* comb, const float* inc, uint16_t* out,
                                       const uint16_t* norm, uint16_t* y, float norm_eps,
                                       uint8_t* values, uint8_t* compact, uint8_t* mma,
                                       const uint16_t* addend) {
    __shared__ float ss[160];
    const int row = blockIdx.x / HC_CL, part = blockIdx.x % HC_CL, t = threadIdx.x, l = t & 31,
              col = part * kHcS * 32 + t * HC_COL;
    // All mutable inputs, including the residual, may come from the preceding launch.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    const uint16_t* rp = res + static_cast<size_t>(row) * 20480 + col;
    HcW r[4];
    Hf4 c[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        r[i] = hc_lw(rp + i * 5120);
        c[i] = hc_lf(comb + row * 16 + i * 4);
    }
    const Hf4 p = hc_lf(post + row * 4), in = hc_lf(inc + row * 4);
    const HcW w = hc_lw(norm + col);
    HcW x = hc_lw(a + static_cast<size_t>(row) * 5120 + col);
    if (addend) {
        // The separate shared and routed outputs meet at a BF16 rounding boundary.
        const HcW shared = hc_lw(addend + static_cast<size_t>(row) * 5120 + col);
#pragma unroll
        for (int h = 0; h < kHcW; ++h)
            asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(x.v[h]) : "r"(x.v[h]), "r"(shared.v[h]));
    }
    HcW o[4], v;
    float e[HC_COL];
#pragma unroll
    for (int h = 0; h < kHcW; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float lo = hc_ml(hc_lo(r[0].v[h]), c[0].v[j]), hi = hc_ml(hc_hi(r[0].v[h]), c[0].v[j]);
            lo = hc_fm(hc_lo(x.v[h]), p.v[j], lo);
            hi = hc_fm(hc_hi(x.v[h]), p.v[j], hi);
#pragma unroll
            for (int i = 1; i < 4; i++) {
                lo = hc_fm(hc_lo(r[i].v[h]), c[i].v[j], lo);
                hi = hc_fm(hc_hi(r[i].v[h]), c[i].v[j], hi);
            }
            o[j].v[h] = hc_pk(hi, lo);
        }
        float lo = hc_ml(hc_lo(o[1].v[h]), in.v[1]), hi = hc_ml(hc_hi(o[1].v[h]), in.v[1]);
        lo = hc_fm(hc_lo(o[0].v[h]), in.v[0], lo);
        hi = hc_fm(hc_hi(o[0].v[h]), in.v[0], hi);
        lo = hc_fm(hc_lo(o[2].v[h]), in.v[2], lo);
        hi = hc_fm(hc_hi(o[2].v[h]), in.v[2], hi);
        lo = hc_fm(hc_lo(o[3].v[h]), in.v[3], lo);
        hi = hc_fm(hc_hi(o[3].v[h]), in.v[3], hi);
        v.v[h] = hc_pk(hi, lo);
        const float vl = hc_lo(v.v[h]), vh = hc_hi(v.v[h]);
        e[2 * h] = hc_ml(vl, vl);
        e[2 * h + 1] = hc_ml(vh, vh);
    }
    uint16_t* op = out + static_cast<size_t>(row) * 20480 + col;
    float s = hc_ad(hc_ad(e[0], e[1]), hc_ad(e[2], e[3]));
    s = hc_split(s, [](float x, float y) { return hc_ad(x, y); });
    // every block needs all 160 sums of its row; the lanes of a split share the stores to the blocks of the
    // cluster
    {
        const int u = t % kHcQ;
        const auto cl = cooperative_groups::this_cluster();

        cl.sync();
        if (u < HC_CL) cl.map_shared_rank(ss, u)[part * kHcS + t / kHcQ] = s;
        // the barrier's release waits for all earlier writes of the thread, so the large ones to global
        // memory come after the arrival: nobody in the cluster reads them
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#pragma unroll
        for (int j = 0; j < 4; j++) hc_sw(op + j * 5120, o[j]);
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    // sixteen sums of ten splits in the package's order, one per lane, then its butterfly; every warp does it
    // for itself, which saves a second barrier
    const int g = (l & 15) * 10;
    float q = hc_ad(0.0f, ss[g]);
#pragma unroll
    for (int i = 1; i < 10; i++) q = hc_ad(q, ss[g + i]);
    q = hc_ad(q, hc_bf<1>(q));
    q = hc_ad(q, hc_bf<2>(q));
    q = hc_ad(q, hc_bf<4>(q));
    q = hc_ad(q, hc_bf<8>(q));
    const float inv = hc_rq(hc_ad(hc_dv(q, 5120.0f), norm_eps));
#pragma unroll
    for (int h = 0; h < kHcW; h++)
        v.v[h] = hc_pk(hc_ml(hc_ml(inv, hc_hi(v.v[h])), hc_hi(w.v[h])),
                       hc_ml(hc_ml(inv, hc_lo(v.v[h])), hc_lo(w.v[h])));

    hc_sw(y + static_cast<size_t>(row) * 5120 + col, v);
    if constexpr (Encode) encode_row(v, row, col, gridDim.x / HC_CL, values, compact, mma);
}

static __device__ __forceinline__ void hc_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                              uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 x 4 exchange inside a lane quad: afterwards lane i of the quad holds word i of lanes 0..3
static __device__ __forceinline__ void hc_tr(uint32_t (&m)[4], int l) {
    const bool o1 = l & 1, o2 = l & 2;
    uint32_t s, u;
    s = o1 ? m[0] : m[1];
    u = o1 ? m[2] : m[3];
    s = __shfl_xor_sync(0xffffffffu, s, 1);
    u = __shfl_xor_sync(0xffffffffu, u, 1);
    if (o1) {
        m[0] = s;
        m[2] = u;
    } else {
        m[1] = s;
        m[3] = u;
    }
    s = o2 ? m[0] : m[2];
    u = o2 ? m[1] : m[3];
    s = __shfl_xor_sync(0xffffffffu, s, 2);
    u = __shfl_xor_sync(0xffffffffu, u, 2);
    if (o2) {
        m[0] = s;
        m[1] = u;
    } else {
        m[2] = s;
        m[3] = u;
    }
}

// A cluster handles ten splits of 32 columns each. Rank v / 5 sums
// coefficient v across the ten splits; the last block combines 16 clusters.
__global__ __launch_bounds__(192)
    __cluster_dims__(5) void coefficients(const uint16_t* out, const float* fn, const float* scale,
                                          const float* bias, float* pre, float* post, float* comb, int rows,
                                          float* partials, uint32_t* arrived, float rms_eps, float eps) {
    // [peer][local split, row, coefficient] plus padding to a vector boundary.
    __shared__ __align__(16) float loc[5][160], part[5 * 160];
    __shared__ uint32_t fin;
    const int l = threadIdx.x & 31, W = threadIdx.x >> 5, tr = W / 3, n3 = W - 3 * tr, q = l & 3, rr = l >> 2,
              r0 = rr, rl = r0 + (q & 2 ? 8 : 0);
    const int group = blockIdx.x / 5, me = blockIdx.x % 5, sp = me * 2 + tr, col = (group * 10 + sp) * 32,
              n0 = n3 * 8 + q * 2;
    const bool live = rl < rows;
    const auto cl = cooperative_groups::this_cluster();
    const float bi = l > 0 && l < 25 ? bias[l - 1] : 0.0f,
                sk = scale[l < 5   ? 0
                           : l < 9 ? 1
                                   : 2];  // value l of a row: its gain and offset, for the end
    uint32_t f[8][4];
    {
        Hf4 B[8];
        const float* fp = fn + static_cast<size_t>(n3 * 8 + rr) * 20480 + col + q * 4;
#pragma unroll
        for (int j = 0; j < 8; j++) B[j] = hc_lf(fp + (j >> 1) * 5120 + (j & 1) * 16);
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) f[j][i] = __float_as_uint(B[j].v[i]);
            hc_tr(f[j], l);
        }
    }
    cudaGridDependencySynchronize();
    Hc4 A[8];
    const uint16_t* ap = out + static_cast<size_t>(live ? rl : 0) * 20480 + col + (q & 1) * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (live)
            A[j] = hc_ld(ap + (j >> 1) * 5120 + (j & 1) * 16);
        else
            A[j] = {{0u, 0u, 0u, 0u}};
    }
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f}, hi[4], lo[4], sm = 0.0f;
    if (n3 == 0) {  // squares of the four streams, 2 x 8 columns per lane
        float u[2];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float e[8];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const uint32_t v0 = A[c].v[h], v1 = A[c + 2].v[h], v2 = A[c + 4].v[h], v3 = A[c + 6].v[h];
                float x = hc_ml(hc_lo(v1), hc_lo(v1)), y = hc_ml(hc_hi(v1), hc_hi(v1));
                x = hc_fm(hc_lo(v0), hc_lo(v0), x);
                y = hc_fm(hc_hi(v0), hc_hi(v0), y);
                x = hc_fm(hc_lo(v2), hc_lo(v2), x);
                y = hc_fm(hc_hi(v2), hc_hi(v2), y);
                e[2 * h] = hc_fm(hc_lo(v3), hc_lo(v3), x);
                e[2 * h + 1] = hc_fm(hc_hi(v3), hc_hi(v3), y);
            }
            float z = hc_ad(hc_ad(hc_ad(e[0], e[1]), hc_ad(e[2], e[3])),
                            hc_ad(hc_ad(e[4], e[5]), hc_ad(e[6], e[7])));
            u[c] = hc_ad(z, hc_bf<1>(z));
        }
        sm = hc_ad(u[0], u[1]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        // A[j] of the quad: rows r0 (lanes 0, 1) and r0 + 8 (lanes 2, 3), eight columns each for matrix steps
        // 2j (lanes 0, 2) and 2j + 1 (lanes 1, 3)
        uint32_t m[4] = {(A[j].v[0] & 0xffffu) | A[j].v[2] << 16, A[j].v[0] >> 16 | (A[j].v[2] & 0xffff0000u),
                         (A[j].v[1] & 0xffffu) | A[j].v[3] << 16,
                         A[j].v[1] >> 16 | (A[j].v[3] & 0xffff0000u)};
        hc_tr(m, l);
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const uint32_t a[4] = {m[k] << 16, m[k + 2] << 16, m[k] & 0xffff0000u, m[k + 2] & 0xffff0000u};
            const float b0 = __uint_as_float(f[j][2 * k]), b1 = __uint_as_float(f[j][2 * k + 1]);
            const uint32_t h0 = hc_tf(b0), h1 = hc_tf(b1);
            const uint32_t l0 = hc_tf(hc_sb(b0, __uint_as_float(h0))),
                           l1 = hc_tf(hc_sb(b1, __uint_as_float(h1)));
            if (!(j & 1) && !k) {
#pragma unroll
                for (int i = 0; i < 4; i++) hi[i] = lo[i] = 0.0f;
            }
            hc_mma(hi, a, h0, h1);
            hc_mma(lo, a, l0, l1);
        }
        if (j & 1) {
#pragma unroll
            for (int i = 0; i < 4; i++) tot[i] = hc_ad(tot[i], hc_ad(hi[i], lo[i]));
        }
    }

    const int nr = rows, n4 = (2 * nr * 5 + 3) / 4;
    {
        auto put = [&](int v, int row, float x) { loc[v / 5][(tr * nr + row) * 5 + v % 5] = x; };
        if (rr < nr) {
            put(1 + n0, rr, tot[0]);
            put(2 + n0, rr, tot[1]);
        }
        if (rr + 8 < nr) {
            put(1 + n0, rr + 8, tot[2]);
            put(2 + n0, rr + 8, tot[3]);
        }
        if (n3 == 0 && live && !(q & 1)) put(0, rl, sm);

        if ((nr & 1) && threadIdx.x < 10) loc[threadIdx.x / 2][10 * nr + threadIdx.x % 2] = 0.f;
        // All destination blocks must be resident before the first peer write.
        cl.sync();
        for (int c = threadIdx.x; c < 5 * n4; c += 192) {
            const int o = c / n4, k = c % n4;
            auto* dst = cl.map_shared_rank(part, o) + me * 160 + k * 4;
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&loc[o][k * 4]);
        }
    }
    cl.sync();
    if (threadIdx.x < 80) {
        const int row = threadIdx.x / 5, k = threadIdx.x % 5;
        if (row < nr) {
            float z = 0.0f;
#pragma unroll
            for (int s = 0; s < 10; s++) z = hc_ad(z, part[(s >> 1) * 160 + ((s & 1) * nr + row) * 5 + k]);
            partials[(row * 16 + group) * 32 + me * 5 + k] = z;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // The arrival counter publishes all prior writes to the last block, which resets it.
        uint32_t k;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                     : "=r"(k)
                     : "l"(arrived), "r"(1u)
                     : "memory");
        const bool last = (k + 1u == gridDim.x);
        if (last) asm volatile("st.release.gpu.global.u32 [%0], 0;" ::"l"(arrived) : "memory");
        fin = last;
    }
    __syncthreads();
    if (!fin) return;
    // Reuse cluster scratch for the 16 logits per row after the peer stores.
    float* run = part;
#pragma unroll 1
    for (int r = W; r < rows; r += 12) {
        float v[2] = {0.0f, 0.0f}, x[2][16];
        const bool two = r + 6 < rows;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const bool load = l < 25 && (!h || two);
            const float* g = partials + (load ? (r + 6 * h) * 512 + l : 0);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                x[h][i] = 0.0f;
                if (load)
                    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(x[h][i]) : "l"(g + i * 32));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (h && !two) break;
            const int rh = r + 6 * h;
#pragma unroll
            for (int i = 0; i < 16; i++) v[h] = hc_ad(v[h], x[h][i]);
            const float inv = hc_rq(hc_ad(hc_dv(__shfl_sync(0xffffffffu, v[h], 0), 20480.0f), rms_eps));
            const float w = hc_fm(hc_ml(inv, v[h]), sk, bi);
            if (l > 0 && l < 9) {
                const float e1 = hc_ad(hc_ez(hc_ml(w, -1.4426950216293334961f)), 1.0f);
                if (l < 5)
                    pre[rh * 4 + l - 1] = hc_ad(hc_rr(e1), eps);
                else
                    post[rh * 4 + l - 5] = hc_dv(2.0f, e1);
            }
            if (l > 8 && l < 25) run[rh * 16 + l - 9] = w;
        }
    }
    __syncthreads();
    if (threadIdx.x < rows) {  // threads 0..rows-1: one row each
        const int r = threadIdx.x;
        float c[16];
        const float* h = run + r * 16;
#pragma unroll
        for (int i = 0; i < 16; i++) c[i] = h[i];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {  // softmax of each group of four
            float m0 = c[i + 1] > c[i] ? c[i + 1] : c[i], m1 = c[i + 3] > c[i + 2] ? c[i + 3] : c[i + 2];
            const float m = m1 > m0 ? m1 : m0;
#pragma unroll
            for (int k = 0; k < 4; k++) c[i + k] = hc_ez(hc_ml(hc_sb(c[i + k], m), 1.4426950216293334961f));
            const float z = hc_rc(hc_ad(hc_ad(c[i], c[i + 1]), hc_ad(c[i + 2], c[i + 3])));
#pragma unroll
            for (int k = 0; k < 4; k++) c[i + k] = hc_fm(c[i + k], z, eps);
        }
        auto cols = [&]() {
            float z[4];
#pragma unroll
            for (int k = 0; k < 4; k++)
                z[k] = hc_rc(hc_ad(hc_ad(hc_ad(c[k], c[4 + k]), hc_ad(c[8 + k], c[12 + k])), eps));
#pragma unroll
            for (int i = 0; i < 16; i++) c[i] = hc_ml(c[i], z[i & 3]);
        };
        auto lines = [&]() {
            float z[4];
#pragma unroll
            for (int k = 0; k < 4; k++)
                z[k] = hc_rc(
                    hc_ad(hc_ad(hc_ad(c[4 * k], c[4 * k + 1]), hc_ad(c[4 * k + 2], c[4 * k + 3])), eps));
#pragma unroll
            for (int i = 0; i < 16; i++) c[i] = hc_ml(c[i], z[i >> 2]);
        };
        cols();
#pragma unroll 1
        for (int it = 0; it < 19; it++) {
            lines();
            cols();
        }
#pragma unroll
        for (int i = 0; i < 16; i += 4)
            *reinterpret_cast<float4*>(comb + r * 16 + i) = make_float4(c[i], c[i + 1], c[i + 2], c[i + 3]);
    }
}

using T = const at::Tensor&;
constexpr auto bf = at::kBFloat16, fp = at::kFloat;

int check_residual(T r) {
    TORCH_CHECK(r.is_cuda() && r.dim() == 3 && r.size(0) >= 1 && r.size(0) <= 16 && r.size(1) == 4 &&
                    r.size(2) == 5120 && r.is_contiguous() && r.scalar_type() == bf &&
                    uintptr_t(r.data_ptr()) % 16 == 0,
                "expected aligned contiguous BF16 CUDA residual [1..16, 4, 5120]");
    return int(r.size(0));
}

void check(T t, T r, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == r.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    t.is_contiguous() && uintptr_t(t.data_ptr()) % 16 == 0,
                "invalid cluster mHC operand: expected ", dtype, " ", shape, " on ", r.device());
}

void separate(std::initializer_list<const at::Tensor*> inputs,
              std::initializer_list<const at::Tensor*> outputs) {
    for (auto it = outputs.begin(); it != outputs.end(); ++it) {
        for (auto* t : inputs) at::assert_no_overlap(**it, *t);
        for (auto prev = outputs.begin(); prev != it; ++prev) at::assert_no_overlap(**it, **prev);
    }
}

template <bool Encode>
void mix(T x, T r, T post, T comb, T inc, T norm, double norm_eps, T out, T y,
         const at::Tensor* values, const at::Tensor* compact, const at::Tensor* mma,
         const std::optional<at::Tensor>& addend) {
    const int n = check_residual(r);
    c10::cuda::CUDAGuard guard(r.device());
    check(x, r, bf, {n, 5120});
    check(post, r, fp, {n, 4});
    check(comb, r, fp, {n, 4, 4});
    check(inc, r, fp, {n, 4});
    check(norm, r, bf, {5120});
    check(out, r, bf, r.sizes());
    check(y, r, bf, x.sizes());
    if (addend) {
        check(*addend, r, bf, x.sizes());
        separate({&*addend}, {&out, &y});
        if constexpr (Encode) separate({&*addend}, {values, compact, mma});
    }
    if constexpr (Encode) {
        check(*values, r, at::kFloat8_e4m3fn, {n, 5120});
        check(*compact, r, at::kByte, {1, n, 160});
        check(*mma, r, at::kByte, {1, 1, 40, 32, 4, 4});
        separate({&x, &r, &post, &comb, &inc, &norm}, {&out, &y, values, compact, mma});
    } else {
        separate({&x, &r, &post, &comb, &inc, &norm}, {&out, &y});
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_cluster_pdl(
        dim3(n * HC_CL), dim3(kHcT), 0, stream, post_norm<Encode>,
        static_cast<const uint16_t*>(x.data_ptr()), static_cast<const uint16_t*>(r.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(), inc.data_ptr<float>(),
        static_cast<uint16_t*>(out.data_ptr()), static_cast<const uint16_t*>(norm.data_ptr()),
        static_cast<uint16_t*>(y.data_ptr()), float(norm_eps),
        Encode ? static_cast<uint8_t*>(values->data_ptr()) : nullptr,
        Encode ? compact->data_ptr<uint8_t>() : nullptr, Encode ? mma->data_ptr<uint8_t>() : nullptr,
        addend ? static_cast<const uint16_t*>(addend->data_ptr()) : nullptr);
}

void mix_out(T x, T r, T post, T comb, T inc, T norm, double norm_eps, T out, T y,
             const std::optional<at::Tensor>& addend) {
    mix<false>(x, r, post, comb, inc, norm, norm_eps, out, y, nullptr, nullptr, nullptr, addend);
}

void mix_encoded_out(T x, T r, T post, T comb, T inc, T norm, double norm_eps, T out, T y,
                     T values, T compact, T mma, const std::optional<at::Tensor>& addend) {
    mix<true>(x, r, post, comb, inc, norm, norm_eps, out, y, &values, &compact, &mma, addend);
}

// Keep the captured program entirely in kernel nodes.
__global__ void reset_count(uint32_t* count) {
    *count = 0;
}

void coefficients_out(T r, T fn, T scale, T bias, double rms_eps, double eps, T partials, T arrived, T pre,
                      T post, T comb, bool reset_arrived) {
    const int n = check_residual(r);
    c10::cuda::CUDAGuard guard(r.device());
    check(fn, r, fp, {24, 20480});
    check(scale, r, fp, {3});
    check(bias, r, fp, {24});
    check(partials, r, fp, {n, 16, 32});
    check(arrived, r, at::kInt, {1});
    check(pre, r, fp, {n, 4});
    check(post, r, fp, {n, 4});
    check(comb, r, fp, {n, 4, 4});
    separate({&r, &fn, &scale, &bias}, {&partials, &arrived, &pre, &post, &comb});
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (reset_arrived) {
        reset_count<<<1, 1, 0, stream>>>(static_cast<uint32_t*>(arrived.data_ptr()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    launch_cluster_pdl(
        dim3(80), dim3(192), 0, stream, coefficients,
        static_cast<const uint16_t*>(r.data_ptr()), fn.data_ptr<float>(), scale.data_ptr<float>(),
        bias.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(), n,
        partials.data_ptr<float>(), static_cast<uint32_t*>(arrived.data_ptr()), float(rms_eps), float(eps));
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(flare, m) {
    m.def(
        "cluster_mix_out(Tensor x, Tensor r, Tensor post, Tensor comb, Tensor inc, Tensor norm, "
        "float norm_eps, Tensor(a!) out, Tensor(b!) y, Tensor? addend=None) -> ()");
    m.def(
        "cluster_mix_encoded_out(Tensor x, Tensor r, Tensor post, Tensor comb, Tensor inc, Tensor norm, "
        "float norm_eps, Tensor(a!) out, Tensor(b!) y, Tensor(c!) values, Tensor(d!) compact, Tensor(e!) mma, "
        "Tensor? addend=None) -> ()");
    m.def(
        "cluster_coefficients_out(Tensor r, Tensor fn, Tensor scale, Tensor bias, float rms_eps, float eps, "
        "Tensor(a!) partials, Tensor(b!) arrived, Tensor(c!) pre, Tensor(d!) post, Tensor(e!) comb, "
        "bool reset_arrived=True) -> ()");
}
TORCH_LIBRARY_IMPL(flare, CUDA, m) {
    m.impl("cluster_mix_out", TORCH_FN(mix_out));
    m.impl("cluster_mix_encoded_out", TORCH_FN(mix_encoded_out));
    m.impl("cluster_coefficients_out", TORCH_FN(coefficients_out));
}
