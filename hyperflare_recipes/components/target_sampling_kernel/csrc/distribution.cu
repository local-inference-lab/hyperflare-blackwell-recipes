// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "launch.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda/atomic>

namespace target {
constexpr float INF = __builtin_huge_valf();
// Each row owns its partials. Stream dependencies publish them without a
// grid barrier or a requirement that all blocks be resident simultaneously.
struct Row {
    float2 part[G];
    float top[G];
    int bad[G];
    float lane[T], mass[32];
    float pivot, maximum, inv, threshold, minimum;
};
static_assert(sizeof(Row) <= row_bytes);
static_assert(SLICE % 4 == 0 && R * G >= V && V % 4 == 0);
struct F2Op {
    __device__ __forceinline__ float2 operator()(const float2 &a, const float2 &b) const {
        if (isinf(a.x))
            return b;
        if (isinf(b.x))
            return a;
        const float m = max(a.x, b.x);
        const float d = a.y * __expf(a.x - m) + b.y * __expf(b.x - m);
        return make_float2(m, d);
    }
};
struct MaxOp {
    __device__ __forceinline__ float operator()(const float &a, const float &b) const { return max(a, b); }
};
union Tmp {
    cub::BlockReduce<float, T>::TempStorage f;
    cub::BlockReduce<float2, T>::TempStorage f2;
};
__device__ __forceinline__ float divrn(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// FlashInfer builds softmax and AIR top-p with --use_fast_math. Match
// those two reciprocals without changing the rounded divisions in the
// score penalties, temperature scaling or final min-p normalization.
__device__ __forceinline__ float filter_reciprocal(float x) {
    return __fdividef(1.f, x);
}

// FlashInfer stores softmax probabilities with subnormal products flushed
// to zero. Use that same probability in the radix bins, mass and min-p.
__device__ __forceinline__ float probability(float delta, float inv) {
    float p;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(__expf(delta)), "f"(inv));
    return p;
}

struct Score {
    const float *L;
    const int *H;
    const int64_t *C;
    const unsigned *M;
    float temp, rep, pres, freq;
    int col;
    bool neutral, one, gram, empty;
    __device__ Score(const In &a, int pid, int safe) {
        const int row = pid / a.width;
        col = pid % a.width;
        const int64_t source = a.indices ? a.indices[pid] : pid;
        L = a.logits + source * V;
        H = a.hist + int64_t(safe) * V;
        C = a.cand;
        if (col)
            C += int64_t(row) * a.cstride;
        M = a.gmask + int64_t(safe) * (V / 32);
        const float *P = a.params + safe * 6;
        temp = P[0] > 0 ? P[0] : 1.f;
        rep = P[3];
        pres = P[4];
        freq = P[5];
        neutral = rep == 1.f && __float_as_int(pres) == 0 && __float_as_int(freq) == 0;
        one = temp == 1.f;
        gram = a.gen_on[safe] != 0;
        empty = false;
        if (a.index) {
            const int64_t r = a.offsets ? int64_t(a.offsets[row]) + col : pid;
            const int m = r >= 0 && r < a.mask_rows ? a.index[r] : -1;
            if (m >= 0) {
                gram = true;
                empty = m >= a.mask_rows;
                if (!empty)
                    M = a.masks + int64_t(m) * a.mask_stride;
            }
        }
    }
    __device__ __noinline__ float pen(float s, int k) const {
        unsigned count = H[k];
        for (int i = 0; i < col; i++)
            count += C[i] == k;
        int n = static_cast<int>(count);
        if (n > 0)
            s = s > 0 ? divrn(s, rep) : __fmul_rn(s, rep);
        const float b = n > 0 ? 1.f : 0.f;
        s = __fsub_rn(s, __fmul_rn(b, pres));
        return __fsub_rn(s, __fmul_rn((float)n, freq));
    }
    __device__ __forceinline__ float one_(float s, int k) const {
        if (!neutral)
            s = pen(s, k);
        if (!one)
            s = divrn(s, temp);
        if (empty || (gram && !((M[k >> 5] >> (k & 31)) & 1)))
            s = -INF;
        return s;
    }
    __device__ __forceinline__ float4 v4(int k) const {
        float4 v = *(const float4 *)(L + k);
        v.x = one_(v.x, k);
        v.y = one_(v.y, k + 1);
        v.z = one_(v.z, k + 2);
        v.w = one_(v.w, k + 3);
        return v;
    } // four tokens, k a multiple of 4
};

__device__ bool state(const In &a, int pid, int &safe) {
    const int row = pid / a.width, col = pid % a.width;
    const int slot = a.slots[row], live = a.live[0];
    safe = min(max(slot, 0), a.capacity - 1);
    if (row >= live || live > a.batch || safe != slot || a.status[safe] != a.running ||
        a.genr[safe] != a.gens[row] || col >= a.limits[row] || (a.gen_on[safe] && col))
        return false;
    if (a.indices && (a.indices[pid] < 0 || a.indices[pid] >= a.packed))
        return false;
    for (int i = 0; i < live; ++i)
        if (i != row && a.slots[i] == slot && a.gens[i] == a.genr[safe])
            return false;
    for (int i = 0; i < col; ++i) {
        int64_t k = a.cand[row * a.cstride + i];
        if (k < 0 || k >= V)
            return false;
    }
    return true;
}
constexpr int NB = 2048;
using u64 = unsigned long long;
__device__ __forceinline__ unsigned tin(float x) {
    return ~(__float_as_uint(x) ^ ((__float_as_uint(x) & 0x80000000u) ? 0xffffffffu : 0x80000000u));
} // twiddleIn(x, false) of the package: large values first
__device__ __forceinline__ float tout(unsigned b) {
    b = ~b;
    return __uint_as_float(b ^ ((b & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}
__device__ __forceinline__ int sbit(int p) {
    const int s = 32 - (p + 1) * 11;
    return s < 0 ? 0 : s;
}
__device__ inline float hval(unsigned count, unsigned ex, u64 sum) { // calcFloatValue
    u64 x = sum >> 23;
    x = ex == 0 ? x : x + count;
    const unsigned ne = 64 - __clzll(x);
    const int nn = ex == 0 ? 0 : -1;
    ex = ex + ((ne + nn) << 23);
    unsigned m;
    if (x != 0) {
        const int mv = 23 - (ne - 1);
        unsigned k = (1u << (ne - 1)) - 1;
        x = x & k;
        if (mv > 0) {
            x = x << mv;
            k = (1u << 23) - 1;
            m = ((sum & k) >> (ne - 1)) | x;
        } else
            m = x >> (-1 * mv);
    } else
        m = sum;
    return __uint_as_float(ex | m);
}
__device__ __forceinline__ unsigned ord(float x) {
    const unsigned b = __float_as_uint(x);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// A disabled top-k costs one control block per logical row. Active rows
// refine the descending score rank one byte at a time, retaining ties.
__global__ void __launch_bounds__(T) select_k(In a) {
    int pid = blockIdx.x, t = threadIdx.x, safe;
    auto &r = a.scratch[pid];
    if (!state(a, pid, safe) || a.topk[safe] <= 0 || a.topk[safe] >= V) {
        if (!t)
            r.pivot = -INF;
        return;
    }
    const Score sc(a, pid, safe);
    __shared__ int N[256];
    unsigned pre = 0;
    int need = a.topk[safe];
    for (int ps = 0; ps < 4; ++ps) {
        int shift = 24 - 8 * ps;
        if (t < 256)
            N[t] = 0;
        __syncthreads();
        for (int i = 4 * t; i < V; i += 4 * T) {
            float4 q = ps ? *reinterpret_cast<const float4 *>(a.scores + pid * V + i) : sc.v4(i);
            if (!ps)
                *reinterpret_cast<float4 *>(a.scores + pid * V + i) = q;
            const float w[4] = {q.x, q.y, q.z, q.w};
            for (int j = 0; j < 4; ++j) {
                unsigned key = ord(w[j]);
                if (!ps || (key >> (shift + 8)) == pre)
                    atomicAdd(N + ((key >> shift) & 255), 1);
            }
        }
        __syncthreads();
        if (!t) {
            int q = 255;
            while (q > 0 && need > N[q])
                need -= N[q--];
            N[0] = q;
        }
        __syncthreads();
        pre = (pre << 8) | N[0];
        __syncthreads();
    }
    if (!t)
        r.pivot = __uint_as_float(pre & 0x80000000u ? pre & 0x7fffffffu : ~pre);
}

// FlashInfer's online softmax maps sixteen vocabulary slices. Preserve
// its floating-point tree, including both vector iterations per slice.
__global__ void __launch_bounds__(T) score_map(In a) {
    const int b = blockIdx.x, pid = blockIdx.y, t = threadIdx.x;
    Row &r = a.scratch[pid];
    int safe;
    if (!state(a, pid, safe)) {
        if (!t) {
            r.top[b] = -INF;
            r.bad[b] = 1;
            r.part[b] = make_float2(-INF, 0.f);
        }
        return;
    }
    __shared__ Tmp tmp;
    __shared__ float s1[1];
    const Score sc(a, pid, safe);
    const float piv = r.pivot;
    const bool saved = a.topk[safe] > 0 && a.topk[safe] < V;
    auto cut = [&](float s) { return s >= piv ? s : -INF; };
    float den = 0.f, mx = -INF, top = -INF;
    int bad = 0;
#pragma unroll 2
    for (int i = 0; i < (SLICE + 4 * T - 1) / (4 * T); i++) {
        float v[4] = {-INF, -INF, -INF, -INF};
        const int o = (i * T + t) * 4;
        if (o < SLICE) {
            float4 *ptr = reinterpret_cast<float4 *>(a.scores + pid * V + b * SLICE + o);
            const float4 q = saved ? *ptr : sc.v4(b * SLICE + o);
            *ptr = make_float4(cut(q.x), cut(q.y), cut(q.z), cut(q.w));
            v[0] = q.x;
            v[1] = q.y;
            v[2] = q.z;
            v[3] = q.w;
        }
        float m = -INF;
        for (int j = 0; j < 4; j++) {
            bad |= v[j] != v[j] || v[j] == INF;
            v[j] = cut(v[j]);
            m = max(m, v[j]);
        }
        float bm = cub::BlockReduce<float, T>(tmp.f).Reduce(m, MaxOp{});
        if (t == 0)
            s1[0] = bm;
        __syncthreads();
        bm = s1[0];
        top = max(top, bm);
        if (!isinf(bm)) {
            float s = 0.f;
            for (int j = 0; j < 4; j++)
                s += __expf(v[j] - bm);
            const float nm = max(mx, bm);
            den = den * __expf(mx - nm) + s * __expf(bm - nm);
            mx = nm;
        }
        __syncthreads();
    }
    const float d = cub::BlockReduce<float, T>(tmp.f).Sum(den);
    bad = __syncthreads_or(bad);
    if (t == 0) {
        r.part[b] = make_float2(mx, d);
        r.top[b] = top;
        r.bad[b] = bad;
    }
}

// Nucleus filtering uses the same three 11-bit radix passes and integer
// significand histograms as deterministic AIR top-p.
__global__ void __launch_bounds__(T) nucleus(In a) {
    const int pid = blockIdx.x, t = threadIdx.x;
    Row &r = a.scratch[pid];
    __shared__ Tmp tmp;
    __shared__ __align__(16) float sh[8192];
    __shared__ float s1[4];
    float fm, inv;
    float2 q = make_float2(-INF, 0.f);
    float slice_top = -INF;
    int bd = 0;
    if (t < G) {
        q = r.part[t];
        slice_top = r.top[t];
        bd = r.bad[t];
    }
    q = cub::BlockReduce<float2, T>(tmp.f2).Reduce(q, F2Op{});
    if (t == 0) {
        s1[0] = q.x;
        s1[1] = q.y;
    }
    bool bad = __syncthreads_or(bd);
    bool finite = __syncthreads_or(slice_top > -INF);
    bad = bad || !finite;
    fm = s1[0];
    inv = filter_reciprocal(s1[1]);
    __syncthreads();
    if (!t) {
        a.valid[pid] = !bad;
        a.maximum[pid] = bad ? __int_as_float(0x7fffffff) : fm;
        r.maximum = fm;
        r.inv = inv;
    }
    if (bad)
        return;
    int safe = a.slots[pid / a.width];
    float tp = a.params[safe * 6 + 1];
    const float *scores = a.scores + pid * V;
    float thr = 0.f;
    if (tp != 1.0f) { // the three radix passes of the package's top-p
        u64 *H = (u64 *)sh;
        int *N = (int *)(H + NB);
        float *hv = (float *)(N + NB);
        __shared__ float ws[64];
        __shared__ cuda::atomic<float, cuda::thread_scope_block> bsum;
        namespace cg = cooperative_groups;
        cg::thread_block block = cg::this_thread_block();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        float cs = 0.f;
        int len = V;
        unsigned kth = 0;
        for (int ps = 0; ps < 3 && len != 0; ps++) {
            for (int i = t; i < NB; i += T) {
                H[i] = 0;
                N[i] = 0;
            }
            __syncthreads();
            const int sb = sbit(ps), pb = ps ? sbit(ps - 1) : 0;
            const unsigned mk = ps ? (1u << (pb - sb)) - 1 : 0x7ff;
            for (int i = t * 4; i < V; i += 4 * T) {
                const float4 v = *reinterpret_cast<const float4 *>(scores + i);
                auto pr = [&](float x) { return probability(x - fm, inv); };
                const float w[4] = {pr(v.x), pr(v.y), pr(v.z), pr(v.w)};
                for (int j = 0; j < 4; j++) {
                    const unsigned z = tin(w[j]);
                    if (ps && ((z >> pb) << pb) != kth)
                        continue;
                    const int k = (z >> sb) & mk;
                    const u64 m = __float_as_uint(w[j]) & 0x7fffff;
                    if (m)
                        atomicAdd(&H[k], m);
                    atomicAdd(&N[k], 1);
                }
            }
            __syncthreads();

            for (int i = t; i < NB; i += T)
                hv[i] =
                    N[i] ? hval(N[i], __float_as_uint(tout(ps ? kth : (unsigned)i << sb)) & ~0x7fffffu, H[i])
                         : 0.f;
            __syncthreads();
            for (int i = t; i < NB; i += T)
                reduce_store_async(warp, ws + i / 32, hv[i], cg::plus<float>{});
            __syncthreads();
            if (t < 32) {
                reduce_store_async(warp, bsum, ws[t], cg::plus<float>{});
                reduce_update_async(warp, bsum, ws[t + 32], cg::plus<float>{});
            }
            __syncthreads();
            if (ps == 0)
                cs = bsum * tp;
            __syncthreads();
            if (t == 0) {
                float prev = 0;
                int st = 0;
                for (int i = 0; i < 64; i++)
                    if (ws[i]) {
                        st = i;
                        if ((prev + ws[i]) >= cs)
                            break;
                        prev += ws[i];
                    }
                int ti = 0;
                for (int i = st * 32; i < NB; i++)
                    if (N[i]) {
                        ti = i;
                        if ((prev + hv[i]) >= cs)
                            break;
                        prev += hv[i];
                    }
                s1[2] = cs - prev;
                const int n = N[ti];
                N[0] = n;
                N[1] = ti;
            }
            __syncthreads();
            cs = s1[2];
            len = N[0];
            kth |= (unsigned)N[1] << sb;
            __syncthreads();
        }
        thr = tout(kth);
    }

    if (!t) {
        r.threshold = thr;
        r.minimum = a.params[safe * 6 + 2];
    }
}

// Transpose vectors into FlashInfer's 1,024 independent strided sums.
__global__ void __launch_bounds__(T) kept_mass(In a) {
    const int pid = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    if (!a.valid[pid])
        return;
    Row &r = a.scratch[pid];
    const float *scores = a.scores + pid * V;
    __shared__ __align__(16) float sh[8192];
    auto pr = [&](float x) { return probability(x - r.maximum, r.inv); };
    float thr = r.threshold;
    auto keep = [&](float p) { return p >= thr ? p : 0.f; };
    for (int i = t; i < 127 * 16; i += T) {
        const int k = i >> 4, l = b * 64 + (i & 15) * 4, o = k * 1024 + l;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (o < V) {
            v = *reinterpret_cast<const float4 *>(scores + o);
            v.x = keep(pr(v.x));
            v.y = keep(pr(v.y));
            v.z = keep(pr(v.z));
            v.w = keep(pr(v.w));
        }
        ((float4 *)sh)[i] = v;
    } // sums of 1,024 lanes in the package's order, 64 lanes per block
    __syncthreads();
    if (t < 64) {
        float s = 0.f;
        const int n = (V - 1 - (b * 64 + t)) / 1024 + 1;
        for (int k = 0; k < n; k++)
            s += sh[k * 64 + t];
        r.lane[b * 64 + t] = s;
    }
}

// Match the two 4,096-token min-p reductions per block. Each block
// sees the entire row's lane sums, and writes a disjoint score interval.
__global__ void __launch_bounds__(T) min_p(In a) {
    const int pid = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    Row &r = a.scratch[pid];
    if (!a.valid[pid]) {
        if (t < 2)
            r.mass[b * 2 + t] = 0.f;
        return;
    }
    const float *scores = a.scores + pid * V + b * R;
    float *O = a.out + pid * V + b * R;
    const int lim = min(R, V - b * R);
    const float inv = r.inv, mp = r.minimum;
    auto pr = [&](float x) { return probability(x - r.maximum, inv); };
    auto keep = [&](float x) { return x >= r.threshold ? x : 0.f; };
    __shared__ Tmp tmp;
    __shared__ float s1[1], sh[2 * T + 8];
    const float ts = cub::BlockReduce<float, T>(tmp.f).Sum(r.lane[t]);
    if (t == 0)
        s1[0] = ts > 1e-8f ? filter_reciprocal(ts) : 1.0f;
    __syncthreads();
    const float norm = s1[0], low = inv * norm * mp;
    const int bb = t >> 9, u = (t >> 7) & 3, l = t & 127;
    float w[8];
    for (int c = 0; c < 2; c++) {
        const int o = bb * 4096 + (2 * u + c) * 512 + l * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (o < lim) {
            v = *reinterpret_cast<const float4 *>(scores + o);
            v.x = keep(pr(v.x)) * norm;
            v.y = keep(pr(v.y)) * norm;
            v.z = keep(pr(v.z)) * norm;
            v.w = keep(pr(v.w)) * norm;
        }
        w[c * 4] = v.x;
        w[c * 4 + 1] = v.y;
        w[c * 4 + 2] = v.z;
        w[c * 4 + 3] = v.w;
    }
    for (int j = 0; j < 8; j++)
        w[j] = w[j] > 0.f && (mp == 0.f || w[j] >= low) ? w[j] : 0.f;
    __syncthreads();
    sh[t] = (w[0] + w[2]) + (w[4] + w[6]);
    sh[T + t] = (w[1] + w[3]) + (w[5] + w[7]);
    __syncthreads(); // sums of 4,096 tokens in the order of the package's _filter
    if (u == 0) {
        const float e = (sh[t] + sh[t + 128]) + (sh[t + 256] + sh[t + 384]),
                    o = (sh[T + t] + sh[T + t + 128]) + (sh[T + t + 256] + sh[T + t + 384]);
        float s = e + o;
        for (int d = 16; d; d >>= 1)
            s += __shfl_xor_sync(~0u, s, d);
        if ((t & 31) == 0)
            sh[2 * T + bb * 4 + (l >> 5)] = s;
    }
    __syncthreads();
    if (t < 2) {
        const float *m = sh + 2 * T + t * 4;
        r.mass[b * 2 + t] = (m[0] + m[2]) + (m[1] + m[3]);
    }
    for (int c = 0; c < 2; c++) {
        int o = bb * 4096 + (2 * u + c) * 512 + l * 4;
        if (o < lim)
            *reinterpret_cast<float4 *>(O + o) =
                make_float4(w[c * 4], w[c * 4 + 1], w[c * 4 + 2], w[c * 4 + 3]);
    }
}

__global__ void __launch_bounds__(T) normalize(In a) {
    const int pid = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    Row &r = a.scratch[pid];
    float *O = a.out + pid * V + b * R;
    const int lim = min(R, V - b * R);
    __shared__ float s1[1];
    if (t < 32) {
        float s = r.mass[t];
        for (int d = 16; d; d >>= 1)
            s += __shfl_xor_sync(~0u, s, d);
        if (t == 0)
            s1[0] = s;
    }
    __syncthreads();
    float tot = s1[0];
    const bool good = tot > 0.f && tot < INF;
    tot = max(tot, 1.1754943508222875e-38f);

    if (!b && !t)
        a.valid[pid] = good;
    for (int o = t * 4; o < lim; o += T * 4) {
        float w[4];
        for (int j = 0; j < 4; j++) {
            w[j] = good ? divrn(O[o + j], tot) : float(b == 0 && o + j == 0);
        }
        *reinterpret_cast<float4 *>(O + o) = make_float4(w[0], w[1], w[2], w[3]);
    }
}

cudaError_t launch(const In &a, cudaStream_t stream) {
    int rows = a.batch * a.width;
    dim3 grid(G, rows);
    select_k<<<rows, T, 0, stream>>>(a);
    if (auto err = cudaGetLastError())
        return err;
    score_map<<<grid, T, 0, stream>>>(a);
    if (auto err = cudaGetLastError())
        return err;
    nucleus<<<rows, T, 0, stream>>>(a);
    if (auto err = cudaGetLastError())
        return err;
    kept_mass<<<grid, T, 0, stream>>>(a);
    if (auto err = cudaGetLastError())
        return err;
    min_p<<<grid, T, 0, stream>>>(a);
    if (auto err = cudaGetLastError())
        return err;
    normalize<<<grid, T, 0, stream>>>(a);
    return cudaGetLastError();
}
} // namespace target
