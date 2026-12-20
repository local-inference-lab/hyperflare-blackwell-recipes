// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Streaming (__ldcs / L2::evict_first) 2-stage DFlash-2 LM-head top-16 shortlist
// with deferred softcap for SM120a / SM121a. Uses full-warp 0xffffffffu
// shuffles for Lachesis verify-sync cleanliness and handles arbitrary V > 0.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint4 mg_hs_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

extern "C" __global__ __launch_bounds__(256, 4)
void dflash2_head_shortlist_stage1_v4(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    int V, int S)
{
    if (V <= 0 || S <= 0) return;
    const int r = blockIdx.y;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* row = logits + static_cast<size_t>(r) * V;

    const int out_base = (r * S + s) * 16;
    if (V < 4096) {
        // Exact slice top-16 for small vocabularies where a single warp may hold >2 winners.
        const int c_start = (static_cast<long long>(V) * s) / S;
        const int c_end = (static_cast<long long>(V) * (s + 1)) / S;
        __shared__ float wv[8];
        __shared__ int wi[8];
        __shared__ float pick_v[16];
        __shared__ int pick_i[16];
        float last_v = 1e30f;
        int last_i = -1;
        for (int k = 0; k < 16; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int c = c_start + tid; c < c_end; c += 256) {
                const float f = __bfloat162float(row[c]);
                const bool taken = (f > last_v) || (f == last_v && c <= last_i);
                if (!taken && (f > bv || (f == bv && c < bi))) { bv = f; bi = c; }
            }
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
            __syncthreads();
            if (wid == 0) {
                float fv = (lane < 8) ? wv[lane] : -1e30f;
                int fi = (lane < 8) ? wi[lane] : 0;
                #pragma unroll
                for (int m = 4; m >= 1; m >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, fv, m);
                    const int oi = __shfl_xor_sync(0xffffffffu, fi, m);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                if (lane == 0) {
                    pick_v[k] = fv;
                    pick_i[k] = fi;
                    part_v[out_base + k] = fv;
                    part_i[out_base + k] = fi;
                }
            }
            __syncthreads();
            last_v = pick_v[k];
            last_i = pick_i[k];
        }
        return;
    }

    float bv0 = -1e30f;
    float bv1 = -1e30f;
    int bi0 = 0;
    int bi1 = 0;

    if ((V & 7) == 0 && (reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
        const int v8 = V >> 3;
        const int c_start = (v8 * s) / S;
        const int c_end = (v8 * (s + 1)) / S;
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        for (int c = c_start + tid; c < c_end; c += 256) {
            const uint4 v = mg_hs_ld_cs_u4(row8 + c);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            const int base = c << 3;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(p[k]);
                const int id0 = base + k * 2;
                const int id1 = id0 + 1;
                if (f.x > bv0) { bv1 = bv0; bi1 = bi0; bv0 = f.x; bi0 = id0; }
                else if (f.x > bv1) { bv1 = f.x; bi1 = id0; }
                if (f.y > bv0) { bv1 = bv0; bi1 = bi0; bv0 = f.y; bi0 = id1; }
                else if (f.y > bv1) { bv1 = f.y; bi1 = id1; }
            }
        }
    } else {
        const int c_start = (static_cast<long long>(V) * s) / S;
        const int c_end = (static_cast<long long>(V) * (s + 1)) / S;
        for (int c = c_start + tid; c < c_end; c += 256) {
            const float f = __bfloat162float(row[c]);
            if (f > bv0) { bv1 = bv0; bi1 = bi0; bv0 = f; bi0 = c; }
            else if (f > bv1) { bv1 = f; bi1 = c; }
        }
    }

    const int warp_out = out_base + wid * 2;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float lv = bv0;
        int li = bi0;
        int lsrc = lane;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, m);
            const int oi = __shfl_xor_sync(0xffffffffu, li, m);
            const int os = __shfl_xor_sync(0xffffffffu, lsrc, m);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lsrc = os; }
        }
        if (lane == 0) {
            part_v[warp_out + k] = lv;
            part_i[warp_out + k] = li;
        }
        if (lane == lsrc) {
            bv0 = bv1;
            bi0 = bi1;
            bv1 = -1e30f;
            bi1 = 0;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void dflash2_head_shortlist_stage2_v4(
    const float* __restrict__ part_v,
    const int* __restrict__ part_i,
    float* __restrict__ out_v,
    int* __restrict__ out_i,
    int total, float ratio, float cap)
{
    if (total <= 0 || total > 256) return;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float wv[4];
    __shared__ int wi[4];

    const int base = r * total;
    sv[tid] = (tid < total) ? part_v[base + tid] : -1e30f;
    si[tid] = (tid < total) ? part_i[base + tid] : 0;
    sv[tid + 128] = (tid + 128 < total) ? part_v[base + tid + 128] : -1e30f;
    si[tid + 128] = (tid + 128 < total) ? part_i[base + tid + 128] : 0;
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float lv = sv[tid];
        float lv2 = sv[tid + 128];
        int li = tid;
        int li2 = tid + 128;
        if (lv2 > lv) { lv = lv2; li = li2; }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, m);
            const int oi = __shfl_xor_sync(0xffffffffu, li, m);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0) {
            wv[wid] = lv;
            wi[wid] = li;
        }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 4) ? wv[lane] : -1e30f;
            int fi = (lane < 4) ? wi[lane] : 0;
            #pragma unroll
            for (int m = 2; m >= 1; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, fv, m);
                const int oi = __shfl_xor_sync(0xffffffffu, fi, m);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                out_v[r * 16 + k] = cap * tanhf(fv * ratio);
                out_i[r * 16 + k] = si[fi];
                sv[fi] = -1e30f;
            }
        }
        __syncthreads();
    }
}
