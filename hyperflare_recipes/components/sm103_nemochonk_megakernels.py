# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 (GB300) hardware-cluster PDL exact radix top-2048 megakernel for NemoChonk DSA.

Replaces FlashInfer's ``radix_filter`` for decode and speculative verification
batches (``1 <= M <= 16``, ``topk == 2048``, contexts up to ``1,048,576``) with
a single-launch SM103 hardware thread-block cluster kernel launched with
Programmatic Dependent Launch (PDL):

- Uses 16 CTAs/cluster (8,192 threads/row) for ``1 <= M <= 8`` when supported by
  the device (falling back cleanly to 8 CTAs/cluster, 4,096 threads/row, for
  ``9 <= M <= 16`` or devices capped at 8-CTA clusters).
- Zero-barrier fast path for ``row_len <= 2048``.
- Warp-level ``__match_any_sync`` histogram aggregation to eliminate shared
  memory atomic bank contention on clustered/ReLU-zeroed indexer logits.
- Hardware Distributed Shared Memory (DSMEM) histogram reduction across the
  cluster with ``cluster.sync()`` instead of grid-wide barriers.
- L2 candidate-compaction shortcut for Passes 3-4 when the Pass-1 threshold
  bucket has ``<= 16,384`` candidates, avoiding full-row re-reads on typical
  distributions while retaining exact 32-bit tie breaking on adversarial inputs.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch


_SM103_CLUSTER_RADIX_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

constexpr int RADIX_BINS    = 2048;
constexpr int TOPK_FIXED    = 2048;
constexpr int RADIX_THREADS = 512;
constexpr int CAND_CAP      = 16384;

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void warp_hist_add(
    uint32_t* __restrict__ smem_hist,
    uint32_t bin,
    int lane
) {
    uint32_t active = __activemask();
    uint32_t same = __match_any_sync(active, bin);
    int leader = __ffs(same) - 1;
    if (lane == leader) {
        atomicAdd(&smem_hist[bin], static_cast<uint32_t>(__popc(same)));
    }
}

__device__ __forceinline__ void block_find_radix_bucket_desc_512(
    uint32_t* __restrict__ smem_hist,
    int num_bins,
    uint32_t target_k,
    int tid,
    uint32_t& out_bucket,
    uint32_t& out_gt_cnt,
    uint32_t& out_bucket_cnt
) {
    const int per = num_bins >> 9;  // 4 for 2048, 2 for 1024
    uint32_t local_sum = 0;
    const int base_desc = tid * per;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < per) {
            int bin = (num_bins - 1) - (base_desc + i);
            local_sum += smem_hist[bin];
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t wval = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, wval, off);
        if (lane >= off) wval += n;
    }
    __shared__ uint32_t warp_totals[16];
    if (lane == 31) warp_totals[warp] = wval;
    __syncthreads();

    if (warp == 0) {
        uint32_t wt = (lane < 16) ? warp_totals[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 16) warp_totals[lane] = wt;
    }
    __syncthreads();

    uint32_t prefix_excl = (warp > 0 ? warp_totals[warp - 1] : 0) + (wval - local_sum);
    uint32_t prefix_incl = prefix_excl + local_sum;

    __shared__ uint32_t res_bucket, res_gt, res_cnt;
    if (tid == 0) {
        res_bucket = 0;
        res_gt = 0;
        res_cnt = 0;
    }
    __syncthreads();

    if (prefix_excl < target_k && prefix_incl >= target_k) {
        uint32_t running = prefix_excl;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < per) {
                int bin = (num_bins - 1) - (base_desc + i);
                uint32_t c = smem_hist[bin];
                if (running + c >= target_k) {
                    res_bucket = static_cast<uint32_t>(bin);
                    res_gt = running;
                    res_cnt = c;
                    break;
                }
                running += c;
            }
        }
    }
    __syncthreads();
    out_bucket = res_bucket;
    out_gt_cnt = res_gt;
    out_bucket_cnt = res_cnt;
}

__device__ __forceinline__ void warp_emit_to_out(
    bool pred,
    int32_t idx_val,
    uint32_t* cursor_ptr,
    int32_t* __restrict__ row_out,
    int lane
) {
    uint32_t active_mask = __activemask();
    uint32_t mask = __ballot_sync(active_mask, pred);
    if (mask) {
        int cnt = __popc(mask);
        int leader = __ffs(mask) - 1;
        int base_pos = 0;
        if (lane == leader) {
            base_pos = static_cast<int>(atomicAdd(cursor_ptr, static_cast<uint32_t>(cnt)));
        }
        base_pos = __shfl_sync(active_mask, base_pos, leader);
        if (pred) {
            int off = __popc(mask & ((1u << lane) - 1u));
            int pos = base_pos + off;
            if (pos < TOPK_FIXED) row_out[pos] = idx_val;
        }
    }
}

__device__ __forceinline__ void warp_emit_cand(
    bool pred,
    int32_t idx_val,
    uint32_t u_val,
    uint32_t* cand_cursor_ptr,
    uint2* __restrict__ row_cand,
    int lane
) {
    uint32_t active_mask = __activemask();
    uint32_t mask = __ballot_sync(active_mask, pred);
    if (mask) {
        int cnt = __popc(mask);
        int leader = __ffs(mask) - 1;
        int base_pos = 0;
        if (lane == leader) {
            base_pos = static_cast<int>(atomicAdd(cand_cursor_ptr, static_cast<uint32_t>(cnt)));
        }
        base_pos = __shfl_sync(active_mask, base_pos, leader);
        if (pred) {
            int off = __popc(mask & ((1u << lane) - 1u));
            int pos = base_pos + off;
            if (pos < CAND_CAP) row_cand[pos] = make_uint2(static_cast<uint32_t>(idx_val), u_val);
        }
    }
}

template <int CLUSTER_CTAS>
__global__ void __launch_bounds__(RADIX_THREADS, 1)
sm103_cluster_radix_topk_2048_kernel(
    const float* __restrict__ logits,     // [M, stride]
    const int32_t* __restrict__ row_lens, // [M]
    int32_t* __restrict__ out_indices,    // [M, 2048]
    uint2* __restrict__ cand_buf,         // [M, CAND_CAP]
    int64_t logits_stride
) {
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ uint32_t smem_hist[RADIX_BINS];
    // [0]=b1, [1]=gt1, [2]=out_pos, [3]=b2, [4]=gt2_total, [5]=need4,
    // [6]=b3, [7]=eq_rem, [8]=cand_pos, [9]=use_cand / tie_cnt
    __shared__ uint32_t smem_ctrl[10];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int cluster_rank = cluster.block_rank();
    const int row = blockIdx.x / CLUSTER_CTAS;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    int32_t rlen = __ldg(row_lens + row);
    if (rlen < 0) rlen = 0;
    if (rlen > static_cast<int32_t>(logits_stride)) rlen = static_cast<int32_t>(logits_stride);

    int32_t* row_out = out_indices + static_cast<int64_t>(row) * TOPK_FIXED;
    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
    uint2* row_cand = cand_buf + static_cast<int64_t>(row) * CAND_CAP;

    // Fast path: rlen <= 2048 -> zero cluster syncs.
    if (rlen <= TOPK_FIXED) {
        if (cluster_rank == 0) {
            for (int i = tid; i < TOPK_FIXED; i += RADIX_THREADS) {
                row_out[i] = (i < rlen) ? i : -1;
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    uint32_t* dsmem_hist0 = cluster.map_shared_rank(smem_hist, 0);
    uint32_t* dsmem_ctrl0 = cluster.map_shared_rank(smem_ctrl, 0);

    const int total_threads_row = CLUSTER_CTAS * RADIX_THREADS;
    const int row_tid = cluster_rank * RADIX_THREADS + tid;
    const int vec4_n = rlen >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_logits);

    // ---------------- Pass 1: Top 11 bits with warp __match_any_sync aggregation ----------------
    for (int i = tid; i < RADIX_BINS; i += RADIX_THREADS) smem_hist[i] = 0;
    if (cluster_rank == 0 && tid < 10) smem_ctrl[tid] = 0;
    __syncthreads();

    for (int v = row_tid; v < vec4_n; v += total_threads_row) {
        float4 f = __ldg(l4 + v);
        warp_hist_add(smem_hist, f32_to_ordered_u32(f.x) >> 21, lane);
        warp_hist_add(smem_hist, f32_to_ordered_u32(f.y) >> 21, lane);
        warp_hist_add(smem_hist, f32_to_ordered_u32(f.z) >> 21, lane);
        warp_hist_add(smem_hist, f32_to_ordered_u32(f.w) >> 21, lane);
    }
    int tail = (vec4_n << 2) + row_tid;
    if (tail < rlen) {
        atomicAdd(&smem_hist[f32_to_ordered_u32(__ldg(row_logits + tail)) >> 21], 1u);
    }
    cluster.sync();

    if (cluster_rank > 0) {
        for (int i = tid; i < RADIX_BINS; i += RADIX_THREADS) {
            uint32_t c = smem_hist[i];
            if (c) atomicAdd(dsmem_hist0 + i, c);
        }
    }
    cluster.sync();

    if (cluster_rank == 0) {
        uint32_t b1, gt1, cnt1;
        block_find_radix_bucket_desc_512(smem_hist, RADIX_BINS, TOPK_FIXED, tid, b1, gt1, cnt1);
        if (tid == 0) {
            smem_ctrl[0] = b1;
            smem_ctrl[1] = gt1;
            smem_ctrl[9] = (cnt1 <= CAND_CAP) ? 1u : 0u;
        }
    }
    cluster.sync();

    // ---------------- Pass 2: Emit > b1, hist mid11, compact candidates if <= CAND_CAP ----------------
    const uint32_t b1 = dsmem_ctrl0[0];
    const bool use_cand = (dsmem_ctrl0[9] != 0u);
    for (int i = tid; i < RADIX_BINS; i += RADIX_THREADS) smem_hist[i] = 0;
    __syncthreads();

    for (int v = row_tid; v < vec4_n; v += total_threads_row) {
        float4 f = __ldg(l4 + v);
        int base_i = v << 2;
        uint32_t us[4] = {
            f32_to_ordered_u32(f.x),
            f32_to_ordered_u32(f.y),
            f32_to_ordered_u32(f.z),
            f32_to_ordered_u32(f.w),
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t t11 = us[j] >> 21;
            warp_emit_to_out(t11 > b1, base_i + j, dsmem_ctrl0 + 2, row_out, lane);
            bool eq1 = (t11 == b1);
            if (eq1) warp_hist_add(smem_hist, (us[j] >> 10) & 0x7FFu, lane);
            if (use_cand) warp_emit_cand(eq1, base_i + j, us[j], dsmem_ctrl0 + 8, row_cand, lane);
        }
    }
    if (tail < rlen) {
        uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
        uint32_t t11 = u >> 21;
        if (t11 > b1) {
            uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
            if (pos < TOPK_FIXED) row_out[pos] = tail;
        } else if (t11 == b1) {
            atomicAdd(&smem_hist[(u >> 10) & 0x7FFu], 1u);
            if (use_cand) {
                uint32_t cpos = atomicAdd(dsmem_ctrl0 + 8, 1u);
                if (cpos < CAND_CAP) row_cand[cpos] = make_uint2(static_cast<uint32_t>(tail), u);
            }
        }
    }
    cluster.sync();

    if (cluster_rank > 0) {
        for (int i = tid; i < RADIX_BINS; i += RADIX_THREADS) {
            uint32_t c = smem_hist[i];
            if (c) atomicAdd(dsmem_hist0 + i, c);
        }
    }
    cluster.sync();

    if (cluster_rank == 0) {
        uint32_t rem_k = TOPK_FIXED - smem_ctrl[1];
        uint32_t b2, gt2_local, cnt2;
        block_find_radix_bucket_desc_512(smem_hist, RADIX_BINS, rem_k, tid, b2, gt2_local, cnt2);
        if (tid == 0) {
            smem_ctrl[3] = b2;
            smem_ctrl[4] = smem_ctrl[1] + gt2_local;
            smem_ctrl[5] = (smem_ctrl[1] + gt2_local + cnt2 > TOPK_FIXED) ? 1u : 0u;
        }
    }
    cluster.sync();

    // ---------------- Pass 3: Emit mid11 > b2 [or >= b2], hist low10 if need4 ----------------
    const uint32_t b2 = dsmem_ctrl0[3];
    const bool need4 = (dsmem_ctrl0[5] != 0u);
    const uint32_t prefix22 = (b1 << 11) | b2;
    const uint32_t cand_n = dsmem_ctrl0[8];

    if (need4) {
        for (int i = tid; i < 1024; i += RADIX_THREADS) smem_hist[i] = 0;
        __syncthreads();
    }

    if (use_cand) {
        for (uint32_t i = row_tid; i < cand_n; i += total_threads_row) {
            uint2 c = row_cand[i];
            uint32_t p22 = c.y >> 10;
            bool emit = need4 ? (p22 > prefix22) : (p22 >= prefix22);
            warp_emit_to_out(emit, static_cast<int32_t>(c.x), dsmem_ctrl0 + 2, row_out, lane);
            if (need4 && p22 == prefix22) warp_hist_add(smem_hist, c.y & 0x3FFu, lane);
        }
    } else {
        for (int v = row_tid; v < vec4_n; v += total_threads_row) {
            float4 f = __ldg(l4 + v);
            int base_i = v << 2;
            uint32_t us[4] = {
                f32_to_ordered_u32(f.x),
                f32_to_ordered_u32(f.y),
                f32_to_ordered_u32(f.z),
                f32_to_ordered_u32(f.w),
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((us[j] >> 21) == b1) {
                    uint32_t p22 = us[j] >> 10;
                    bool emit = need4 ? (p22 > prefix22) : (p22 >= prefix22);
                    if (emit) {
                        uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                    } else if (need4 && p22 == prefix22) {
                        warp_hist_add(smem_hist, us[j] & 0x3FFu, lane);
                    }
                }
            }
        }
        if (tail < rlen) {
            uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
            if ((u >> 21) == b1) {
                uint32_t p22 = u >> 10;
                bool emit = need4 ? (p22 > prefix22) : (p22 >= prefix22);
                if (emit) {
                    uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                    if (pos < TOPK_FIXED) row_out[pos] = tail;
                } else if (need4 && p22 == prefix22) {
                    atomicAdd(&smem_hist[u & 0x3FFu], 1u);
                }
            }
        }
    }

    if (!need4) {
        cluster.sync();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    cluster.sync();
    if (cluster_rank > 0) {
        for (int i = tid; i < 1024; i += RADIX_THREADS) {
            uint32_t c = smem_hist[i];
            if (c) atomicAdd(dsmem_hist0 + i, c);
        }
    }
    cluster.sync();

    if (cluster_rank == 0) {
        uint32_t rem_k = TOPK_FIXED - smem_ctrl[4];
        uint32_t b3, gt3_local, cnt3;
        block_find_radix_bucket_desc_512(smem_hist, 1024, rem_k, tid, b3, gt3_local, cnt3);
        if (tid == 0) {
            smem_ctrl[6] = b3;
            smem_ctrl[7] = rem_k - gt3_local;
            smem_ctrl[9] = 0u;
        }
    }
    cluster.sync();

    // ---------------- Pass 4: Exact low10 tie break ----------------
    const uint32_t exact_u = (prefix22 << 10) | dsmem_ctrl0[6];
    const uint32_t eq_rem = dsmem_ctrl0[7];
    if (use_cand) {
        for (uint32_t i = row_tid; i < cand_n; i += total_threads_row) {
            uint2 c = row_cand[i];
            if ((c.y >> 10) == prefix22) {
                if (c.y > exact_u) {
                    uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                    if (pos < TOPK_FIXED) row_out[pos] = static_cast<int32_t>(c.x);
                } else if (c.y == exact_u && *reinterpret_cast<volatile uint32_t*>(dsmem_ctrl0 + 9) < eq_rem) {
                    uint32_t prev = atomicAdd(dsmem_ctrl0 + 9, 1u);
                    if (prev < eq_rem) {
                        uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = static_cast<int32_t>(c.x);
                    }
                }
            }
        }
    } else {
        for (int v = row_tid; v < vec4_n; v += total_threads_row) {
            float4 f = __ldg(l4 + v);
            int base_i = v << 2;
            uint32_t us[4] = {
                f32_to_ordered_u32(f.x),
                f32_to_ordered_u32(f.y),
                f32_to_ordered_u32(f.z),
                f32_to_ordered_u32(f.w),
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((us[j] >> 10) == prefix22) {
                    if (us[j] > exact_u) {
                        uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                    } else if (us[j] == exact_u && *reinterpret_cast<volatile uint32_t*>(dsmem_ctrl0 + 9) < eq_rem) {
                        uint32_t prev = atomicAdd(dsmem_ctrl0 + 9, 1u);
                        if (prev < eq_rem) {
                            uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                            if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                        }
                    }
                }
            }
        }
        if (tail < rlen) {
            uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
            if ((u >> 10) == prefix22) {
                if (u > exact_u) {
                    uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                    if (pos < TOPK_FIXED) row_out[pos] = tail;
                } else if (u == exact_u && *reinterpret_cast<volatile uint32_t*>(dsmem_ctrl0 + 9) < eq_rem) {
                    uint32_t prev = atomicAdd(dsmem_ctrl0 + 9, 1u);
                    if (prev < eq_rem) {
                        uint32_t pos = atomicAdd(dsmem_ctrl0 + 2, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = tail;
                    }
                }
            }
        }
    }

    cluster.sync();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

bool supports_cluster16(int dev) {
    static int cached = -1;
    if (cached != -1) return cached == 1;
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(sm103_cluster_radix_topk_2048_kernel<16>),
        cudaFuncAttributeNonPortableClusterSizeAllowed,
        1
    );
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(16, 1, 1);
    cfg.blockDim = dim3(RADIX_THREADS, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int max_cluster = 0;
    cudaError_t err = cudaOccupancyMaxPotentialClusterSize(
        &max_cluster,
        reinterpret_cast<const void*>(sm103_cluster_radix_topk_2048_kernel<16>),
        &cfg
    );
    cached = (err == cudaSuccess && max_cluster >= 16) ? 1 : 0;
    return cached == 1;
}

template <int CLUSTER_CTAS>
void launch_cluster_radix_impl(
    const float* log_ptr,
    const int32_t* rl_ptr,
    int32_t* out_ptr,
    uint2* cand_ptr,
    int M,
    int64_t stride,
    cudaStream_t stream
) {
    void* args[] = {&log_ptr, &rl_ptr, &out_ptr, &cand_ptr, &stride};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(M * CLUSTER_CTAS, 1, 1);
    cfg.blockDim = dim3(RADIX_THREADS, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_CTAS;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelExC(
        &cfg,
        reinterpret_cast<const void*>(sm103_cluster_radix_topk_2048_kernel<CLUSTER_CTAS>),
        args
    );
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelExC cluster+PDL failed: ", cudaGetErrorString(err));
}

}  // namespace

void launch_cluster_radix_topk_2048(
    torch::Tensor logits,
    torch::Tensor row_lens,
    torch::Tensor out_indices,
    torch::Tensor workspace,
    int64_t forced_cluster_ctas
) {
    const int M = static_cast<int>(logits.size(0));
    const int64_t stride = logits.stride(0);
    TORCH_CHECK(M >= 1 && M <= 16, "Cluster radix topk-2048 requires 1 <= M <= 16, got ", M);
    TORCH_CHECK(out_indices.size(1) == TOPK_FIXED, "Expected topk=2048");
    const int64_t need_bytes = static_cast<int64_t>(M) * CAND_CAP * sizeof(uint2);
    TORCH_CHECK(workspace.nbytes() >= need_bytes, "Workspace too small for cluster_radix_topk_2048");

    const int dev = logits.device().index();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    const float* log_ptr = logits.data_ptr<float>();
    const int32_t* rl_ptr = row_lens.data_ptr<int32_t>();
    int32_t* out_ptr = out_indices.data_ptr<int32_t>();
    uint2* cand_ptr = reinterpret_cast<uint2*>(workspace.data_ptr());

    const bool use16 = (forced_cluster_ctas == 16)
        || (forced_cluster_ctas == 0 && M <= 8 && supports_cluster16(dev));
    if (use16) {
        launch_cluster_radix_impl<16>(log_ptr, rl_ptr, out_ptr, cand_ptr, M, stride, stream);
    } else {
        launch_cluster_radix_impl<8>(log_ptr, rl_ptr, out_ptr, cand_ptr, M, stride, stream);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_cluster_radix_topk_2048", &launch_cluster_radix_topk_2048);
}
"""


@lru_cache(maxsize=1)
def load_sm103_megakernels_ext():
    """Compile and cache the SM103 hardware-cluster PDL exact radix top-2048 extension."""
    from torch.utils.cpp_extension import load_inline

    src_hash = hashlib.sha256(_SM103_CLUSTER_RADIX_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    build_dir = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "flare"
        / "cuda_ext"
        / f"sm103_cluster_radix_v1_{src_hash}"
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=f"sm103_cluster_radix_v1_{src_hash}",
        cpp_sources="",
        cuda_sources=_SM103_CLUSTER_RADIX_CUDA_SRC,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_103a,code=sm_103a",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )


def radix_topk_workspace_bytes(max_m: int) -> int:
    """Return required byte workspace for ``launch_sm103_cluster_radix_topk_2048``."""
    return max_m * 16384 * 8


def launch_sm103_cluster_radix_topk_2048(
    logits: torch.Tensor,
    row_lengths: torch.Tensor,
    out_indices: torch.Tensor,
    workspace: torch.Tensor,
    *,
    cluster_ctas: int = 0,
) -> None:
    """Launch SM103 hardware-cluster exact radix top-2048 with PDL."""
    ext = load_sm103_megakernels_ext()
    ext.launch_cluster_radix_topk_2048(logits, row_lengths, out_indices, workspace, int(cluster_ctas))
