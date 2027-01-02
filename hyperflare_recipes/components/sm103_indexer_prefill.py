# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 prefill DeepSeek Sparse Attention (DSA) indexer using FlashInfer UMMA scoring.

Scores paged FP8 indexer keys in 32-token virtual batches through FlashInfer's
``fp8_paged_mqa_logits`` kernel, selects exact top-2048 token indices per query
row using FlashInfer's ``gvr_2`` varlen top-K kernel paired with a tie-proof
SM103 CUDA post-pass for dense prefixes and non-positive-weight rows, and
handles contexts exceeding one scoring window via GPU-gated multi-window exact
top-2048 merging.

All per-forward buffers are pre-allocated at preparation time so execution is
zero-allocation, host-sync-free, and CUDA-Graph capturable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, warmup_triton

INDEX_RECORD_BYTES = 132


@triton.jit
def _indexer_qk_quant_write_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    q_fp8_ptr,
    w_out_ptr,
    kv_fused_ptr,
    slot_mapping_ptr,
    seq_lens_ptr,
    positions_ptr,
    requests_ptr,
    row_lengths_ptr,
    q_row_stride,
    w_row_stride,
    k_row_stride,
    page_stride,
    max_seq_len,
    weights_scale,
    q_amax_floor,
    k_amax_floor,
    NEXT_N: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
):
    """Fused DSA indexer prep: Q quantize + weight scale + row_lengths + K planar page write."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)

    # Last program along axis 1 quantizes K and writes the planar 132-byte index record.
    if role == N_HEADS_PAD:
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        k = tl.load(k_ptr + row * k_row_stride + cols).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(k), axis=0), k_amax_floor)
        scale = amax / 448.0
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        page = slot // PAGE_SIZE
        offset = slot % PAGE_SIZE
        page_base = kv_fused_ptr + page * page_stride
        tl.store(page_base + offset * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
        scales_base = (page_base + PAGE_SIZE * HEAD_DIM).to(tl.pointer_type(tl.float32))
        tl.store(scales_base + offset, scale)
        return

    if role == 0:
        if USE_POSITIONS:
            req_id = tl.load(requests_ptr + row)
            pos = tl.load(positions_ptr + row)
            vis = tl.where(req_id >= 0, tl.minimum(pos + 1, max_seq_len), 0)
        else:
            req = row // NEXT_N
            slot_in_req = row % NEXT_N
            vis = tl.load(seq_lens_ptr + req) - (NEXT_N - 1 - slot_in_req)
        tl.store(row_lengths_ptr + row, tl.maximum(vis, 0))
    if role >= N_HEADS:
        tl.store(
            q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols,
            tl.zeros((HEAD_DIM,), dtype=tl.float8e4nv),
        )
        tl.store(w_out_ptr + row * N_HEADS_PAD + role, 0.0)
        return
    q = tl.load(q_ptr + row * q_row_stride + role * HEAD_DIM + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=0), q_amax_floor)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    q_fp8 = tl.maximum(tl.minimum(q * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols, q_fp8)
    w = tl.load(w_ptr + row * w_row_stride + role).to(tl.float32)
    tl.store(w_out_ptr + row * N_HEADS_PAD + role, w * scale * weights_scale)

_INDEX_DIM = 128
_TOPK_FIXED = 2048
_VIRT_NEXT_N = 32
_DEFAULT_WIN_STRIDE = 262144

_EXT_CACHE: dict[tuple[str, str, str], Any] = {}


_SM103_PREFILL_INDEXER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int TOPK_FIXED = 2048;
constexpr int VIRT_NEXT_N = 32;
constexpr int THREADS = 256;
constexpr int CAND_CAP = 4096;  // 32 KB dynamic SMEM (uint2)
constexpr int COMP_CAP = 1024;  // 8 KB dynamic SMEM (uint2, aliased onto smem_eq during Step 3)
constexpr int HIST_BINS = 256;  // 1 KB static SMEM -> 1-warp prefix scan

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void find_one_bucket_256(
    const uint32_t* __restrict__ smem_hist,
    uint32_t target_k,
    int tid,
    uint32_t& out_b,
    uint32_t& out_gt,
    uint32_t& out_cnt
) {
    __shared__ uint32_t s_out[3];
    if (tid < 32) {
        uint32_t c[8];
        uint32_t sum = 0;
        const int base_desc = tid * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i] = smem_hist[255 - (base_desc + i)];
            sum += c[i];
        }
        uint32_t incl = sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, incl, off);
            if (tid >= off) incl += n;
        }
        uint32_t excl = incl - sum;
        if (tid == 0) { s_out[0] = 0; s_out[1] = 0; s_out[2] = 0; }
        __syncwarp();
        if (excl < target_k && incl >= target_k) {
            uint32_t r = excl;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (r + c[i] >= target_k) {
                    s_out[0] = 255 - (base_desc + i);
                    s_out[1] = r;
                    s_out[2] = c[i];
                    break;
                }
                r += c[i];
            }
        }
    }
    __syncthreads();
    out_b = s_out[0];
    out_gt = s_out[1];
    out_cnt = s_out[2];
}

__device__ void select_k_from_smem_compact(
    uint2* __restrict__ buf_a,
    uint2* __restrict__ buf_b,
    uint32_t cand_n,
    uint32_t need_k,
    uint32_t* __restrict__ smem_hist,
    uint32_t* __restrict__ out_cnt_ptr,
    uint32_t* __restrict__ eq_out_cnt_ptr,
    int32_t* __restrict__ row_out_idx,
    float* __restrict__ row_out_val,
    int tid
) {
    __shared__ uint32_t s_comp_n;
    const uint2* cur = buf_a;
    uint32_t cur_n = cand_n;
    bool filtered_to_prefix = false;
    uint32_t prefix = 0;
    uint32_t rem = need_k;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        smem_hist[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < cur_n; i += THREADS) {
            uint32_t y = cur[i].y;
            if (filtered_to_prefix || pass == 0 || (y >> (shift + 8)) == prefix) {
                atomicAdd(&smem_hist[(y >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t b, gt, cnt;
        find_one_bucket_256(smem_hist, rem, tid, b, gt, cnt);
        const bool exact = (gt + cnt == rem);
        const uint32_t next_prefix = (prefix << 8) | b;

        if (pass < 3) {
            const bool do_compact = (!exact) && (cnt <= COMP_CAP);
            uint2* dst = (cur == buf_a) ? buf_b : buf_a;
            if (tid == 0) s_comp_n = 0;
            __syncthreads();
            for (uint32_t i = tid; i < cur_n; i += THREADS) {
                uint2 c = cur[i];
                if (filtered_to_prefix || pass == 0 || (c.y >> (shift + 8)) == prefix) {
                    uint32_t dig = (c.y >> shift) & 0xFFu;
                    if (exact ? (dig >= b) : (dig > b)) {
                        uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                        if (pos < TOPK_FIXED) {
                            row_out_idx[pos] = static_cast<int32_t>(c.x);
                            if (row_out_val != nullptr) row_out_val[pos] = ordered_u32_to_f32(c.y);
                        }
                    } else if (do_compact && dig == b) {
                        uint32_t p = atomicAdd(&s_comp_n, 1u);
                        if (p < COMP_CAP) dst[p] = c;
                    }
                }
            }
            if (exact) return;
            __syncthreads();
            if (do_compact) {
                cur = dst;
                cur_n = s_comp_n;
                filtered_to_prefix = true;
            }
            prefix = next_prefix;
            rem -= gt;
        } else {
            const uint32_t exact_u = next_prefix;
            const uint32_t eq_rem = rem - gt;
            if (tid == 0) *eq_out_cnt_ptr = 0;
            __syncthreads();
            for (uint32_t i = tid; i < cur_n; i += THREADS) {
                uint2 c = cur[i];
                if (filtered_to_prefix || (c.y >> 8) == prefix) {
                    if (c.y > exact_u) {
                        uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                        if (pos < TOPK_FIXED) {
                            row_out_idx[pos] = static_cast<int32_t>(c.x);
                            if (row_out_val != nullptr) row_out_val[pos] = ordered_u32_to_f32(c.y);
                        }
                    } else if (c.y == exact_u && *reinterpret_cast<volatile uint32_t*>(eq_out_cnt_ptr) < eq_rem) {
                        uint32_t prev = atomicAdd(eq_out_cnt_ptr, 1u);
                        if (prev < eq_rem) {
                            uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                            if (pos < TOPK_FIXED) {
                                row_out_idx[pos] = static_cast<int32_t>(c.x);
                                if (row_out_val != nullptr) row_out_val[pos] = ordered_u32_to_f32(c.y);
                            }
                        }
                    }
                }
            }
            return;
        }
    }
}

__device__ void exact_radix_fallback_row(
    const float* __restrict__ row_logits,
    int32_t rlen,
    uint2* __restrict__ smem_cand,
    uint2* __restrict__ smem_comp,
    uint32_t* __restrict__ smem_hist,
    uint32_t* __restrict__ out_cnt_ptr,
    uint32_t* __restrict__ eq_out_cnt_ptr,
    int32_t* __restrict__ row_out,
    int tid
) {
    __shared__ uint32_t s_comp_n;
    const int vec4_n = rlen >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_logits);
    const int tail = (vec4_n << 2) + tid;
    if (tid == 0) { *out_cnt_ptr = 0; *eq_out_cnt_ptr = 0; }
    __syncthreads();

    uint32_t prefix = 0;
    uint32_t rem = TOPK_FIXED;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        smem_hist[tid] = 0;
        __syncthreads();
        for (int v = tid; v < vec4_n; v += THREADS) {
            float4 f = __ldcs(l4 + v);
            uint32_t us[4] = {
                f32_to_ordered_u32(f.x), f32_to_ordered_u32(f.y),
                f32_to_ordered_u32(f.z), f32_to_ordered_u32(f.w)
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (pass == 0 || (us[j] >> (shift + 8)) == prefix) {
                    atomicAdd(&smem_hist[(us[j] >> shift) & 0xFFu], 1u);
                }
            }
        }
        if (tail < rlen) {
            uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
            if (pass == 0 || (u >> (shift + 8)) == prefix) {
                atomicAdd(&smem_hist[(u >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t b, gt, cnt;
        find_one_bucket_256(smem_hist, rem, tid, b, gt, cnt);
        const bool exact = (gt + cnt == rem);
        const uint32_t next_prefix = (prefix << 8) | b;

        if (pass < 3) {
            const bool finish_in_smem = (!exact) && (cnt <= CAND_CAP);
            if (tid == 0) s_comp_n = 0;
            __syncthreads();
            for (int v = tid; v < vec4_n; v += THREADS) {
                float4 f = __ldcs(l4 + v);
                int base_i = v << 2;
                uint32_t us[4] = {
                    f32_to_ordered_u32(f.x), f32_to_ordered_u32(f.y),
                    f32_to_ordered_u32(f.z), f32_to_ordered_u32(f.w)
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (pass == 0 || (us[j] >> (shift + 8)) == prefix) {
                        uint32_t dig = (us[j] >> shift) & 0xFFu;
                        if (exact ? (dig >= b) : (dig > b)) {
                            uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                            if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                        } else if (finish_in_smem && dig == b) {
                            uint32_t p = atomicAdd(&s_comp_n, 1u);
                            if (p < CAND_CAP) smem_cand[p] = make_uint2(static_cast<uint32_t>(base_i + j), us[j]);
                        }
                    }
                }
            }
            if (tail < rlen) {
                uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
                if (pass == 0 || (u >> (shift + 8)) == prefix) {
                    uint32_t dig = (u >> shift) & 0xFFu;
                    if (exact ? (dig >= b) : (dig > b)) {
                        uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = tail;
                    } else if (finish_in_smem && dig == b) {
                        uint32_t p = atomicAdd(&s_comp_n, 1u);
                        if (p < CAND_CAP) smem_cand[p] = make_uint2(static_cast<uint32_t>(tail), u);
                    }
                }
            }
            if (exact) return;
            __syncthreads();
            if (finish_in_smem) {
                select_k_from_smem_compact(
                    smem_cand, smem_comp, s_comp_n, rem - gt,
                    smem_hist, out_cnt_ptr, eq_out_cnt_ptr, row_out, nullptr, tid
                );
                return;
            }
            prefix = next_prefix;
            rem -= gt;
        } else {
            const uint32_t exact_u = next_prefix;
            const uint32_t eq_rem = rem - gt;
            if (tid == 0) *eq_out_cnt_ptr = 0;
            __syncthreads();
            for (int v = tid; v < vec4_n; v += THREADS) {
                float4 f = __ldcs(l4 + v);
                int base_i = v << 2;
                uint32_t us[4] = {
                    f32_to_ordered_u32(f.x), f32_to_ordered_u32(f.y),
                    f32_to_ordered_u32(f.z), f32_to_ordered_u32(f.w)
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((us[j] >> 8) == prefix) {
                        if (us[j] > exact_u) {
                            uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                            if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                        } else if (us[j] == exact_u && *reinterpret_cast<volatile uint32_t*>(eq_out_cnt_ptr) < eq_rem) {
                            uint32_t prev = atomicAdd(eq_out_cnt_ptr, 1u);
                            if (prev < eq_rem) {
                                uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                                if (pos < TOPK_FIXED) row_out[pos] = base_i + j;
                            }
                        }
                    }
                }
            }
            if (tail < rlen) {
                uint32_t u = f32_to_ordered_u32(__ldg(row_logits + tail));
                if ((u >> 8) == prefix) {
                    if (u > exact_u) {
                        uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                        if (pos < TOPK_FIXED) row_out[pos] = tail;
                    } else if (u == exact_u && *reinterpret_cast<volatile uint32_t*>(eq_out_cnt_ptr) < eq_rem) {
                        uint32_t prev = atomicAdd(eq_out_cnt_ptr, 1u);
                        if (prev < eq_rem) {
                            uint32_t pos = atomicAdd(out_cnt_ptr, 1u);
                            if (pos < TOPK_FIXED) row_out[pos] = tail;
                        }
                    }
                }
            }
            return;
        }
    }
}

// Kernel 1: Copy block_table[0] clamping negative page ids to 0 and zero-padding tail pages.
__global__ void clamp_block_table_kernel(
    const int32_t* __restrict__ bt_in,
    int32_t* __restrict__ bt_safe_out,
    int32_t table_width,
    int32_t safe_len
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < safe_len) {
        int32_t v = (i < table_width) ? __ldg(bt_in + i) : 0;
        bt_safe_out[i] = (v >= 0) ? v : 0;
    }
}

// Kernel 2: Build per-window virtual seq_lens [num_windows, total_virt_groups] and has_long flag.
// Shared across all attention layers in a forward pass (depends only on row_lengths).
__global__ void build_virt_seq_lens_kernel(
    const int32_t* __restrict__ row_lengths,
    int32_t* __restrict__ virt_seq_lens,  // [num_windows, total_groups]
    int32_t* __restrict__ has_long,
    int32_t total_rows,
    int32_t total_groups,
    int32_t max_seq_len,
    int32_t win_stride_toks,
    int32_t win_cols,
    int32_t num_windows,
    int32_t virt_next_n
) {
    const int g = blockIdx.x;
    const int w = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (g >= total_groups || w >= num_windows) return;

    int32_t need_s = 0;
    if (lane < virt_next_n) {
        const int row = g * virt_next_n + lane;
        int32_t rlen = (row < total_rows) ? __ldg(row_lengths + row) : 0;
        if (rlen < 0) rlen = 0;
        if (rlen > max_seq_len) rlen = max_seq_len;

        if (w == 0 && rlen > win_stride_toks) {
            *has_long = 1;
        }

        const int32_t win_off = w * win_stride_toks;
        int32_t w_len = rlen - win_off;
        if (w_len < 0) w_len = 0;
        if (w_len > win_stride_toks) w_len = win_stride_toks;

        // For window 0, dense prefixes (<= 2048) skip scoring completely.
        // For window w >= 1, any w_len > 0 must be scored to merge against window 0's top-2048.
        if (w == 0) {
            if (w_len > TOPK_FIXED) {
                need_s = w_len + (virt_next_n - 1 - lane);
            }
        } else {
            if (w_len > 0) {
                need_s = w_len + (virt_next_n - 1 - lane);
            }
        }
        if (need_s > win_cols) need_s = win_cols;
    }

    // Warp max reduction over 32 lanes
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int32_t other = __shfl_xor_sync(0xffffffffu, need_s, off);
        if (other > need_s) need_s = other;
    }
    if (lane == 0) {
        virt_seq_lens[static_cast<int64_t>(w) * total_groups + g] = need_s;
    }
}

// Kernel 3: Per-layer weight-aware classification for a window:
// Splits rows into gvr_2 fast path (mode 0), canonical dense/padding path (mode 1),
// non-positive-sum zero-pivot path (mode 2), and all-non-positive-weights early-exit path (mode 3).
__global__ void classify_window_rows_kernel(
    const int32_t* __restrict__ row_lengths,
    const float* __restrict__ weights_fp32,
    int32_t* __restrict__ gvr2_rl_out,
    int32_t* __restrict__ win_rl_out,
    uint8_t* __restrict__ mode_out,
    const int32_t* __restrict__ has_long,
    int32_t total_rows,
    int32_t n_heads,
    int32_t n_heads_pad,
    int32_t max_seq_len,
    int32_t win_offset,
    int32_t win_stride_toks,
    int32_t win_idx
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows) return;

    if (win_idx > 0 && has_long != nullptr && __ldg(has_long) == 0) {
        gvr2_rl_out[row] = 0;
        win_rl_out[row] = 0;
        mode_out[row] = 0;
        return;
    }

    int32_t rlen = __ldg(row_lengths + row);
    if (rlen < 0) rlen = 0;
    if (rlen > max_seq_len) rlen = max_seq_len;

    int32_t w_len = rlen - win_offset;
    if (w_len < 0) w_len = 0;
    if (w_len > win_stride_toks) w_len = win_stride_toks;
    win_rl_out[row] = w_len;

    if (win_idx > 0 && w_len == 0) {
        gvr2_rl_out[row] = 0;
        mode_out[row] = 0;
        return;
    }
    if (w_len <= TOPK_FIXED) {
        gvr2_rl_out[row] = 0;
        mode_out[row] = 1;
        return;
    }

    if (w_len <= 16384) {
        gvr2_rl_out[row] = w_len;
        mode_out[row] = 0;
        return;
    }

    const float* wrow = weights_fp32 + static_cast<int64_t>(row) * n_heads_pad;
    float sum_w = 0.0f;
    float max_w = -1e38f;
    for (int h = 0; h < n_heads; ++h) {
        float wv = __ldg(wrow + h);
        sum_w += wv;
        if (wv > max_w) max_w = wv;
    }
    if (max_w <= 0.0f) {
        gvr2_rl_out[row] = 0;
        mode_out[row] = 3; // All logits <= 0.0f (0.0f is the maximum value)
    } else if (sum_w <= 0.0f) {
        gvr2_rl_out[row] = 0;
        mode_out[row] = 2; // Candidate for 0.0f tie mass at top-2048; refined by probe_zero_tie_cliff_kernel
    } else {
        gvr2_rl_out[row] = w_len;
        mode_out[row] = 0; // Handled by FlashInfer gvr_2
    }
}

// Kernel 3b: Warp-level L2-hot probe on sum_w <= 0 rows (mode == 2) after scoring.
// Routes rows whose top-2048 lies strictly above 0.0f (est_pos > 2600) or lacks a large
// zero tie mass (est_zero < 1500) to gvr_2 (mode 0), keeping zero-tie-cliff rows in mode 2.
__global__ void probe_zero_tie_cliff_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ win_rl,
    int32_t* __restrict__ gvr2_rl,
    uint8_t* __restrict__ modes,
    const int32_t* __restrict__ has_long,
    int64_t logits_stride,
    int32_t win_idx
) {
    if (win_idx > 0 && has_long != nullptr && __ldg(has_long) == 0) return;
    const int row = blockIdx.x;
    if (__ldg(modes + row) != 2) return;

    const int lane = threadIdx.x; // 0..31
    int32_t rlen = __ldg(win_rl + row);
    if (rlen <= TOPK_FIXED) return;

    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
    int pos_cnt = 0;
    int zero_cnt = 0;
    // Sample 128 evenly spaced entries across [0, rlen) (4 per lane)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = static_cast<int>((static_cast<int64_t>(lane + s * 32) * rlen) >> 7);
        if (idx < rlen) {
            float v = __ldg(row_logits + idx);
            if (v > 0.0f) pos_cnt += 1;
            else if (v == 0.0f) zero_cnt += 1;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        pos_cnt += __shfl_xor_sync(0xffffffffu, pos_cnt, off);
        zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, off);
    }
    if (lane == 0) {
        // Only keep rows in zero-pivot special_topk when 0.0f is actually a large tie mass at top-2048.
        int64_t est_pos = (static_cast<int64_t>(pos_cnt) * rlen) >> 7;
        int64_t est_zero = (static_cast<int64_t>(zero_cnt) * rlen) >> 7;
        if (est_pos > 2600 || est_zero < 1500) {
            gvr2_rl[row] = rlen;
            modes[row] = 0;
        }
    }
}

// Kernel 4: Post-pass for dense prefixes (mode 1) and tie-cliff rows (modes 2 & 3).
// Normal rows handled by gvr_2 (mode 0) exit immediately in 2 instructions.
__global__ void __launch_bounds__(THREADS, 5)
sm103_prefill_special_topk_2048_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ win_rl,
    const uint8_t* __restrict__ modes,
    int32_t* __restrict__ out_indices,
    const int32_t* __restrict__ has_long,
    int64_t logits_stride,
    int32_t win_idx
) {
    if (win_idx > 0 && has_long != nullptr && __ldg(has_long) == 0) return;

    const int row = blockIdx.x;
    const uint8_t mode = __ldg(modes + row);
    if (mode == 0) return;

    const int tid = threadIdx.x;
    int32_t rlen = __ldg(win_rl + row);
    if (rlen < 0) rlen = 0;
    if (rlen > static_cast<int32_t>(logits_stride)) rlen = static_cast<int32_t>(logits_stride);

    int32_t* row_out = out_indices + static_cast<int64_t>(row) * TOPK_FIXED;

    if (mode == 1 || rlen <= TOPK_FIXED) {
        for (int i = tid; i < TOPK_FIXED; i += THREADS) {
            row_out[i] = (i < rlen) ? i : -1;
        }
        return;
    }

    extern __shared__ uint8_t dyn_smem[];
    uint2* smem_gt = reinterpret_cast<uint2*>(dyn_smem);                    // 32 KB (4096 uint2)
    int32_t* smem_eq = reinterpret_cast<int32_t*>(dyn_smem + CAND_CAP * 8); // 8 KB (2048 i32)
    uint2* smem_comp = reinterpret_cast<uint2*>(smem_eq);
    __shared__ uint32_t smem_hist[HIST_BINS];                               // 1 KB
    __shared__ uint32_t smem_ctrl[4]; // [0]=gt_cnt, [1]=eq_cnt, [2]=out_cnt, [3]=eq_out_cnt

    if (tid < 4) smem_ctrl[tid] = 0;
    __syncthreads();

    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
    const int vec4_n = rlen >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_logits);
    const int tail = (vec4_n << 2) + tid;

    if (mode == 3) {
        // Every logit is <= 0.0f; harvest exact 0.0f indices with early exit once 2048 are collected.
        for (int v = tid; v < vec4_n; v += THREADS) {
            if (*reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) >= TOPK_FIXED) break;
            float4 f = __ldcs(l4 + v);
            if (fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)) >= 0.0f) {
                int base_i = v << 2;
                float vals[4] = {f.x, f.y, f.z, f.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (vals[j] > 0.0f) {
                        uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
                        if (p < CAND_CAP) smem_gt[p] = make_uint2(static_cast<uint32_t>(base_i + j), f32_to_ordered_u32(vals[j]));
                    } else if (vals[j] == 0.0f && *reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) < TOPK_FIXED) {
                        uint32_t p = atomicAdd(&smem_ctrl[1], 1u);
                        if (p < TOPK_FIXED) smem_eq[p] = base_i + j;
                    }
                }
            }
        }
        if (tail < rlen && *reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) < TOPK_FIXED) {
            float val = __ldg(row_logits + tail);
            if (val > 0.0f) {
                uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
                if (p < CAND_CAP) smem_gt[p] = make_uint2(static_cast<uint32_t>(tail), f32_to_ordered_u32(val));
            } else if (val == 0.0f) {
                uint32_t p = atomicAdd(&smem_ctrl[1], 1u);
                if (p < TOPK_FIXED) smem_eq[p] = tail;
            }
        }
    } else {
        // mode == 2: single 4x-unrolled streaming scan around pivot 0.0f
        int v = tid;
        for (; v + THREADS * 3 < vec4_n; v += THREADS * 4) {
            float4 f0 = __ldcs(l4 + v);
            float4 f1 = __ldcs(l4 + v + THREADS);
            float4 f2 = __ldcs(l4 + v + THREADS * 2);
            float4 f3 = __ldcs(l4 + v + THREADS * 3);
            float m0 = fmaxf(fmaxf(f0.x, f0.y), fmaxf(f0.z, f0.w));
            float m1 = fmaxf(fmaxf(f1.x, f1.y), fmaxf(f1.z, f1.w));
            float m2 = fmaxf(fmaxf(f2.x, f2.y), fmaxf(f2.z, f2.w));
            float m3 = fmaxf(fmaxf(f3.x, f3.y), fmaxf(f3.z, f3.w));
            if (fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) >= 0.0f) {
                float4 fs[4] = {f0, f1, f2, f3};
                int bs[4] = {v << 2, (v + THREADS) << 2, (v + THREADS * 2) << 2, (v + THREADS * 3) << 2};
                float ms[4] = {m0, m1, m2, m3};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (ms[k] >= 0.0f) {
                        float vals[4] = {fs[k].x, fs[k].y, fs[k].z, fs[k].w};
                        uint2 gbuf[4];
                        int ng = 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (vals[j] > 0.0f) {
                                gbuf[ng++] = make_uint2(static_cast<uint32_t>(bs[k] + j), f32_to_ordered_u32(vals[j]));
                            } else if (vals[j] == 0.0f && *reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) < TOPK_FIXED) {
                                uint32_t p = atomicAdd(&smem_ctrl[1], 1u);
                                if (p < TOPK_FIXED) smem_eq[p] = bs[k] + j;
                            }
                        }
                        if (ng > 0) {
                            uint32_t p = atomicAdd(&smem_ctrl[0], static_cast<uint32_t>(ng));
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j < ng && (p + j) < CAND_CAP) smem_gt[p + j] = gbuf[j];
                            }
                        }
                    }
                }
            }
        }
        for (; v < vec4_n; v += THREADS) {
            float4 f0 = __ldcs(l4 + v);
            if (fmaxf(fmaxf(f0.x, f0.y), fmaxf(f0.z, f0.w)) >= 0.0f) {
                int base_i = v << 2;
                float vals[4] = {f0.x, f0.y, f0.z, f0.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (vals[j] > 0.0f) {
                        uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
                        if (p < CAND_CAP) smem_gt[p] = make_uint2(static_cast<uint32_t>(base_i + j), f32_to_ordered_u32(vals[j]));
                    } else if (vals[j] == 0.0f && *reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) < TOPK_FIXED) {
                        uint32_t p = atomicAdd(&smem_ctrl[1], 1u);
                        if (p < TOPK_FIXED) smem_eq[p] = base_i + j;
                    }
                }
            }
        }
        if (tail < rlen) {
            float val = __ldg(row_logits + tail);
            if (val > 0.0f) {
                uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
                if (p < CAND_CAP) smem_gt[p] = make_uint2(static_cast<uint32_t>(tail), f32_to_ordered_u32(val));
            } else if (val == 0.0f && *reinterpret_cast<volatile uint32_t*>(&smem_ctrl[1]) < TOPK_FIXED) {
                uint32_t p = atomicAdd(&smem_ctrl[1], 1u);
                if (p < TOPK_FIXED) smem_eq[p] = tail;
            }
        }
    }
    __syncthreads();

    const uint32_t gt_cnt = smem_ctrl[0];
    const uint32_t eq_cnt = smem_ctrl[1];

    if (gt_cnt == 0 && eq_cnt >= TOPK_FIXED) {
        for (int i = tid; i < TOPK_FIXED; i += THREADS) row_out[i] = smem_eq[i];
    } else if (gt_cnt >= TOPK_FIXED && gt_cnt <= CAND_CAP) {
        select_k_from_smem_compact(
            smem_gt, smem_comp, gt_cnt, TOPK_FIXED,
            smem_hist, &smem_ctrl[2], &smem_ctrl[3], row_out, nullptr, tid
        );
    } else if (gt_cnt < TOPK_FIXED && (gt_cnt + eq_cnt) >= TOPK_FIXED) {
        for (int i = tid; i < TOPK_FIXED; i += THREADS) {
            row_out[i] = (static_cast<uint32_t>(i) < gt_cnt)
                ? static_cast<int32_t>(smem_gt[i].x)
                : smem_eq[i - gt_cnt];
        }
    } else {
        exact_radix_fallback_row(
            row_logits, rlen, smem_gt, smem_comp, smem_hist, &smem_ctrl[2], &smem_ctrl[3], row_out, tid
        );
    }
}

// Kernel 5: Gather window-0 values into merge buffers for rows exceeding win_stride_toks.
__global__ void sm103_gather_window0_vals_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_lengths,
    const int32_t* __restrict__ out_indices,
    int32_t* __restrict__ merge_idx,
    float* __restrict__ merge_val,
    const int32_t* __restrict__ has_long,
    int64_t logits_stride,
    int32_t win_stride_toks
) {
    if (__ldg(has_long) == 0) return;
    const int row = blockIdx.x;
    const int32_t rlen = __ldg(row_lengths + row);
    if (rlen <= win_stride_toks) return;

    const int tid = threadIdx.x;
    const int32_t win0_len = (rlen < win_stride_toks) ? rlen : win_stride_toks;
    const int64_t idx_bound = (static_cast<int64_t>(win0_len) < logits_stride)
        ? static_cast<int64_t>(win0_len)
        : logits_stride;
    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
    const int32_t* row_in = out_indices + static_cast<int64_t>(row) * TOPK_FIXED;
    int32_t* m_idx = merge_idx + static_cast<int64_t>(row) * TOPK_FIXED;
    float* m_val = merge_val + static_cast<int64_t>(row) * TOPK_FIXED;

    for (int i = tid; i < TOPK_FIXED; i += THREADS) {
        int32_t idx = row_in[i];
        if (idx >= 0 && static_cast<int64_t>(idx) < idx_bound) {
            m_idx[i] = idx;
            m_val[i] = __ldg(row_logits + idx);
        } else {
            m_idx[i] = -1;
            m_val[i] = -INFINITY;
        }
    }
}

// Kernel 6: Exact top-2048 merge between running (merge_idx, merge_val) and incoming window (win_idx, logits).
__global__ void __launch_bounds__(THREADS, 5)
sm103_merge_window_topk_2048_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_lengths,
    const int32_t* __restrict__ win_idx,
    int32_t* __restrict__ merge_idx,
    float* __restrict__ merge_val,
    int32_t* __restrict__ final_out_indices,
    const int32_t* __restrict__ has_long,
    int64_t logits_stride,
    int32_t win_stride_toks,
    int32_t win_offset,
    int32_t write_final
) {
    if (__ldg(has_long) == 0) return;
    const int row = blockIdx.x;
    const int32_t rlen = __ldg(row_lengths + row);
    const int tid = threadIdx.x;
    if (rlen <= win_stride_toks) return;
    if (rlen <= win_offset) {
        if (write_final != 0) {
            const int32_t* m_idx = merge_idx + static_cast<int64_t>(row) * TOPK_FIXED;
            int32_t* dst = final_out_indices + static_cast<int64_t>(row) * TOPK_FIXED;
            for (int i = tid; i < TOPK_FIXED; i += THREADS) dst[i] = m_idx[i];
        }
        return;
    }

    extern __shared__ uint8_t dyn_smem[];
    uint2* smem_cand = reinterpret_cast<uint2*>(dyn_smem);                     // 32 KB (4096 uint2)
    uint2* smem_comp = reinterpret_cast<uint2*>(dyn_smem + CAND_CAP * 8);      // 8 KB (1024 uint2)
    __shared__ uint32_t smem_hist[HIST_BINS];                                  // 1 KB
    __shared__ uint32_t smem_ctrl[4]; // [0]=cand_n, [1]=out_cnt, [2]=eq_out_cnt

    if (tid < 4) smem_ctrl[tid] = 0;
    __syncthreads();

    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
    int32_t* m_idx = merge_idx + static_cast<int64_t>(row) * TOPK_FIXED;
    float* m_val = merge_val + static_cast<int64_t>(row) * TOPK_FIXED;
    const int32_t* w_idx = win_idx + static_cast<int64_t>(row) * TOPK_FIXED;

    // Load running winners into smem_cand (defensively skipping invalid/padding -1 entries).
    for (int i = tid; i < TOPK_FIXED; i += THREADS) {
        int32_t idx = m_idx[i];
        if (idx >= 0) {
            float v = m_val[i];
            uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
            if (p < CAND_CAP) {
                smem_cand[p] = make_uint2(static_cast<uint32_t>(idx), f32_to_ordered_u32(v));
            }
        }
    }
    __syncthreads();

    // Append valid candidates from the active window (bounded by window length and logits stride).
    const int32_t rem_len = rlen - win_offset;
    const int32_t win_len = (rem_len < win_stride_toks) ? rem_len : win_stride_toks;
    const int64_t lidx_bound = (static_cast<int64_t>(win_len) < logits_stride)
        ? static_cast<int64_t>(win_len)
        : logits_stride;
    for (int i = tid; i < TOPK_FIXED; i += THREADS) {
        int32_t lidx = w_idx[i];
        if (lidx >= 0 && static_cast<int64_t>(lidx) < lidx_bound) {
            float v = __ldg(row_logits + lidx);
            uint32_t p = atomicAdd(&smem_ctrl[0], 1u);
            if (p < CAND_CAP) {
                smem_cand[p] = make_uint2(static_cast<uint32_t>(lidx + win_offset), f32_to_ordered_u32(v));
            }
        }
    }
    __syncthreads();

    const uint32_t total_cand = smem_ctrl[0];
    int32_t* dst_idx = (write_final != 0)
        ? (final_out_indices + static_cast<int64_t>(row) * TOPK_FIXED)
        : m_idx;
    float* dst_val = (write_final != 0) ? nullptr : m_val;

    // Pre-fill -1 padding so a short candidate list never leaves stale indices behind.
    for (int i = tid; i < TOPK_FIXED; i += THREADS) dst_idx[i] = -1;
    __syncthreads();

    select_k_from_smem_compact(
        smem_cand, smem_comp, total_cand, TOPK_FIXED,
        smem_hist, &smem_ctrl[1], &smem_ctrl[2], dst_idx, dst_val, tid
    );
}

// Kernel 7: Copy tail rows (< 32) into a 32-row zero-padded buffer for FlashInfer scoring.
__global__ void copy_tail_qw_kernel(
    const uint8_t* __restrict__ q_src,
    const float* __restrict__ w_src,
    uint8_t* __restrict__ q_dst,
    float* __restrict__ w_dst,
    int32_t c0,
    int32_t rem_rows,
    int32_t n_heads_pad
) {
    const int r = blockIdx.x; // 0..31
    const int tid = threadIdx.x;
    const int q_elems = n_heads_pad * 128;
    if (r < rem_rows) {
        const uint8_t* qs = q_src + static_cast<int64_t>(c0 + r) * q_elems;
        uint8_t* qd = q_dst + static_cast<int64_t>(r) * q_elems;
        for (int i = tid; i < q_elems; i += THREADS) qd[i] = qs[i];
        if (tid < n_heads_pad) {
            w_dst[static_cast<int64_t>(r) * n_heads_pad + tid] = w_src[static_cast<int64_t>(c0 + r) * n_heads_pad + tid];
        }
    } else {
        uint8_t* qd = q_dst + static_cast<int64_t>(r) * q_elems;
        for (int i = tid; i < q_elems; i += THREADS) qd[i] = 0;
        if (tid < n_heads_pad) {
            w_dst[static_cast<int64_t>(r) * n_heads_pad + tid] = 0.0f;
        }
    }
}

} // namespace

void launch_build_prefill_schedule_meta(
    torch::Tensor bt_1d,
    torch::Tensor bt_safe,
    torch::Tensor row_lengths,
    torch::Tensor virt_seq_lens,
    torch::Tensor has_long,
    int64_t max_seq_len,
    int64_t win_stride_toks,
    int64_t win_cols,
    int64_t num_windows,
    int64_t virt_next_n = VIRT_NEXT_N
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(row_lengths.device().index()).stream();
    int32_t table_width = static_cast<int32_t>(bt_1d.numel());
    int32_t safe_len = static_cast<int32_t>(bt_safe.numel());
    int bt_blocks = (safe_len + 255) / 256;
    clamp_block_table_kernel<<<bt_blocks, 256, 0, stream>>>(
        bt_1d.data_ptr<int32_t>(),
        bt_safe.data_ptr<int32_t>(),
        table_width,
        safe_len
    );
    cudaMemsetAsync(has_long.data_ptr<int32_t>(), 0, sizeof(int32_t), stream);

    int32_t total_rows = static_cast<int32_t>(row_lengths.numel());
    int32_t total_groups = static_cast<int32_t>(virt_seq_lens.size(1));
    dim3 grid(total_groups, static_cast<unsigned int>(num_windows), 1);
    build_virt_seq_lens_kernel<<<grid, 32, 0, stream>>>(
        row_lengths.data_ptr<int32_t>(),
        virt_seq_lens.data_ptr<int32_t>(),
        has_long.data_ptr<int32_t>(),
        total_rows,
        total_groups,
        static_cast<int32_t>(max_seq_len),
        static_cast<int32_t>(win_stride_toks),
        static_cast<int32_t>(win_cols),
        static_cast<int32_t>(num_windows),
        static_cast<int32_t>(virt_next_n)
    );
}

void launch_classify_window_rows(
    torch::Tensor row_lengths,
    torch::Tensor weights_fp32,
    torch::Tensor gvr2_rl_out,
    torch::Tensor win_rl_out,
    torch::Tensor mode_out,
    torch::Tensor has_long,
    int64_t n_heads,
    int64_t max_seq_len,
    int64_t win_offset,
    int64_t win_stride_toks,
    int64_t win_idx
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(row_lengths.device().index()).stream();
    int32_t total_rows = static_cast<int32_t>(row_lengths.numel());
    int32_t n_heads_pad = static_cast<int32_t>(weights_fp32.size(1));
    int blocks = (total_rows + 255) / 256;
    classify_window_rows_kernel<<<blocks, 256, 0, stream>>>(
        row_lengths.data_ptr<int32_t>(),
        weights_fp32.data_ptr<float>(),
        gvr2_rl_out.data_ptr<int32_t>(),
        win_rl_out.data_ptr<int32_t>(),
        mode_out.data_ptr<uint8_t>(),
        has_long.data_ptr<int32_t>(),
        total_rows,
        static_cast<int32_t>(n_heads),
        n_heads_pad,
        static_cast<int32_t>(max_seq_len),
        static_cast<int32_t>(win_offset),
        static_cast<int32_t>(win_stride_toks),
        static_cast<int32_t>(win_idx)
    );
}

void launch_probe_zero_tie_cliff(
    torch::Tensor logits,
    torch::Tensor win_rl,
    torch::Tensor gvr2_rl,
    torch::Tensor modes,
    torch::Tensor has_long,
    int64_t win_idx
) {
    int M = static_cast<int>(win_rl.numel());
    int64_t stride = logits.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    probe_zero_tie_cliff_kernel<<<M, 32, 0, stream>>>(
        logits.data_ptr<float>(),
        win_rl.data_ptr<int32_t>(),
        gvr2_rl.data_ptr<int32_t>(),
        modes.data_ptr<uint8_t>(),
        has_long.data_ptr<int32_t>(),
        stride,
        static_cast<int32_t>(win_idx)
    );
}

void launch_special_topk_2048(
    torch::Tensor logits,
    torch::Tensor win_rl,
    torch::Tensor modes,
    torch::Tensor out_indices,
    torch::Tensor has_long,
    int64_t win_idx
) {
    constexpr int DYN_SMEM = CAND_CAP * 8 + TOPK_FIXED * 4; // 40960 B (40 KB -> 5 CTAs/SM)
    int M = static_cast<int>(win_rl.numel());
    int64_t stride = logits.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    sm103_prefill_special_topk_2048_kernel<<<M, THREADS, DYN_SMEM, stream>>>(
        logits.data_ptr<float>(),
        win_rl.data_ptr<int32_t>(),
        modes.data_ptr<uint8_t>(),
        out_indices.data_ptr<int32_t>(),
        has_long.data_ptr<int32_t>(),
        stride,
        static_cast<int32_t>(win_idx)
    );
}

void launch_gather_window0_vals(
    torch::Tensor logits,
    torch::Tensor row_lengths,
    torch::Tensor out_indices,
    torch::Tensor merge_idx,
    torch::Tensor merge_val,
    torch::Tensor has_long,
    int64_t win_stride_toks
) {
    int M = static_cast<int>(row_lengths.numel());
    int64_t stride = logits.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    sm103_gather_window0_vals_kernel<<<M, THREADS, 0, stream>>>(
        logits.data_ptr<float>(),
        row_lengths.data_ptr<int32_t>(),
        out_indices.data_ptr<int32_t>(),
        merge_idx.data_ptr<int32_t>(),
        merge_val.data_ptr<float>(),
        has_long.data_ptr<int32_t>(),
        stride,
        static_cast<int32_t>(win_stride_toks)
    );
}

void launch_merge_window_topk_2048(
    torch::Tensor logits,
    torch::Tensor row_lengths,
    torch::Tensor win_idx,
    torch::Tensor merge_idx,
    torch::Tensor merge_val,
    torch::Tensor final_out_indices,
    torch::Tensor has_long,
    int64_t win_stride_toks,
    int64_t win_offset,
    int64_t write_final
) {
    constexpr int DYN_SMEM = CAND_CAP * 8 + COMP_CAP * 8; // 40960 B (40 KB -> 5 CTAs/SM)
    int M = static_cast<int>(row_lengths.numel());
    int64_t stride = logits.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    sm103_merge_window_topk_2048_kernel<<<M, THREADS, DYN_SMEM, stream>>>(
        logits.data_ptr<float>(),
        row_lengths.data_ptr<int32_t>(),
        win_idx.data_ptr<int32_t>(),
        merge_idx.data_ptr<int32_t>(),
        merge_val.data_ptr<float>(),
        final_out_indices.data_ptr<int32_t>(),
        has_long.data_ptr<int32_t>(),
        stride,
        static_cast<int32_t>(win_stride_toks),
        static_cast<int32_t>(win_offset),
        static_cast<int32_t>(write_final)
    );
}

void launch_copy_tail_qw(
    torch::Tensor q_fp8,
    torch::Tensor w_fp32,
    torch::Tensor tail_q_fp8,
    torch::Tensor tail_w_fp32,
    int64_t c0,
    int64_t rem_rows
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_fp8.device().index()).stream();
    int32_t n_heads_pad = static_cast<int32_t>(w_fp32.size(1));
    int32_t tail_rows = static_cast<int32_t>(tail_w_fp32.size(0));
    copy_tail_qw_kernel<<<tail_rows, THREADS, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        w_fp32.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(tail_q_fp8.data_ptr()),
        tail_w_fp32.data_ptr<float>(),
        static_cast<int32_t>(c0),
        static_cast<int32_t>(rem_rows),
        n_heads_pad
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "launch_build_prefill_schedule_meta",
        &launch_build_prefill_schedule_meta,
        pybind11::arg("bt_1d"),
        pybind11::arg("bt_safe"),
        pybind11::arg("row_lengths"),
        pybind11::arg("virt_seq_lens"),
        pybind11::arg("has_long"),
        pybind11::arg("max_seq_len"),
        pybind11::arg("win_stride_toks"),
        pybind11::arg("win_cols"),
        pybind11::arg("num_windows"),
        pybind11::arg("virt_next_n") = VIRT_NEXT_N
    );
    m.def("launch_classify_window_rows", &launch_classify_window_rows);
    m.def("launch_probe_zero_tie_cliff", &launch_probe_zero_tie_cliff);
    m.def("launch_special_topk_2048", &launch_special_topk_2048);
    m.def("launch_gather_window0_vals", &launch_gather_window0_vals);
    m.def("launch_merge_window_topk_2048", &launch_merge_window_topk_2048);
    m.def("launch_copy_tail_qw", &launch_copy_tail_qw);
}
"""


def _load_prefill_indexer_ext(
    device: torch.device,
    kernel_cache: Path | None = None,
) -> Any:
    """Compile or load the cached SM103 prefill indexer CUDA extension."""
    from torch.utils.cpp_extension import load_inline

    from hyperflare_recipes.components._cuda_device import guard_sm103_extension_load

    guard_sm103_extension_load(
        device,
        capability_error="SM103 prefill indexer kernels require an SM103 device",
        capture_error="SM103 prefill indexer kernels must be compiled before capture",
    )

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"{major}{minor}{'a' if major >= 9 else ''}"
    digest = hashlib.sha256(_SM103_PREFILL_INDEXER_CUDA_SRC.encode("utf-8"))
    digest.update(f"|{torch.__version__}|{torch.version.cuda}".encode("utf-8"))
    src_hash = digest.hexdigest()[:16]
    cache_root = (
        Path(kernel_cache).resolve()
        if kernel_cache is not None
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).resolve() / "flare" / "cuda_ext"
    )
    key = (arch, src_hash, str(cache_root))
    ext = _EXT_CACHE.get(key)
    if ext is not None:
        return ext

    build_dir = cache_root / f"sm103_idx_prefill_{arch}_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load_inline(
        name=f"sm103_idx_prefill_{arch}_{src_hash}",
        cpp_sources="",
        cuda_sources=_SM103_PREFILL_INDEXER_CUDA_SRC,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )
    _EXT_CACHE[key] = ext
    return ext


@dataclass
class Sm103PrefillSchedule:
    """Reusable GPU schedule metadata shared across attention layers in a prefill pass.

    Contains clamped block-table indices, per-window virtual sequence lengths,
    the GPU-resident long-context flag, FlashInfer UMMA schedule tensors for
    every `(window, chunk)` pair, and the virtual group width `virt_next_n`.
    """

    rows: int
    chunk_q: int
    win_cols: int
    win_stride_toks: int
    num_windows: int
    bt_safe: torch.Tensor
    virt_seq_lens: torch.Tensor
    has_long: torch.Tensor
    chunk_scheds: list[list[torch.Tensor]]
    virt_next_n: int = _VIRT_NEXT_N


class Sm103PrefillIndexer:
    """SM103 prefill FP8 DSA indexer using FlashInfer UMMA logits and tie-proof exact top-2048.

    Supports single-request prefill batches (`batch_size == 1`, arbitrary `rows`,
    `head_dim == 128`, `topk == 2048`, `page_size == 64`) over planar 132-byte/token
    indexer KV cache pages.

    For every chunk of up to `chunk_q` query rows (multiple of 32), the indexer:
    1. Scores paged FP8 keys in 32-token virtual batches with FlashInfer
       `fp8_paged_mqa_logits` (`output_dtype=torch.float32`), broadcasting the
       clamped block table with stride 0 across virtual batches.
    2. Classifies rows on GPU into three exact selection lanes:
       - Positive-weight sparse rows (`sum(w) > 0`, `w_len > 2048`): FlashInfer
         `top_k_varlen(..., backend="gvr_2")`.
       - Dense prefixes and padding rows (`w_len <= 2048`): canonical identity
         indices `[0..w_len-1, -1..]` matching sparse-MQA dense-prefix probes.
       - Non-positive-weight sparse rows (`sum(w) <= 0`, `w_len > 2048`):
         single-pass zero-pivot CUDA selection with exact 4-pass radix fallback,
         preventing `gvr_2` tie-mass stalls on ReLU-zeroed logits.
    3. When `max_seq_len` exceeds a single window (`win_stride_toks`), executes
       additional page-shifted windows gated on GPU by `has_long` and merges
       each window's top-2048 with the running top-2048 in shared memory.
    """

    @staticmethod
    def supports(
        batch_size: int,
        next_n: int,
        topk: int,
        n_heads: int,
        page_size: int = 64,
    ) -> bool:
        """Return whether the SM103 FlashInfer prefill indexer supports the given shape."""
        return batch_size == 1 and next_n > 32 and topk == _TOPK_FIXED and n_heads >= 1 and page_size == 64

    @staticmethod
    def can_reuse_schedule(
        shared_schedule: Sm103PrefillSchedule | None,
        *,
        rows: int,
        chunk_q: int,
        win_cols: int,
        win_stride_toks: int,
        num_windows: int,
        virt_next_n: int,
    ) -> bool:
        """Return whether ``shared_schedule`` matches this indexer's window and virtual-group geometry."""
        total_groups = (rows + virt_next_n - 1) // virt_next_n
        return (
            isinstance(shared_schedule, Sm103PrefillSchedule)
            and shared_schedule.rows == rows
            and shared_schedule.chunk_q == chunk_q
            and shared_schedule.win_cols == win_cols
            and shared_schedule.win_stride_toks == win_stride_toks
            and shared_schedule.num_windows == num_windows
            and shared_schedule.virt_next_n == virt_next_n
            and tuple(shared_schedule.virt_seq_lens.shape) == (num_windows, total_groups)
        )

    @staticmethod
    def _plan_window_layout(
        rows: int,
        max_seq_len: int,
        page_size: int,
        avail_floats: int,
        *,
        padded_seq_len_fn: Any,
        virt_next_n: int = _VIRT_NEXT_N,
    ) -> tuple[int, int, int, int]:
        """Compute `(win_cols, win_stride_toks, num_windows, chunk_q)` fitting in `avail_floats`."""
        aligned_max = ((max_seq_len + page_size - 1) // page_size) * page_size
        # Reserve one 64-token page above win_stride_toks so every lane in a virt_next_n-row
        # virtual group (need_s = w_len + virt_next_n - 1 - lane) fits within win_cols without
        # causal tail truncation.
        default_win_cols = int(padded_seq_len_fn(_DEFAULT_WIN_STRIDE + page_size))
        if aligned_max == _DEFAULT_WIN_STRIDE and avail_floats >= 512 * default_win_cols:
            win_stride_toks = _DEFAULT_WIN_STRIDE
            win_cols = default_win_cols
            num_windows = 1
            max_chunks_rows = avail_floats // win_cols
        else:
            target_stride = min(_DEFAULT_WIN_STRIDE, max(4096, aligned_max))
            min_stride = max(4096, ((_TOPK_FIXED + page_size) // page_size) * page_size)

            win_stride_toks = target_stride
            win_cols = int(padded_seq_len_fn(win_stride_toks + page_size))
            while win_stride_toks > min_stride and avail_floats < virt_next_n * win_cols:
                win_stride_toks = max(min_stride, ((win_stride_toks // 2) // page_size) * page_size)
                win_cols = int(padded_seq_len_fn(win_stride_toks + page_size))

            num_windows = max(1, math.ceil(max_seq_len / win_stride_toks))

            # When num_windows > 1, carve merge buffers (3 * chunk_q * 2048 floats) from avail_floats
            # so multi-window exact merging incurs zero extra VRAM allocation.
            per_row_floats = win_cols + (3 * _TOPK_FIXED if num_windows > 1 else 0)
            max_chunks_rows = avail_floats // per_row_floats
            if max_chunks_rows < virt_next_n:
                while win_stride_toks > min_stride and avail_floats < virt_next_n * (win_cols + 3 * _TOPK_FIXED):
                    win_stride_toks = max(min_stride, ((win_stride_toks // 2) // page_size) * page_size)
                    win_cols = int(padded_seq_len_fn(win_stride_toks + page_size))
                num_windows = max(1, math.ceil(max_seq_len / win_stride_toks))
                per_row_floats = win_cols + (3 * _TOPK_FIXED if num_windows > 1 else 0)
                max_chunks_rows = avail_floats // per_row_floats

        if max_chunks_rows < virt_next_n:
            raise ValueError(
                f"logits_scratch ({avail_floats} float32) too small for minimum "
                f"{virt_next_n} rows x {win_cols} cols"
            )

        # Round chunk_q down to a multiple of virt_next_n, capped at 512 (optimal wave balance on GB300)
        # or 1024 when win_cols <= 131072.
        max_chunk_cap = 1024 if win_cols <= 131072 else 512
        full_rows_target = ((rows + virt_next_n - 1) // virt_next_n) * virt_next_n
        raw_chunk_q = min(full_rows_target, max_chunk_cap, max_chunks_rows)
        chunk_q = max(virt_next_n, (raw_chunk_q // virt_next_n) * virt_next_n)
        return win_cols, win_stride_toks, num_windows, chunk_q

    def __init__(
        self,
        q_bf16: torch.Tensor,
        weights_bf16: torch.Tensor,
        k_bf16: torch.Tensor,
        kv_fused: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        *,
        next_n: int,
        max_seq_len: int,
        page_size: int = 64,
        positions: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        logits_scratch: torch.Tensor | None = None,
        topk_workspace: torch.Tensor | None = None,
        q_fp8_scratch: torch.Tensor | None = None,
        weights_fp32_scratch: torch.Tensor | None = None,
        row_lengths_scratch: torch.Tensor | None = None,
        shared_schedule: Sm103PrefillSchedule | None = None,
        compute_shared_schedule: bool = True,
        max_logits_bytes: int = 512 * 1024 * 1024,
        q_amax_floor: float = 1e-10,
        k_amax_floor: float = 1e-10,
        kernel_cache: Path | None = None,
        warmup: bool = True,
    ) -> None:
        import flashinfer
        from flashinfer.attn_scores import (
            compute_paged_mqa_logits_schedule,
            fp8_paged_mqa_logits,
            padded_seq_len,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes
        from ignition.preparation.persistent import persistent_zeros

        rows, n_heads, head_dim = q_bf16.shape
        if head_dim != _INDEX_DIM or rows % next_n != 0:
            raise ValueError(f"Expected q_bf16 [B*next_n, n_heads, {_INDEX_DIM}]")
        batch_size = rows // next_n
        if batch_size != 1:
            raise ValueError(f"Sm103PrefillIndexer requires batch_size == 1, got {batch_size}")
        if page_size != 64:
            raise ValueError(f"Sm103PrefillIndexer requires page_size == 64, got {page_size}")
        if output_indices.shape != (rows, _TOPK_FIXED) or output_indices.dtype != torch.int32:
            raise ValueError(f"Expected int32 output_indices [{rows}, {_TOPK_FIXED}]")
        if seq_lens.shape != (1,) or seq_lens.dtype != torch.int32:
            raise ValueError("Expected int32 seq_lens [1]")
        if block_tables.shape[0] != 1 or block_tables.dtype != torch.int32:
            raise ValueError("Expected int32 block_tables [1, width]")
        if (
            kv_fused.ndim != 2
            or kv_fused.dtype != torch.uint8
            or kv_fused.shape[1] != page_size * INDEX_RECORD_BYTES
        ):
            raise ValueError(f"Expected uint8 kv_fused [pages, {page_size * INDEX_RECORD_BYTES}]")
        use_positions = positions is not None or requests is not None
        if use_positions:
            if positions is None or requests is None:
                raise ValueError("positions and requests must both be provided when using exact row lengths")
            if positions.shape != (rows,) or requests.shape != (rows,):
                raise ValueError(f"Expected positions and requests [{rows}]")

        device = q_bf16.device
        n_heads_pad = ((n_heads + 3) // 4) * 4
        # SM103 fp8_paged_mqa_logits exceeds the 227 KiB CTA SMEM cap at H=32, next_n=32;
        # next_n=8 stays within SMEM for H=32 (GLM-5.4) while preserving next_n=32 for H<=16.
        self.virt_next_n = 8 if n_heads_pad > 16 else _VIRT_NEXT_N

        self.batch_size = 1
        self.next_n = next_n
        self.rows = rows
        self.n_heads = n_heads
        self.n_heads_pad = n_heads_pad
        self.max_seq_len = max_seq_len
        self.page_size = page_size
        self.topk = _TOPK_FIXED
        self.kv_fused = kv_fused
        self._kv_view = kv_fused.view(kv_fused.shape[0], page_size, 1, INDEX_RECORD_BYTES)
        self.block_tables = block_tables
        self._bt_1d = block_tables[0]
        self.seq_lens = seq_lens
        self.output_indices = output_indices
        self._fp8_paged_mqa_logits = fp8_paged_mqa_logits
        self._compute_schedule = compute_paged_mqa_logits_schedule
        self._top_k_varlen = flashinfer.top_k_varlen
        self._ext = (
            _load_prefill_indexer_ext(device, kernel_cache=kernel_cache)
            if kernel_cache is not None
            else _load_prefill_indexer_ext(device)
        )

        if q_fp8_scratch is not None:
            need = rows * n_heads_pad * head_dim
            if (
                q_fp8_scratch.dtype != torch.float8_e4m3fn
                or q_fp8_scratch.device != device
                or q_fp8_scratch.numel() < need
            ):
                raise ValueError(f"q_fp8_scratch must hold at least {need} float8_e4m3fn elements on {device}")
            self.q_fp8 = q_fp8_scratch.view(-1)[:need].view(rows, n_heads_pad, head_dim)
        else:
            self.q_fp8 = torch.empty((rows, n_heads_pad, head_dim), dtype=torch.float8_e4m3fn, device=device)

        if weights_fp32_scratch is not None:
            need_w = rows * n_heads_pad
            if (
                weights_fp32_scratch.dtype != torch.float32
                or weights_fp32_scratch.device != device
                or weights_fp32_scratch.numel() < need_w
            ):
                raise ValueError(
                    f"weights_fp32_scratch must hold at least {need_w} float32 elements on {device}"
                )
            self.weights_fp32 = weights_fp32_scratch.view(-1)[:need_w].view(rows, n_heads_pad)
        else:
            self.weights_fp32 = torch.empty((rows, n_heads_pad), dtype=torch.float32, device=device)

        if row_lengths_scratch is not None:
            if (
                row_lengths_scratch.dtype != torch.int32
                or row_lengths_scratch.device != device
                or row_lengths_scratch.numel() < rows
            ):
                raise ValueError(f"row_lengths_scratch must hold at least {rows} int32 elements on {device}")
            self.row_lengths = row_lengths_scratch.view(-1)[:rows]
        else:
            self.row_lengths = torch.empty((rows,), dtype=torch.int32, device=device)

        if logits_scratch is not None:
            if logits_scratch.dtype != torch.float32 or logits_scratch.device != device:
                raise ValueError(f"logits_scratch must be float32 on {device}")
            self._logits_backing = logits_scratch.view(-1)
        else:
            default_floats = max(_VIRT_NEXT_N * 4096, max_logits_bytes // 4)
            self._logits_backing = torch.empty((default_floats,), dtype=torch.float32, device=device)

        avail_floats = int(self._logits_backing.numel())
        win_cols, win_stride_toks, num_windows, chunk_q = self._plan_window_layout(
            rows,
            max_seq_len,
            page_size,
            avail_floats,
            padded_seq_len_fn=padded_seq_len,
            virt_next_n=self.virt_next_n,
        )
        self.win_cols = win_cols
        self.win_stride_toks = win_stride_toks
        self.win_stride_pages = win_stride_toks // page_size
        self.win_pages = win_cols // page_size
        self.num_windows = num_windows
        self.chunk_q = chunk_q

        logits_floats = chunk_q * win_cols
        self._logits_win = self._logits_backing[:logits_floats].view(chunk_q, win_cols)

        if num_windows > 1:
            m_elems = chunk_q * _TOPK_FIXED
            off0 = logits_floats
            self._merge_idx = self._logits_backing[off0 : off0 + m_elems].view(torch.int32).view(chunk_q, _TOPK_FIXED)
            off1 = off0 + m_elems
            self._merge_val = self._logits_backing[off1 : off1 + m_elems].view(chunk_q, _TOPK_FIXED)
            off2 = off1 + m_elems
            self._win_idx = self._logits_backing[off2 : off2 + m_elems].view(torch.int32).view(chunk_q, _TOPK_FIXED)
        else:
            self._merge_idx = None
            self._merge_val = None
            self._win_idx = None

        if topk_workspace is None:
            self.topk_workspace = persistent_zeros((workspace_bytes(),), dtype=torch.uint8, device=device)
        else:
            self.topk_workspace = topk_workspace
        self._topk_ws_dict = {"gvr2_workspace": self.topk_workspace}

        # Q/K/W quantization and planar KV page write kernel (matches Sm103NemochonkIndexer)
        weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)
        self._qk_grid = (rows, n_heads_pad + 1, 1)
        self._qk_opts = {
            "NEXT_N": next_n,
            "N_HEADS": n_heads,
            "N_HEADS_PAD": n_heads_pad,
            "PAGE_SIZE": page_size,
            "HEAD_DIM": head_dim,
            "USE_POSITIONS": use_positions,
        }
        pos_arg = positions if use_positions else slot_mapping
        req_arg = requests if use_positions else slot_mapping
        self._qk_args = (
            q_bf16,
            weights_bf16,
            k_bf16,
            self.q_fp8,
            self.weights_fp32,
            kv_fused,
            slot_mapping,
            seq_lens,
            pos_arg,
            req_arg,
            self.row_lengths,
            q_bf16.stride(0),
            weights_bf16.stride(0),
            k_bf16.stride(0),
            kv_fused.stride(0),
            int(max_seq_len),
            float(weights_scale),
            float(q_amax_floor),
            float(k_amax_floor),
        )
        self._qk_compiled = warmup_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

        # Build chunk descriptors: every full virt_next_n group uses zero-copy views;
        # an optional tail (< virt_next_n rows) uses a zero-padded buffer.
        vn = self.virt_next_n
        full_rows = (rows // vn) * vn
        rem_rows = rows - full_rows
        self._chunks: list[tuple[int, int, int, int, bool]] = []
        # tuple: (c0, c_rows, g0, b_virt, is_tail_padded)
        for c0 in range(0, full_rows, chunk_q):
            c_rows = min(chunk_q, full_rows - c0)
            self._chunks.append((c0, c_rows, c0 // vn, c_rows // vn, False))
        if rem_rows > 0:
            self._chunks.append((full_rows, rem_rows, full_rows // vn, 1, True))
            self._tail_q_fp8 = torch.zeros(
                (vn, n_heads_pad, head_dim), dtype=torch.float8_e4m3fn, device=device
            )
            self._tail_w_fp32 = torch.zeros(
                (vn, n_heads_pad), dtype=torch.float32, device=device
            )
        else:
            self._tail_q_fp8 = None
            self._tail_w_fp32 = None

        self._total_groups = (rows + vn - 1) // vn

        # Small tail chunks (<= vn rows) pass zero row_starts with max_window_len so
        # FlashInfer selects windowed prefill top-k instead of the decode split path.
        self._zero_row_starts = torch.zeros((vn,), dtype=torch.int32, device=device)

        # Per-layer row-classification scratch (tiny: 9 bytes/row = 72 KB at T=8192)
        self._gvr2_rl = torch.empty((rows,), dtype=torch.int32, device=device)
        self._win_rl = torch.empty((rows,), dtype=torch.int32, device=device)
        self._row_modes = torch.empty((rows,), dtype=torch.uint8, device=device)

        # Shared schedule across attention layers (safe_bt, virt_seq_lens, has_long, FlashInfer chunk scheds)
        reuse_ok = self.can_reuse_schedule(
            shared_schedule,
            rows=rows,
            chunk_q=chunk_q,
            win_cols=win_cols,
            win_stride_toks=win_stride_toks,
            num_windows=num_windows,
            virt_next_n=self.virt_next_n,
        )
        if reuse_ok:
            assert shared_schedule is not None
            self.schedule = shared_schedule
            self._compute_shared_schedule = bool(compute_shared_schedule)
        else:
            table_width = int(block_tables.shape[1])
            safe_bt_len = max(table_width, (num_windows - 1) * self.win_stride_pages + self.win_pages)
            bt_safe = torch.zeros((safe_bt_len,), dtype=torch.int32, device=device)
            virt_seq_lens = torch.zeros((num_windows, self._total_groups), dtype=torch.int32, device=device)
            has_long = torch.zeros((1,), dtype=torch.int32, device=device)
            chunk_scheds: list[list[torch.Tensor]] = []
            for w in range(num_windows):
                w_scheds: list[torch.Tensor] = []
                for _c0, _c_rows, g0, b_virt, _is_tail in self._chunks:
                    sl_slice = virt_seq_lens[w, g0 : g0 + b_virt]
                    sched = self._compute_schedule(
                        sl_slice,
                        device=device,
                        next_n=self.virt_next_n,
                        variant="fp8",
                        use_gpu_kernel=True,
                    )
                    w_scheds.append(sched)
                chunk_scheds.append(w_scheds)
            self.schedule = Sm103PrefillSchedule(
                rows=rows,
                chunk_q=chunk_q,
                win_cols=win_cols,
                win_stride_toks=win_stride_toks,
                num_windows=num_windows,
                bt_safe=bt_safe,
                virt_seq_lens=virt_seq_lens,
                has_long=has_long,
                chunk_scheds=chunk_scheds,
                virt_next_n=self.virt_next_n,
            )
            self._compute_shared_schedule = True

        # Pre-create stride-0 broadcast block-table views for every (window, chunk) so
        # score_and_topk allocates zero Python/Tensor metadata during execution.
        self._bt_views: list[list[torch.Tensor]] = []
        for w in range(num_windows):
            p0 = w * self.win_stride_pages
            bt_w_1d = self.schedule.bt_safe[p0 : p0 + self.win_pages]
            w_views: list[torch.Tensor] = []
            for _c0, _c_rows, _g0, b_virt, _is_tail in self._chunks:
                w_views.append(bt_w_1d.unsqueeze(0).expand(b_virt, self.win_pages))
            self._bt_views.append(w_views)

        # Warm up FlashInfer scoring and top_k_varlen launchers without mutating caller
        # kv_fused pages or live output_indices (Triton Q/K/W write kernel is already
        # compiled via warmup_triton above without executing on GPU).
        if warmup:
            self._warmup_score_and_topk()

    def _warmup_score_and_topk(self) -> None:
        self.q_fp8.zero_()
        self.weights_fp32.zero_()
        self.row_lengths.zero_()
        live_out = self.output_indices
        self.output_indices = torch.empty_like(live_out)
        try:
            self.score_and_topk()
        finally:
            self.output_indices = live_out

    def write_only(self) -> None:
        """Quantize indexer Q/K/W and write planar FP8 keys to `kv_fused` without scoring."""
        launch_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_compiled,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

    def _compute_schedule_gpu(self) -> None:
        sched = self.schedule
        self._ext.launch_build_prefill_schedule_meta(
            self._bt_1d,
            sched.bt_safe,
            self.row_lengths,
            sched.virt_seq_lens,
            sched.has_long,
            self.max_seq_len,
            self.win_stride_toks,
            self.win_cols,
            self.num_windows,
            self.virt_next_n,
        )
        device = self.row_lengths.device
        for w in range(self.num_windows):
            w_scheds = sched.chunk_scheds[w]
            for ci, (_c0, _c_rows, g0, b_virt, _is_tail) in enumerate(self._chunks):
                sl_slice = sched.virt_seq_lens[w, g0 : g0 + b_virt]
                self._compute_schedule(
                    sl_slice,
                    device=device,
                    next_n=self.virt_next_n,
                    variant="fp8",
                    use_gpu_kernel=True,
                    out=w_scheds[ci],
                )

    def _score_and_select_chunk(
        self,
        w: int,
        ci: int,
        c0: int,
        c_rows: int,
        g0: int,
        b_virt: int,
        is_tail: bool,
        out_target: torch.Tensor,
    ) -> torch.Tensor:
        """Score one chunk for window `w` and populate `out_target[:c_rows]`."""
        sched = self.schedule
        sl_slice = sched.virt_seq_lens[w, g0 : g0 + b_virt]
        sched_meta = sched.chunk_scheds[w][ci]
        bt_virt = self._bt_views[w][ci]
        vn = self.virt_next_n
        score_rows = b_virt * vn
        logits_score = self._logits_win[:score_rows]

        if is_tail:
            assert self._tail_q_fp8 is not None and self._tail_w_fp32 is not None
            self._ext.launch_copy_tail_qw(
                self.q_fp8,
                self.weights_fp32,
                self._tail_q_fp8,
                self._tail_w_fp32,
                c0,
                c_rows,
            )
            q_in = self._tail_q_fp8.view(1, vn, self.n_heads_pad, _INDEX_DIM)
            w_in = self._tail_w_fp32
        else:
            q_in = self.q_fp8[c0 : c0 + c_rows].view(b_virt, vn, self.n_heads_pad, _INDEX_DIM)
            w_in = self.weights_fp32[c0 : c0 + c_rows]

        self._fp8_paged_mqa_logits(
            q_in,
            self._kv_view,
            w_in,
            bt_virt,
            sl_slice,
            self.win_cols,
            schedule_meta=sched_meta,
            output_dtype=torch.float32,
            out=logits_score,
        )

        logits_active = self._logits_win[:c_rows]
        self._ext.launch_probe_zero_tie_cliff(
            logits_active,
            self._win_rl[c0 : c0 + c_rows],
            self._gvr2_rl[c0 : c0 + c_rows],
            self._row_modes[c0 : c0 + c_rows],
            sched.has_long,
            w,
        )
        if c_rows <= vn:
            self._top_k_varlen(
                logits_active,
                self._gvr2_rl[c0 : c0 + c_rows],
                _TOPK_FIXED,
                row_starts=self._zero_row_starts[:c_rows],
                max_window_len=self.win_stride_toks,
                out_indices=out_target,
                backend="gvr_2",
                workspace=self._topk_ws_dict,
            )
        else:
            self._top_k_varlen(
                logits_active,
                self._gvr2_rl[c0 : c0 + c_rows],
                _TOPK_FIXED,
                out_indices=out_target,
                backend="gvr_2",
                workspace=self._topk_ws_dict,
            )
        self._ext.launch_special_topk_2048(
            logits_active,
            self._win_rl[c0 : c0 + c_rows],
            self._row_modes[c0 : c0 + c_rows],
            out_target,
            sched.has_long,
            w,
        )
        return logits_active

    def score_and_topk(self) -> None:
        """Compute exact top-2048 indices assuming `q_fp8`, `weights_fp32`, `kv_fused`, and `row_lengths` are ready."""
        if self._compute_shared_schedule:
            self._compute_schedule_gpu()

        sched = self.schedule
        if self.num_windows == 1:
            self._ext.launch_classify_window_rows(
                self.row_lengths,
                self.weights_fp32,
                self._gvr2_rl,
                self._win_rl,
                self._row_modes,
                sched.has_long,
                self.n_heads,
                self.max_seq_len,
                0,
                self.win_stride_toks,
                0,
            )
            for ci, (c0, c_rows, g0, b_virt, is_tail) in enumerate(self._chunks):
                self._score_and_select_chunk(
                    0,
                    ci,
                    c0,
                    c_rows,
                    g0,
                    b_virt,
                    is_tail,
                    self.output_indices[c0 : c0 + c_rows],
                )
            return

        # Multi-window exact path (chunk-outer so merge buffers hold only chunk_q rows).
        assert self._merge_idx is not None and self._merge_val is not None and self._win_idx is not None
        for ci, (c0, c_rows, g0, b_virt, is_tail) in enumerate(self._chunks):
            out_slice = self.output_indices[c0 : c0 + c_rows]
            rl_slice = self.row_lengths[c0 : c0 + c_rows]
            m_idx_slice = self._merge_idx[:c_rows]
            m_val_slice = self._merge_val[:c_rows]
            w_idx_slice = self._win_idx[:c_rows]

            # Window 0: directly populates out_slice; gathers values into merge buf only if has_long != 0.
            self._ext.launch_classify_window_rows(
                rl_slice,
                self.weights_fp32[c0 : c0 + c_rows],
                self._gvr2_rl[c0 : c0 + c_rows],
                self._win_rl[c0 : c0 + c_rows],
                self._row_modes[c0 : c0 + c_rows],
                sched.has_long,
                self.n_heads,
                self.max_seq_len,
                0,
                self.win_stride_toks,
                0,
            )
            logits_w0 = self._score_and_select_chunk(0, ci, c0, c_rows, g0, b_virt, is_tail, out_slice)
            self._ext.launch_gather_window0_vals(
                logits_w0,
                rl_slice,
                out_slice,
                m_idx_slice,
                m_val_slice,
                sched.has_long,
                self.win_stride_toks,
            )

            # Windows 1..num_windows-1: GPU-gated on has_long; exact SMEM merge into running top-2048.
            for w in range(1, self.num_windows):
                win_off = w * self.win_stride_toks
                self._ext.launch_classify_window_rows(
                    rl_slice,
                    self.weights_fp32[c0 : c0 + c_rows],
                    self._gvr2_rl[c0 : c0 + c_rows],
                    self._win_rl[c0 : c0 + c_rows],
                    self._row_modes[c0 : c0 + c_rows],
                    sched.has_long,
                    self.n_heads,
                    self.max_seq_len,
                    win_off,
                    self.win_stride_toks,
                    w,
                )
                logits_w = self._score_and_select_chunk(w, ci, c0, c_rows, g0, b_virt, is_tail, w_idx_slice)
                write_final = 1 if (w == self.num_windows - 1) else 0
                self._ext.launch_merge_window_topk_2048(
                    logits_w,
                    rl_slice,
                    w_idx_slice,
                    m_idx_slice,
                    m_val_slice,
                    out_slice,
                    sched.has_long,
                    self.win_stride_toks,
                    win_off,
                    write_final,
                )

    def __call__(self) -> None:
        self.write_only()
        self.score_and_topk()
