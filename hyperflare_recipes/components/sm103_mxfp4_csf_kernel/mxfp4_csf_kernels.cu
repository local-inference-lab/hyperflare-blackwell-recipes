// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Vectorized SM103 1-bit MXFP4-CSF active-expert scale expansion directly into
// Blackwell's 6D CuTe MMA layout [E, N//128, K//128, 32_r32, 4_r4, 4_c4].
//
// Design:
//   - 1-CTA shared-memory bitmap deduplicates active routed expert IDs.
//   - Each warp owns a chunk of consecutive K-tiles (TC_CHUNK = 4) for one
//     (active_expert, row_tile_128), loading and 4x-splatting row bases b0..b3
//     once in registers and reusing them across all tiles in the chunk.
//   - Per 512-byte CuTe tile: lane == r32 (0..31) reads one uint16_t (16 offset
//     bits), packs 4 uint32_t words via splat+add, and issues one coalesced
//     16-byte uint4 store (512 bytes/warp).
//   - Sparse exceptions use compact 16-bit delta records (9-bit tile offset |
//     7-bit signed delta in [-63, +63] from row base), patched in parallel across
//     all 32 lanes. An optional 32-bit overflow table preserves 100% lossless
//     reconstruction for arbitrary uint8 inputs while consuming 0 bytes on real
//     model weights.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr uint32_t kTcChunk = 4;

__global__ void collect_active_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ active_ids,
    int32_t* __restrict__ active_count,
    int32_t num_routes,
    int32_t num_experts
) {
    // Supports up to 1024 experts via 32 uint32 bitmap words in shared memory.
    __shared__ uint32_t bitmap[32];
    int tid = threadIdx.x;
    if (tid < 32) {
        bitmap[tid] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < num_routes; i += blockDim.x) {
        int32_t eid = topk_ids[i];
        if (static_cast<uint32_t>(eid) < static_cast<uint32_t>(num_experts)) {
            atomicOr(&bitmap[eid >> 5], 1u << (eid & 31));
        }
    }
    __syncthreads();

    // Compact set bits across up to 32 words using warp 0.
    if (tid < 32) {
        int num_words = (num_experts + 31) >> 5;
        uint32_t word = (tid < num_words) ? bitmap[tid] : 0u;
        int pop = __popc(word);
        int scan = pop;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, scan, offset);
            if (tid >= offset) scan += up;
        }
        int base_out = scan - pop;
        if (tid == 31) {
            *active_count = scan;
        }
        int base_e = tid << 5;
        while (word != 0u) {
            int bit = __ffs(word) - 1;
            active_ids[base_out++] = base_e + bit;
            word &= (word - 1u);
        }
    }
}

__device__ __forceinline__ uint32_t pack_four_scales_splat(uint32_t base_splat, uint32_t mask4) {
    // base <= 254 and bit <= 1, so each byte sum is <= 255 with zero inter-byte carry.
    uint32_t bits =
        (mask4 & 1u) |
        ((mask4 & 2u) << 7) |
        ((mask4 & 4u) << 14) |
        ((mask4 & 8u) << 21);
    return base_splat + bits;
}

__device__ __forceinline__ void expand_tc_chunk(
    int64_t eid,
    uint32_t tr,
    uint32_t tc_start,
    uint32_t n_rows,
    uint32_t tiles_c,
    uint32_t tiles_per_e,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ codes,
    const int32_t* __restrict__ tile_exc_offsets,
    const uint16_t* __restrict__ exc_u16,
    const int32_t* __restrict__ tile_far_offsets,
    const uint32_t* __restrict__ exc_far,
    uint8_t* __restrict__ out_phys,
    int lane
) {
    const uint8_t* base_row =
        bases + eid * static_cast<int64_t>(n_rows) + static_cast<int64_t>(tr) * 128;
    uint32_t bs0 = static_cast<uint32_t>(__ldg(base_row + 0 * 32 + lane)) * 0x01010101u;
    uint32_t bs1 = static_cast<uint32_t>(__ldg(base_row + 1 * 32 + lane)) * 0x01010101u;
    uint32_t bs2 = static_cast<uint32_t>(__ldg(base_row + 2 * 32 + lane)) * 0x01010101u;
    uint32_t bs3 = static_cast<uint32_t>(__ldg(base_row + 3 * 32 + lane)) * 0x01010101u;

    uint32_t tc_end = tc_start + kTcChunk;
    if (tc_end > tiles_c) tc_end = tiles_c;

    int64_t base_flat_tile =
        eid * static_cast<int64_t>(tiles_per_e) + static_cast<int64_t>(tr) * tiles_c;

    #pragma unroll
    for (uint32_t tc = tc_start; tc < tc_end; ++tc) {
        int64_t flat_tile = base_flat_tile + static_cast<int64_t>(tc);

        const uint16_t* code_tile = reinterpret_cast<const uint16_t*>(codes + flat_tile * 64);
        uint32_t mask16 = static_cast<uint32_t>(__ldg(code_tile + lane));

        uint4 packed;
        packed.x = pack_four_scales_splat(bs0, mask16);
        packed.y = pack_four_scales_splat(bs1, mask16 >> 4);
        packed.z = pack_four_scales_splat(bs2, mask16 >> 8);
        packed.w = pack_four_scales_splat(bs3, mask16 >> 12);

        uint8_t* out_tile = out_phys + flat_tile * 512;
        reinterpret_cast<uint4*>(out_tile)[lane] = packed;

        int32_t exc_start = __ldg(tile_exc_offsets + flat_tile);
        int32_t exc_end = __ldg(tile_exc_offsets + flat_tile + 1);
        int32_t far_start = (exc_far != nullptr) ? __ldg(tile_far_offsets + flat_tile) : 0;
        int32_t far_end = (exc_far != nullptr) ? __ldg(tile_far_offsets + flat_tile + 1) : 0;

        if (exc_start < exc_end || far_start < far_end) {
            // Ensure every lane's 16-byte store is issued before cross-lane exception patches.
            __syncwarp();
            for (int32_t i = exc_start + lane; i < exc_end; i += 32) {
                uint32_t rec = static_cast<uint32_t>(__ldg(exc_u16 + i));
                uint32_t pos = rec & 0x1FFu;
                int32_t delta = static_cast<int32_t>(rec >> 9) - 63;
                uint32_t r32 = pos >> 4;
                uint32_t r4 = (pos >> 2) & 3u;
                uint32_t row_in_tile = (r4 << 5) | r32;
                int32_t bval = static_cast<int32_t>(__ldg(base_row + row_in_tile));
                out_tile[pos] = static_cast<uint8_t>(bval + delta);
            }
            for (int32_t i = far_start + lane; i < far_end; i += 32) {
                uint32_t rec = __ldg(exc_far + i);
                out_tile[rec & 0xFFFFu] = static_cast<uint8_t>(rec >> 16);
            }
        }
    }
}

__global__ void expand_active_single_plane_kernel(
    const int32_t* __restrict__ active_ids,
    const int32_t* __restrict__ active_count_ptr,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ codes,
    const int32_t* __restrict__ tile_exc_offsets,
    const uint16_t* __restrict__ exc_u16,
    const int32_t* __restrict__ tile_far_offsets,
    const uint32_t* __restrict__ exc_far,
    uint8_t* __restrict__ out_phys,
    uint32_t n_rows,
    uint32_t tiles_r,
    uint32_t tiles_c,
    uint32_t tiles_per_e,
    uint32_t chunks_c
) {
    uint32_t active_count = static_cast<uint32_t>(*active_count_ptr);
    uint32_t chunks_per_e = tiles_r * chunks_c;
    uint32_t total_chunks = active_count * chunks_per_e;

    uint32_t warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t warps_per_cta = blockDim.x >> 5;
    uint32_t global_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    uint32_t stride = gridDim.x * warps_per_cta;

    for (uint32_t work = global_warp; work < total_chunks; work += stride) {
        uint32_t act_slot = work / chunks_per_e;
        uint32_t rem = work - act_slot * chunks_per_e;
        uint32_t tr = rem / chunks_c;
        uint32_t tc_start = (rem - tr * chunks_c) * kTcChunk;
        int64_t eid = static_cast<int64_t>(__ldg(active_ids + act_slot));
        expand_tc_chunk(
            eid, tr, tc_start, n_rows, tiles_c, tiles_per_e,
            bases, codes, tile_exc_offsets, exc_u16, tile_far_offsets, exc_far,
            out_phys, lane
        );
    }
}

__global__ void expand_active_w1_w2_csf_kernel(
    const int32_t* __restrict__ active_ids,
    const int32_t* __restrict__ active_count_ptr,
    // w1 plane
    const uint8_t* __restrict__ w1_bases,
    const uint8_t* __restrict__ w1_codes,
    const int32_t* __restrict__ w1_exc_offsets,
    const uint16_t* __restrict__ w1_exc_u16,
    const int32_t* __restrict__ w1_far_offsets,
    const uint32_t* __restrict__ w1_exc_far,
    uint8_t* __restrict__ w1_out_phys,
    uint32_t w1_n_rows,
    uint32_t w1_tiles_r,
    uint32_t w1_tiles_c,
    uint32_t w1_tiles_per_e,
    uint32_t w1_chunks_c,
    // w2 plane
    const uint8_t* __restrict__ w2_bases,
    const uint8_t* __restrict__ w2_codes,
    const int32_t* __restrict__ w2_exc_offsets,
    const uint16_t* __restrict__ w2_exc_u16,
    const int32_t* __restrict__ w2_far_offsets,
    const uint32_t* __restrict__ w2_exc_far,
    uint8_t* __restrict__ w2_out_phys,
    uint32_t w2_n_rows,
    uint32_t w2_tiles_r,
    uint32_t w2_tiles_c,
    uint32_t w2_tiles_per_e,
    uint32_t w2_chunks_c
) {
    uint32_t active_count = static_cast<uint32_t>(*active_count_ptr);
    uint32_t w1_chunks_per_e = w1_tiles_r * w1_chunks_c;
    uint32_t w2_chunks_per_e = w2_tiles_r * w2_chunks_c;
    uint32_t w1_total = active_count * w1_chunks_per_e;
    uint32_t w2_total = active_count * w2_chunks_per_e;
    uint32_t total_chunks = w1_total + w2_total;

    uint32_t warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t warps_per_cta = blockDim.x >> 5;
    uint32_t global_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    uint32_t stride = gridDim.x * warps_per_cta;

    for (uint32_t work = global_warp; work < total_chunks; work += stride) {
        if (work < w1_total) {
            uint32_t act_slot = work / w1_chunks_per_e;
            uint32_t rem = work - act_slot * w1_chunks_per_e;
            uint32_t tr = rem / w1_chunks_c;
            uint32_t tc_start = (rem - tr * w1_chunks_c) * kTcChunk;
            int64_t eid = static_cast<int64_t>(__ldg(active_ids + act_slot));
            expand_tc_chunk(
                eid, tr, tc_start, w1_n_rows, w1_tiles_c, w1_tiles_per_e,
                w1_bases, w1_codes, w1_exc_offsets, w1_exc_u16, w1_far_offsets, w1_exc_far,
                w1_out_phys, lane
            );
        } else {
            uint32_t w2_work = work - w1_total;
            uint32_t act_slot = w2_work / w2_chunks_per_e;
            uint32_t rem = w2_work - act_slot * w2_chunks_per_e;
            uint32_t tr = rem / w2_chunks_c;
            uint32_t tc_start = (rem - tr * w2_chunks_c) * kTcChunk;
            int64_t eid = static_cast<int64_t>(__ldg(active_ids + act_slot));
            expand_tc_chunk(
                eid, tr, tc_start, w2_n_rows, w2_tiles_c, w2_tiles_per_e,
                w2_bases, w2_codes, w2_exc_offsets, w2_exc_u16, w2_far_offsets, w2_exc_far,
                w2_out_phys, lane
            );
        }
    }
}

void collect_active_experts(
    torch::Tensor topk_ids,
    torch::Tensor active_ids,
    torch::Tensor active_count,
    int64_t num_experts
) {
    TORCH_CHECK(num_experts > 0 && num_experts <= 1024, "num_experts must be in [1, 1024]");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous(),
                "topk_ids must be contiguous CUDA int32");
    TORCH_CHECK(active_ids.is_cuda() && active_ids.dtype() == torch::kInt32 && active_ids.is_contiguous(),
                "active_ids must be contiguous CUDA int32");
    TORCH_CHECK(active_count.is_cuda() && active_count.dtype() == torch::kInt32 && active_count.is_contiguous(),
                "active_count must be contiguous CUDA int32");

    c10::cuda::CUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    collect_active_experts_kernel<<<1, 128, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        active_ids.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(),
        static_cast<int32_t>(topk_ids.numel()),
        static_cast<int32_t>(num_experts)
    );
}

void expand_active_single_plane(
    torch::Tensor active_ids,
    torch::Tensor active_count,
    torch::Tensor bases,
    torch::Tensor codes,
    torch::Tensor tile_exc_offsets,
    torch::Tensor exc_u16,
    torch::Tensor tile_far_offsets,
    torch::Tensor exc_far,
    torch::Tensor out_phys,
    int64_t n_rows,
    int64_t tiles_c,
    int64_t tiles_per_e,
    int64_t num_ctas
) {
    TORCH_CHECK(num_ctas > 0, "num_ctas must be positive");
    c10::cuda::CUDAGuard device_guard(active_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint32_t tiles_r = static_cast<uint32_t>(n_rows / 128);
    uint32_t u_tiles_c = static_cast<uint32_t>(tiles_c);
    uint32_t chunks_c = (u_tiles_c + kTcChunk - 1) / kTcChunk;
    bool has_far = exc_far.numel() > 0;

    expand_active_single_plane_kernel<<<static_cast<int>(num_ctas), 256, 0, stream>>>(
        active_ids.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(),
        bases.data_ptr<uint8_t>(),
        codes.data_ptr<uint8_t>(),
        tile_exc_offsets.data_ptr<int32_t>(),
        exc_u16.numel() > 0 ? reinterpret_cast<const uint16_t*>(exc_u16.data_ptr()) : nullptr,
        has_far ? tile_far_offsets.data_ptr<int32_t>() : nullptr,
        has_far ? reinterpret_cast<const uint32_t*>(exc_far.data_ptr()) : nullptr,
        out_phys.data_ptr<uint8_t>(),
        static_cast<uint32_t>(n_rows),
        tiles_r,
        u_tiles_c,
        static_cast<uint32_t>(tiles_per_e),
        chunks_c
    );
}

__device__ __forceinline__ int cta_collect_active_experts_smem(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ smem_active_ids,
    int32_t num_routes,
    int32_t num_experts
) {
    __shared__ uint32_t bitmap[32];
    __shared__ int32_t smem_count;
    int tid = threadIdx.x;
    if (tid < 32) {
        bitmap[tid] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < num_routes; i += blockDim.x) {
        int32_t eid = __ldg(topk_ids + i);
        if (static_cast<uint32_t>(eid) < static_cast<uint32_t>(num_experts)) {
            atomicOr(&bitmap[eid >> 5], 1u << (eid & 31));
        }
    }
    __syncthreads();

    if (tid < 32) {
        int num_words = (num_experts + 31) >> 5;
        uint32_t word = (tid < num_words) ? bitmap[tid] : 0u;
        int pop = __popc(word);
        int scan = pop;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, scan, offset);
            if (tid >= offset) scan += up;
        }
        int base_out = scan - pop;
        if (tid == 31) {
            smem_count = scan;
        }
        int base_e = tid << 5;
        while (word != 0u) {
            int bit = __ffs(word) - 1;
            smem_active_ids[base_out++] = base_e + bit;
            word &= (word - 1u);
        }
    }
    __syncthreads();
    return smem_count;
}

__global__ __launch_bounds__(256, 4) void expand_active_w1_w2_direct_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t num_routes,
    int32_t num_experts,
    int32_t* __restrict__ out_active_ids,
    int32_t* __restrict__ out_active_count,
    // w1 plane
    const uint8_t* __restrict__ w1_bases,
    const uint8_t* __restrict__ w1_codes,
    const int32_t* __restrict__ w1_exc_offsets,
    const uint16_t* __restrict__ w1_exc_u16,
    const int32_t* __restrict__ w1_far_offsets,
    const uint32_t* __restrict__ w1_exc_far,
    uint8_t* __restrict__ w1_out_phys,
    uint32_t w1_n_rows,
    uint32_t w1_tiles_r,
    uint32_t w1_tiles_c,
    uint32_t w1_tiles_per_e,
    uint32_t w1_chunks_c,
    // w2 plane
    const uint8_t* __restrict__ w2_bases,
    const uint8_t* __restrict__ w2_codes,
    const int32_t* __restrict__ w2_exc_offsets,
    const uint16_t* __restrict__ w2_exc_u16,
    const int32_t* __restrict__ w2_far_offsets,
    const uint32_t* __restrict__ w2_exc_far,
    uint8_t* __restrict__ w2_out_phys,
    uint32_t w2_n_rows,
    uint32_t w2_tiles_r,
    uint32_t w2_tiles_c,
    uint32_t w2_tiles_per_e,
    uint32_t w2_chunks_c
) {
    __shared__ int32_t smem_active_ids[1024];
    uint32_t active_count = static_cast<uint32_t>(
        cta_collect_active_experts_smem(topk_ids, smem_active_ids, num_routes, num_experts)
    );
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            *out_active_count = static_cast<int32_t>(active_count);
        }
        for (uint32_t i = threadIdx.x; i < active_count; i += blockDim.x) {
            out_active_ids[i] = smem_active_ids[i];
        }
    }

    uint32_t w1_chunks_per_e = w1_tiles_r * w1_chunks_c;
    uint32_t w2_chunks_per_e = w2_tiles_r * w2_chunks_c;
    uint32_t w1_total = active_count * w1_chunks_per_e;
    uint32_t w2_total = active_count * w2_chunks_per_e;
    uint32_t total_chunks = w1_total + w2_total;

    uint32_t warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t warps_per_cta = blockDim.x >> 5;
    uint32_t global_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    uint32_t stride = gridDim.x * warps_per_cta;

    for (uint32_t work = global_warp; work < total_chunks; work += stride) {
        if (work < w1_total) {
            uint32_t act_slot = work / w1_chunks_per_e;
            uint32_t rem = work - act_slot * w1_chunks_per_e;
            uint32_t tr = rem / w1_chunks_c;
            uint32_t tc_start = (rem - tr * w1_chunks_c) * kTcChunk;
            int64_t eid = static_cast<int64_t>(smem_active_ids[act_slot]);
            expand_tc_chunk(
                eid, tr, tc_start, w1_n_rows, w1_tiles_c, w1_tiles_per_e,
                w1_bases, w1_codes, w1_exc_offsets, w1_exc_u16, w1_far_offsets, w1_exc_far,
                w1_out_phys, lane
            );
        } else {
            uint32_t w2_work = work - w1_total;
            uint32_t act_slot = w2_work / w2_chunks_per_e;
            uint32_t rem = w2_work - act_slot * w2_chunks_per_e;
            uint32_t tr = rem / w2_chunks_c;
            uint32_t tc_start = (rem - tr * w2_chunks_c) * kTcChunk;
            int64_t eid = static_cast<int64_t>(smem_active_ids[act_slot]);
            expand_tc_chunk(
                eid, tr, tc_start, w2_n_rows, w2_tiles_c, w2_tiles_per_e,
                w2_bases, w2_codes, w2_exc_offsets, w2_exc_u16, w2_far_offsets, w2_exc_far,
                w2_out_phys, lane
            );
        }
    }
}

void expand_active_mxfp4_csf(
    torch::Tensor topk_ids,
    torch::Tensor active_ids,
    torch::Tensor active_count,
    torch::Tensor w1_bases,
    torch::Tensor w1_codes,
    torch::Tensor w1_exc_offsets,
    torch::Tensor w1_exc_u16,
    torch::Tensor w1_far_offsets,
    torch::Tensor w1_exc_far,
    torch::Tensor w1_out_phys,
    int64_t w1_n_rows,
    int64_t w1_tiles_c,
    int64_t w1_tiles_per_e,
    torch::Tensor w2_bases,
    torch::Tensor w2_codes,
    torch::Tensor w2_exc_offsets,
    torch::Tensor w2_exc_u16,
    torch::Tensor w2_far_offsets,
    torch::Tensor w2_exc_far,
    torch::Tensor w2_out_phys,
    int64_t w2_n_rows,
    int64_t w2_tiles_c,
    int64_t w2_tiles_per_e,
    int64_t num_experts,
    int64_t num_ctas
) {
    TORCH_CHECK(num_experts > 0 && num_experts <= 1024, "num_experts must be in [1, 1024]");
    TORCH_CHECK(num_ctas > 0, "num_ctas must be positive");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous(),
                "topk_ids must be contiguous CUDA int32");
    TORCH_CHECK(active_ids.is_cuda() && active_ids.dtype() == torch::kInt32 && active_ids.is_contiguous(),
                "active_ids must be contiguous CUDA int32");
    TORCH_CHECK(active_count.is_cuda() && active_count.dtype() == torch::kInt32 && active_count.is_contiguous(),
                "active_count must be contiguous CUDA int32");

    c10::cuda::CUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint32_t w1_tiles_r = static_cast<uint32_t>(w1_n_rows / 128);
    uint32_t w1_u_tiles_c = static_cast<uint32_t>(w1_tiles_c);
    uint32_t w1_chunks_c = (w1_u_tiles_c + kTcChunk - 1) / kTcChunk;
    bool w1_has_far = w1_exc_far.numel() > 0;

    uint32_t w2_tiles_r = static_cast<uint32_t>(w2_n_rows / 128);
    uint32_t w2_u_tiles_c = static_cast<uint32_t>(w2_tiles_c);
    uint32_t w2_chunks_c = (w2_u_tiles_c + kTcChunk - 1) / kTcChunk;
    bool w2_has_far = w2_exc_far.numel() > 0;

    if (topk_ids.numel() <= 2048) {
        // Single-launch path: each CTA deduplicates topk_ids in L2-broadcast SMEM (~15ns),
        // eliminating the separate collect launch and inter-kernel drain barrier.
        expand_active_w1_w2_direct_kernel<<<static_cast<int>(num_ctas), 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            static_cast<int32_t>(topk_ids.numel()),
            static_cast<int32_t>(num_experts),
            active_ids.data_ptr<int32_t>(),
            active_count.data_ptr<int32_t>(),
            w1_bases.data_ptr<uint8_t>(),
            w1_codes.data_ptr<uint8_t>(),
            w1_exc_offsets.data_ptr<int32_t>(),
            w1_exc_u16.numel() > 0 ? reinterpret_cast<const uint16_t*>(w1_exc_u16.data_ptr()) : nullptr,
            w1_has_far ? w1_far_offsets.data_ptr<int32_t>() : nullptr,
            w1_has_far ? reinterpret_cast<const uint32_t*>(w1_exc_far.data_ptr()) : nullptr,
            w1_out_phys.data_ptr<uint8_t>(),
            static_cast<uint32_t>(w1_n_rows),
            w1_tiles_r,
            w1_u_tiles_c,
            static_cast<uint32_t>(w1_tiles_per_e),
            w1_chunks_c,
            w2_bases.data_ptr<uint8_t>(),
            w2_codes.data_ptr<uint8_t>(),
            w2_exc_offsets.data_ptr<int32_t>(),
            w2_exc_u16.numel() > 0 ? reinterpret_cast<const uint16_t*>(w2_exc_u16.data_ptr()) : nullptr,
            w2_has_far ? w2_far_offsets.data_ptr<int32_t>() : nullptr,
            w2_has_far ? reinterpret_cast<const uint32_t*>(w2_exc_far.data_ptr()) : nullptr,
            w2_out_phys.data_ptr<uint8_t>(),
            static_cast<uint32_t>(w2_n_rows),
            w2_tiles_r,
            w2_u_tiles_c,
            static_cast<uint32_t>(w2_tiles_per_e),
            w2_chunks_c
        );
        return;
    }

    collect_active_experts(topk_ids, active_ids, active_count, num_experts);

    expand_active_w1_w2_csf_kernel<<<static_cast<int>(num_ctas), 256, 0, stream>>>(
        active_ids.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(),
        w1_bases.data_ptr<uint8_t>(),
        w1_codes.data_ptr<uint8_t>(),
        w1_exc_offsets.data_ptr<int32_t>(),
        w1_exc_u16.numel() > 0 ? reinterpret_cast<const uint16_t*>(w1_exc_u16.data_ptr()) : nullptr,
        w1_has_far ? w1_far_offsets.data_ptr<int32_t>() : nullptr,
        w1_has_far ? reinterpret_cast<const uint32_t*>(w1_exc_far.data_ptr()) : nullptr,
        w1_out_phys.data_ptr<uint8_t>(),
        static_cast<uint32_t>(w1_n_rows),
        w1_tiles_r,
        w1_u_tiles_c,
        static_cast<uint32_t>(w1_tiles_per_e),
        w1_chunks_c,
        w2_bases.data_ptr<uint8_t>(),
        w2_codes.data_ptr<uint8_t>(),
        w2_exc_offsets.data_ptr<int32_t>(),
        w2_exc_u16.numel() > 0 ? reinterpret_cast<const uint16_t*>(w2_exc_u16.data_ptr()) : nullptr,
        w2_has_far ? w2_far_offsets.data_ptr<int32_t>() : nullptr,
        w2_has_far ? reinterpret_cast<const uint32_t*>(w2_exc_far.data_ptr()) : nullptr,
        w2_out_phys.data_ptr<uint8_t>(),
        static_cast<uint32_t>(w2_n_rows),
        w2_tiles_r,
        w2_u_tiles_c,
        static_cast<uint32_t>(w2_tiles_per_e),
        w2_chunks_c
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("collect_active_experts", &collect_active_experts,
          "Deduplicate active routed expert IDs into compact active_ids");
    m.def("expand_active_single_plane", &expand_active_single_plane,
          "Expand active experts' 1-bit MXFP4-CSF scales for one plane into CuTe MMA scratch");
    m.def("expand_active_mxfp4_csf", &expand_active_mxfp4_csf,
          "Deduplicate active experts and expand w1+w2 1-bit MXFP4-CSF scales into CuTe MMA scratch");
}
