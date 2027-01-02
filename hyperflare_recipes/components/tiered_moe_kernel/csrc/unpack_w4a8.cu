// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone CUDA entry points for unpacking canonical multi-atom MXFP4 slabs and repacking
// resident StridedInitializerSpec-loaded W4A8 weight tensors in place inside startup tuning graphs.
#include "kernels_decl.cuh"
#include "unpack_w4a8.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace tiered_moe {

__global__ void unpack_w4a8_from_atoms_kernel(
    const uint8_t* __restrict__ raw_slabs,
    uint8_t* __restrict__ dst_w1,
    uint8_t* __restrict__ dst_w2,
    int32_t count,
    int64_t slab_bytes,
    int32_t atoms_per_expert,
    uint32_t atom_bytes,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack,
    int64_t b_w1,
    int64_t b_w2,
    int32_t canonical_presplit
) {
    if (count <= 0) return;
    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + count - 1) / count);
    const int total_tiles = count * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int e = tile_id / tiles_per_exp;
        const int sub = tile_id - e * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        unpack_canonical_w4a8_slot_range(
            raw_slabs + static_cast<int64_t>(e) * slab_bytes,
            dst_w1 + static_cast<int64_t>(e) * b_w1,
            dst_w2 + static_cast<int64_t>(e) * b_w2,
            start, stride,
            atoms_per_expert, atom_bytes, hidden_size, i_atom, n64_repack,
            b_w1, b_w2, canonical_presplit);
    }
}

// Full-GPU chunked resident W4A8 repacker: unpacks `count` experts from logical MXFP4
// storage into `scratch_raw`, gated inside every block on `repack_needed[0] != 0` so live
// preparation and repeated startup replays are zero-traffic no-ops.
__global__ void repack_w4a8_chunk_to_scratch_kernel(
    const uint8_t* __restrict__ weight_raw,
    uint8_t* __restrict__ scratch_raw,
    const int32_t* __restrict__ repack_needed,
    int32_t count,
    int32_t rows,
    int32_t group_rows,
    int32_t k_dim,
    int32_t n64_repack,
    int64_t expert_bytes,
    int32_t canonical_presplit
) {
    if (count <= 0) return;
    if (repack_needed != nullptr && *repack_needed == 0) return;
    const int64_t word_count = expert_bytes >> 2;
    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + count - 1) / count);
    const int total_tiles = count * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int e = tile_id / tiles_per_exp;
        const int sub = tile_id - e * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const uint32_t* src_words = reinterpret_cast<const uint32_t*>(
            weight_raw + static_cast<int64_t>(e) * expert_bytes);
        uint32_t* dst_words = reinterpret_cast<uint32_t*>(
            scratch_raw + static_cast<int64_t>(e) * expert_bytes);
        repack_logical_matrix_w4a8_range(
            src_words, dst_words, start, stride,
            rows, group_rows, k_dim, n64_repack, word_count, canonical_presplit);
    }
}

// Copy a repacked chunk from `src_raw` back into `dst_raw` using 16-byte vector transfers
// when aligned, with a byte-safe tail loop for sizes not divisible by 16.
__global__ void copy_w4a8_chunk_back_kernel(
    uint8_t* __restrict__ dst_raw,
    const uint8_t* __restrict__ src_raw,
    const int32_t* __restrict__ repack_needed,
    int64_t total_bytes
) {
    if (total_bytes <= 0) return;
    if (repack_needed != nullptr && *repack_needed == 0) return;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst_raw) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_raw) & 15u) == 0u);
    if (aligned16) {
        const int64_t v4_count = total_bytes >> 4;
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_raw);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src_raw);
        for (int64_t i = tid; i < v4_count; i += stride) {
            dst_u4[i] = src_u4[i];
        }
        const int64_t tail_start = v4_count << 4;
        for (int64_t b = tail_start + tid; b < total_bytes; b += stride) {
            dst_raw[b] = src_raw[b];
        }
    } else {
        const int64_t w_count = total_bytes >> 2;
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_raw);
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_raw);
        for (int64_t i = tid; i < w_count; i += stride) {
            dst_u32[i] = src_u32[i];
        }
        const int64_t tail_start = w_count << 2;
        for (int64_t b = tail_start + tid; b < total_bytes; b += stride) {
            dst_raw[b] = src_raw[b];
        }
    }
}

__global__ void finish_w4a8_repack_kernel(
    int32_t* __restrict__ repack_needed,
    int32_t* __restrict__ repack_ready,
    int32_t* __restrict__ repack_status
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (repack_needed != nullptr) *repack_needed = 0;
    if (repack_ready != nullptr) *repack_ready = 1;
    if (repack_status != nullptr) *repack_status = 0;
}

void tiered_moe_unpack_w4a8_from_atoms(
    torch::Tensor raw_slabs,
    torch::Tensor dst_w1,
    torch::Tensor dst_w2,
    int64_t slab_bytes,
    int atoms_per_expert,
    int64_t atom_bytes,
    int hidden_size,
    int i_atom,
    int n64_repack,
    int canonical_presplit
) {
    TORCH_CHECK(raw_slabs.is_cuda() && dst_w1.is_cuda() && dst_w2.is_cuda(), "tensors must be on CUDA");
    const auto dev = raw_slabs.device();
    TORCH_CHECK(
        dst_w1.device() == dev && dst_w2.device() == dev,
        "W4A8 unpack tensors must reside on the same CUDA device ", dev);
    TORCH_CHECK(raw_slabs.is_contiguous() && dst_w1.is_contiguous() && dst_w2.is_contiguous(), "tensors must be contiguous");
    const int32_t count = static_cast<int32_t>(raw_slabs.size(0));
    TORCH_CHECK(count > 0, "raw_slabs must contain at least one expert");
    const int64_t total_w1 = dst_w1.numel() * dst_w1.element_size();
    const int64_t total_w2 = dst_w2.numel() * dst_w2.element_size();
    TORCH_CHECK(total_w1 % count == 0 && total_w2 % count == 0, "dst_w1/dst_w2 bytes must divide evenly by count");
    const int64_t b_w1 = total_w1 / count;
    const int64_t b_w2 = total_w2 / count;
    validate_canonical_unpack_geometry(
        atoms_per_expert, atom_bytes, 0, hidden_size, i_atom, n64_repack, b_w1, b_w2,
        "tiered_moe_unpack_w4a8_from_atoms");
    TORCH_CHECK(
        slab_bytes >= static_cast<int64_t>(atoms_per_expert) * atom_bytes,
        "slab_bytes (", slab_bytes, ") smaller than atoms_per_expert * atom_bytes");
    TORCH_CHECK(
        raw_slabs.numel() * raw_slabs.element_size() >= static_cast<int64_t>(count) * slab_bytes,
        "raw_slabs buffer smaller than count * slab_bytes");
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev.index());
    unpack_w4a8_from_atoms_kernel<<<752, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(raw_slabs.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_w1.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_w2.data_ptr()),
        count, slab_bytes,
        atoms_per_expert, static_cast<uint32_t>(atom_bytes),
        hidden_size, i_atom, n64_repack, b_w1, b_w2, canonical_presplit);
}

void tiered_moe_repack_w4a8_resident(
    torch::Tensor w13_rp,
    torch::Tensor w2_rp,
    torch::Tensor scratch_w13,
    torch::Tensor scratch_w2,
    int hidden_size,
    int intermediate_size,
    int n64_repack,
    c10::optional<torch::Tensor> repack_needed,
    int canonical_presplit
) {
    TORCH_CHECK(
        w13_rp.is_cuda() && w2_rp.is_cuda() && scratch_w13.is_cuda() && scratch_w2.is_cuda(),
        "resident repack tensors must be on CUDA");
    const auto dev = w13_rp.device();
    TORCH_CHECK(
        w2_rp.device() == dev && scratch_w13.device() == dev && scratch_w2.device() == dev,
        "resident repack tensors must reside on the same CUDA device ", dev);
    TORCH_CHECK(
        w13_rp.is_contiguous() && w2_rp.is_contiguous() && scratch_w13.is_contiguous() && scratch_w2.is_contiguous(),
        "resident repack tensors must be contiguous");
    const int32_t* flag_ptr = nullptr;
    if (repack_needed.has_value()) {
        TORCH_CHECK(
            repack_needed->is_cuda()
                && repack_needed->device() == dev
                && repack_needed->scalar_type() == torch::kInt32
                && repack_needed->is_contiguous()
                && repack_needed->numel() >= 1,
            "repack_needed must be a contiguous CUDA int32 tensor on ", dev, " with at least 1 element");
        flag_ptr = repack_needed->data_ptr<int32_t>();
    }
    const int32_t E = static_cast<int32_t>(w13_rp.size(0));
    TORCH_CHECK(E > 0 && static_cast<int32_t>(w2_rp.size(0)) == E, "resident repack requires positive matching expert counts");
    const int64_t total_w1 = w13_rp.numel() * w13_rp.element_size();
    const int64_t total_w2 = w2_rp.numel() * w2_rp.element_size();
    TORCH_CHECK(total_w1 % E == 0 && total_w2 % E == 0, "resident repack tensor bytes must divide evenly by num_experts");
    const int64_t b_w1 = total_w1 / E;
    const int64_t b_w2 = total_w2 / E;
    validate_w4a8_matrix_geometry(
        2 * intermediate_size, intermediate_size, hidden_size, n64_repack, b_w1,
        "tiered_moe_repack_w4a8_resident.w13");
    validate_w4a8_matrix_geometry(
        hidden_size, hidden_size, intermediate_size, n64_repack, b_w2,
        "tiered_moe_repack_w4a8_resident.w2");
    const int32_t chunk1 = static_cast<int32_t>(
        (scratch_w13.numel() * scratch_w13.element_size()) / std::max<int64_t>(1, b_w1));
    const int32_t chunk2 = static_cast<int32_t>(
        (scratch_w2.numel() * scratch_w2.element_size()) / std::max<int64_t>(1, b_w2));
    TORCH_CHECK(chunk1 >= 1 && chunk2 >= 1, "resident repack scratch must hold at least one expert");

    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev.index());
    uint8_t* w1_base = reinterpret_cast<uint8_t*>(w13_rp.data_ptr());
    uint8_t* w2_base = reinterpret_cast<uint8_t*>(w2_rp.data_ptr());
    uint8_t* s1_base = reinterpret_cast<uint8_t*>(scratch_w13.data_ptr());
    uint8_t* s2_base = reinterpret_cast<uint8_t*>(scratch_w2.data_ptr());

    for (int32_t e0 = 0; e0 < E; e0 += chunk1) {
        const int32_t cnt = std::min<int32_t>(chunk1, E - e0);
        uint8_t* dst_chunk = w1_base + static_cast<int64_t>(e0) * b_w1;
        repack_w4a8_chunk_to_scratch_kernel<<<752, 256, 0, stream>>>(
            dst_chunk, s1_base, flag_ptr, cnt,
            2 * intermediate_size, intermediate_size, hidden_size, n64_repack, b_w1,
            canonical_presplit);
        copy_w4a8_chunk_back_kernel<<<752, 256, 0, stream>>>(
            dst_chunk, s1_base, flag_ptr, static_cast<int64_t>(cnt) * b_w1);
    }
    for (int32_t e0 = 0; e0 < E; e0 += chunk2) {
        const int32_t cnt = std::min<int32_t>(chunk2, E - e0);
        uint8_t* dst_chunk = w2_base + static_cast<int64_t>(e0) * b_w2;
        repack_w4a8_chunk_to_scratch_kernel<<<752, 256, 0, stream>>>(
            dst_chunk, s2_base, flag_ptr, cnt,
            hidden_size, hidden_size, intermediate_size, n64_repack, b_w2,
            canonical_presplit);
        copy_w4a8_chunk_back_kernel<<<752, 256, 0, stream>>>(
            dst_chunk, s2_base, flag_ptr, static_cast<int64_t>(cnt) * b_w2);
    }
}

void tiered_moe_finish_w4a8_repack(
    torch::Tensor repack_needed,
    torch::Tensor repack_ready,
    torch::Tensor repack_status
) {
    TORCH_CHECK(
        repack_needed.is_cuda() && repack_ready.is_cuda() && repack_status.is_cuda(),
        "repack status tensors must be on CUDA");
    const auto dev = repack_needed.device();
    TORCH_CHECK(
        repack_ready.device() == dev && repack_status.device() == dev,
        "repack status tensors must reside on the same CUDA device ", dev);
    TORCH_CHECK(
        repack_needed.scalar_type() == torch::kInt32
            && repack_ready.scalar_type() == torch::kInt32
            && repack_status.scalar_type() == torch::kInt32
            && repack_needed.numel() >= 1
            && repack_ready.numel() >= 1
            && repack_status.numel() >= 1,
        "repack status tensors must be non-empty int32 CUDA tensors");
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev.index());
    finish_w4a8_repack_kernel<<<1, 1, 0, stream>>>(
        repack_needed.data_ptr<int32_t>(),
        repack_ready.data_ptr<int32_t>(),
        repack_status.data_ptr<int32_t>());
}

}  // namespace tiered_moe
