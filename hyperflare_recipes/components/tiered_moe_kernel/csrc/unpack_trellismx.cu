// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone CUDA entry point for unpacking canonical multi-atom TrellisMX slabs
// into canonical P8 direct-pool layout [G_interleaved, U_interleaved, D_concat].
#include "kernels_decl.cuh"
#include "unpack_trellismx.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>

namespace tiered_moe {

__global__ void unpack_trellismx_from_atoms_kernel(
    const uint8_t* __restrict__ raw_slabs,
    uint8_t* __restrict__ dst_slabs,
    int32_t count,
    int64_t slab_bytes,
    int32_t atoms_per_expert,
    int32_t hidden_size
) {
    if (count <= 0) return;
    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + count - 1) / count);
    const int total_tiles = count * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int e = tile_id / tiles_per_exp;
        const int sub = tile_id - e * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        unpack_canonical_trellismx_slot_range(
            raw_slabs + static_cast<int64_t>(e) * slab_bytes,
            dst_slabs + static_cast<int64_t>(e) * slab_bytes,
            start,
            stride,
            atoms_per_expert,
            hidden_size,
            slab_bytes);
    }
}

void tiered_moe_unpack_trellismx_from_atoms(
    torch::Tensor raw_slabs,
    torch::Tensor dst_slabs,
    int atoms_per_expert,
    int hidden_size
) {
    TORCH_CHECK(raw_slabs.is_cuda() && dst_slabs.is_cuda(), "TrellisMX unpack tensors must be on CUDA");
    const auto dev = raw_slabs.device();
    TORCH_CHECK(dst_slabs.device() == dev, "TrellisMX unpack tensors must reside on the same CUDA device ", dev);
    TORCH_CHECK(
        raw_slabs.is_contiguous() && dst_slabs.is_contiguous(),
        "TrellisMX unpack tensors must be contiguous");
    TORCH_CHECK(atoms_per_expert > 1, "atoms_per_expert must be > 1 for TrellisMX multi-atom unpack");
    TORCH_CHECK(hidden_size > 0 && (hidden_size % 16) == 0, "hidden_size must be a positive multiple of 16");
    TORCH_CHECK(raw_slabs.dim() >= 2, "raw_slabs must be at least 2D [count, slab_bytes]");
    const int32_t count = static_cast<int32_t>(raw_slabs.size(0));
    TORCH_CHECK(count > 0 && static_cast<int32_t>(dst_slabs.size(0)) == count, "matching positive slab count required");
    const int64_t raw_total = raw_slabs.numel() * raw_slabs.element_size();
    const int64_t dst_total = dst_slabs.numel() * dst_slabs.element_size();
    TORCH_CHECK(raw_total == dst_total && (raw_total % count) == 0, "matching byte sizes required");
    const int64_t slab_bytes = raw_total / count;
    const int64_t k_tiles = static_cast<int64_t>(hidden_size >> 4);
    TORCH_CHECK(
        (slab_bytes % (3LL * static_cast<int64_t>(atoms_per_expert) * k_tiles * 4LL)) == 0,
        "slab_bytes must divide evenly into 3 * atoms_per_expert * (hidden_size / 16) * 4");
    const int grid_blocks = std::min(
        192,
        std::max(1, static_cast<int>((raw_total + 4095LL) / 4096LL)));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev.index());
    unpack_trellismx_from_atoms_kernel<<<grid_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(raw_slabs.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_slabs.data_ptr()),
        count,
        slab_bytes,
        atoms_per_expert,
        hidden_size);
}

}  // namespace tiered_moe
