// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0


#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "resident.cuh"

namespace tiered_moe {

__global__ void partition_kernel(
    const int64_t* meta, const int32_t* count, const int32_t* active,
    const int32_t* slots, const int32_t* completions, const uint8_t* unpack,
    const int64_t* offsets, const int32_t* rates, const int64_t* sizes,
    int64_t* gate_up, int64_t* down, const int32_t* ids, const float* weights,
    int32_t* hits, float* hit_weights, int32_t* misses, float* miss_weights,
    int layer, int experts, int routes
) {
    __shared__ uint8_t ready[SMEM_CAP];
    const int i = threadIdx.x;
    for (int e = i; e < experts; e += blockDim.x) ready[e] = 0;
    __syncthreads();
    if (meta[0] && i < *count) {
        resident::bind_ready(layer, experts, active[i], slots[i], completions[i],
                             unpack, offsets, rates, sizes, gate_up, down, ready);
    }
    __syncthreads();
    if (i < routes) {
        resident::split_route(experts, ready, ids[i], weights[i],
                              hits[i], hit_weights[i], misses[i], miss_weights[i]);
    }
}

void split_p8_routes(
    torch::Tensor meta, torch::Tensor count, torch::Tensor active, torch::Tensor slots,
    torch::Tensor completions, torch::Tensor unpack, torch::Tensor offsets,
    torch::Tensor rates, torch::Tensor sizes, torch::Tensor gate_up, torch::Tensor down,
    torch::Tensor ids, torch::Tensor weights, torch::Tensor hits, torch::Tensor hit_weights,
    torch::Tensor misses, torch::Tensor miss_weights, int layer
) {
    const int64_t experts = down.numel();
    const int64_t routes = ids.numel();
    TORCH_CHECK(experts > 0 && experts <= SMEM_CAP && gate_up.numel() == 2 * experts);
    TORCH_CHECK(layer >= 0 && (layer + 1) * experts <= rates.numel());
    TORCH_CHECK(routes <= MAX_STAGING_SLOTS && routes <= active.numel());
    TORCH_CHECK(slots.numel() == active.numel() && completions.numel() == active.numel());
    TORCH_CHECK(meta.numel() && count.numel() && sizes.numel() && unpack.numel() >= offsets.numel());
    for (const auto& tensor : {meta, count, active, slots, completions, unpack, offsets, rates, sizes,
                               gate_up, down, ids, weights, hits, hit_weights, misses, miss_weights}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.device() == ids.device() && tensor.is_contiguous());
    }
    for (const auto& tensor : {weights, hits, hit_weights, misses, miss_weights}) {
        TORCH_CHECK(tensor.numel() == routes);
    }
    partition_kernel<<<1, MAX_STAGING_SLOTS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        meta.data_ptr<int64_t>(), count.data_ptr<int32_t>(), active.data_ptr<int32_t>(),
        slots.data_ptr<int32_t>(), completions.data_ptr<int32_t>(), unpack.data_ptr<uint8_t>(),
        offsets.data_ptr<int64_t>(), rates.data_ptr<int32_t>(), sizes.data_ptr<int64_t>(),
        gate_up.data_ptr<int64_t>(), down.data_ptr<int64_t>(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
        hits.data_ptr<int32_t>(), hit_weights.data_ptr<float>(), misses.data_ptr<int32_t>(),
        miss_weights.data_ptr<float>(), layer, experts, routes);
}

}  // namespace tiered_moe
