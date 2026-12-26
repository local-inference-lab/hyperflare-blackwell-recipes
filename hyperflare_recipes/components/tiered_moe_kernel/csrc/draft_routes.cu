// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "draft_routes.cuh"
#include "kernels_decl.cuh"

#include <c10/cuda/CUDAStream.h>

namespace tiered_moe {

__global__ void restrict_draft_routes_kernel(
    const float* logits, const float* bias, const int* offsets,
    float* selected, int* ids, float* weights,
    int rows, int batch, int depth, float scale, bool normalize
) {
    // Only early rows supply the mask. They are read-only across all blocks.
    __shared__ unsigned allowed[4];
    int tid = threadIdx.x;
    if (tid < 4) allowed[tid] = 0;
    __syncthreads();
    for (int i = tid; i < batch * depth * draft_picks; i += blockDim.x) {
        int row = prefix_row(offsets, i / draft_picks, depth);
        if (row < 0 || row >= rows) continue;
        int id = ids[row * draft_picks + i % draft_picks];
        if (id >= 0 && id < draft_experts) atomicOr(allowed + id / 32, 1u << (id % 32));
    }
    __syncthreads();

    int row = blockIdx.x * (blockDim.x / 32) + tid / 32;
    if (row >= rows) return;
    int lane = tid % 32;
    int out = row * draft_picks;
    if (row >= offsets[batch]) {
        if (lane < draft_picks) {
            ids[out + lane] = -1;
            selected[out + lane] = weights[out + lane] = 0;
        }
        return;
    }
    if (in_prefix(offsets, batch, row, depth)) return;
    const float* values = logits + row * draft_experts;
    float scores[4];
    bool eligible[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = lane + 32 * i;
        eligible[i] = allowed[i] & (1u << lane);
        scores[i] = DraftChoice<float>::activate(values[e]) + bias[e];
    }
    int picks[draft_picks];
    #pragma unroll
    for (int j = 0; j < draft_picks; ++j) {
        DraftChoice<float> best{0, -1};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eligible[i]) best.consider(scores[i], lane + i * 32);
        }
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) {
            float score = __shfl_xor_sync(0xffffffffu, best.score, delta);
            int id = __shfl_xor_sync(0xffffffffu, best.id, delta);
            best.consider(score, id);
        }
        picks[j] = best.id;
        #pragma unroll
        for (int i = 0; i < 4; ++i) eligible[i] &= best.id != lane + i * 32;
    }
    if (lane == 0) write_routes(values, picks, scale, normalize, selected + out, ids + out, weights + out);
}

void restrict_draft_routes(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor offsets,
    torch::Tensor selected, torch::Tensor ids, torch::Tensor weights,
    int depth, double scale, bool normalize
) {
    int rows = logits.size(0);
    TORCH_CHECK(logits.dim() == 2 && rows > 0 && logits.size(1) == draft_experts
                && bias.numel() == draft_experts && offsets.dim() == 1 && offsets.numel() > 1
                && ids.dim() == 2 && ids.size(0) == rows && ids.size(1) == draft_picks
                && selected.sizes() == ids.sizes() && weights.sizes() == ids.sizes() && depth > 0 && depth <= 7,
                "invalid DSpark route geometry");
    for (auto& t : {logits, bias, offsets, selected, ids, weights}) {
        TORCH_CHECK(t.is_cuda() && t.device() == logits.device() && t.is_contiguous(),
                    "DSpark routing requires contiguous tensors on one GPU");
    }
    restrict_draft_routes_kernel<<<(rows + 3) / 4, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), bias.data_ptr<float>(), offsets.data_ptr<int>(),
        selected.data_ptr<float>(), ids.data_ptr<int>(), weights.data_ptr<float>(),
        rows, offsets.numel() - 1, depth, float(scale), normalize);
}

}  // namespace tiered_moe
