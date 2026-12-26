// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Per-engine history, live-row masking and native CUDA streams.
#include "kernels_decl.cuh"
#include "early_router_score.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace tiered_moe {
namespace {

using forecast::width;
using forecast::experts;
using forecast::reduce_warp;
using forecast::Bf16Group;

// The main stream visits layers in order. Read the destination's previous mix
// before that layer publishes its own live-row means. Empty steps preserve both.
__global__ void early_router_mix_kernel(
    const __nv_bfloat16* residual, const float* ffn, const float* attention, const float* pre,
    const int* live, int rows, float* current, const float* following, __nv_bfloat16* estimate
) {
    int row = blockIdx.x, lane = threadIdx.x;
    int count = min(rows, max(0, *live));
    if (!ffn && !row && lane < 20 && count) {
        bool matrix = lane < 16;
        const float* src = matrix ? attention + lane : pre + (lane - 16);
        float total = 0;
        for (int r = 0; r < count; ++r) total += src[r * (matrix ? 16 : 4)];
        current[lane] = total / count;
    }
    estimate += row * width;
    if (row >= count) {
        for (int d = lane; d < width; d += 256) estimate[d] = __float2bfloat16(0.f);
        return;
    }
    __shared__ float coefficients[4], sums[8];
    if (lane < 4) {
        // Form (C * B) * p, retaining the two ordered FP32 reductions.
        float coeff = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!ffn) {
                coeff += attention[row * 16 + lane * 4 + j] * pre[row * 4 + j];
            } else {
                float product = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    product += ffn[row * 16 + lane * 4 + k] * following[k * 4 + j];
                coeff += product * following[16 + j];
            }
        }
        coefficients[lane] = coeff;
    }
    __syncthreads();
    residual += row * 4 * width;
    float values[width / 256], square = 0;
    #pragma unroll
    for (int j = 0; j < width / 256; ++j) {
        int d = lane + j * 256;
        float v = coefficients[0] * __bfloat162float(residual[d]);
        #pragma unroll
        for (int i = 1; i < 4; ++i) v += coefficients[i] * __bfloat162float(residual[d + i * width]);
        values[j] = v;
        square += v * v;
    }
    square = reduce_warp(square);
    if (!(lane & 31)) sums[lane >> 5] = square;
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sums[i];
    float inv = rsqrtf(total / width + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < width / 256; ++j)
        estimate[lane + j * 256] = __float2bfloat16_rn(values[j] * inv);
}

template<int Rows>
__global__ void early_router_score_kernel(forecast::Gate gate, const int* live, int rows, float* scores) {
    forecast::score<Rows>(gate.input, gate.norm, gate.weights, gate.bias, live, rows, scores);
}

void check(const torch::Tensor& t, const torch::Device& device, at::ScalarType dtype,
           int64_t elements, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == dtype && t.is_contiguous()
                && t.numel() == elements, "invalid early router ", name);
}

const Bf16Group* groups_of(const torch::Tensor& t) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(Bf16Group) == 0,
                "early router expects 16-byte aligned gate, norm and input");
    return reinterpret_cast<const Bf16Group*>(t.data_ptr<at::BFloat16>());
}

}  // namespace

void tiered_moe_router_mix(
    torch::Tensor residual, c10::optional<torch::Tensor> ffn, torch::Tensor attention, torch::Tensor pre,
    torch::Tensor live, torch::Tensor history, torch::Tensor estimate, int layer
) {
    TORCH_CHECK(residual.dim() == 3 && residual.size(1) == 4 && residual.size(2) == width
                && residual.size(0) >= 1 && residual.size(0) <= 16, "invalid early router residual");
    TORCH_CHECK(history.dim() == 2 && history.size(1) == 20 && layer >= 0 && layer < history.size(0),
                "invalid early router history or layer");
    int rows = residual.size(0);
    TORCH_CHECK(!ffn || layer + 1 < history.size(0), "missing destination router history");
    auto device = residual.device();
    check(residual, device, at::kBFloat16, rows * 4 * width, "residual");
    if (ffn) check(*ffn, device, at::kFloat, rows * 16, "feed-forward coefficients");
    check(attention, device, at::kFloat, rows * 16, "attention coefficients");
    check(pre, device, at::kFloat, rows * 4, "pre weights");
    check(live, device, at::kInt, 1, "live count");
    check(history, device, at::kFloat, history.size(0) * 20, "history");
    check(estimate, device, at::kBFloat16, rows * width, "estimate");
    const c10::cuda::CUDAGuard guard(device);
    auto* state = history.data_ptr<float>() + layer * 20;
    early_router_mix_kernel<<<rows, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        ffn ? ffn->data_ptr<float>() : nullptr, attention.data_ptr<float>(), pre.data_ptr<float>(), live.data_ptr<int>(),
        rows, state, ffn ? state + 20 : nullptr,
        reinterpret_cast<__nv_bfloat16*>(estimate.data_ptr<at::BFloat16>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

forecast::Gate forecast::checked_gate(
    torch::Tensor input, torch::Tensor norm, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor live, torch::Tensor scores
) {
    TORCH_CHECK(input.dim() == 2 && input.size(0) >= 1 && input.size(0) <= 16 && input.size(1) == width
                && weight.dim() == 2 && weight.size(0) == experts && weight.size(1) == width
                && scores.numel() >= 17 * experts, "invalid early router gate or scratch");
    int rows = input.size(0);
    auto device = input.device();
    check(input, device, at::kBFloat16, rows * width, "input");
    check(norm, device, at::kBFloat16, width, "norm");
    check(weight, device, at::kBFloat16, experts * width, "gate");
    check(bias, device, at::kFloat, experts, "bias");
    check(live, device, at::kInt, 1, "live count");
    check(scores, device, at::kFloat, scores.numel(), "scores");
    return {groups_of(input), groups_of(norm), groups_of(weight), bias.data_ptr<float>()};
}

void early_router_scores(
    torch::Tensor input, torch::Tensor norm, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor live, torch::Tensor scores
) {
    auto gate = forecast::checked_gate(input, norm, weight, bias, live, scores);
    const int rows = input.size(0);
    const c10::cuda::CUDAGuard guard(input.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (rows <= 8) {
        early_router_score_kernel<8><<<experts / 8, 256, 0, stream>>>(
            gate, live.data_ptr<int>(), rows, scores.data_ptr<float>());
    } else {
        early_router_score_kernel<16><<<experts / 8, 256, 0, stream>>>(
            gate, live.data_ptr<int>(), rows, scores.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tiered_moe
