// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "launch.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {
using View = const at::Tensor &;
using Maybe = const std::optional<at::Tensor> &;

void run(View logits, View histogram, View candidates, View slots, View parameters, View grammar,
         View enabled, View limits, View generations, View live, View generation, View status, View top_k,
         Maybe indices, Maybe offsets, Maybe mask_index, Maybe masks, View scores, View output, View maximum,
         View valid, View workspace, int running) {
    using target::V;
    TORCH_CHECK(logits.is_cuda() && output.dim() == 3 && output.size(0) >= 1 && output.size(0) <= 16 &&
                    output.size(1) >= 1 && output.size(1) <= 8,
                "Target sampling expects 1 to 16 CUDA rows and width 1 to 8");
    const c10::cuda::CUDAGuard guard(logits.device());
    const int b = output.size(0), w = output.size(1), rows = b * w;
    TORCH_CHECK(generation.numel() > 0 && generation.numel() <= INT32_MAX / 6 && logits.size(0) > 0 &&
                    logits.size(0) <= INT32_MAX,
                "Invalid request or packed row capacity");
    const int cap = generation.numel(), packed = indices ? logits.size(0) : rows;
    auto check = [&](View t, at::ScalarType dtype, at::IntArrayRef shape, const char *name, int alignment = 1,
                     bool strided = false) {
        TORCH_CHECK(t.device() == logits.device() && t.sizes() == shape && t.scalar_type() == dtype &&
                        (strided ? (t.size(1) <= 1 || t.stride(1) == 1) : t.is_contiguous()) &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                    "Target sampling: invalid ", name, "; expected ", shape, " ", dtype, " on ",
                    logits.device(), " aligned to ", alignment, " bytes");
        if (!t.numel())
            return;
        auto lo = reinterpret_cast<uintptr_t>(t.data_ptr());
        auto hi =
            lo + (strided ? ((t.size(0) - 1) * t.stride(0) + t.size(1)) * t.element_size() : t.nbytes());
        for (auto out : {&scores, &output, &maximum, &valid, &workspace}) {
            if (out == &t)
                continue;
            auto ptr = reinterpret_cast<uintptr_t>(out->data_ptr());
            TORCH_CHECK(hi <= ptr || ptr + out->nbytes() <= lo,
                        "Target sampling: overlapping writable tensors at ", name);
        }
    };
    check(scores, at::kFloat, {b, w, V}, "scores", 16);
    check(output, at::kFloat, {b, w, V}, "probabilities", 16);
    check(maximum, at::kFloat, {b, w}, "maximum");
    check(valid, at::kBool, {b, w}, "valid");
    check(workspace, at::kByte, {workspace.numel()}, "workspace", 16);
    TORCH_CHECK(workspace.numel() >= rows * target::row_bytes, "Target sampling workspace too small");
    if (indices) {
        check(logits, at::kFloat, {packed, V}, "packed logits", 16);
        check(*indices, at::kLong, {rows}, "sample indices");
    } else
        check(logits, at::kFloat, {b, w, V}, "logits", 16);
    check(histogram, at::kInt, {cap, V}, "histogram");
    TORCH_CHECK(candidates.dim() == 2 && candidates.size(1) >= w - 1, "Insufficient prefix candidates");
    check(candidates, at::kLong, {b, candidates.size(1)}, "candidates", 8, true);
    check(slots, at::kInt, {b}, "slots");
    check(parameters, at::kFloat, {cap, 6}, "parameters");
    check(grammar, at::kInt, {cap, V / 32}, "grammar");
    check(enabled, at::kInt, {cap}, "grammar enabled");
    check(limits, at::kInt, {b}, "limits");
    check(generations, at::kLong, {b}, "generations");
    check(live, at::kInt, {1}, "live rows");
    check(generation, at::kLong, {cap}, "request generation");
    check(status, at::kInt, {cap}, "status");
    check(top_k, at::kInt, {cap}, "top k");

    TORCH_CHECK(bool(mask_index) == bool(masks) && (!offsets || masks), "Incomplete asynchronous grammar");
    if (offsets)
        check(*offsets, at::kInt, {b}, "row offsets");
    if (masks) {
        TORCH_CHECK(mask_index->numel() > 0 && mask_index->numel() <= INT32_MAX && masks->dim() == 2 &&
                        masks->size(1) >= V / 32,
                    "Invalid async mask capacity");
        check(*mask_index, at::kInt, {mask_index->numel()}, "mask index");
        check(*masks, at::kInt, {mask_index->numel(), masks->size(1)}, "compact masks", 4, true);
    }
    target::In a{logits.data_ptr<float>(),
                 histogram.data_ptr<int>(),
                 candidates.data_ptr<int64_t>(),
                 slots.data_ptr<int>(),
                 parameters.data_ptr<float>(),
                 reinterpret_cast<unsigned *>(grammar.data_ptr<int>()),
                 enabled.data_ptr<int>(),
                 limits.data_ptr<int>(),
                 generations.data_ptr<int64_t>(),
                 live.data_ptr<int>(),
                 generation.data_ptr<int64_t>(),
                 status.data_ptr<int>(),
                 top_k.data_ptr<int>(),
                 indices ? indices->data_ptr<int64_t>() : nullptr,
                 offsets ? offsets->data_ptr<int>() : nullptr,
                 mask_index ? mask_index->data_ptr<int>() : nullptr,
                 masks ? reinterpret_cast<unsigned *>(masks->data_ptr<int>()) : nullptr,
                 scores.data_ptr<float>(),
                 output.data_ptr<float>(),
                 maximum.data_ptr<float>(),
                 valid.data_ptr<bool>(),
                 reinterpret_cast<target::Row *>(workspace.data_ptr()),
                 b,
                 w,
                 cap,
                 packed,
                 mask_index ? int(mask_index->numel()) : 0,
                 running,
                 candidates.stride(0),
                 masks ? masks->stride(0) : 0};
    C10_CUDA_CHECK(target::launch(a, c10::cuda::getCurrentCUDAStream().stream()));
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
