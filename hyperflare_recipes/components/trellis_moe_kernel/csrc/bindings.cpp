// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "launch.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <torch/extension.h>

namespace {
using at::Tensor;
using View = const Tensor &;

void separate(View a, View b) {
    auto p = reinterpret_cast<uintptr_t>(a.data_ptr());
    auto q = reinterpret_cast<uintptr_t>(b.data_ptr());
    TORCH_CHECK(p + a.nbytes() <= q || q + b.nbytes() <= p,
                "TrellisMX output or workspace overlaps another tensor");
}

void run(View x, View ids, View weights, View pool, View w13, View w2, View rates, View up, View down,
         View rot, const std::optional<Tensor> &resident, const std::optional<Tensor> &saved, View scratch,
         View out, bool save, const std::optional<Tensor> &tiles, const std::optional<Tensor> &pool_bytes,
         const std::optional<Tensor> &arrivals, const std::optional<Tensor> &groups) {
    constexpr int H = 5120, I = FLARE_TRELLIS_INTERMEDIATE, E = 384, K = 6;
    const int max_rows = arrivals ? trellis::MaxRows : trellis::MaxSplitRows;
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= max_rows,
                "TrellisMX expects 1 to ", max_rows, " CUDA rows");
    const int rows = x.size(0);
    const c10::cuda::CUDAGuard guard(x.device());
    auto check = [&](View t, at::ScalarType type, at::IntArrayRef shape, const char *name, int align = 1) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.scalar_type() == type &&
                        t.sizes() == shape && reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
                    "TrellisMX ", name, " must be contiguous ", type, " ", shape, " on ", x.device(),
                    " aligned to ", align, " bytes");
        if (&t != &out)
            separate(t, out);
        if (&t != &scratch)
            separate(t, scratch);
    };
    check(x, at::kBFloat16, {rows, H}, "source");
    check(ids, at::kInt, {rows, K}, "ids");
    check(weights, at::kFloat, {rows, K}, "weights");
    check(pool, at::kInt, {pool.numel()}, "pool", 16);
    if (pool_bytes)
        check(*pool_bytes, at::kLong, {1}, "pool byte extent", 8);
    check(w13, at::kLong, {2 * E}, "gate/up offsets");
    check(w2, at::kLong, {E}, "down offsets");
    check(rates, at::kInt, {E}, "rates");
    check(rot, at::kHalf, {2 * H + (E + 1) * 3 * I}, "rotations");

    check(up, at::kInt, {up.numel()}, "gate/up scales", 8);
    check(down, at::kInt, {down.numel()}, "down scales", 8);
    TORCH_CHECK(pool.numel() >= H * I / 16 && up.numel() >= 256 && down.numel() >= 256 &&
                    up.numel() <= INT32_MAX && down.numel() <= INT32_MAX,
                "TrellisMX invalid pool or scale extent");
    TORCH_CHECK(resident.has_value() == saved.has_value() && !(saved && save),
                "TrellisMX requires both resident IDs and saved values on the finishing pass only");
    if (saved) {
        check(*resident, at::kInt, {rows, K}, "resident IDs");
        check(*saved, at::kFloat, {rows, K, H}, "saved values");
    }
    if (tiles) {
        TORCH_CHECK(saved, "Prepared routes require the finishing TrellisMX projection");
        check(*tiles, at::kInt, {rows * K, 4}, "prepared routes");
    }
    check(scratch, at::kByte, {scratch.numel()}, "workspace", 16);
    if (groups) {
        TORCH_CHECK(arrivals && rows > trellis::MaxSplitRows, "TrellisMX groups require wide arrivals");
        check(*groups, at::kInt, {E + 1}, "expert groups");
    }
    int blocks = 0;
    if (arrivals) {
        TORCH_CHECK(!save && !saved && !tiles, "TrellisMX arrivals require one complete pass");
        check(*arrivals, at::kLong, {E, 8}, "arrivals", 8);
        int sms;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device()));
#if FLARE_TRELLIS_INTERMEDIATE == 2304
        // On SM120 the persistent pass hides HBM weight latency. Pending tickets
        // depend only on the copy stream.
        int major, minor;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, x.get_device()));
        const bool sm120 = (major == 12 && minor == 0);
        if (groups) {
            blocks = (sm120 ? 5 : 4) * sms;
        } else if (rows == 1) {
            blocks = (sm120 ? 6 : 4) * sms;
        } else {
            blocks = (sm120 ? 7 : 4) * sms;
        }
#else
        // On SM120 the fifth 128-thread block hides the latency of fetching
        // weights. Its pending tickets depend only on the copy stream.
        int major, minor;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, x.get_device()));
        blocks = (major == 12 && minor == 0 ? 5 : 4) * sms;
#endif
    }
    const int bytes = arrivals ? trellis::single_scratch_bytes(rows, groups.has_value()) : trellis::scratch_bytes(rows);
    TORCH_CHECK(scratch.numel() >= bytes, "TrellisMX workspace too small");
    if (save)
        check(out, at::kFloat, {rows, K, H}, "route outputs");
    else
        check(out, at::kBFloat16, {rows, H}, "output");
    trellis::Inputs inputs{x.data_ptr(),
                           ids.data_ptr<int>(),
                           weights.data_ptr<float>(),
                           static_cast<const uint32_t *>(pool.data_ptr()),
                           w13.data_ptr<int64_t>(),
                           w2.data_ptr<int64_t>(),
                           rates.data_ptr<int>(),
                           static_cast<const uint8_t *>(up.data_ptr()),
                           static_cast<const uint8_t *>(down.data_ptr()),
                           static_cast<const uint16_t *>(rot.data_ptr()),
                           resident ? resident->data_ptr<int>() : nullptr,
                           saved ? saved->data_ptr<float>() : nullptr,
                           tiles ? tiles->data_ptr<int>() : nullptr,
                           pool_bytes ? pool_bytes->data_ptr<int64_t>() : nullptr,
                           pool.numel(),
                           4 * up.numel(),
                           4 * down.numel(),
                           arrivals ? arrivals->data_ptr<int64_t>() : nullptr,
                           groups ? groups->data_ptr<int>() : nullptr,
                           blocks};
    C10_CUDA_CHECK(trellis::launch(inputs, rows, scratch.data_ptr(), out.data_ptr(), save,
                                   c10::cuda::getCurrentCUDAStream()));
}
} // namespace

#ifdef FLARE_DERIVED_SCALES
#include "derived_bindings.cuh"
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef FLARE_DERIVED_SCALES
    bind_derived(m);
#endif
    m.def("run", &run, py::arg("x"), py::arg("ids"), py::arg("weights"), py::arg("pool"),
          py::arg("w13"), py::arg("w2"), py::arg("rates"), py::arg("up"), py::arg("down"), py::arg("rot"),
          py::arg("resident"), py::arg("saved"), py::arg("scratch"), py::arg("out"), py::arg("save"),
          py::arg("tiles"), py::arg("pool_bytes"), py::arg("arrivals"), py::arg("groups") = std::nullopt);
    m.def("scratch_bytes", &trellis::scratch_bytes);
    m.def("single_scratch_bytes", &trellis::single_scratch_bytes, py::arg("rows"), py::arg("grouped") = false);
}
