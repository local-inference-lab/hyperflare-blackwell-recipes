// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "derived_launch.cuh"

namespace {
using Up = trellis::Layout<FLARE_TRELLIS_INTERMEDIATE, 160, 768>;
using Down = trellis::Layout<5120, FLARE_TRELLIS_INTERMEDIATE / 32, 384>;

struct Checked {
    c10::cuda::CUDAGuard guard;
    at::Device device;
    cudaStream_t stream;
    explicit Checked(View t)
        : guard(t.device()), device(t.device()), stream(c10::cuda::getCurrentCUDAStream()) {}
    void check(View t, at::ScalarType type, int64_t n, int alignment = 1) const {
        TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.numel() == n &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                    "Invalid TrellisMX scale tensor: expected ", n, " contiguous ", type, " elements on ",
                    device);
    }
    template <class T> void samples(View x) const { check(x, at::kShort, T::size * T::cols); }
};

template <class T> void read(bool down, int rate, View bank, View sections, View source, View samples) {
    Checked c(samples);
    c.samples<T>(samples);
    int64_t n = sections.numel();
    TORCH_CHECK(n >= 1 && n <= T::sections && rate >= 0 && rate <= 3 && source.nbytes() >= T::pos,
                "Invalid TrellisMX bank geometry");
    c.check(bank, at::kInt, n * T::rows * T::cols / 8 * (16 + rate * 4 + (rate == 3 ? 4 : 0)), 16);
    c.check(sections, at::kInt, n);
    c.check(source, at::kInt, source.numel(), 8);
    for (auto t : {&source, &sections, &bank})
        separate(*t, samples);
    C10_CUDA_CHECK(trellis::read_bank(down, rate, static_cast<const uint32_t *>(bank.data_ptr()),
                                      sections.data_ptr<int>(), n,
                                      static_cast<const uint8_t *>(source.data_ptr()), source.nbytes(),
                                      static_cast<uint16_t *>(samples.data_ptr()), c.stream));
}

template <class T> auto fit(bool down, View samples) {
    Checked c(samples);
    c.samples<T>(samples);
    auto opts = samples.options().dtype(at::kInt);
    auto pairs = at::empty({T::size}, samples.options());
    auto exceptions = at::empty_like(samples);
    auto used = at::zeros({256}, opts);
    Tensor ends = at::empty({T::sections * T::groups}, opts);
    C10_CUDA_CHECK(trellis::count_residuals(down, static_cast<const uint16_t *>(samples.data_ptr()),
                                            static_cast<uint16_t *>(pairs.data_ptr()),
                                            static_cast<uint16_t *>(exceptions.data_ptr()),
                                            ends.data_ptr<int>(), used.data_ptr<int>(), c.stream));
    return std::make_tuple(pairs, exceptions, ends, used, T::entries, T::pos);
}

template <class T> int store(bool down, View samples, View exceptions, View ends, View codes, View out) {
    Checked c(samples);
    c.samples<T>(samples);
    c.samples<T>(exceptions);
    c.check(ends, at::kInt, T::sections * T::groups);
    c.check(codes, at::kInt, 256);
    c.check(out, at::kByte, out.numel(), 16);
    TORCH_CHECK(out.numel() >= T::entries, "Truncated derived scale table");
    for (auto t : {&samples, &exceptions, &ends, &codes})
        separate(*t, out);
    auto errors = at::zeros({1}, ends.options());
    C10_CUDA_CHECK(trellis::store_residuals(
        down, static_cast<const uint16_t *>(samples.data_ptr()),
        static_cast<const uint16_t *>(exceptions.data_ptr()), ends.data_ptr<int>(), codes.data_ptr<int>(),
        out.data_ptr<uint8_t>(), out.nbytes(), errors.data_ptr<int>(), c.stream));
    return errors.item<int>();
}

void expand(View ids, View rates, View gate, View down, View pool, const std::optional<Tensor> &limit,
            View up_tbl, View down_tbl, View up_out, View down_out) {
    Checked c(ids);
    c.check(ids, at::kInt, ids.numel());
    TORCH_CHECK(ids.numel() > 0 && ids.numel() <= INT32_MAX, "Invalid TrellisMX route count");
    c.check(rates, at::kInt, 384);
    c.check(gate, at::kLong, 768);
    c.check(down, at::kLong, 384);
    c.check(pool, at::kInt, pool.numel(), 16);
    if (limit) {
        c.check(*limit, at::kLong, 1);
        separate(*limit, up_out);
        separate(*limit, down_out);
    }
    for (auto t : {&up_tbl, &down_tbl, &up_out, &down_out})
        c.check(*t, at::kInt, t->numel(), 16);
    TORCH_CHECK(up_tbl.nbytes() >= Up::entries && down_tbl.nbytes() >= Down::entries &&
                    up_out.nbytes() >= Up::pos && down_out.nbytes() >= Down::pos,
                "Truncated TrellisMX scale storage");
    separate(up_out, down_out);
    for (auto t : {&ids, &rates, &gate, &down, &pool, &up_tbl, &down_tbl}) {
        separate(*t, up_out);
        separate(*t, down_out);
    }
    auto active = at::empty({384}, ids.options());
    auto view = [](View src, View dst) {
        return trellis::ScaleView{static_cast<const uint8_t *>(src.data_ptr()), int64_t(src.nbytes()),
                                  static_cast<uint8_t *>(dst.data_ptr()), int64_t(dst.nbytes())};
    };
    C10_CUDA_CHECK(trellis::expand_scales(
        ids.data_ptr<int>(), ids.numel(), active.data_ptr<int>(), rates.data_ptr<int>(),
        gate.data_ptr<int64_t>(), down.data_ptr<int64_t>(), static_cast<const uint32_t *>(pool.data_ptr()),
        pool.numel(), limit ? limit->data_ptr<int64_t>() : nullptr, view(up_tbl, up_out),
        view(down_tbl, down_out), c.stream));
}

void bind_derived(py::module_ &m) {
    m.def("read_bank", [](bool d, int r, View b, View s, View x, View y) {
        (d ? read<Down> : read<Up>)(d, r, b, s, x, y);
    });
    m.def("fit", [](bool d, View x) { return (d ? fit<Down> : fit<Up>)(d, x); });
    m.def("store", [](bool d, View x, View e, View ends, View codes, View out) {
        return (d ? store<Down> : store<Up>)(d, x, e, ends, codes, out);
    });
    m.def("expand", &expand);
}
} // namespace
