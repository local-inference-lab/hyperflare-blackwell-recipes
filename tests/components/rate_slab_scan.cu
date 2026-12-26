// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "rate_slabs.cuh"

namespace {

using namespace tiered_moe;

void scan(torch::Tensor storage, torch::Tensor admission, torch::Tensor used, torch::Tensor pin,
          torch::Tensor ticket, torch::Tensor unpack, torch::Tensor meta,
          torch::Tensor resident, torch::Tensor ids, int num_rates) {
    TORCH_CHECK(num_rates >= 1 && num_rates <= RateSlabs::max_rates);
    auto slabs = RateSlabs::bind(storage, used);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* pins = reinterpret_cast<uint64_t*>(pin.data_ptr<int64_t>());
    pin_slab_hits<<<1, 128, 0, stream>>>(
        meta.data_ptr<int64_t>(), resident.data_ptr<int32_t>(), pins, ids.data_ptr<int32_t>(),
        nullptr, ids.size(0), ids.size(1), 384);
    score_slabs<<<(used.numel() + 127) / 128, 128, 0, stream>>>(
        slabs, meta.data_ptr<int64_t>(), admission.data_ptr<int32_t>(), used.numel(), num_rates,
        reinterpret_cast<uint64_t*>(used.data_ptr<int64_t>()), pins, ticket.data_ptr<int32_t>(),
        unpack.data_ptr<uint8_t>());
    select_slab_victims<<<num_rates, 256, 0, stream>>>(slabs, meta.data_ptr<int64_t>());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scan", &scan);
}
