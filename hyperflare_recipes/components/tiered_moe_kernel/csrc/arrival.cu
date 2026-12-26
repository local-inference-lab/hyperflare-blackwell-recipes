// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels_decl.cuh"
#include "abi_ring.cuh"
#include "arrival_bind.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <initializer_list>

namespace tiered_moe {
namespace {

static_assert(STATE_RUNNING == 1 && COMPLETION_ERROR_BIT == (1ULL << 63) && RAM_FMT_CANONICAL == 1);

// Demand pins one slot per distinct expert through the join. Snapshot the
// bindings before the wait stream mutates directory state and ordinary bases.
template <bool Wide>
__global__ void bind_arrivals(
    const int64_t* meta, ControlHeader* hdr, int64_t control_bytes, uint64_t* dev, int64_t dev_len,
    const int32_t* count, const int32_t* active, int capacity, const int32_t* slots,
    const int32_t* first, const int64_t* cookies, const uint8_t* commands, const uint8_t* unpack,
    const int64_t* offsets, int nv, const int32_t* rates, const int64_t* sizes, int nr,
    const int64_t* pool_bytes, int64_t* w13, int64_t* w2, int64_t* table, int layer,
    const int32_t* resident, const uint8_t* split_gate
) {
    constexpr int E = arrivals::experts;
    constexpr int S = arrivals::stride;
    // Start the reads for the active experts before clearing the output
    // tables. Only pending transfers need the mapped control header.
    const int lane = threadIdx.x;
    const int64_t layers = meta[0];
    const int entries = *count;
    const bool valid = layer < layers && meta[1] == E && meta[3] <= nv && entries <= capacity && entries <= E;
    const bool live = valid && lane < entries;
    const int first_slot = live ? first[lane] : -1;
    const int expert = live ? active[lane] : -1;
    const int destination = live ? slots[lane] : -1;
    const uint32_t flags = first_slot >= 0 ? hdr->flags : 0;
    const uint32_t ncomp = first_slot >= 0 ? hdr->completion_slots : 0;
    const uint32_t ncmd = first_slot >= 0 ? hdr->ring_capacity : 0;
    const int key = unsigned(expert) < E ? rates[layer * E + expert] : -1;
    const bool mapped = destination >= 0 && destination < meta[3];
    const int64_t address = mapped ? offsets[destination] : -1;
    const bool raw = mapped && unpack[destination];
    const int64_t limit = *pool_bytes;
    const int64_t size = key >= 0 && key < nr ? sizes[key] : 0;
    const uint8_t n = live ? commands[lane] : 0;
    const int64_t ticket = live ? cookies[lane] : 0;
    // Dry capture keeps global IDs but uses the dummy expert at offset zero.
#pragma unroll
    for (int i = lane; i < E * S; i += E) {
        table[i] = i % S == arrivals::state ? (layers == 0 ? arrivals::ready : arrivals::invalid) : 0;
    }
    w13[2 * lane] = w13[2 * lane + 1] = w2[lane] = 0;
    __syncthreads();
    if (!valid) return;
    if constexpr (Wide) {
        // Wide demand keeps hits pinned outside the bounded transfer list.
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            const int slot = resident[layer * E + e], rate = rates[layer * E + e];
            if (slot < 0 || slot >= meta[3] || rate < 0 || rate >= nr) continue;
            arrivals::bind(table + e * S, w13 + 2 * e, w2 + e, offsets[slot], sizes[rate],
                           *pool_bytes, unpack[slot], -1, 0, 0, 0, nullptr, nullptr, false);
        }
        __syncthreads();
    }
    if (lane >= entries || !mapped || key < 0 || key >= nr) return;
    uint64_t* words = nullptr;
    bool device = false;
    if (first_slot >= 0) {
        device = dev && (flags & FLAG_DEVICE_COMPLETIONS);
        const uint64_t off = sizeof(ControlHeader) + sizeof(TransferCommand) * ncmd;
        if (ncomp < 2 || (device ? ncomp > dev_len
            : off + sizeof(uint64_t) * ncomp > static_cast<uint64_t>(control_bytes))) return;
        words = device ? dev : reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(hdr) + off);
    }
    arrivals::bind(table + expert * S, w13 + 2 * expert, w2 + expert, address, size,
                   limit, raw, first_slot, ticket, n, ncomp,
                   words, &hdr->worker_state, device);
    if constexpr (!Wide) {
        if (split_gate && split_gate[lane] && n == 2 && table[expert * S] == arrivals::device)
            table[expert * S] = arrivals::split_device;
    }
}

__global__ void check_backing(
    const int64_t* meta, const int32_t* vram, const int32_t* ram,
    const uint8_t* unpack, const uint8_t* format, int total, int nv, int nr, int32_t* status
) {
    if (meta[0] == 0) return;
    const bool resident = meta[12] != 0;
    bool bad = meta[0] != total / arrivals::experts || meta[1] != arrivals::experts ||
               meta[3] <= 0 || meta[3] > nv || (!resident && (meta[4] != total || meta[4] > nr));
    for (int i = threadIdx.x; !bad && i < total; i += blockDim.x) {
        bad = !arrivals::canonical(resident, vram[i], ram[i], unpack, format, meta[3], meta[4]);
    }
    const int failed = __syncthreads_or(bad);
    // Directory initialization and canonicalization reserve status codes 1 through 12.
    if (!threadIdx.x && failed && !*status) *status = 13;
}

void check_inputs(const torch::Tensor& meta, std::initializer_list<torch::Tensor> inputs) {
    TORCH_CHECK(meta.is_cuda() && meta.is_contiguous() && meta.numel() >= 13,
                "Arrival binding requires a contiguous CUDA directory header");
    for (const auto& t : inputs) {
        TORCH_CHECK(t.device() == meta.device() && t.is_contiguous() && t.numel() <= INT_MAX,
                    "Arrival buffers must be contiguous on the directory device");
    }
}

}  // namespace

void tiered_moe_arrivals(
    torch::Tensor meta, torch::Tensor control, torch::Tensor completions, torch::Tensor count,
    torch::Tensor active, torch::Tensor slots, torch::Tensor first, torch::Tensor cookies, torch::Tensor commands,
    torch::Tensor unpack, torch::Tensor offsets, torch::Tensor rates, torch::Tensor sizes, torch::Tensor pool_bytes,
    torch::Tensor w13, torch::Tensor w2, torch::Tensor table, int64_t layer,
    c10::optional<torch::Tensor> resident
) {
    check_inputs(meta, {control, completions, count, active, slots, first, cookies, commands,
                        unpack, offsets, rates, sizes, pool_bytes, w13, w2, table});
    constexpr int E = arrivals::experts;
    const auto cap = active.numel();
    if (resident) {
        check_inputs(meta, {*resident});
        TORCH_CHECK(resident->numel() == rates.numel(), "Incomplete resident expert directory");
    }
    TORCH_CHECK(count.numel() == 1 && slots.numel() >= cap && first.numel() >= cap &&
                cookies.numel() >= cap && commands.numel() >= cap, "Incomplete active expert bindings");
    TORCH_CHECK(layer >= 0 && layer < rates.numel() / E && control.numel() >= sizeof(ControlHeader) &&
                completions.numel() >= 2 && unpack.numel() >= offsets.numel() && pool_bytes.numel() == 1,
                "Invalid expert arrival directory or transfer region");
    TORCH_CHECK(w13.numel() == 2 * E && w2.numel() == E && table.numel() == E * arrivals::stride,
                "Expert arrival table requires 384 global expert IDs");
    c10::cuda::CUDAGuard guard(meta.device());
    auto bind = resident ? bind_arrivals<true> : bind_arrivals<false>;
    bind<<<1, E, 0, c10::cuda::getCurrentCUDAStream()>>>(
        meta.data_ptr<int64_t>(), reinterpret_cast<ControlHeader*>(control.data_ptr<uint8_t>()),
        control.numel(), reinterpret_cast<uint64_t*>(completions.data_ptr<int64_t>()), completions.numel(),
        count.data_ptr<int32_t>(), active.data_ptr<int32_t>(), cap, slots.data_ptr<int32_t>(),
        first.data_ptr<int32_t>(), cookies.data_ptr<int64_t>(), commands.data_ptr<uint8_t>(),
        unpack.data_ptr<uint8_t>(), offsets.data_ptr<int64_t>(), offsets.numel(), rates.data_ptr<int32_t>(),
        sizes.data_ptr<int64_t>(), sizes.numel(), pool_bytes.data_ptr<int64_t>(), w13.data_ptr<int64_t>(),
        w2.data_ptr<int64_t>(), table.data_ptr<int64_t>(), layer,
        resident ? resident->data_ptr<int32_t>() : nullptr,
        (!resident && commands.dim() == 2 && commands.size(0) == 2 && commands.size(1) == cap)
            ? commands.data_ptr<uint8_t>() + cap : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tiered_moe_check_backing(
    torch::Tensor meta, torch::Tensor vram, torch::Tensor ram, torch::Tensor unpack,
    torch::Tensor format, torch::Tensor status
) {
    check_inputs(meta, {vram, ram, unpack, format, status});
    TORCH_CHECK(vram.numel() == ram.numel() && vram.numel() % arrivals::experts == 0 && status.numel() == 1,
                "Incomplete expert placement for single-pass projection");
    c10::cuda::CUDAGuard guard(meta.device());
    check_backing<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        meta.data_ptr<int64_t>(), vram.data_ptr<int32_t>(), ram.data_ptr<int32_t>(),
        unpack.data_ptr<uint8_t>(), format.data_ptr<uint8_t>(), vram.numel(),
        unpack.numel(), format.numel(), status.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tiered_moe
