// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

namespace {
__device__ __align__(256) int g_l2pf_pos;
__device__ int g_l2pf_last_miss;
__device__ unsigned g_l2pf_sink;

struct Ranges {
    // Residual mixing, index and projection weights are separate allocations.
    static constexpr int capacity = 24;
    const char* base[capacity];
    unsigned bytes[capacity];
    int count;
};

// Only the main stream reads demand scratch. A later demand may reuse it
// before this layer's preload leaves the auxiliary stream.
__global__ void mark_position(int me, const int* count, const int* wait, const int* src, int capacity) {
    bool miss = false;
    if (count) {
        if (wait) {
            for (int u = threadIdx.x; u < min(*count, capacity); u += 32)
                miss |= wait[u] >= 0 || src[u] < 0;
        } else {
            miss = *count > 0;
        }
        miss = __any_sync(0xffffffffu, miss);
    }
    if (threadIdx.x == 0) {
        if (me == 0) {
            atomicExch(&g_l2pf_last_miss, -1);
            atomicExch(&g_l2pf_pos, 0);
        } else {
            atomicMax(&g_l2pf_pos, me);
            if (miss) atomicExch(&g_l2pf_last_miss, me);
        }
    }
}

__device__ __forceinline__ int read_marker(const int* ptr) {
    int value;
    asm volatile("ld.relaxed.gpu.global.s32 %0,[%1];" : "=r"(value) : "l"(ptr) : "memory");
    return value;
}

__device__ __forceinline__ unsigned cycles() {
    unsigned t;
    asm volatile("mov.u32 %0,%%clock;" : "=r"(t) :: "memory");
    return t;
}

template <int N>
__device__ __forceinline__ void preload(const Ranges& ranges, int me, unsigned threshold) {
    unsigned chunk = blockIdx.x, sum = 0;
    bool slow = false;
#pragma unroll 1
    for (int r = 0; r < ranges.count; ++r) {
        unsigned bytes = ranges.bytes[r];
        unsigned chunks = (bytes + 1023) / 1024;
        while (chunk < chunks) {
            // Sample progress in parallel with this burst. The ranges are
            // immutable until the stream joins, so one last burst is safe.
            unsigned start = cycles(), words[N] = {};
            const int position = read_marker(&g_l2pf_pos);
            unsigned burst = 1;
#pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                unsigned index = chunk + i * gridDim.x;
                if (!i || (!slow && index < chunks)) {
                    burst = i + 1;
                    unsigned offset = index * 1024 + threadIdx.x * 32;
                    if (offset < bytes)
                        asm volatile("ld.global.u32 %0,[%1];" : "=r"(words[i]) : "l"(ranges.base[r] + offset));
                }
            }
            // Consume the oldest load before sampling the clock.
            sum += words[0];
            if (sum == 0x9e3779b9u) atomicExch(&g_l2pf_sink, sum);
            unsigned latency = cycles() - start;
#pragma unroll
            for (int i = 1; i < N; ++i) sum += words[i];
            if (sum == 0x12345679u) atomicExch(&g_l2pf_sink, sum);
            if (position > me) return;
            chunk += burst * gridDim.x;
            slow = threshold && latency > threshold;
            if (slow) {
                unsigned pause = cycles();
                while (cycles() - pause < 1500u) {}
            }
        }
        chunk -= chunks;
    }
}
}  // namespace

extern "C" __global__ void x_l2pf(const __grid_constant__ Ranges ranges, int me) {
    // Keep the SM120 shared memory carveout compatible with concurrent expert kernels.
    __shared__ volatile unsigned reservation[512];
    if (threadIdx.x == 0) reservation[blockIdx.x & 511] = me;
    if (me & 1)
        preload<2>(ranges, me, read_marker(&g_l2pf_last_miss) == me ? 0u : 2048u);
    else
        preload<4>(ranges, me, 0);
}

// Opposite phases run on separate streams. A late block must never undo a
// later publication, even at position zero. The compute stream owns reset.
extern "C" __global__ void x_l2pf_fused(
    const __grid_constant__ Ranges ranges, int me, int rows, const int* misses, bool head
) {
    __shared__ volatile unsigned reservation[512];
    if (threadIdx.x == 0) {
        reservation[blockIdx.x & 511] = me;
        if (blockIdx.x == 0) atomicMax(&g_l2pf_pos, me);
    }
    // Each demand owns a pair of words until both streams join. Only
    // resident expert work competes with these reads for the full bandwidth.
    const bool busy = (me & 1) && !head && !(misses && (misses[0] || misses[1]));
    const unsigned threshold = busy ? 2048u : 0u;
    if (rows > 0 && rows <= 8)
        preload<8>(ranges, me, threshold);
    else if (me & 1)
        preload<2>(ranges, me, threshold);
    else
        preload<4>(ranges, me, 0);
}

namespace {
void mark(at::Tensor anchor, int me, const std::vector<at::Tensor>& demand) {
    TORCH_CHECK(anchor.is_cuda() && me >= 0);
    const c10::cuda::CUDAGuard guard(anchor.device());
    TORCH_CHECK(demand.empty() || demand.size() == 1 || demand.size() == 3);
    for (const auto& t : demand)
        TORCH_CHECK(t.device() == anchor.device() && t.is_contiguous() && t.scalar_type() == at::kInt && t.numel());
    const bool slots = demand.size() == 3;
    if (slots) TORCH_CHECK(demand[1].numel() == demand[2].numel());
    mark_position<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        me, demand.empty() ? nullptr : demand[0].data_ptr<int>(), slots ? demand[1].data_ptr<int>() : nullptr,
        slots ? demand[2].data_ptr<int>() : nullptr, slots ? demand[1].numel() : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Fused>
void launch(const std::vector<at::Tensor>& weights, int me, int sms, int rows,
            const std::optional<at::Tensor>& misses, bool head) {
    TORCH_CHECK(!weights.empty() && weights.size() <= (Fused ? Ranges::capacity : 8)
                && weights[0].is_cuda() && sms > 0 && me >= 0 && rows >= 0 && rows <= 16);
    TORCH_CHECK(!head || (Fused && (me & 1) && !misses));
    if (misses) {
        TORCH_CHECK(Fused && (me & 1) && misses->device() == weights[0].device() &&
                    misses->is_contiguous() && misses->scalar_type() == at::kInt && misses->numel() == 2);
    }
    const c10::cuda::CUDAGuard guard(weights[0].device());
    Ranges ranges{};
    ranges.count = static_cast<int>(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto& t = weights[i];
        TORCH_CHECK(t.device() == weights[0].device() && t.is_contiguous() && t.nbytes() <= INT_MAX &&
                    t.nbytes() % 4 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0);
        ranges.base[i] = static_cast<const char*>(t.data_ptr());
        ranges.bytes[i] = t.nbytes();
    }
    if constexpr (Fused)
        x_l2pf_fused<<<sms, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
            ranges, me, rows, misses ? misses->data_ptr<int>() : nullptr, head);
    else
        x_l2pf<<<sms, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(ranges, me);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mark", &mark);
    m.def("launch", [](const std::vector<at::Tensor>& weights, int me, int sms) {
        launch<false>(weights, me, sms, 0, std::nullopt, false);
    });
    namespace py = pybind11;
    m.def("launch_fused", &launch<true>, py::arg("weights"), py::arg("me"), py::arg("sms"),
          py::arg("rows") = 0, py::arg("misses") = std::nullopt, py::arg("head") = false);
}
