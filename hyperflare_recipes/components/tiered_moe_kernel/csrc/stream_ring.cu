// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "stream_ring.cuh"
#include "prefill_workspace.cuh"
#include "rate_slabs.cuh"

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <initializer_list>

namespace tiered_moe {
namespace {

constexpr int kHidden = 5120;
constexpr int kRoutes = 6;
constexpr int kExperts = 384;

void check_storage(const torch::Tensor& first, std::initializer_list<const torch::Tensor*> rest) {
    TORCH_CHECK(first.is_cuda() && first.is_contiguous() && first.numel() > 0, "invalid streaming buffer");
    for (const auto* t : rest) {
        TORCH_CHECK(t->device() == first.device() && t->is_contiguous(), "incompatible streaming buffer");
    }
}

// A joined predictor or refill kernel can still have transfers in either completion partition.
__global__ void drain_transfers(
    ControlHeader* hdr, uint64_t* dev_comp, const uint64_t* expected, const int64_t* directory, int64_t capacity
) {
    if (directory[0] <= 0) return;
    if (hdr->completion_slots != capacity || ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) __trap();
    const bool device = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < capacity; i += blockDim.x * gridDim.x) {
        if (expected[i] && !wait_cookie(hdr, comp, i, expected[i], device)) __trap();
    }
}

// stream_drain completes both transfer partitions before this kernel.
// Tiled prefill only writes bypass slots, so an empty slot stays empty
// until the next decode issues a new load.
__global__ void release_prefix(
    PrefillRange range, const int64_t* meta, const int64_t* offsets, RateSlabs slabs,
    int32_t* resident, int32_t* transfer, int32_t* passing, uint8_t* commands,
    int32_t* owner, uint64_t* used, uint64_t* pin, int32_t* ticket, uint64_t* cookie,
    uint8_t* count, uint8_t* unpack
) {
    if (!meta[0]) return;
    if (!range.valid(meta, offsets)) __trap();
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < range.experts) {
        range.forget(index, meta[5], offsets, resident, transfer, passing, commands, owner, slabs.owner_base,
                     slabs.generation, used, pin, ticket, cookie, count, unpack);
    }
}

__global__ void copy_snapshot(uint4* dst, const uint4* src, int64_t count, const int* status, const int64_t* directory) {
    if (*status != 0 || directory[0] <= 0) return;
    stream_ring::copy(dst, src, count, blockDim.x * blockIdx.x + threadIdx.x, blockDim.x * gridDim.x);
}

__global__ void tile_groups(
    const int* ids, const int* hits, const int* valid, int8_t* groups, int tile, int logical_width, bool direct
) {
    __shared__ unsigned mask[kExperts / 32];
    const int t = threadIdx.x;
    const int start = blockIdx.x * tile * kRoutes;
    const int stop = start + tile * kRoutes;
    const int live = valid ? *valid * kRoutes : stop;
    if (t < kExperts / 32) mask[t] = 0;
    __syncthreads();
    for (int i = start + t; i < stop && i < live; i += blockDim.x) {
        const int e = ids[i];
        if (e >= kExperts) __trap();
        if (e >= 0 && hits[i] < 0) atomicOr(mask + (e >> 5), 1u << (e & 31));
    }
    __syncthreads();
    for (int i = start + t; i < stop; i += blockDim.x) {
        const int e = i < live ? ids[i] : -1;
        int rank = 0;
        if (e >= 0 && hits[i] < 0) {
            rank = __popc(mask[e >> 5] & ((1u << (e & 31)) - 1));
            for (int w = 0; w < (e >> 5); ++w) rank += __popc(mask[w]);
        }
        groups[i] = stream_ring::group(e, hits[i], rank, logical_width, direct);
    }
}

// Only FC2 owns valid lanes. Dropped lanes of its temporary may contain another bank's data.
__global__ void collect_routes(
    const int* ids, const int* selected, const uint4* partial, uint4* saved, int* seen, int edges, int stride
) {
    for (int e = blockIdx.x; e < edges; e += gridDim.x) {
        const int expert = selected[e];
        if (expert < 0) continue;
        if (threadIdx.x == 0) {
            if (!stream_ring::accept(ids[e], expert, seen[e])) __trap();
            seen[e] = 1;
        }
        const int64_t base = stream_ring::lane_offset(e, stride, 1);
        for (int j = threadIdx.x; j < stride; j += blockDim.x) saved[base + j] = partial[base + j];
    }
}

__device__ __forceinline__ float4 had128(float4 x) {
    const float a = x.x + x.y, b = x.x - x.y;
    const float c = x.z + x.w, d = x.z - x.w;
    x = make_float4(a + c, b + d, a - c, b - d);
    #pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        float4 y = make_float4(
            __shfl_xor_sync(0xffffffff, x.x, s), __shfl_xor_sync(0xffffffff, x.y, s),
            __shfl_xor_sync(0xffffffff, x.z, s), __shfl_xor_sync(0xffffffff, x.w, s));
        if (threadIdx.x & s) x = make_float4(y.x - x.x, y.y - x.y, y.z - x.z, y.w - x.w);
        else x = make_float4(y.x + x.x, y.y + x.y, y.z + x.z, y.w + x.w);
    }
    constexpr float r = 0.088388347648f;
    return make_float4(__fmul_rn(x.x, r), __fmul_rn(x.y, r), __fmul_rn(x.z, r), __fmul_rn(x.w, r));
}

template <bool Half>
__global__ void reduce_routes(
    const uint8_t* saved, const int8_t* groups, const int* seen, const float* weights,
    const __half* svh, __nv_bfloat16* output
) {
    // One CTA performs P8's router-order sum and the complete H512 for one token block.
    __shared__ float4 stage[128];
    const int t = threadIdx.x;
    const int token = blockIdx.x / (kHidden / 512);
    const int col = (blockIdx.x % (kHidden / 512)) * 512 + 4 * t;
    const int edge = token * kRoutes;
    unsigned pending = 0;
    #pragma unroll
    for (int j = 0; j < kRoutes; ++j) {
        const int g = groups[edge + j];
        if (!stream_ring::complete(g, seen[edge + j])) __trap();
        if (g >= 0) pending |= 1u << g;
    }
    const auto zero = __float2bfloat16_rn(0.f);
    __nv_bfloat16 result[4] = {zero, zero, zero, zero};
    bool first = true;
    while (pending) {
        const int g = __ffs(pending) - 1;
        pending &= pending - 1;
        float4 x = {};
        #pragma unroll
        for (int j = 0; j < kRoutes; ++j) {
            const int e = edge + j;
            if (groups[e] != g || weights[e] == 0.f) continue;
            const int64_t pos = stream_ring::lane_offset(e, kHidden, 1) + col;
            float4 v;
            if constexpr (Half) {
                const auto* p = reinterpret_cast<const __half*>(saved) + pos;
                v = make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
            } else {
                v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(saved) + pos);
            }
            const float w = weights[e];
            x.x = __fmaf_rn(w, v.x, x.x);
            x.y = __fmaf_rn(w, v.y, x.y);
            x.z = __fmaf_rn(w, v.z, x.z);
            x.w = __fmaf_rn(w, v.w, x.w);
        }
        if constexpr (Half) {
            x = had128(x);
            x.x = __fmul_rn(x.x, __half2float(svh[col]));
            x.y = __fmul_rn(x.y, __half2float(svh[col + 1]));
            x.z = __fmul_rn(x.z, __half2float(svh[col + 2]));
            x.w = __fmul_rn(x.w, __half2float(svh[col + 3]));
        }
        stage[t] = had128(x);
        __syncthreads();
        const int lane = t & 31;
        const float* h = reinterpret_cast<const float*>(stage) + 4 * lane;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto value = __float2bfloat16_rn(
                stream_ring::had4(h[j], h[j + 128], h[j + 256], h[j + 384], t >> 5));
            result[j] = first ? value : __float2bfloat16_rn(__bfloat162float(result[j]) + __bfloat162float(value));
        }
        first = false;
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) output[token * kHidden + col + j] = result[j];
}

}  // namespace

void stream_drain(torch::Tensor control, torch::Tensor dev_comp, torch::Tensor expected, torch::Tensor directory) {
    check_storage(control, {&dev_comp, &expected, &directory});
    TORCH_CHECK(control.nbytes() >= sizeof(ControlHeader) && directory.numel() > 0 &&
                dev_comp.numel() > 0 && dev_comp.numel() == expected.numel(), "invalid TrellisMX completion table");
    drain_transfers<<<16, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<ControlHeader*>(control.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        reinterpret_cast<const uint64_t*>(expected.data_ptr<int64_t>()),
        directory.data_ptr<int64_t>(), expected.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stream_release_prefix(
    torch::Tensor meta, torch::Tensor offsets, torch::Tensor slabs, int64_t end,
    torch::Tensor resident, torch::Tensor transfer, torch::Tensor passing, torch::Tensor commands,
    torch::Tensor owner, torch::Tensor used, torch::Tensor pin, torch::Tensor ticket, torch::Tensor cookie,
    torch::Tensor count, torch::Tensor unpack) {
    check_storage(meta, {&offsets, &slabs, &resident, &transfer, &passing, &commands,
                         &owner, &used, &pin, &ticket, &cookie, &count, &unpack});
    const auto n = resident.numel();
    TORCH_CHECK(meta.numel() >= 13 && end > 0 && n == 40 * kExperts,
                "invalid prefill workspace dimensions");
    for (const auto* vector : {&offsets, &transfer, &passing, &commands, &owner, &used,
                               &pin, &ticket, &cookie, &count, &unpack}) {
        TORCH_CHECK(vector->numel() == n, "prefill workspace directory length mismatch");
    }
    auto rates = RateSlabs::bind(slabs, resident);
    release_prefix<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        {end, n}, meta.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), rates,
        resident.data_ptr<int32_t>(), transfer.data_ptr<int32_t>(), passing.data_ptr<int32_t>(),
        commands.data_ptr<uint8_t>(), owner.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(used.data_ptr<int64_t>()), reinterpret_cast<uint64_t*>(pin.data_ptr<int64_t>()),
        ticket.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(cookie.data_ptr<int64_t>()),
        count.data_ptr<uint8_t>(), unpack.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stream_copy(torch::Tensor dst, torch::Tensor src, torch::Tensor status, torch::Tensor directory) {
    TORCH_CHECK(dst.is_cuda() && dst.device() == src.device() && dst.device() == status.device()
                && directory.device() == dst.device() && directory.numel() > 0
                && dst.is_contiguous() && src.is_contiguous() && dst.numel() == src.numel()
                && dst.numel() % 16 == 0 && status.numel() == 1, "invalid TrellisMX snapshot");
    copy_snapshot<<<1024, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<uint4*>(dst.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(src.data_ptr<uint8_t>()),
        src.numel() / 16, status.data_ptr<int>(), directory.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stream_groups(
    torch::Tensor ids, torch::Tensor hits, c10::optional<torch::Tensor> valid,
    torch::Tensor groups, int tile, int logical_width, bool direct
) {
    check_storage(ids, {&hits, &groups});
    if (valid) {
        check_storage(ids, {&*valid});
        TORCH_CHECK(valid->numel() == 1, "invalid live count");
    }
    TORCH_CHECK(ids.dim() == 2 && ids.size(1) == kRoutes && tile > 0 && ids.size(0) % tile == 0
                && ids.sizes() == hits.sizes() && ids.sizes() == groups.sizes() && logical_width >= 32,
                "invalid TrellisMX tile");
    tile_groups<<<ids.size(0) / tile, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), hits.data_ptr<int>(), valid ? valid->data_ptr<int>() : nullptr,
        groups.data_ptr<int8_t>(), tile, logical_width, direct);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stream_collect(
    torch::Tensor ids, torch::Tensor selected, torch::Tensor partial, torch::Tensor saved,
    torch::Tensor seen, bool half
) {
    check_storage(ids, {&selected, &seen, &partial, &saved});
    const int stride = kHidden * (half ? 2 : 4) / 16;
    const int64_t bytes = ids.numel() * stride * 16;
    TORCH_CHECK(ids.sizes() == selected.sizes() && ids.sizes() == seen.sizes()
                && partial.nbytes() == static_cast<size_t>(bytes) && saved.numel() == bytes
                && ids.dim() == 2 && ids.size(1) == kRoutes, "invalid P8 FC2 lane storage");
    collect_routes<<<std::min<int64_t>(ids.numel(), 8192), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), selected.data_ptr<int>(), reinterpret_cast<const uint4*>(partial.data_ptr<float>()),
        reinterpret_cast<uint4*>(saved.data_ptr<uint8_t>()), seen.data_ptr<int>(), ids.numel(), stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stream_reduce(
    torch::Tensor saved, torch::Tensor groups, torch::Tensor seen, torch::Tensor weights,
    torch::Tensor scales, torch::Tensor output, bool half
) {
    check_storage(groups, {&seen, &weights, &saved, &scales, &output});
    constexpr int svh_offset = kHidden + 3 * kExperts * 2304;
    TORCH_CHECK(groups.dim() == 2 && groups.size(1) == kRoutes && groups.sizes() == seen.sizes()
                && groups.sizes() == weights.sizes() && scales.numel() >= svh_offset + kHidden
                && saved.numel() == groups.numel() * kHidden * (half ? 2 : 4)
                && output.numel() == groups.size(0) * kHidden, "invalid P8 reduction geometry");
    const int blocks = output.numel() / 512;
    auto launch = [&](auto fp16) {
        reduce_routes<decltype(fp16)::value><<<blocks, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
            saved.data_ptr<uint8_t>(), groups.data_ptr<int8_t>(), seen.data_ptr<int>(), weights.data_ptr<float>(),
            reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()) + svh_offset,
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()));
    };
    if (half) launch(std::true_type{});
    else launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tiered_moe
