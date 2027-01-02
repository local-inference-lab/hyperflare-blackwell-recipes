// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Each warp projects eight vocabulary rows. It reconstructs the BF16
// fragments in registers and reuses them for up to 64 hidden vectors.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/csrc/utils/pybind.h>

namespace {
using at::Tensor;
using Word = unsigned int;
constexpr int Hidden = 5120;
constexpr int Vocab = 129280;
constexpr int Groups = Hidden / 32;
constexpr Word Escape = 240;
constexpr int Exceptions = 240;
constexpr int Trailer = Groups + 2 * Exceptions;
constexpr int RowBytes = Hidden + Trailer;
constexpr int Tile = 128;
constexpr int DecodeTokens = 72;
constexpr int DecodeBlocks = (Vocab + DecodeTokens - 1) / DecodeTokens;
// Balance the decode waves for 188 SMs (RTX PRO 6000 / GB202). Each warp
// completes its own dot products, so a smaller GPU or partition can schedule
// the same grid.
constexpr int DecodeSMs = 188;
constexpr int DecodeGrid = (DecodeBlocks + DecodeSMs - 1) / DecodeSMs * DecodeSMs;
// Only the ninth warp can be absent. The first eight stage all 16 input rows.
static_assert(DecodeGrid * (DecodeTokens - 8) <= Vocab);
static_assert((DecodeTokens - 8) * 4 >= 16 * 16);
static_assert(Hidden % Tile == 0 && Vocab % 128 == 0 && RowBytes % 32 == 0);

struct Weights {
    const uint8_t *residual;
    const uint8_t *codes;
    const Word *scales;
    const uint4 *predictors;
};

// Four adjacent tokens in warp order share an F8_128x4 scale sector.
__device__ __forceinline__ int token_id(int n) {
    return (n & ~127) + (n & 127) / 4 + (n & 3) * 32;
}

// A projection streams over a gigabyte of weights. Keep the reused hidden
// rows and predictor table at higher priority than any vocabulary row.
__device__ __forceinline__ uint64_t streaming_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint64_t reuse_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 stream_vector(const uint4 *src, uint64_t policy) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src), "l"(policy));
    return v;
}

struct Group {
    uint4 bytes[2];
    uint4 codes;
    Word scales;
    Word start;
};

__device__ __forceinline__ Group read_group(const Weights &w, unsigned token, unsigned group,
                                             uint64_t policy) {
    // Even the last vocabulary row fits in a 32-bit byte offset. Form
    // the group offset before widening it for the global load.
    const unsigned row = token * RowBytes;
    const auto *delta = reinterpret_cast<const uint4 *>(w.residual + (row + group * 32));
    const auto *codes = reinterpret_cast<const uint4 *>(w.codes + (token * (Hidden / 2) + group * 16));
    // The physical scale view is [N/128, K/64, 32, 4, 4].
    const unsigned tile = (token / 128) * (Hidden / 64) + group / 2;
    const unsigned lane = (token % 32) * 4 + (token / 32) % 4;
    Group data;
    // A naturally aligned group occupies one sector. Sliced tensors can
    // have only the 16-byte alignment required by the storage contract.
    if ((uintptr_t(w.residual) & 31) == 0) {
        uint4 &a = data.bytes[0], &b = data.bytes[1];
        asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
              "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
            : "l"(delta));
    } else {
        data.bytes[0] = stream_vector(delta, policy);
        data.bytes[1] = stream_vector(delta + 1, policy);
    }
    data.codes = stream_vector(codes, policy);
    // The two groups sharing a scale word can read their halves directly.
    const unsigned offset = tile * 512 + lane * 4 + (group % 2) * 2;
    const auto *scale = reinterpret_cast<const uint8_t *>(w.scales) + offset;
    asm("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=r"(data.scales) : "l"(scale), "l"(policy));
    // Adjacent K tiles reuse the same sector of exception offsets in L1.
    asm("ld.global.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(data.start) : "l"(w.residual + (row + Hidden + group)), "l"(policy));
    return data;
}

// Two BF16 pairs in increasing column order. The high bit of each
// nibble supplies the sign. Predictor + delta cannot carry into a peer
// half-word, even for a byte that selects a verbatim exception.
__device__ __forceinline__ uint2 decode(Word d, Word codes, uint4 table,
                                         const uint8_t *row, Word start) {
    // Fold the group's start into the base once. Byte 240 selects the
    // first exception of this group. Clamp to the last word of the row.
    const Word last = Escape + Exceptions - 1 - start;
    const auto *exceptions = reinterpret_cast<const uint16_t *>(
        row + (Hidden + Groups - 2 * Escape + 2 * start));
    const Word index = codes & 0x7777u;
    const Word lo = __byte_perm(table.x, table.y, index);
    const Word signs = __byte_perm(codes << 4, codes, 0x5140) & 0x80808080u;
    const Word hi = __byte_perm(table.z, table.w, index) | signs;
    uint2 pair = {__byte_perm(lo, hi, 0x5140) + __byte_perm(d, 0, 0x4140),
                  __byte_perm(lo, hi, 0x7362) + __byte_perm(d, 0, 0x4342)};
    // Load only escaped words. Nearby groups reuse the same 32-byte
    // sector in L1. Replace just the selected half of the MMA register.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // PRMT extracts a middle byte without a separate shift and mask.
        const Word byte = (i == 1 || i == 2) ? __byte_perm(d, 0, 0x4440 + i)
                                             : (d >> (i * 8)) & 255u;
        if (byte >= Escape) {
            const Word raw = exceptions[min(byte, last)];
            auto &dst = i < 2 ? pair.x : pair.y;
            dst = __byte_perm(dst, raw, (i & 1) ? 0x5410 : 0x3254);
        }
    }
    return pair;
}

__device__ __forceinline__ Word part(uint4 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// One block per vocabulary row. Verify the same fragment decoder and
// physical draft layout that the projection consumes before capture.
__global__ void check_words(Weights w, const Word *target, bool *bad) {
    const int token = blockIdx.x;
    const int group = threadIdx.x;
    const auto *row = w.residual + token * RowBytes;
    const Group packed = read_group(w, token, group, streaming_policy());
    bool mismatch = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const Word scale = (packed.scales >> (8 * (i / 4))) & 127u;
        const Word codes = part(packed.codes, i / 2) >> (16 * (i % 2));
        const uint2 v = decode(part(packed.bytes[i / 4], i % 4), codes, w.predictors[scale],
                               row, packed.start);
        const Word *ref = target + token * (Hidden / 2) + group * 16 + 2 * i;
        mismatch |= v.x != ref[0] || v.y != ref[1];
    }
    const int errors = __syncthreads_or(mismatch);
    if (group == 0)
        bad[token] = errors != 0;
}

__device__ __forceinline__ void mma(float4 &sum, Word a, Word b, Word c, Word d, uint2 w) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(w.x), "r"(w.y));
}

template <class Output>
__device__ __forceinline__ Output convert(float value) {
    if constexpr (std::is_same_v<Output, float>)
        return value;
    else
        return __float2bfloat16_rn(value);
}

__device__ __forceinline__ void copy_vector(uint4 *dst, const void *src, uint64_t policy) {
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "l"(policy) : "memory");
}

// Each MMA read uses consecutive 16-byte vectors. During a row-major
// copy, four lanes visit the even bank groups and four visit the odd
// ones because the plane pitch is 2 mod 8.
template <int Rows>
constexpr int ActivationPitch = Rows * 4 + 2;

template <int Rows>
__device__ __forceinline__ int activation_index(int row, int group, int u) {
    return u * ActivationPitch<Rows> + row * 4 + group;
}

template <int Rows, int Threads>
__device__ __forceinline__ void stage_input(uint4 *x, const uint16_t *input, int64_t stride,
                                            int rows, int k, uint64_t policy) {
#pragma unroll
    for (int i = 0; i < Rows * 16; i += Threads) {
        const int v = threadIdx.x + i;
        if (v < Rows * 16) {
            const unsigned row = v / 16;
            const auto *src = input + min(row, unsigned(rows - 1)) * stride + k * Tile;
            copy_vector(x + activation_index<Rows>(row, (v / 4) % 4, v % 4),
                        src + (v % 16) * 8, policy);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Rows, int Tokens, class Output>
__global__ __launch_bounds__(Tokens * 4, Rows <= 16 ? 4 : 2)
void logits(Weights w, const uint16_t *input, int64_t stride, int rows, Output *output) {
    constexpr int Threads = Tokens * 4;
    constexpr int Stages = Rows <= 16 ? 2 : 1;
    constexpr int Bands = (Rows + 15) / 16;
    static_assert(Tokens % 8 == 0 && (Rows == 8 || Rows % 16 == 0));
    static_assert(Stages == 2 || Vocab % Tokens == 0);
    __shared__ uint4 bases[128];
    __shared__ uint4 x[Stages][4 * ActivationPitch<Rows>];
    const int t = threadIdx.x;
    const int group = t & 3;
    const int m = (t / 4) % 8;
    // Stripe warp tiles across the grid so the short blocks each lose
    // only their last warp. The other warps own all input copies.
    const int base = (blockIdx.x + gridDim.x * (t / 32)) * 8;
    const bool active = base < Vocab;
    const unsigned token = active ? token_id(base + m) : 0;
    const uint64_t stream = streaming_policy();
    const uint64_t reuse = reuse_policy();
    // The first input commit covers the predictor copies as well.
    if (t < 128)
        copy_vector(bases + t, w.predictors + t, reuse);
    const auto *row = w.residual + token * RowBytes;
    stage_input<Rows, Threads>(x[0], input, stride, rows, 0, reuse);
    float4 total[Bands] = {};
    Group data;
    if constexpr (Stages == 1)
        data = read_group(w, token, group, stream);
#pragma unroll 1
    for (int k = 0; k < Hidden / Tile; ++k) {
        // Four 288-thread CTAs leave 56 registers per decode thread.
        // Issue the weights before the input wait, keeping one group live.
        // The smaller prefill CTAs can prefetch a second group below.
        if constexpr (Stages == 2)
            data = active ? read_group(w, token, k * 4 + group, stream) : Group{};
        // This barrier publishes tile k and retires every read of k - 1.
        // The two-stage path can immediately reuse that slot for k + 1.
        // The inactive tail warp must also reach every block barrier.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        Group following = data;
        if (k + 1 < Hidden / Tile) {
            if constexpr (Stages == 2)
                stage_input<Rows, Threads>(x[(k + 1) % 2], input, stride, rows, k + 1, reuse);
            else
                following = read_group(w, token, (k + 1) * 4 + group, stream);
        }
        if (active) {
            const auto *current = x[k % Stages];
            float4 partial[Bands] = {};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 table = bases[(data.scales >> (8 * (u / 2))) & 127u];
                const Word codes = part(data.codes, u);
                const uint4 deltas = data.bytes[u / 2];
                const uint2 left = decode(part(deltas, 2 * (u % 2)), codes, table, row, data.start);
                const uint2 right = decode(part(deltas, 2 * (u % 2) + 1), codes >> 16,
                                           table, row, data.start);
#pragma unroll
                for (int j = 0; j < Bands; ++j) {
                    const auto *v = current + activation_index<Rows>(16 * j + m, group, u);
                    const uint4 a = v[0];
                    uint4 b = {};
                    if constexpr (Rows > 8)
                        b = v[8 * 4];
                    mma(partial[j], a.x, b.x, a.y, b.y, left);
                    mma(partial[j], a.z, b.z, a.w, b.w, right);
                }
            }
            // Each warp reduces one 128-column tile before adding it to the
            // FP32 totals. Keep this rounding boundary for every row count.
#pragma unroll
            for (int j = 0; j < Bands; ++j) {
                total[j].x += partial[j].x;
                total[j].y += partial[j].y;
                total[j].z += partial[j].z;
                total[j].w += partial[j].w;
            }
        }
        if constexpr (Stages == 1) {
            data = following;
            if (k + 1 < Hidden / Tile) {
                __syncthreads();
                stage_input<Rows, Threads>(x[0], input, stride, rows, k + 1, reuse);
            }
        }
    }
    if (!active)
        return;
    const int n = base + 2 * group;
#pragma unroll
    for (int j = 0; j < Bands; ++j) {
        const int row = 16 * j + m;
        if (row < rows) {
            output[row * Vocab + token_id(n)] = convert<Output>(total[j].x);
            output[row * Vocab + token_id(n + 1)] = convert<Output>(total[j].y);
        }
        if (Rows > 8 && row + 8 < rows) {
            output[(row + 8) * Vocab + token_id(n)] = convert<Output>(total[j].z);
            output[(row + 8) * Vocab + token_id(n + 1)] = convert<Output>(total[j].w);
        }
    }
}

Weights checked_weights(const Tensor &residual, const Tensor &codes, const Tensor &scales,
                        const Tensor &predictors, const Tensor &writer) {
    TORCH_CHECK(residual.is_cuda() && writer.device() == residual.device() && writer.is_contiguous(),
                "expected a contiguous CUDA destination on the vocabulary device");
    const auto *device = at::cuda::getDeviceProperties(residual.get_device());
    TORCH_CHECK(device->major == 12 && device->minor <= 1, "expected SM120 or SM121");
    for (const auto *tensor : {&residual, &codes, &scales, &predictors}) {
        TORCH_CHECK(tensor->device() == residual.device() && tensor->scalar_type() == at::kByte &&
                    tensor->is_contiguous() && uintptr_t(tensor->data_ptr()) % (tensor == &scales ? 4 : 16) == 0,
                    "invalid residual vocabulary storage");
        at::assert_no_overlap(writer, *tensor);
    }
    TORCH_CHECK(residual.sizes() == at::IntArrayRef({Vocab, RowBytes}) &&
                codes.sizes() == at::IntArrayRef({Vocab, Hidden / 2}) &&
                scales.sizes() == at::IntArrayRef({1, Vocab / 128, Hidden / 64, 32, 4, 4}) &&
                predictors.sizes() == at::IntArrayRef({128, 16}), "invalid residual vocabulary dimensions");
    return {residual.data_ptr<uint8_t>(), codes.data_ptr<uint8_t>(),
            reinterpret_cast<const Word *>(scales.data_ptr()),
            reinterpret_cast<const uint4 *>(predictors.data_ptr())};
}

void check(const Tensor &target, const Tensor &residual, const Tensor &codes,
           const Tensor &scales, const Tensor &predictors, Tensor bad) {
    c10::cuda::CUDAGuard guard(residual.device());
    const auto weights = checked_weights(residual, codes, scales, predictors, bad);
    TORCH_CHECK(target.device() == residual.device() && target.scalar_type() == at::kBFloat16 &&
                target.sizes() == at::IntArrayRef({Vocab, Hidden}) && target.is_contiguous() &&
                uintptr_t(target.data_ptr()) % 4 == 0 && bad.scalar_type() == at::kBool &&
                bad.sizes() == at::IntArrayRef({Vocab}), "invalid BF16 vocabulary check tensors");
    at::assert_no_overlap(bad, target);
    check_words<<<Vocab, Groups, 0, c10::cuda::getCurrentCUDAStream()>>>(
        weights, reinterpret_cast<const Word *>(target.data_ptr()), bad.data_ptr<bool>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void project(const Tensor &source, const Tensor &residual, const Tensor &codes,
             const Tensor &scales, const Tensor &predictors, Tensor out) {
    c10::cuda::CUDAGuard guard(residual.device());
    const auto weights = checked_weights(residual, codes, scales, predictors, out);
    TORCH_CHECK(source.device() == residual.device() && source.scalar_type() == at::kBFloat16 &&
                source.dim() == 2 && source.size(0) > 0 && source.size(1) == Hidden &&
                source.stride(1) == 1 && source.stride(0) >= Hidden && source.stride(0) % 8 == 0 &&
                uintptr_t(source.data_ptr()) % 16 == 0, "expected aligned BF16 hidden rows");
    TORCH_CHECK(out.sizes() == at::IntArrayRef({source.size(0), Vocab}) &&
                (out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16),
                "expected contiguous FP32 or BF16 vocabulary logits");
    // PyTorch may report unknown overlap for padded input rows.
    const auto src = uintptr_t(source.data_ptr()), dst = uintptr_t(out.data_ptr());
    const auto span = ((source.size(0) - 1) * source.stride(0) + Hidden) * sizeof(uint16_t);
    TORCH_CHECK(dst + out.nbytes() <= src || src + span <= dst, "logits overlap hidden rows");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    for (int64_t i = 0; i < source.size(0); i += 64) {
        const int rows = std::min<int64_t>(source.size(0) - i, 64);
        const auto *x = reinterpret_cast<const uint16_t *>(source.data_ptr()) + i * source.stride(0);
        auto launch = [&](auto *dst) {
            if (rows <= 8)
                logits<8, DecodeTokens><<<DecodeGrid, DecodeTokens * 4, 0, stream>>>(
                    weights, x, source.stride(0), rows, dst);
            else if (rows <= 16)
                logits<16, DecodeTokens><<<DecodeGrid, DecodeTokens * 4, 0, stream>>>(
                    weights, x, source.stride(0), rows, dst);
            else if (rows <= 32)
                logits<32, 32><<<Vocab / 32, 128, 0, stream>>>(weights, x, source.stride(0), rows, dst);
            else
                logits<64, 32><<<Vocab / 32, 128, 0, stream>>>(weights, x, source.stride(0), rows, dst);
        };
        if (out.scalar_type() == at::kFloat)
            launch(out.data_ptr<float>() + i * Vocab);
        else
            launch(reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()) + i * Vocab);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("check", &check);
    module.def("project", &project);
}
