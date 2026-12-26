// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 split-tier ReLU2 sparse down_proj + branchless 4-bit delta scale decode + fused post-expert RMSNorm/combine.
// Supports both decode/verify (T <= 32, 1D-TMA neuron-major sparse gather over HBM T1 + Grace T2/T3)
// and prefill (T > 32, zero-skipped neuron-major down_proj over the exact same W_down_T layout).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace ergo_split {

constexpr int kHidden = 8192;
constexpr int kIntermediate = 4096;
constexpr int kNTiles = kHidden / 128;          // 64
constexpr int kGroups = kIntermediate / 32;     // 128
constexpr int kMetaStride = 258;                // [expert_id, valid_m, (tok<<8)|slot ...]
constexpr int kDecodeBlockM = 16;
constexpr int kSparseTileN = 128;
constexpr int kNumSparseTiles = kIntermediate / kSparseTileN; // 32

// Order-independent Q31.32 fixed-point accumulation across 32 canonical tiles.
// Each finite tile is clamped to +/-2^51 (+/-524,288.0 in Q31.32), so any sum of up to
// 32 finite tiles remains in [-2^56, +2^56]. Each NaN tile contributes +2^57: for any
// k in 1..32 NaN tiles, sum >= 2^57 - 31 * 2^51 = +33 * 2^51 > 2^56 and
// sum <= 32 * 2^57 = 2^62 < INT64_MAX, preserving OCP MX UE8M0 255 -> NaN semantics
// without signed 64-bit overflow or reduction-order dependence.
constexpr double kFixedScale = 4294967296.0;
constexpr double kInvFixedScale = 1.0 / 4294967296.0;
constexpr int64_t kFixedTileClampI64 = 1LL << 51;
constexpr double kFixedTileClamp = static_cast<double>(kFixedTileClampI64);
constexpr int64_t kMaxFiniteSum = static_cast<int64_t>(kNumSparseTiles) * kFixedTileClampI64; // 2^56
constexpr int64_t kNanSentinelStep = 1LL << 57;

static_assert(sizeof(int64_t) == sizeof(unsigned long long), "int64_t must be 64-bit");
static_assert(
    kNanSentinelStep - static_cast<int64_t>(kNumSparseTiles - 1) * kFixedTileClampI64 > kMaxFiniteSum,
    "NaN sentinel must stay strictly above the finite 32-tile sum range");
static_assert(
    static_cast<int64_t>(kNumSparseTiles) <= (INT64_MAX / kNanSentinelStep),
    "NaN sentinel sum across 32 tiles must not overflow int64_t");

__device__ __forceinline__ int32_t ld_acquire_gpu_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int32_t ld_relaxed_gpu_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_relaxed_gpu_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t f32_to_q31_32(float v) {
    if (isnan(v)) return kNanSentinelStep;
    double scaled = static_cast<double>(v) * kFixedScale;
    if (scaled >= kFixedTileClamp) return kFixedTileClampI64;
    if (scaled <= -kFixedTileClamp) return -kFixedTileClampI64;
    return __double2ll_rn(scaled);
}

__device__ __forceinline__ float q31_32_to_f32(int64_t q) {
    if (q > kMaxFiniteSum || q < -kMaxFiniteSum) {
        return __uint_as_float(0x7FC00000u); // quiet NaN
    }
    return static_cast<float>(static_cast<double>(q) * kInvFixedScale);
}

__device__ __forceinline__ void atomic_add_i64(int64_t* dst, int64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long*>(dst), static_cast<unsigned long long>(val));
}

__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);   // OCP MX UE8M0 0 -> 2^-127 (FP32 subnormal)
    if (e >= 255u) return __uint_as_float(0x7FC00000u); // OCP MX UE8M0 255 -> qNaN
    return __uint_as_float(e << 23);
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void cp_async_bulk_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr) : "memory"
    );
}

// Branchless 4-bit delta scale decode: 1 base byte per (e, grp) + 1 coalesced uint16_t (4 nibbles) per (warp, lane).
__device__ __forceinline__ void decode_scales_4bit_lane(
    const uint8_t* __restrict__ s_base,  // [E, 128] U8
    const uint8_t* __restrict__ s_delta, // [E, 128, 4096] U8 ([E, 128, 64 n_tiles, 32 lanes, 2 bytes])
    int e_id,
    int grp,
    int nt,
    int lane,
    float s_out[4]
) {
    const uint32_t base_e = static_cast<uint32_t>(__ldg(s_base + static_cast<size_t>(e_id) * kGroups + grp));
    const uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(
        s_delta + (static_cast<size_t>(e_id) * kGroups + grp) * 4096ull + nt * 64 + lane * 2));
    s_out[0] = e8m0_to_f32(base_e + ((sp >>  0) & 0xFu));
    s_out[1] = e8m0_to_f32(base_e + ((sp >>  4) & 0xFu));
    s_out[2] = e8m0_to_f32(base_e + ((sp >>  8) & 0xFu));
    s_out[3] = e8m0_to_f32(base_e + ((sp >> 12) & 0xFu));
}

// ---------------------------------------------------------------------------
// Kernel 1 (Decode/Verify T <= 32, Non-PDL): Deterministic Tile-Canonical 1D-TMA sparse down_proj
// Grid: (16, gy, max_blocks) with gy in [1, 32], Block: 128 threads.
// Reads tile-local canonical slices written by DeepGEMM via GPU-coherent relaxed loads
// (avoiding read-only cache LDG.E.CONSTANT on dynamic producer buffers) and accumulates each
// tile's FP32 result into int64 Q31.32 v_buf for bit-identical reduction order across non-PDL
// (sk=1 or sk>1) and PDL paths.
// ---------------------------------------------------------------------------
template <int STAGES, int BATCH_K, int MAX_M_REG>
__global__ void ergo_sparse_down_decode_kernel(
    const uint8_t*     __restrict__ w_hbm,          // [N_hbm_down, 4096, 4096] packed-tile neuron-major U8
    const uint8_t*     __restrict__ w_host,         // [N_host_down, 4096, 4096] packed-tile neuron-major U8
    const int32_t*     __restrict__ down_slot_map,  // [E] >=0: HBM index; <0: host index -(slot+1)
    const uint8_t*     __restrict__ s_base,         // [E, 128] HBM U8 base exponent per (expert, grp)
    const uint8_t*     __restrict__ s_delta,        // [E, 128, 4096] HBM U8 4-bit deltas
    const uint16_t*                 sparse_act_idx, // [max_blocks, 4096] (32 canonical 128-neuron tiles)
    const int32_t*                  sparse_act_cnt, // [max_blocks, 32] per-tile active neuron counts
    const nv_bfloat16*              sparse_act_val, // [max_blocks, 4096, 16]
    const int32_t*                  sparse_meta,    // [max_blocks, 258]
    const int32_t*                  sparse_num_blks,// [1]
    int64_t*           __restrict__ v_buf           // [max_blocks, 16, 8192] Q31.32 INT64 (zeroed by combine!)
) {
    static_assert((MAX_M_REG & (MAX_M_REG - 1)) == 0, "MAX_M_REG must be power of 2");
    const int pb = blockIdx.z;
    const int num_blocks = (ld_relaxed_gpu_s32(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int32_t* cnt_row = sparse_act_cnt + static_cast<size_t>(pb) * kNumSparseTiles;
    if (gridDim.y == kNumSparseTiles && ld_relaxed_gpu_s32(cnt_row + blockIdx.y) <= 0) return;

    constexpr int BYTES_PER_CTA = 256;
    __shared__ alignas(128) uint8_t smem_w[STAGES][BATCH_K][BYTES_PER_CTA];
    __shared__ alignas(8) uint64_t mbar[STAGES];
    __shared__ int32_t smem_e_id;
    __shared__ int32_t smem_valid_m;
    __shared__ uint16_t smem_idx[kSparseTileN];
    __shared__ uint16_t smem_val[kSparseTileN * MAX_M_REG];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_block = blockIdx.x;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
        fence_proxy_async_shared_cta();
        const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
        smem_e_id = ld_relaxed_gpu_s32(meta + 0);
        smem_valid_m = min(max(ld_relaxed_gpu_s32(meta + 1), 0), MAX_M_REG);
    }
    __syncthreads();

    const int e_id = smem_e_id;
    const int valid_m = smem_valid_m;
    if (valid_m <= 0) return;

    const int32_t slot = __ldg(down_slot_map + e_id);
    const uint8_t* w_exp = (slot >= 0)
        ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
        : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));

    const int byte_off = h_block * BYTES_PER_CTA;
    const uint16_t* idx_row = sparse_act_idx + static_cast<size_t>(pb) * kIntermediate;
    const uint16_t* val_row = reinterpret_cast<const uint16_t*>(
        sparse_act_val + static_cast<size_t>(pb) * kIntermediate * kDecodeBlockM);
    const int nt = h_block * 4 + warp;

    int64_t direct_sum[MAX_M_REG][4];
    if (gridDim.y == 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M_REG; ++m) {
            direct_sum[m][0] = 0; direct_sum[m][1] = 0;
            direct_sum[m][2] = 0; direct_sum[m][3] = 0;
        }
    }

    uint32_t total_batch_idx = 0;
    for (int tile_idx = blockIdx.y; tile_idx < kNumSparseTiles; tile_idx += gridDim.y) {
        const int num_k = min(ld_relaxed_gpu_s32(cnt_row + tile_idx), kSparseTileN);
        if (num_k <= 0) continue;

        const int k_beg = tile_idx * kSparseTileN;
        if (tid < num_k) {
            smem_idx[tid] = ld_relaxed_gpu_u16(idx_row + k_beg + tid);
        }
        const int total_val_slots = num_k * MAX_M_REG;
        for (int s = tid; s < total_val_slots; s += 128) {
            const int lk = s / MAX_M_REG;
            const int m = s & (MAX_M_REG - 1);
            if (m < valid_m) {
                smem_val[s] = ld_relaxed_gpu_u16(val_row + static_cast<size_t>(k_beg + lk) * kDecodeBlockM + m);
            }
        }
        __syncthreads();

        const int num_batches = (num_k + BATCH_K - 1) / BATCH_K;
        auto issue_batch = [&](int b_idx, int stage) {
            int local_start = b_idx * BATCH_K;
            int b_cnt = min(BATCH_K, num_k - local_start);
            mbarrier_arrive_expect_tx(&mbar[stage], static_cast<uint32_t>(b_cnt * BYTES_PER_CTA));
            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk < b_cnt) {
                    uint32_t j = static_cast<uint32_t>(smem_idx[local_start + bk]);
                    cp_async_bulk_1d(&smem_w[stage][bk][0], w_exp + static_cast<size_t>(j) * 4096ull + byte_off,
                                     BYTES_PER_CTA, &mbar[stage]);
                }
            }
        };

        int prime = min(num_batches, STAGES);
        if (tid == 0) {
            for (int p = 0; p < prime; ++p) issue_batch(p, static_cast<int>((total_batch_idx + p) % STAGES));
        }

        float acc[MAX_M_REG][4];
        #pragma unroll
        for (int m = 0; m < MAX_M_REG; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }

        int last_grp = -1;
        float s_cached[4];

        for (int b = 0; b < num_batches; ++b) {
            uint32_t g_idx = total_batch_idx + static_cast<uint32_t>(b);
            int stage = static_cast<int>(g_idx % STAGES);
            uint32_t phase = (g_idx / STAGES) & 1u;
            mbarrier_wait_parity(&mbar[stage], phase);

            int local_start = b * BATCH_K;
            int b_cnt = min(BATCH_K, num_k - local_start);

            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk >= b_cnt) break;
                int ki_local = local_start + bk;
                uint32_t j = static_cast<uint32_t>(smem_idx[ki_local]);
                int grp = static_cast<int>(j >> 5);
                if (grp != last_grp) {
                    last_grp = grp;
                    decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, lane, s_cached);
                }

                const uint16_t packed_w = reinterpret_cast<const uint16_t*>(&smem_w[stage][bk][warp * 64])[lane];
                float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w & 0xFFu));
                float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w >> 8));
                float w0 = f01.x * s_cached[0];
                float w1 = f01.y * s_cached[1];
                float w2 = f23.x * s_cached[2];
                float w3 = f23.y * s_cached[3];

                const uint16_t* v_smem = smem_val + ki_local * MAX_M_REG;
                if constexpr (MAX_M_REG == 1) {
                    float a0 = __bfloat162float(__ushort_as_bfloat16(v_smem[0]));
                    acc[0][0] = fmaf(a0, w0, acc[0][0]);
                    acc[0][1] = fmaf(a0, w1, acc[0][1]);
                    acc[0][2] = fmaf(a0, w2, acc[0][2]);
                    acc[0][3] = fmaf(a0, w3, acc[0][3]);
                } else {
                    if (valid_m == 1) {
                        float a0 = __bfloat162float(__ushort_as_bfloat16(v_smem[0]));
                        acc[0][0] = fmaf(a0, w0, acc[0][0]);
                        acc[0][1] = fmaf(a0, w1, acc[0][1]);
                        acc[0][2] = fmaf(a0, w2, acc[0][2]);
                        acc[0][3] = fmaf(a0, w3, acc[0][3]);
                    } else {
                        for (int m = 0; m < valid_m; ++m) {
                            float am = __bfloat162float(__ushort_as_bfloat16(v_smem[m]));
                            acc[m][0] = fmaf(am, w0, acc[m][0]);
                            acc[m][1] = fmaf(am, w1, acc[m][1]);
                            acc[m][2] = fmaf(am, w2, acc[m][2]);
                            acc[m][3] = fmaf(am, w3, acc[m][3]);
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0 && b + STAGES < num_batches) {
                issue_batch(b + STAGES, stage);
            }
        }
        total_batch_idx += static_cast<uint32_t>(num_batches);

        if (gridDim.y == 1) {
            for (int m = 0; m < valid_m; ++m) {
                direct_sum[m][0] += f32_to_q31_32(acc[m][0]);
                direct_sum[m][1] += f32_to_q31_32(acc[m][1]);
                direct_sum[m][2] += f32_to_q31_32(acc[m][2]);
                direct_sum[m][3] += f32_to_q31_32(acc[m][3]);
            }
        } else {
            const int h_tile_base = nt * 128 + lane;
            for (int m = 0; m < valid_m; ++m) {
                int64_t* dst = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden + h_tile_base;
                atomic_add_i64(dst + 0,  f32_to_q31_32(acc[m][0]));
                atomic_add_i64(dst + 32, f32_to_q31_32(acc[m][1]));
                atomic_add_i64(dst + 64, f32_to_q31_32(acc[m][2]));
                atomic_add_i64(dst + 96, f32_to_q31_32(acc[m][3]));
            }
        }
        if (tile_idx + gridDim.y < kNumSparseTiles) {
            __syncthreads();
        }
    }

    if (gridDim.y == 1) {
        const int h_tile_base = nt * 128 + lane;
        for (int m = 0; m < valid_m; ++m) {
            int64_t* dst = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden + h_tile_base;
            dst[0]  = direct_sum[m][0];
            dst[32] = direct_sum[m][1];
            dst[64] = direct_sum[m][2];
            dst[96] = direct_sum[m][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b (Decode/Verify T <= 32, Pipelined PDL): Persistent Deterministic 1D-TMA sparse down_proj
// Consumes tile-canonical chunks (pb, tile_idx in 0..31) published by DeepGEMM via GPU-coherent loads
// and shared-memory staging, accumulating into int64 Q31.32 v_buf via commutative atomic_add_i64.
// ---------------------------------------------------------------------------
template <int STAGES, int BATCH_K, int MAX_M_REG>
__global__ void ergo_sparse_down_decode_pdl_kernel(
    const uint8_t*     __restrict__ w_hbm,
    const uint8_t*     __restrict__ w_host,
    const int32_t*     __restrict__ down_slot_map,
    const uint8_t*     __restrict__ s_base,
    const uint8_t*     __restrict__ s_delta,
    const uint16_t*                 sparse_act_idx,
    const int32_t*                  sparse_act_cnt,
    const nv_bfloat16*              sparse_act_val,
    const int32_t*                  sparse_meta,
    const int32_t*                  sparse_num_blks,
    const int32_t*                  sparse_ready_chunks,
    const int32_t*                  sparse_ready_chunk_tail,
    const int32_t*                  sparse_published_blocks,
    int32_t*           __restrict__ sparse_task_cursor,
    int64_t*           __restrict__ v_buf
) {
    static_assert((MAX_M_REG & (MAX_M_REG - 1)) == 0, "MAX_M_REG must be power of 2");
    constexpr int BYTES_PER_CTA = 256;
    __shared__ alignas(128) uint8_t smem_w[STAGES][BATCH_K][BYTES_PER_CTA];
    __shared__ alignas(8) uint64_t mbar[STAGES];
    __shared__ int32_t smem_num_blocks;
    __shared__ int32_t smem_packed;
    __shared__ int32_t smem_h_block;
    __shared__ int32_t smem_num_k;
    __shared__ int32_t smem_e_id;
    __shared__ int32_t smem_valid_m;
    __shared__ uint16_t smem_idx[kSparseTileN];
    __shared__ uint16_t smem_val[kSparseTileN * MAX_M_REG];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
        fence_proxy_async_shared_cta();
        int32_t nb_raw;
        while ((nb_raw = ld_acquire_gpu_s32(sparse_num_blks)) == 0) {
            __nanosleep(64);
        }
        smem_num_blocks = (nb_raw & 0xFFFF) - 1;
    }
    __syncthreads();

    const int32_t num_blocks = smem_num_blocks;
    if (num_blocks <= 0) return;

    uint32_t total_batch_idx = 0;
    while (true) {
        if (tid == 0) {
            int32_t item = atomicAdd(sparse_task_cursor, 1);
            int32_t c_idx = item >> 4;
            smem_h_block = item & 15;
            int32_t packed = -1;
            while (true) {
                int32_t done_b = ld_acquire_gpu_s32(sparse_published_blocks) & 0xFFFF;
                int32_t c_tail = ld_acquire_gpu_s32(sparse_ready_chunk_tail);
                if (c_idx < c_tail) {
                    int32_t packed_plus1 = ld_acquire_gpu_s32(sparse_ready_chunks + c_idx);
                    if (packed_plus1 > 0) {
                        packed = packed_plus1 - 1;
                        break;
                    }
                } else if (done_b >= num_blocks) {
                    if (c_idx >= ld_acquire_gpu_s32(sparse_ready_chunk_tail)) {
                        packed = -1;
                        break;
                    }
                }
                __nanosleep(64);
            }
            smem_packed = packed;
        }
        __syncthreads();

        const int32_t packed = smem_packed;
        if (packed < 0) break;

        const int pb = packed >> 8;
        const int tile_idx = packed & 0xFF;
        const int h_block = smem_h_block;
        const int k_beg = tile_idx * kSparseTileN;
        if (tid == 0) {
            const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
            smem_num_k = (tile_idx < kNumSparseTiles)
                ? min(ld_relaxed_gpu_s32(sparse_act_cnt + static_cast<size_t>(pb) * kNumSparseTiles + tile_idx), kSparseTileN)
                : 0;
            smem_e_id = ld_relaxed_gpu_s32(meta + 0);
            smem_valid_m = min(max(ld_relaxed_gpu_s32(meta + 1), 0), MAX_M_REG);
        }
        __syncthreads();

        const int num_k = smem_num_k;
        const int valid_m = smem_valid_m;
        if (num_k <= 0 || valid_m <= 0) {
            __syncthreads();
            continue;
        }
        const int num_batches = (num_k + BATCH_K - 1) / BATCH_K;
        const int e_id = smem_e_id;
        const int32_t slot = __ldg(down_slot_map + e_id);
        const uint8_t* w_exp = (slot >= 0)
            ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
            : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));

        const int byte_off = h_block * BYTES_PER_CTA;
        const uint16_t* idx_row = sparse_act_idx + static_cast<size_t>(pb) * kIntermediate;
        const uint16_t* val_row = reinterpret_cast<const uint16_t*>(
            sparse_act_val + static_cast<size_t>(pb) * kIntermediate * kDecodeBlockM);
        if (tid < num_k) {
            smem_idx[tid] = ld_relaxed_gpu_u16(idx_row + k_beg + tid);
        }
        const int total_val_slots = num_k * MAX_M_REG;
        for (int s = tid; s < total_val_slots; s += 128) {
            const int lk = s / MAX_M_REG;
            const int m = s & (MAX_M_REG - 1);
            if (m < valid_m) {
                smem_val[s] = ld_relaxed_gpu_u16(val_row + static_cast<size_t>(k_beg + lk) * kDecodeBlockM + m);
            }
        }
        __syncthreads();
        const int nt = h_block * 4 + warp;

        auto issue_batch = [&](int b_idx, int stage) {
            int local_start = b_idx * BATCH_K;
            int b_cnt = min(BATCH_K, num_k - local_start);
            mbarrier_arrive_expect_tx(&mbar[stage], static_cast<uint32_t>(b_cnt * BYTES_PER_CTA));
            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk < b_cnt) {
                    uint32_t j = static_cast<uint32_t>(smem_idx[local_start + bk]);
                    cp_async_bulk_1d(&smem_w[stage][bk][0], w_exp + static_cast<size_t>(j) * 4096ull + byte_off,
                                     BYTES_PER_CTA, &mbar[stage]);
                }
            }
        };

        int prime = min(num_batches, STAGES);
        if (tid == 0) {
            for (int p = 0; p < prime; ++p) issue_batch(p, static_cast<int>((total_batch_idx + p) % STAGES));
        }

        float acc[MAX_M_REG][4];
        #pragma unroll
        for (int m = 0; m < MAX_M_REG; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }

        int last_grp = -1;
        float s_cached[4];

        for (int b = 0; b < num_batches; ++b) {
            uint32_t g_idx = total_batch_idx + static_cast<uint32_t>(b);
            int stage = static_cast<int>(g_idx % STAGES);
            uint32_t phase = (g_idx / STAGES) & 1u;
            mbarrier_wait_parity(&mbar[stage], phase);

            int local_start = b * BATCH_K;
            int b_cnt = min(BATCH_K, num_k - local_start);

            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk >= b_cnt) break;
                int ki_local = local_start + bk;
                uint32_t j = static_cast<uint32_t>(smem_idx[ki_local]);
                int grp = static_cast<int>(j >> 5);
                if (grp != last_grp) {
                    last_grp = grp;
                    decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, lane, s_cached);
                }

                const uint16_t packed_w = reinterpret_cast<const uint16_t*>(&smem_w[stage][bk][warp * 64])[lane];
                float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w & 0xFFu));
                float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w >> 8));
                float w0 = f01.x * s_cached[0];
                float w1 = f01.y * s_cached[1];
                float w2 = f23.x * s_cached[2];
                float w3 = f23.y * s_cached[3];

                const uint16_t* v_smem = smem_val + ki_local * MAX_M_REG;
                if constexpr (MAX_M_REG == 1) {
                    float a0 = __bfloat162float(__ushort_as_bfloat16(v_smem[0]));
                    acc[0][0] = fmaf(a0, w0, acc[0][0]);
                    acc[0][1] = fmaf(a0, w1, acc[0][1]);
                    acc[0][2] = fmaf(a0, w2, acc[0][2]);
                    acc[0][3] = fmaf(a0, w3, acc[0][3]);
                } else {
                    if (valid_m == 1) {
                        float a0 = __bfloat162float(__ushort_as_bfloat16(v_smem[0]));
                        acc[0][0] = fmaf(a0, w0, acc[0][0]);
                        acc[0][1] = fmaf(a0, w1, acc[0][1]);
                        acc[0][2] = fmaf(a0, w2, acc[0][2]);
                        acc[0][3] = fmaf(a0, w3, acc[0][3]);
                    } else {
                        for (int m = 0; m < valid_m; ++m) {
                            float am = __bfloat162float(__ushort_as_bfloat16(v_smem[m]));
                            acc[m][0] = fmaf(am, w0, acc[m][0]);
                            acc[m][1] = fmaf(am, w1, acc[m][1]);
                            acc[m][2] = fmaf(am, w2, acc[m][2]);
                            acc[m][3] = fmaf(am, w3, acc[m][3]);
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0 && b + STAGES < num_batches) {
                issue_batch(b + STAGES, stage);
            }
        }
        total_batch_idx += static_cast<uint32_t>(num_batches);

        const int h_tile_base = nt * 128 + lane;
        for (int m = 0; m < valid_m; ++m) {
            int64_t* dst = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden + h_tile_base;
            atomic_add_i64(dst + 0,  f32_to_q31_32(acc[m][0]));
            atomic_add_i64(dst + 32, f32_to_q31_32(acc[m][1]));
            atomic_add_i64(dst + 64, f32_to_q31_32(acc[m][2]));
            atomic_add_i64(dst + 96, f32_to_q31_32(acc[m][3]));
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2a (Decode/Verify): Per-(pb, m) post-expert RMSNorm (BF16) -> slot_out[tok, slot, 8192]
// Dequantizes Q31.32 int64 v_buf[pb, m, :] and zeroes v_buf, sparse_act_cnt[pb, 0..31], and sparse_tile_done[pb].
// ---------------------------------------------------------------------------
__global__ void ergo_decode_norm_scatter_kernel(
    int64_t*           __restrict__ v_buf,
    int32_t*           __restrict__ sparse_act_cnt,
    int32_t*           __restrict__ sparse_tile_done,
    const int32_t*                  sparse_meta,
    const int32_t*                  sparse_num_blks,
    const nv_bfloat16* __restrict__ post_norm_w,
    nv_bfloat16*       __restrict__ slot_out,
    int num_topk,
    float eps
) {
    const int pb = blockIdx.x;
    const int num_blocks = (ld_relaxed_gpu_s32(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int tid = threadIdx.x;
    const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
    const int e_id = ld_relaxed_gpu_s32(meta + 0);
    const int valid_m = min(max(ld_relaxed_gpu_s32(meta + 1), 0), kDecodeBlockM);
    const nv_bfloat16* w_ptr = post_norm_w + static_cast<size_t>(e_id) * kHidden;

    __shared__ float smem_sq[8];
    __shared__ float smem_inv_rms;

    for (int m = 0; m < valid_m; ++m) {
        const int packed_ts = ld_relaxed_gpu_s32(meta + 2 + m);
        const int tok = packed_ts >> 8;
        const int slot = packed_ts & 0xFF;

        int64_t* row = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden;
        float vals[32];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = (i * 256 + tid) * 4;
            longlong2 v01 = *reinterpret_cast<const longlong2*>(row + col);
            longlong2 v23 = *reinterpret_cast<const longlong2*>(row + col + 2);
            *reinterpret_cast<longlong2*>(row + col) = make_longlong2(0LL, 0LL);
            *reinterpret_cast<longlong2*>(row + col + 2) = make_longlong2(0LL, 0LL);
            float f0 = q31_32_to_f32(v01.x);
            float f1 = q31_32_to_f32(v01.y);
            float f2 = q31_32_to_f32(v23.x);
            float f3 = q31_32_to_f32(v23.y);
            float2 a = __bfloat1622float2(__float22bfloat162_rn(make_float2(f0, f1)));
            float2 b = __bfloat1622float2(__float22bfloat162_rn(make_float2(f2, f3)));
            vals[i * 4 + 0] = a.x; vals[i * 4 + 1] = a.y;
            vals[i * 4 + 2] = b.x; vals[i * 4 + 3] = b.y;
            local_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, local_sq))));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        if ((tid & 31) == 0) smem_sq[tid >> 5] = local_sq;
        __syncthreads();
        float total_sq = (tid < 8) ? smem_sq[tid] : 0.0f;
        if (tid < 32) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) total_sq += __shfl_down_sync(0xffffffffu, total_sq, off);
            if (tid == 0) smem_inv_rms = rsqrtf(total_sq / static_cast<float>(kHidden) + eps);
        }
        __syncthreads();
        const float inv_rms = smem_inv_rms;

        nv_bfloat16* dst = slot_out + (static_cast<size_t>(tok) * num_topk + slot) * kHidden;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = (i * 256 + tid) * 4;
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(w_ptr + col));
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.y));
            uint2 out4;
            *reinterpret_cast<nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(
                make_float2(vals[i * 4 + 0] * inv_rms * w01.x, vals[i * 4 + 1] * inv_rms * w01.y));
            *reinterpret_cast<nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(
                make_float2(vals[i * 4 + 2] * inv_rms * w23.x, vals[i * 4 + 3] * inv_rms * w23.y));
            *reinterpret_cast<uint2*>(dst + col) = out4;
        }
    }
    if (tid < kNumSparseTiles) {
        sparse_act_cnt[static_cast<size_t>(pb) * kNumSparseTiles + tid] = 0;
    }
    if (tid == 0 && sparse_tile_done != nullptr) {
        sparse_tile_done[pb] = 0;
    }
}

__global__ void ergo_slot_reduce_kernel(
    const nv_bfloat16* __restrict__ slot_out,
    const int64_t*     __restrict__ topk_idx,
    const float*       __restrict__ topk_weights,
    const nv_bfloat16* __restrict__ shared_out,
    nv_bfloat16*       __restrict__ y_out,
    int num_topk,
    int32_t*           __restrict__ sparse_ready_chunks,
    int32_t*           __restrict__ sparse_ready_chunk_tail,
    int32_t*           __restrict__ sparse_published_blocks,
    int32_t*           __restrict__ sparse_task_cursor,
    int32_t*           __restrict__ sparse_num_blocks
) {
    const int tok = blockIdx.x;
    const int col = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (sparse_ready_chunks != nullptr) {
            const int c_tail = *sparse_ready_chunk_tail;
            for (int i = threadIdx.x; i < c_tail; i += blockDim.x) {
                sparse_ready_chunks[i] = 0;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                *sparse_ready_chunk_tail = 0;
                *sparse_published_blocks = 0;
                *sparse_task_cursor = 0;
            }
        }
        if (threadIdx.x == 0 && sparse_num_blocks != nullptr) {
            *sparse_num_blocks = 0;
        }
    }
    if (col >= kHidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t* tk_row = topk_idx + static_cast<size_t>(tok) * num_topk;
    const float* tw_row = topk_weights + static_cast<size_t>(tok) * num_topk;
    for (int k = 0; k < num_topk; ++k) {
        if (__ldg(tk_row + k) >= 0) {
            const float wt = __ldg(tw_row + k);
            const nv_bfloat16* src = slot_out + (static_cast<size_t>(tok) * num_topk + k) * kHidden + col;
            uint2 v4 = __ldg(reinterpret_cast<const uint2*>(src));
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.y));
            s0 = fmaf(f01.x, wt, s0); s1 = fmaf(f01.y, wt, s1);
            s2 = fmaf(f23.x, wt, s2); s3 = fmaf(f23.y, wt, s3);
        }
    }
    if (shared_out != nullptr) {
        uint2 sv4 = __ldg(reinterpret_cast<const uint2*>(shared_out + static_cast<size_t>(tok) * kHidden + col));
        float2 sf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.x));
        float2 sf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.y));
        s0 += sf01.x; s1 += sf01.y; s2 += sf23.x; s3 += sf23.y;
    }
    uint2 o4;
    *reinterpret_cast<nv_bfloat162*>(&o4.x) = __float22bfloat162_rn(make_float2(s0, s1));
    *reinterpret_cast<nv_bfloat162*>(&o4.y) = __float22bfloat162_rn(make_float2(s2, s3));
    *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(tok) * kHidden + col) = o4;
}

// ---------------------------------------------------------------------------
// Kernel 3 (Prefill T > 32): Single-read cp.async + BF16 Tensor Core (m16n8k16) neuron-major down_proj.
// Streams each expert weight once per block across all valid_m tokens (no per-16-row C2C re-reads),
// skips the dead-neuron scan when valid_m >= 24,
// and computes the GEMM via warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(dst_addr), "l"(gmem_src) : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(dst_addr), "l"(gmem_src) : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int STAGES, int M_CAP, int N_CTA, int WARPS_M, int WARPS_N>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, (WARPS_M * WARPS_N <= 8) ? 2 : 1)
void ergo_prefill_down_tc_kernel(
    const uint8_t*     __restrict__ w_hbm,
    const uint8_t*     __restrict__ w_host,
    const int32_t*     __restrict__ down_slot_map,
    const uint8_t*     __restrict__ s_base,
    const uint8_t*     __restrict__ s_delta,
    const nv_bfloat16* __restrict__ dense_act_val,
    const int32_t*     __restrict__ sparse_meta,
    const int32_t*     __restrict__ sparse_num_blks,
    nv_bfloat16*       __restrict__ slot_out,
    float*             __restrict__ sum_sq_buf,
    int block_m,
    int num_topk
) {
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int N_TILES_CTA = N_CTA / 128;
    constexpr int BYTES_PER_CTA = N_CTA / 2;
    constexpr int VEC16_PER_ROW = BYTES_PER_CTA / 16;
    constexpr int K_STEP = 16;
    constexpr int M_TILES_PER_WARP = (M_CAP / 16) / WARPS_M;
    constexpr int N_TILES_PER_WARP = (N_CTA / 8) / WARPS_N;
    static_assert(M_CAP % (WARPS_M * 16) == 0, "M_CAP must divide evenly across WARPS_M * 16");
    static_assert(N_CTA % (WARPS_N * 16) == 0, "N_CTA must divide evenly across WARPS_N * 16");

    const int pb = blockIdx.z;
    const int num_blocks = (__ldg(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
    const int valid_m = __ldg(meta + 1);
    if (valid_m <= 0) return;

    __shared__ alignas(128) uint8_t smem_w[STAGES][K_STEP][BYTES_PER_CTA];
    __shared__ alignas(128) nv_bfloat16 smem_A[STAGES][M_CAP][K_STEP];
    __shared__ alignas(128) nv_bfloat16 smem_B[N_CTA][K_STEP];
    __shared__ uint16_t smem_active_k[kIntermediate];
    __shared__ int smem_num_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    const int h_block = blockIdx.x;

    const int e_id = __ldg(meta + 0);
    const int32_t slot = __ldg(down_slot_map + e_id);
    const uint8_t* w_exp = (slot >= 0)
        ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
        : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));
    const int byte_off = h_block * BYTES_PER_CTA;

    for (int m_pass_beg = 0; m_pass_beg < valid_m; m_pass_beg += M_CAP) {
        const int pass_m = min(M_CAP, valid_m - m_pass_beg);
        const nv_bfloat16* act_base =
            dense_act_val + static_cast<size_t>(pb * block_m + m_pass_beg) * kIntermediate;
        const bool dense_mode = (pass_m >= 24);

        int num_k = kIntermediate;
        if (!dense_mode) {
            if (tid == 0) smem_num_active = 0;
            __syncthreads();
            for (int j_base = 0; j_base < kIntermediate; j_base += NUM_THREADS) {
                int j = j_base + tid;
                bool act = false;
                if (j < kIntermediate) {
                    for (int m = 0; m < pass_m; ++m) {
                        uint16_t bits = __bfloat16_as_ushort(
                            __ldg(act_base + static_cast<size_t>(m) * kIntermediate + j));
                        if ((bits & 0x7FFFu) != 0u) {
                            act = true;
                            break;
                        }
                    }
                }
                uint32_t mask = __ballot_sync(0xffffffffu, act);
                if (mask != 0u) {
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&smem_num_active, __popc(mask));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (act) {
                        int pos = base + __popc(mask & ((1u << lane) - 1u));
                        smem_active_k[pos] = static_cast<uint16_t>(j);
                    }
                }
            }
            __syncthreads();
            num_k = smem_num_active;
        } else if (pass_m < M_CAP) {
            // Pre-zero unused padded M rows across all pipeline stages once per pass.
            for (int s = 0; s < STAGES; ++s) {
                for (int idx = tid; idx < M_CAP * 2; idx += NUM_THREADS) {
                    int m = idx >> 1;
                    if (m >= pass_m) {
                        int half = idx & 1;
                        *reinterpret_cast<uint4*>(&smem_A[s][m][half * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();
        }

        const int num_batches = (num_k + K_STEP - 1) / K_STEP;
        auto issue_batch = [&](int b_idx, int stage) {
            if (b_idx < num_batches) {
                int k_start = b_idx * K_STEP;
                int b_cnt = min(K_STEP, num_k - k_start);
                constexpr int TOTAL_VEC = K_STEP * VEC16_PER_ROW;
                #pragma unroll
                for (int idx = tid; idx < TOTAL_VEC; idx += NUM_THREADS) {
                    int bk = idx / VEC16_PER_ROW;
                    int col16 = (idx % VEC16_PER_ROW) * 16;
                    if (bk < b_cnt) {
                        uint32_t j = dense_mode ? static_cast<uint32_t>(k_start + bk)
                                                : static_cast<uint32_t>(smem_active_k[k_start + bk]);
                        cp_async_cg_16(&smem_w[stage][bk][col16],
                                       w_exp + static_cast<size_t>(j) * 4096ull + byte_off + col16);
                    }
                }
                if (dense_mode) {
                    #pragma unroll
                    for (int idx = tid; idx < M_CAP * 2; idx += NUM_THREADS) {
                        int m = idx >> 1;
                        if (m < pass_m) {
                            int half = idx & 1;
                            int swiz_half = half ^ ((m >> 2) & 1);
                            cp_async_ca_16(
                                &smem_A[stage][m][swiz_half * 8],
                                act_base + static_cast<size_t>(m) * kIntermediate + k_start + half * 8);
                        }
                    }
                }
            }
            cp_async_commit();
        };

        #pragma unroll
        for (int p = 0; p < STAGES; ++p) {
            issue_batch(p, p);
        }

        float acc[M_TILES_PER_WARP][N_TILES_PER_WARP][4];
        #pragma unroll
        for (int mi = 0; mi < M_TILES_PER_WARP; ++mi) {
            #pragma unroll
            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                acc[mi][nj][0] = 0.0f;
                acc[mi][nj][1] = 0.0f;
                acc[mi][nj][2] = 0.0f;
                acc[mi][nj][3] = 0.0f;
            }
        }

        constexpr int TOTAL_W_ITEMS = N_TILES_CTA * 32 * 4;
        int cached_grp = -1;
        float cached_s[4];

        for (int b = 0; b < num_batches; ++b) {
            int stage = b % STAGES;
            cp_async_wait_group<STAGES - 1>();
            __syncthreads();

            const int k_base = b * K_STEP;
            const int b_cnt = min(K_STEP, num_k - k_base);

            // 1. In sparse mode only, gather active neurons into smem_A[stage].
            if (!dense_mode) {
                for (int idx = tid; idx < M_CAP * K_STEP; idx += NUM_THREADS) {
                    int m = idx >> 4;
                    int bk = idx & 15;
                    int half = bk >> 3;
                    int off = bk & 7;
                    int swiz_col = ((half ^ ((m >> 2) & 1)) << 3) | off;
                    nv_bfloat16 val = __float2bfloat16(0.0f);
                    if (m < pass_m && bk < b_cnt) {
                        uint32_t j = smem_active_k[k_base + bk];
                        val = __ldg(act_base + static_cast<size_t>(m) * kIntermediate + j);
                    }
                    smem_A[stage][m][swiz_col] = val;
                }
            }

            // 2. Dequantize smem_w[stage][16][BYTES_PER_CTA] into swizzled smem_B[N_CTA][16].
            for (int idx = tid; idx < TOTAL_W_ITEMS; idx += NUM_THREADS) {
                int bk_grp = idx & 3;
                int tmp = idx >> 2;
                int w_lane = tmp & 31;
                int nt_local = tmp >> 5;
                int nt = h_block * N_TILES_CTA + nt_local;
                int bk0 = bk_grp * 4;
                int half = bk0 >> 3;
                int off_base = bk0 & 7;
                int n0 = nt_local * 128 + w_lane;
                int swiz_col = ((half ^ ((n0 >> 2) & 1)) << 3) | off_base;

                float s_c[4];
                int last_grp = -1;
                if (dense_mode) {
                    int grp = k_base >> 5;
                    if constexpr (TOTAL_W_ITEMS <= NUM_THREADS) {
                        if (grp != cached_grp) {
                            cached_grp = grp;
                            decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, w_lane, cached_s);
                        }
                        s_c[0] = cached_s[0]; s_c[1] = cached_s[1]; s_c[2] = cached_s[2]; s_c[3] = cached_s[3];
                    } else {
                        decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, w_lane, s_c);
                    }
                    last_grp = grp;
                }

                nv_bfloat16 w_vals[4][4];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    int bk = bk0 + bi;
                    if (bk < b_cnt) {
                        if (!dense_mode) {
                            int grp = static_cast<int>(smem_active_k[k_base + bk] >> 5);
                            if (grp != last_grp) {
                                last_grp = grp;
                                decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, w_lane, s_c);
                            }
                        }
                        const uint16_t packed = reinterpret_cast<const uint16_t*>(
                            &smem_w[stage][bk][nt_local * 64])[w_lane];
                        float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed & 0xFFu));
                        float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed >> 8));
                        w_vals[0][bi] = __float2bfloat16_rn(f01.x * s_c[0]);
                        w_vals[1][bi] = __float2bfloat16_rn(f01.y * s_c[1]);
                        w_vals[2][bi] = __float2bfloat16_rn(f23.x * s_c[2]);
                        w_vals[3][bi] = __float2bfloat16_rn(f23.y * s_c[3]);
                    } else {
                        nv_bfloat16 z = __float2bfloat16(0.0f);
                        w_vals[0][bi] = z;
                        w_vals[1][bi] = z;
                        w_vals[2][bi] = z;
                        w_vals[3][bi] = z;
                    }
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    nv_bfloat16* dst = &smem_B[n0 + c * 32][swiz_col];
                    *reinterpret_cast<nv_bfloat162*>(dst + 0) = __halves2bfloat162(w_vals[c][0], w_vals[c][1]);
                    *reinterpret_cast<nv_bfloat162*>(dst + 2) = __halves2bfloat162(w_vals[c][2], w_vals[c][3]);
                }
            }

            // Ensure smem_B is ready before MMA.
            __syncthreads();

            // 3. Warp-level BF16 Tensor Core MMA reading smem_A[stage] and smem_B.
            #pragma unroll
            for (int mi = 0; mi < M_TILES_PER_WARP; ++mi) {
                int m_tile_base = wm * (M_TILES_PER_WARP * 16) + mi * 16;
                if (m_tile_base >= pass_m) break;
                int a_row = m_tile_base + (lane & 15);
                int a_half = (lane >> 4) ^ ((a_row >> 2) & 1);
                uint32_t a[4];
                ldmatrix_x4(a, &smem_A[stage][a_row][a_half * 8]);

                #pragma unroll
                for (int np = 0; np < N_TILES_PER_WARP / 2; ++np) {
                    int n_tile_base = wn * (N_TILES_PER_WARP * 8) + np * 16;
                    int b_row = n_tile_base + ((lane >> 4) * 8) + (lane & 7);
                    int b_half = ((lane >> 3) & 1) ^ ((b_row >> 2) & 1);
                    uint32_t b_frag[4];
                    ldmatrix_x4(b_frag, &smem_B[b_row][b_half * 8]);

                    mma_m16n8k16_bf16(acc[mi][np * 2 + 0], a, &b_frag[0]);
                    mma_m16n8k16_bf16(acc[mi][np * 2 + 1], a, &b_frag[2]);
                }
            }
            // Wait until all warps finish reading smem_A[stage] and smem_B, then refill stage.
            __syncthreads();
            issue_batch(b + STAGES, stage);
        }
        cp_async_wait_group<0>();
        __syncthreads();

        // 4. Store rounded BF16 slot_out and accumulate per-slot sum_sq_buf.
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int h_cta_base = h_block * N_CTA + wn * (N_TILES_PER_WARP * 8);

        #pragma unroll
        for (int mi = 0; mi < M_TILES_PER_WARP; ++mi) {
            const int r0 = wm * (M_TILES_PER_WARP * 16) + mi * 16 + group_id;
            const int r1 = r0 + 8;

            float sq0 = 0.0f;
            int tok0 = 0, tk_slot0 = 0;
            if (r0 < pass_m) {
                const int packed_ts = __ldg(meta + 2 + m_pass_beg + r0);
                tok0 = packed_ts >> 8;
                tk_slot0 = packed_ts & 0xFF;
                nv_bfloat16* dst_row =
                    slot_out + (static_cast<size_t>(tok0) * num_topk + tk_slot0) * kHidden + h_cta_base;
                #pragma unroll
                for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                    nv_bfloat16 b0 = __float2bfloat16_rn(acc[mi][nj][0]);
                    nv_bfloat16 b1 = __float2bfloat16_rn(acc[mi][nj][1]);
                    *reinterpret_cast<nv_bfloat162*>(dst_row + nj * 8 + tid_in_grp * 2) = __halves2bfloat162(b0, b1);
                    float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
                    sq0 = fmaf(f0, f0, fmaf(f1, f1, sq0));
                }
            }
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
            if (r0 < pass_m && tid_in_grp == 0) {
                atomicAdd(sum_sq_buf + tok0 * num_topk + tk_slot0, sq0);
            }

            float sq1 = 0.0f;
            int tok1 = 0, tk_slot1 = 0;
            if (r1 < pass_m) {
                const int packed_ts = __ldg(meta + 2 + m_pass_beg + r1);
                tok1 = packed_ts >> 8;
                tk_slot1 = packed_ts & 0xFF;
                nv_bfloat16* dst_row =
                    slot_out + (static_cast<size_t>(tok1) * num_topk + tk_slot1) * kHidden + h_cta_base;
                #pragma unroll
                for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                    nv_bfloat16 b2 = __float2bfloat16_rn(acc[mi][nj][2]);
                    nv_bfloat16 b3 = __float2bfloat16_rn(acc[mi][nj][3]);
                    *reinterpret_cast<nv_bfloat162*>(dst_row + nj * 8 + tid_in_grp * 2) = __halves2bfloat162(b2, b3);
                    float f2 = __bfloat162float(b2), f3 = __bfloat162float(b3);
                    sq1 = fmaf(f2, f2, fmaf(f3, f3, sq1));
                }
            }
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
            if (r1 < pass_m && tid_in_grp == 0) {
                atomicAdd(sum_sq_buf + tok1 * num_topk + tk_slot1, sq1);
            }
        }
    }
}

// Kernel 3b (Prefill T >= 2048, block_m > 64): Persistent N_CTA=512 (256B C2C burst)
// double-buffered K_CHUNK=128 (32 KiB) Tensor Core kernel.
// Streams each expert weight once over C2C in 256B bursts into 64 KiB double-buffered SMEM,
// dequantizes each 128-neuron chunk once into 128 KiB SMEM for reuse across 64-row M-slices,
// overlaps C2C weight streaming with Tensor Core compute, accumulates partial FP32 in per-CTA
// v_buf (self-zeroed on the final chunk), and handles valid_m <= 64 purely in registers.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(512, 1)
void ergo_prefill_down_tc_persistent_kernel(
    const uint8_t*     __restrict__ w_hbm,
    const uint8_t*     __restrict__ w_host,
    const int32_t*     __restrict__ down_slot_map,
    const uint8_t*     __restrict__ s_base,
    const uint8_t*     __restrict__ s_delta,
    const nv_bfloat16* __restrict__ dense_act_val,
    const int32_t*     __restrict__ sparse_meta,
    const int32_t*     __restrict__ sparse_num_blks,
    float*             __restrict__ v_buf,
    nv_bfloat16*       __restrict__ slot_out,
    float*             __restrict__ sum_sq_buf,
    int block_m,
    int num_topk
) {
    constexpr int NUM_THREADS = 512;
    constexpr int WARPS_N = 4;
    constexpr int N_CTA = 512;
    constexpr int N_TILES_CTA = 4;
    constexpr int BYTES_PER_CTA = 256;
    constexpr int VEC16_PER_ROW = 16;
    constexpr int K_CHUNK = 128;
    constexpr int NUM_CHUNKS = kIntermediate / K_CHUNK; // 32
    constexpr int K_STEP = 16;
    constexpr int K_STEPS_PER_CHUNK = K_CHUNK / K_STEP; // 8
    constexpr int M_SLICE = 64;
    constexpr int N_TILES_PER_WARP = 16; // 128 cols / 8

    const int num_blocks = (__ldg(sparse_num_blks) & 0xFFFF) - 1;
    if (num_blocks <= 0) return;

    extern __shared__ uint8_t smem_raw[];
    uint8_t (*smem_w)[K_CHUNK][BYTES_PER_CTA] =
        reinterpret_cast<uint8_t (*)[K_CHUNK][BYTES_PER_CTA]>(smem_raw);
    nv_bfloat16 (*smem_A)[M_SLICE][K_STEP] =
        reinterpret_cast<nv_bfloat16 (*)[M_SLICE][K_STEP]>(smem_raw + 2 * K_CHUNK * BYTES_PER_CTA);
    nv_bfloat16 (*smem_B)[N_CTA][K_STEP] =
        reinterpret_cast<nv_bfloat16 (*)[N_CTA][K_STEP]>(
            smem_raw + 2 * K_CHUNK * BYTES_PER_CTA + K_STEPS_PER_CHUNK * M_SLICE * K_STEP * sizeof(nv_bfloat16));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int cta_id = blockIdx.x;

    // Per-CTA scratch slice in v_buf: [256 rows, 512 cols] FP32 = 512 KiB (80 MiB total across 160 SMs, L2-resident).
    float* cta_vbuf = v_buf + static_cast<size_t>(cta_id) * (256ull * N_CTA);

    // Precompute per-thread dequant mapping (512 items mapped 1:1 to 512 threads).
    const int dq_bk_grp = tid & 3;
    const int dq_tmp = tid >> 2;
    const int dq_w_lane = dq_tmp & 31;
    const int dq_nt_local = dq_tmp >> 5;
    const int dq_bk0 = dq_bk_grp * 4;
    const int dq_half = dq_bk0 >> 3;
    const int dq_off_base = dq_bk0 & 7;
    const int dq_n0 = dq_nt_local * 128 + dq_w_lane;
    const int dq_swiz_col = ((dq_half ^ ((dq_n0 >> 2) & 1)) << 3) | dq_off_base;

    const int total_items = num_blocks * 16;
    for (int item = cta_id; item < total_items; item += gridDim.x) {
        const int pb = item >> 4;
        const int h_block = item & 15;

        const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
        const int valid_m = __ldg(meta + 1);
        if (valid_m <= 0) continue;

        const int e_id = __ldg(meta + 0);
        const int32_t slot = __ldg(down_slot_map + e_id);
        const uint8_t* w_exp = (slot >= 0)
            ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
            : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));
        const int byte_off = h_block * BYTES_PER_CTA;
        const int dq_nt = h_block * N_TILES_CTA + dq_nt_local;
        const nv_bfloat16* act_block_base =
            dense_act_val + static_cast<size_t>(pb * block_m) * kIntermediate;
        const int h_cta_base = h_block * N_CTA + wn * (N_TILES_PER_WARP * 8);
        const int num_slices = (valid_m + M_SLICE - 1) / M_SLICE;

        auto issue_w_chunk = [&](int kc, int w_stage) {
            const int k_chunk_base = kc * K_CHUNK;
            constexpr int TOTAL_VEC = K_CHUNK * VEC16_PER_ROW; // 2048 -> 4 per thread
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VEC; idx += NUM_THREADS) {
                int j_local = idx >> 4;
                int col16 = (idx & 15) * 16;
                cp_async_cg_16(
                    &smem_w[w_stage][j_local][col16],
                    w_exp + static_cast<size_t>(k_chunk_base + j_local) * 4096ull + byte_off + col16);
            }
            cp_async_commit();
        };

        // Prime chunk 0 into smem_w[0].
        issue_w_chunk(0, 0);

        float acc[N_TILES_PER_WARP][4];
        if (num_slices == 1) {
            #pragma unroll
            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                acc[nj][0] = 0.0f; acc[nj][1] = 0.0f;
                acc[nj][2] = 0.0f; acc[nj][3] = 0.0f;
            }
        }

        for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
            const int w_stage = kc & 1;
            cp_async_wait_group<0>();
            __syncthreads();

            // Immediately start streaming next 32 KiB C2C chunk into the alternate buffer while computing.
            if (kc + 1 < NUM_CHUNKS) {
                issue_w_chunk(kc + 1, (kc + 1) & 1);
            }

            const int k_chunk_base = kc * K_CHUNK;

            // Dequantize the 128x512 FP4 chunk once into smem_B[8][512][16] for reuse across M-slices.
            int cached_grp = -1;
            float s_c[4];
            #pragma unroll
            for (int ks = 0; ks < K_STEPS_PER_CHUNK; ++ks) {
                const int k_local = ks * K_STEP;
                const int k_global = k_chunk_base + k_local;
                const int grp = k_global >> 5;
                if (grp != cached_grp) {
                    cached_grp = grp;
                    decode_scales_4bit_lane(s_base, s_delta, e_id, grp, dq_nt, dq_w_lane, s_c);
                }
                nv_bfloat16 w_vals[4][4];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint16_t packed = reinterpret_cast<const uint16_t*>(
                        &smem_w[w_stage][k_local + dq_bk0 + bi][dq_nt_local * 64])[dq_w_lane];
                    float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed & 0xFFu));
                    float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed >> 8));
                    w_vals[0][bi] = __float2bfloat16_rn(f01.x * s_c[0]);
                    w_vals[1][bi] = __float2bfloat16_rn(f01.y * s_c[1]);
                    w_vals[2][bi] = __float2bfloat16_rn(f23.x * s_c[2]);
                    w_vals[3][bi] = __float2bfloat16_rn(f23.y * s_c[3]);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    nv_bfloat16* dst = &smem_B[ks][dq_n0 + c * 32][dq_swiz_col];
                    *reinterpret_cast<nv_bfloat162*>(dst + 0) = __halves2bfloat162(w_vals[c][0], w_vals[c][1]);
                    *reinterpret_cast<nv_bfloat162*>(dst + 2) = __halves2bfloat162(w_vals[c][2], w_vals[c][3]);
                }
            }

            for (int ms = 0; ms < num_slices; ++ms) {
                const int m_beg = ms * M_SLICE;
                const int slice_m = min(M_SLICE, valid_m - m_beg);
                const nv_bfloat16* act_base = act_block_base + static_cast<size_t>(m_beg) * kIntermediate;
                const int r0_local = wm * 16 + group_id;
                const int r1_local = r0_local + 8;

                if (num_slices > 1) {
                    if (kc == 0) {
                        #pragma unroll
                        for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                            acc[nj][0] = 0.0f; acc[nj][1] = 0.0f;
                            acc[nj][2] = 0.0f; acc[nj][3] = 0.0f;
                        }
                    } else {
                        const int n_warp_off = wn * (N_TILES_PER_WARP * 8) + tid_in_grp * 2;
                        const float2 z2 = make_float2(0.0f, 0.0f);
                        if (r0_local < slice_m) {
                            float* p0 = cta_vbuf + static_cast<size_t>(m_beg + r0_local) * N_CTA + n_warp_off;
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                                float2 v = *reinterpret_cast<const float2*>(p0 + nj * 8);
                                acc[nj][0] = v.x; acc[nj][1] = v.y;
                                if (kc == NUM_CHUNKS - 1) *reinterpret_cast<float2*>(p0 + nj * 8) = z2;
                            }
                        } else {
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) { acc[nj][0] = 0.0f; acc[nj][1] = 0.0f; }
                        }
                        if (r1_local < slice_m) {
                            float* p1 = cta_vbuf + static_cast<size_t>(m_beg + r1_local) * N_CTA + n_warp_off;
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                                float2 v = *reinterpret_cast<const float2*>(p1 + nj * 8);
                                acc[nj][2] = v.x; acc[nj][3] = v.y;
                                if (kc == NUM_CHUNKS - 1) *reinterpret_cast<float2*>(p1 + nj * 8) = z2;
                            }
                        } else {
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) { acc[nj][2] = 0.0f; acc[nj][3] = 0.0f; }
                        }
                    }
                }

                // Load 64x128 BF16 activation slice (16 KiB) in 2 coalesced 256B loads per thread.
                #pragma unroll
                for (int row_iter = 0; row_iter < 2; ++row_iter) {
                    int m = row_iter * 32 + warp * 2 + (lane >> 4);
                    int col16 = lane & 15;
                    int ks_dst = col16 >> 1;
                    int half = col16 & 1;
                    int swiz_half = half ^ ((m >> 2) & 1);
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < slice_m) {
                        v = __ldg(reinterpret_cast<const uint4*>(
                            act_base + static_cast<size_t>(m) * kIntermediate + k_chunk_base + col16 * 8));
                    }
                    *reinterpret_cast<uint4*>(&smem_A[ks_dst][m][swiz_half * 8]) = v;
                }

                __syncthreads();

                // Barrier-free 8-step Tensor Core MMA over the 128-neuron chunk.
                if (wm * 16 < slice_m) {
                    int a_row = wm * 16 + (lane & 15);
                    int a_half = (lane >> 4) ^ ((a_row >> 2) & 1);
                    #pragma unroll
                    for (int ks = 0; ks < K_STEPS_PER_CHUNK; ++ks) {
                        uint32_t a[4];
                        ldmatrix_x4(a, &smem_A[ks][a_row][a_half * 8]);

                        #pragma unroll
                        for (int np = 0; np < N_TILES_PER_WARP / 2; ++np) {
                            int n_tile_base = wn * (N_TILES_PER_WARP * 8) + np * 16;
                            int b_row = n_tile_base + ((lane >> 4) * 8) + (lane & 7);
                            int b_half = ((lane >> 3) & 1) ^ ((b_row >> 2) & 1);
                            uint32_t b_frag[4];
                            ldmatrix_x4(b_frag, &smem_B[ks][b_row][b_half * 8]);

                            mma_m16n8k16_bf16(acc[np * 2 + 0], a, &b_frag[0]);
                            mma_m16n8k16_bf16(acc[np * 2 + 1], a, &b_frag[2]);
                        }
                    }
                }
                __syncthreads();

                if (kc < NUM_CHUNKS - 1) {
                    if (num_slices > 1) {
                        const int n_warp_off = wn * (N_TILES_PER_WARP * 8) + tid_in_grp * 2;
                        if (r0_local < slice_m) {
                            float* p0 = cta_vbuf + static_cast<size_t>(m_beg + r0_local) * N_CTA + n_warp_off;
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                                *reinterpret_cast<float2*>(p0 + nj * 8) = make_float2(acc[nj][0], acc[nj][1]);
                            }
                        }
                        if (r1_local < slice_m) {
                            float* p1 = cta_vbuf + static_cast<size_t>(m_beg + r1_local) * N_CTA + n_warp_off;
                            #pragma unroll
                            for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                                *reinterpret_cast<float2*>(p1 + nj * 8) = make_float2(acc[nj][2], acc[nj][3]);
                            }
                        }
                    }
                } else {
                    // Final chunk: write rounded BF16 slot_out and accumulate sum_sq_buf.
                    float sq0 = 0.0f;
                    int tok0 = 0, tk_slot0 = 0;
                    if (r0_local < slice_m) {
                        const int packed_ts = __ldg(meta + 2 + m_beg + r0_local);
                        tok0 = packed_ts >> 8;
                        tk_slot0 = packed_ts & 0xFF;
                        nv_bfloat16* dst_row =
                            slot_out + (static_cast<size_t>(tok0) * num_topk + tk_slot0) * kHidden + h_cta_base;
                        #pragma unroll
                        for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                            nv_bfloat16 b0 = __float2bfloat16_rn(acc[nj][0]);
                            nv_bfloat16 b1 = __float2bfloat16_rn(acc[nj][1]);
                            *reinterpret_cast<nv_bfloat162*>(dst_row + nj * 8 + tid_in_grp * 2) =
                                __halves2bfloat162(b0, b1);
                            float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
                            sq0 = fmaf(f0, f0, fmaf(f1, f1, sq0));
                        }
                    }
                    sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
                    sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
                    if (r0_local < slice_m && tid_in_grp == 0) {
                        atomicAdd(sum_sq_buf + tok0 * num_topk + tk_slot0, sq0);
                    }

                    float sq1 = 0.0f;
                    int tok1 = 0, tk_slot1 = 0;
                    if (r1_local < slice_m) {
                        const int packed_ts = __ldg(meta + 2 + m_beg + r1_local);
                        tok1 = packed_ts >> 8;
                        tk_slot1 = packed_ts & 0xFF;
                        nv_bfloat16* dst_row =
                            slot_out + (static_cast<size_t>(tok1) * num_topk + tk_slot1) * kHidden + h_cta_base;
                        #pragma unroll
                        for (int nj = 0; nj < N_TILES_PER_WARP; ++nj) {
                            nv_bfloat16 b2 = __float2bfloat16_rn(acc[nj][2]);
                            nv_bfloat16 b3 = __float2bfloat16_rn(acc[nj][3]);
                            *reinterpret_cast<nv_bfloat162*>(dst_row + nj * 8 + tid_in_grp * 2) =
                                __halves2bfloat162(b2, b3);
                            float f2 = __bfloat162float(b2), f3 = __bfloat162float(b3);
                            sq1 = fmaf(f2, f2, fmaf(f3, f3, sq1));
                        }
                    }
                    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
                    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
                    if (r1_local < slice_m && tid_in_grp == 0) {
                        atomicAdd(sum_sq_buf + tok1 * num_topk + tk_slot1, sq1);
                    }
                }
            }
            // Ensure all warps finished reading smem_w[w_stage] before the next iteration refills it.
            __syncthreads();
        }
    }
}

__global__ void ergo_prefill_norm_reduce_kernel(
    const nv_bfloat16* __restrict__ slot_out,
    float*             __restrict__ sum_sq_buf,
    const int64_t*     __restrict__ topk_idx,
    const float*       __restrict__ topk_weights,
    const nv_bfloat16* __restrict__ post_norm_w,
    const nv_bfloat16* __restrict__ shared_out,
    nv_bfloat16*       __restrict__ y_out,
    int32_t*           __restrict__ sparse_num_blocks,
    int num_topk,
    float eps
) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && sparse_num_blocks != nullptr) {
        *sparse_num_blocks = 0;
    }
    const int tok = blockIdx.x;
    const int col = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (col >= kHidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t* tk_row = topk_idx + static_cast<size_t>(tok) * num_topk;
    const float* tw_row = topk_weights + static_cast<size_t>(tok) * num_topk;
    for (int k = 0; k < num_topk; ++k) {
        int64_t e_id = __ldg(tk_row + k);
        if (e_id >= 0) {
            float sq = __ldg(sum_sq_buf + tok * num_topk + k);
            float inv_rms = rsqrtf(sq / static_cast<float>(kHidden) + eps);
            float wt = __ldg(tw_row + k);
            uint2 v4 = __ldg(reinterpret_cast<const uint2*>(
                slot_out + (static_cast<size_t>(tok) * num_topk + k) * kHidden + col));
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(
                post_norm_w + static_cast<size_t>(e_id) * kHidden + col));
            float2 vf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.x));
            float2 vf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.y));
            float2 wf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.x));
            float2 wf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.y));
            float2 n01 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vf01.x * inv_rms * wf01.x, vf01.y * inv_rms * wf01.y)));
            float2 n23 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vf23.x * inv_rms * wf23.x, vf23.y * inv_rms * wf23.y)));
            s0 = fmaf(n01.x, wt, s0); s1 = fmaf(n01.y, wt, s1);
            s2 = fmaf(n23.x, wt, s2); s3 = fmaf(n23.y, wt, s3);
        }
    }
    if (shared_out != nullptr) {
        uint2 sv4 = __ldg(reinterpret_cast<const uint2*>(shared_out + static_cast<size_t>(tok) * kHidden + col));
        float2 sf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.x));
        float2 sf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.y));
        s0 += sf01.x; s1 += sf01.y; s2 += sf23.x; s3 += sf23.y;
    }
    uint2 o4;
    *reinterpret_cast<nv_bfloat162*>(&o4.x) = __float22bfloat162_rn(make_float2(s0, s1));
    *reinterpret_cast<nv_bfloat162*>(&o4.y) = __float22bfloat162_rn(make_float2(s2, s3));
    *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(tok) * kHidden + col) = o4;
}

__global__ void pack_down_neuron_major_kernel(
    const uint8_t* __restrict__ src,
    uint8_t*       __restrict__ dst,
    int num_experts
) {
    const int nt = blockIdx.x;
    const int j = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.z;

    const int j_byte = j >> 1;
    const int j_shift = (j & 1) << 2;

    const uint8_t* src_e = src + static_cast<size_t>(e) * (8192ull * 2048ull);
    const int h0 = nt * 128 + lane;
    uint8_t n0 = (src_e[static_cast<size_t>(h0 +  0) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n1 = (src_e[static_cast<size_t>(h0 + 32) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n2 = (src_e[static_cast<size_t>(h0 + 64) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n3 = (src_e[static_cast<size_t>(h0 + 96) * 2048ull + j_byte] >> j_shift) & 0xFu;

    uint8_t* dst_ptr = dst + static_cast<size_t>(e) * (4096ull * 4096ull)
                           + static_cast<size_t>(j) * 4096ull
                           + static_cast<size_t>(nt) * 64ull
                           + static_cast<size_t>(lane) * 2ull;
    dst_ptr[0] = static_cast<uint8_t>(n0 | (n1 << 4));
    dst_ptr[1] = static_cast<uint8_t>(n2 | (n3 << 4));
}

// Fast GPU packer: packs down_proj_scale [E, 8192, 128] U8 into:
//   s_base  [E, 128] U8 (base = max(min_exp, max_exp - 15), preserving the top 16 exponent levels)
//   s_delta [E, 128, 4096] U8 ([E, 128, 64 n_tiles, 32 lanes, 2 bytes], 4-bit delta per channel)
// Note: any channel with exponent < max_exp - 15 is clamped up to max_exp - 15. On Amazon-FMR/Ergo
// (16,911,433,728 scales across 63 MoE layers), 3 scales (1.77e-10, all in layer 61 expert 174) clamp
// by +1 exponent (2^-19 -> 2^-18 vs group max 2^-3; isolated affected-row rel_l2 <= 5.47e-5).
__global__ void pack_down_scales_4bit_kernel(
    const uint8_t* __restrict__ src,         // [E, 8192, 128] U8
    uint8_t*       __restrict__ s_base,      // [E, 128] U8
    uint8_t*       __restrict__ s_delta,     // [E, 128, 4096] U8
    int32_t*       __restrict__ clamp_stats  // optional [2]: [max_clamp_delta, clamped_count]
) {
    // Grid: (128 groups, E experts), Block: 256 threads
    const int grp = blockIdx.x;
    const int e = blockIdx.y;
    const int tid = threadIdx.x;
    const uint8_t* src_e = src + static_cast<size_t>(e) * (8192ull * 128ull);

    int local_max = 0;
    int local_min = 255;
    for (int h = tid; h < kHidden; h += 256) {
        int v = static_cast<int>(src_e[static_cast<size_t>(h) * 128ull + grp]);
        if (v > local_max) local_max = v;
        if (v < local_min) local_min = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        local_min = min(local_min, __shfl_down_sync(0xffffffffu, local_min, off));
    }
    __shared__ int sm_max[8], sm_min[8];
    if ((tid & 31) == 0) { sm_max[tid >> 5] = local_max; sm_min[tid >> 5] = local_min; }
    __syncthreads();
    if (tid == 0) {
        int gmax = 0, gmin = 255;
        for (int i = 0; i < 8; ++i) { gmax = max(gmax, sm_max[i]); gmin = min(gmin, sm_min[i]); }
        int base = max(gmin, gmax - 15);
        sm_min[0] = base;
        s_base[static_cast<size_t>(e) * kGroups + grp] = static_cast<uint8_t>(base);
        if (clamp_stats != nullptr && base > gmin) {
            atomicMax(clamp_stats + 0, base - gmin);
        }
    }
    __syncthreads();
    const int base = sm_min[0];

    // Pack 64 n_tiles * 32 lanes = 2048 pairs across 256 threads (8 per thread)
    int local_clamped = 0;
    uint8_t* dst_grp = s_delta + (static_cast<size_t>(e) * kGroups + grp) * 4096ull;
    for (int idx = tid; idx < kNTiles * 32; idx += 256) {
        int nt = idx >> 5;
        int lane = idx & 31;
        int h0 = nt * 128 + lane;
        int raw0 = static_cast<int>(src_e[static_cast<size_t>(h0 +  0) * 128ull + grp]) - base;
        int raw1 = static_cast<int>(src_e[static_cast<size_t>(h0 + 32) * 128ull + grp]) - base;
        int raw2 = static_cast<int>(src_e[static_cast<size_t>(h0 + 64) * 128ull + grp]) - base;
        int raw3 = static_cast<int>(src_e[static_cast<size_t>(h0 + 96) * 128ull + grp]) - base;
        if (clamp_stats != nullptr) {
            local_clamped += (raw0 < 0) + (raw1 < 0) + (raw2 < 0) + (raw3 < 0);
        }
        int d0 = max(0, min(15, raw0));
        int d1 = max(0, min(15, raw1));
        int d2 = max(0, min(15, raw2));
        int d3 = max(0, min(15, raw3));
        dst_grp[nt * 64 + lane * 2 + 0] = static_cast<uint8_t>(d0 | (d1 << 4));
        dst_grp[nt * 64 + lane * 2 + 1] = static_cast<uint8_t>(d2 | (d3 << 4));
    }
    if (clamp_stats != nullptr) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_clamped += __shfl_down_sync(0xffffffffu, local_clamped, off);
        }
        if ((tid & 31) == 0 && local_clamped > 0) {
            atomicAdd(clamp_stats + 1, local_clamped);
        }
    }
}

} // namespace ergo_split

namespace {

inline void check_cuda_contig(
    const torch::Tensor& t,
    const c10::Device& dev,
    torch::ScalarType dtype,
    const char* name
) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev, name, " must be a CUDA tensor on device ", dev);
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype, ", got ", t.scalar_type());
}

inline void check_split_down_common(
    const torch::Tensor& w_hbm,
    const torch::Tensor& w_host,
    const torch::Tensor& down_slot_map,
    const torch::Tensor& s_base,
    const torch::Tensor& s_delta,
    const torch::Tensor& sparse_num_blocks,
    const torch::Tensor& post_norm_w,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const torch::Tensor& slot_out,
    const c10::optional<torch::Tensor>& shared_out,
    const torch::Tensor& y_out
) {
    TORCH_CHECK(y_out.is_cuda(), "y_out must be a CUDA tensor");
    const auto dev = y_out.device();
    check_cuda_contig(y_out, dev, torch::kBFloat16, "y_out");
    TORCH_CHECK(y_out.dim() == 2 && y_out.size(0) > 0 && y_out.size(1) == ergo_split::kHidden,
                "y_out must have shape [T, 8192] with T > 0, got ", y_out.sizes());
    const int64_t num_tokens = y_out.size(0);

    check_cuda_contig(down_slot_map, dev, torch::kInt32, "down_slot_map");
    TORCH_CHECK(down_slot_map.dim() == 1 && down_slot_map.size(0) > 0,
                "down_slot_map must have shape [E] with E > 0, got ", down_slot_map.sizes());
    const int64_t num_experts = down_slot_map.size(0);

    check_cuda_contig(w_hbm, dev, torch::kUInt8, "w_hbm");
    if (w_hbm.numel() > 0) {
        TORCH_CHECK(w_hbm.dim() == 3 && w_hbm.size(1) == ergo_split::kIntermediate
                    && w_hbm.size(2) == ergo_split::kHidden / 2,
                    "w_hbm must have shape [E_hbm, 4096, 4096], got ", w_hbm.sizes());
    }
    check_cuda_contig(w_host, dev, torch::kUInt8, "w_host");
    if (w_host.numel() > 0) {
        TORCH_CHECK(w_host.dim() == 3 && w_host.size(1) == ergo_split::kIntermediate
                    && w_host.size(2) == ergo_split::kHidden / 2,
                    "w_host must have shape [E_host, 4096, 4096], got ", w_host.sizes());
    }
    TORCH_CHECK(w_hbm.numel() > 0 || w_host.numel() > 0,
                "at least one of w_hbm or w_host must be non-empty");

    check_cuda_contig(s_base, dev, torch::kUInt8, "s_base");
    TORCH_CHECK(s_base.dim() == 2 && s_base.size(0) == num_experts && s_base.size(1) == ergo_split::kGroups,
                "s_base must have shape [E, 128], got ", s_base.sizes());

    check_cuda_contig(s_delta, dev, torch::kUInt8, "s_delta");
    TORCH_CHECK(s_delta.dim() == 3 && s_delta.size(0) == num_experts
                && s_delta.size(1) == ergo_split::kGroups && s_delta.size(2) == ergo_split::kHidden / 2,
                "s_delta must have shape [E, 128, 4096], got ", s_delta.sizes());

    check_cuda_contig(sparse_num_blocks, dev, torch::kInt32, "sparse_num_blocks");
    TORCH_CHECK(sparse_num_blocks.numel() >= 1, "sparse_num_blocks must have at least 1 element");

    check_cuda_contig(post_norm_w, dev, torch::kBFloat16, "post_norm_w");
    TORCH_CHECK(post_norm_w.dim() == 2 && post_norm_w.size(0) == num_experts
                && post_norm_w.size(1) == ergo_split::kHidden,
                "post_norm_w must have shape [E, 8192], got ", post_norm_w.sizes());

    check_cuda_contig(topk_weights, dev, torch::kFloat32, "topk_weights");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == num_tokens && topk_weights.size(1) > 0,
                "topk_weights must have shape [T, K] with K > 0, got ", topk_weights.sizes());
    const int64_t num_topk = topk_weights.size(1);

    check_cuda_contig(topk_idx, dev, torch::kInt64, "topk_idx");
    TORCH_CHECK(topk_idx.dim() == 2 && topk_idx.size(0) == num_tokens && topk_idx.size(1) == num_topk,
                "topk_idx must have shape [T, K], got ", topk_idx.sizes());

    check_cuda_contig(slot_out, dev, torch::kBFloat16, "slot_out");
    TORCH_CHECK(slot_out.dim() == 3 && slot_out.size(0) == num_tokens
                && slot_out.size(1) == num_topk && slot_out.size(2) == ergo_split::kHidden,
                "slot_out must have shape [T, K, 8192], got ", slot_out.sizes());

    if (shared_out.has_value()) {
        check_cuda_contig(*shared_out, dev, torch::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->dim() == 2 && shared_out->size(0) == num_tokens
                    && shared_out->size(1) == ergo_split::kHidden,
                    "shared_out must have shape [T, 8192], got ", shared_out->sizes());
    }
}

inline void check_decode_sparse_buffers(
    const c10::Device& dev,
    const torch::Tensor& sparse_act_idx,
    const torch::Tensor& sparse_act_cnt,
    const torch::Tensor& sparse_act_val,
    const torch::Tensor& sparse_meta,
    const torch::Tensor& v_buf
) {
    check_cuda_contig(sparse_act_cnt, dev, torch::kInt32, "sparse_act_cnt");
    TORCH_CHECK(sparse_act_cnt.dim() == 2 && sparse_act_cnt.size(0) > 0
                && sparse_act_cnt.size(1) == ergo_split::kNumSparseTiles,
                "sparse_act_cnt must have shape [max_blocks, 32] with max_blocks > 0, got ", sparse_act_cnt.sizes());
    const int64_t max_blocks = sparse_act_cnt.size(0);

    check_cuda_contig(sparse_act_idx, dev, torch::kInt16, "sparse_act_idx");
    TORCH_CHECK(sparse_act_idx.dim() == 2 && sparse_act_idx.size(0) == max_blocks
                && sparse_act_idx.size(1) == ergo_split::kIntermediate,
                "sparse_act_idx must have shape [max_blocks, 4096], got ", sparse_act_idx.sizes());

    check_cuda_contig(sparse_act_val, dev, torch::kBFloat16, "sparse_act_val");
    TORCH_CHECK(sparse_act_val.dim() == 3 && sparse_act_val.size(0) == max_blocks
                && sparse_act_val.size(1) == ergo_split::kIntermediate
                && sparse_act_val.size(2) == ergo_split::kDecodeBlockM,
                "sparse_act_val must have shape [max_blocks, 4096, 16], got ", sparse_act_val.sizes());

    check_cuda_contig(sparse_meta, dev, torch::kInt32, "sparse_meta");
    TORCH_CHECK(sparse_meta.dim() == 2 && sparse_meta.size(0) == max_blocks
                && sparse_meta.size(1) == ergo_split::kMetaStride,
                "sparse_meta must have shape [max_blocks, 258], got ", sparse_meta.sizes());

    check_cuda_contig(v_buf, dev, torch::kInt64, "v_buf");
    TORCH_CHECK(v_buf.dim() == 3 && v_buf.size(0) == max_blocks
                && v_buf.size(1) == ergo_split::kDecodeBlockM
                && v_buf.size(2) == ergo_split::kHidden,
                "v_buf must have shape [max_blocks, 16, 8192], got ", v_buf.sizes());
}

constexpr size_t kPersistPrefillSmemBytes =
    2 * 128 * 256 + 8 * 64 * 16 * sizeof(nv_bfloat16) + 8 * 512 * 16 * sizeof(nv_bfloat16);

int ensure_persistent_prefill_prepared(int device_index) {
    TORCH_CHECK(device_index >= 0, "device_index must be nonnegative, got ", device_index);
    static std::mutex mu;
    static std::unordered_map<int, int> device_sms;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = device_sms.find(device_index);
        if (it != device_sms.end()) {
            return it->second;
        }
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ergo_split::ergo_prefill_down_tc_persistent_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kPersistPrefillSmemBytes)
    ));
    int num_sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_index));
    TORCH_CHECK(num_sms > 0, "failed to query SM count for CUDA device ", device_index);
    std::lock_guard<std::mutex> lock(mu);
    device_sms[device_index] = num_sms;
    return num_sms;
}

} // namespace

int64_t prepare_persistent_prefill(int64_t device_index) {
    return static_cast<int64_t>(ensure_persistent_prefill_prepared(static_cast<int>(device_index)));
}

void pack_down_neuron_major(torch::Tensor src, torch::Tensor dst) {
    TORCH_CHECK(src.is_cuda(), "pack_down_neuron_major requires CUDA tensors");
    const auto dev = src.device();
    check_cuda_contig(src, dev, torch::kUInt8, "src");
    check_cuda_contig(dst, dev, torch::kUInt8, "dst");
    TORCH_CHECK(src.dim() == 3 && src.size(0) > 0 && src.size(1) == ergo_split::kHidden
                && src.size(2) == ergo_split::kIntermediate / 2,
                "pack_down_neuron_major src must have shape [E, 8192, 2048], got ", src.sizes());
    TORCH_CHECK(dst.dim() == 3 && dst.size(0) == src.size(0) && dst.size(1) == ergo_split::kIntermediate
                && dst.size(2) == ergo_split::kHidden / 2,
                "pack_down_neuron_major dst must have shape [E, 4096, 4096], got ", dst.sizes());
    c10::cuda::CUDAGuard guard(dev);
    int num_experts = static_cast<int>(src.size(0));
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    ergo_split::pack_down_neuron_major_kernel<<<dim3(64, 1024, num_experts), 128, 0, stream>>>(
        src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), num_experts);
}

void pack_down_scales_4bit(
    torch::Tensor src,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    c10::optional<torch::Tensor> clamp_stats = c10::nullopt
) {
    TORCH_CHECK(src.is_cuda(), "pack_down_scales_4bit requires CUDA tensors");
    const auto dev = src.device();
    check_cuda_contig(src, dev, torch::kUInt8, "src");
    check_cuda_contig(s_base, dev, torch::kUInt8, "s_base");
    check_cuda_contig(s_delta, dev, torch::kUInt8, "s_delta");
    TORCH_CHECK(src.dim() == 3 && src.size(0) > 0 && src.size(1) == ergo_split::kHidden
                && src.size(2) == ergo_split::kGroups,
                "pack_down_scales_4bit src must have shape [E, 8192, 128], got ", src.sizes());
    TORCH_CHECK(s_base.dim() == 2 && s_base.size(0) == src.size(0) && s_base.size(1) == ergo_split::kGroups,
                "pack_down_scales_4bit s_base must have shape [E, 128], got ", s_base.sizes());
    TORCH_CHECK(s_delta.dim() == 3 && s_delta.size(0) == src.size(0)
                && s_delta.size(1) == ergo_split::kGroups && s_delta.size(2) == ergo_split::kHidden / 2,
                "pack_down_scales_4bit s_delta must have shape [E, 128, 4096], got ", s_delta.sizes());
    int32_t* stats_ptr = nullptr;
    if (clamp_stats.has_value()) {
        check_cuda_contig(*clamp_stats, dev, torch::kInt32, "clamp_stats");
        TORCH_CHECK(clamp_stats->numel() >= 2, "clamp_stats must have at least 2 int32 elements");
        stats_ptr = clamp_stats->data_ptr<int32_t>();
    }
    c10::cuda::CUDAGuard guard(dev);
    int num_experts = static_cast<int>(src.size(0));
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    ergo_split::pack_down_scales_4bit_kernel<<<dim3(128, num_experts), 256, 0, stream>>>(
        src.data_ptr<uint8_t>(), s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(), stats_ptr);
}

void run_sparse_down_decode(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor sparse_act_idx,
    torch::Tensor sparse_act_cnt,
    torch::Tensor sparse_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor v_buf,
    torch::Tensor slot_out,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t split_k,
    double eps
) {
    check_split_down_common(
        w_hbm, w_host, down_slot_map, s_base, s_delta, sparse_num_blocks,
        post_norm_w, topk_idx, topk_weights, slot_out, shared_out, y_out);
    const auto dev = y_out.device();
    check_decode_sparse_buffers(
        dev, sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, v_buf);
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const int max_blocks = static_cast<int>(sparse_act_cnt.size(0));
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int max_m = std::min(num_tokens, 16);
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int sk = static_cast<int>(split_k);

    const int gy = (sk <= 1) ? 1 : std::min(sk, ergo_split::kNumSparseTiles);

    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    if (max_m <= 1) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 1><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<int64_t>());
    } else if (max_m <= 4) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 4><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<int64_t>());
    } else if (max_m <= 8) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 8><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<int64_t>());
    } else {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 16><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<int64_t>());
    }

    ergo_split::ergo_decode_norm_scatter_kernel<<<dim3(max_blocks), 256, 0, stream>>>(
        v_buf.data_ptr<int64_t>(),
        sparse_act_cnt.data_ptr<int32_t>(),
        nullptr,
        sparse_meta.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
        num_topk,
        static_cast<float>(eps)
    );

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_slot_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        topk_idx.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        num_topk,
        nullptr, nullptr, nullptr, nullptr, sparse_num_blocks.data_ptr<int32_t>()
    );
}

void run_sparse_down_decode_pdl(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor sparse_act_idx,
    torch::Tensor sparse_act_cnt,
    torch::Tensor sparse_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor sparse_tile_done,
    torch::Tensor sparse_ready_chunks,
    torch::Tensor sparse_ready_chunk_tail,
    torch::Tensor sparse_published_blocks,
    torch::Tensor sparse_task_cursor,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor v_buf,
    torch::Tensor slot_out,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t persistent_ctas,
    double eps
) {
    check_split_down_common(
        w_hbm, w_host, down_slot_map, s_base, s_delta, sparse_num_blocks,
        post_norm_w, topk_idx, topk_weights, slot_out, shared_out, y_out);
    const auto dev = y_out.device();
    check_decode_sparse_buffers(
        dev, sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, v_buf);
    const int max_blocks = static_cast<int>(sparse_act_cnt.size(0));
    check_cuda_contig(sparse_tile_done, dev, torch::kInt32, "sparse_tile_done");
    TORCH_CHECK(sparse_tile_done.dim() == 1 && sparse_tile_done.size(0) == max_blocks,
                "sparse_tile_done must have shape [max_blocks], got ", sparse_tile_done.sizes());
    check_cuda_contig(sparse_ready_chunks, dev, torch::kInt32, "sparse_ready_chunks");
    TORCH_CHECK(sparse_ready_chunks.dim() == 1
                && sparse_ready_chunks.numel() >= static_cast<int64_t>(max_blocks) * ergo_split::kNumSparseTiles,
                "sparse_ready_chunks must have at least max_blocks * 32 elements, got ", sparse_ready_chunks.sizes());
    check_cuda_contig(sparse_ready_chunk_tail, dev, torch::kInt32, "sparse_ready_chunk_tail");
    TORCH_CHECK(sparse_ready_chunk_tail.numel() >= 1, "sparse_ready_chunk_tail must have at least 1 element");
    check_cuda_contig(sparse_published_blocks, dev, torch::kInt32, "sparse_published_blocks");
    TORCH_CHECK(sparse_published_blocks.numel() >= 1, "sparse_published_blocks must have at least 1 element");
    check_cuda_contig(sparse_task_cursor, dev, torch::kInt32, "sparse_task_cursor");
    TORCH_CHECK(sparse_task_cursor.numel() >= 1, "sparse_task_cursor must have at least 1 element");
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int max_m = std::min(num_tokens, 16);
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int ctas = static_cast<int>(persistent_ctas > 0 ? persistent_ctas : 240);

    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ctas, 1, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto launch_pdl = [&](auto kernel_fn) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, kernel_fn,
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()),
            sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()),
            sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(),
            sparse_ready_chunks.data_ptr<int32_t>(),
            sparse_ready_chunk_tail.data_ptr<int32_t>(),
            sparse_published_blocks.data_ptr<int32_t>(),
            sparse_task_cursor.data_ptr<int32_t>(),
            v_buf.data_ptr<int64_t>()
        ));
    };

    if (max_m <= 1) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 1>);
    } else if (max_m <= 4) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 4>);
    } else if (max_m <= 8) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 8>);
    } else {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 16>);
    }

    ergo_split::ergo_decode_norm_scatter_kernel<<<dim3(max_blocks), 256, 0, stream>>>(
        v_buf.data_ptr<int64_t>(),
        sparse_act_cnt.data_ptr<int32_t>(),
        sparse_tile_done.data_ptr<int32_t>(),
        sparse_meta.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
        num_topk,
        static_cast<float>(eps)
    );

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_slot_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        topk_idx.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        num_topk,
        sparse_ready_chunks.data_ptr<int32_t>(),
        sparse_ready_chunk_tail.data_ptr<int32_t>(),
        sparse_published_blocks.data_ptr<int32_t>(),
        sparse_task_cursor.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>()
    );
}

void run_prefill_down(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor dense_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor slot_out,
    torch::Tensor sum_sq_buf,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t block_m,
    double eps,
    c10::optional<torch::Tensor> v_buf = c10::nullopt
) {
    check_split_down_common(
        w_hbm, w_host, down_slot_map, s_base, s_delta, sparse_num_blocks,
        post_norm_w, topk_idx, topk_weights, slot_out, shared_out, y_out);
    const auto dev = y_out.device();
    check_cuda_contig(sparse_meta, dev, torch::kInt32, "sparse_meta");
    TORCH_CHECK(sparse_meta.dim() == 2 && sparse_meta.size(0) > 0
                && sparse_meta.size(1) == ergo_split::kMetaStride,
                "sparse_meta must have shape [max_blocks, 258], got ", sparse_meta.sizes());
    TORCH_CHECK(block_m > 0, "block_m must be positive, got ", block_m);
    const int max_blocks = static_cast<int>(sparse_meta.size(0));
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int bm = static_cast<int>(block_m);
    check_cuda_contig(dense_act_val, dev, torch::kBFloat16, "dense_act_val");
    TORCH_CHECK(dense_act_val.dim() == 2 && dense_act_val.size(1) == ergo_split::kIntermediate
                && dense_act_val.size(0) >= static_cast<int64_t>(max_blocks) * bm,
                "dense_act_val must have shape [>= max_blocks * block_m, 4096], got ", dense_act_val.sizes());
    check_cuda_contig(sum_sq_buf, dev, torch::kFloat32, "sum_sq_buf");
    TORCH_CHECK(sum_sq_buf.dim() == 2 && sum_sq_buf.size(0) == num_tokens && sum_sq_buf.size(1) == num_topk,
                "sum_sq_buf must have shape [T, K], got ", sum_sq_buf.sizes());
    if (v_buf.has_value()) {
        check_cuda_contig(*v_buf, dev, torch::kFloat32, "v_buf");
    }
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();

    sum_sq_buf.zero_();
    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    auto launch_tc = [&](auto kernel, int grid_x, int threads) {
        kernel<<<dim3(grid_x, 1, max_blocks), threads, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const nv_bfloat16*>(dense_act_val.data_ptr()),
            sparse_meta.data_ptr<int32_t>(), sparse_num_blocks.data_ptr<int32_t>(),
            reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
            sum_sq_buf.data_ptr<float>(), bm, num_topk
        );
    };

    if (bm <= 32) {
        launch_tc(ergo_split::ergo_prefill_down_tc_kernel<4, 32, 512, 2, 4>, 16, 256);
    } else if (bm <= 64) {
        launch_tc(ergo_split::ergo_prefill_down_tc_kernel<3, 64, 512, 4, 4>, 16, 512);
    } else if (v_buf.has_value() && v_buf->numel() >= 256 * 512) {
        TORCH_CHECK(bm <= 256, "persistent prefill down_proj requires block_m <= 256, got ", bm);
        const int num_sms = ensure_persistent_prefill_prepared(dev.index());
        const int max_vbuf_ctas = static_cast<int>(v_buf->numel() / (256 * 512));
        const int num_ctas = std::min(num_sms, max_vbuf_ctas);
        ergo_split::ergo_prefill_down_tc_persistent_kernel<<<num_ctas, 512, kPersistPrefillSmemBytes, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const nv_bfloat16*>(dense_act_val.data_ptr()),
            sparse_meta.data_ptr<int32_t>(), sparse_num_blocks.data_ptr<int32_t>(),
            v_buf->data_ptr<float>(),
            reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
            sum_sq_buf.data_ptr<float>(), bm, num_topk
        );
    } else if (bm <= 128) {
        launch_tc(ergo_split::ergo_prefill_down_tc_kernel<4, 128, 256, 8, 2>, 32, 512);
    } else {
        TORCH_CHECK(bm <= 192, "non-persistent prefill down_proj requires block_m <= 192, got ", bm);
        launch_tc(ergo_split::ergo_prefill_down_tc_kernel<3, 192, 256, 3, 4>, 32, 384);
    }

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_prefill_norm_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        sum_sq_buf.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        sparse_num_blocks.data_ptr<int32_t>(),
        num_topk,
        static_cast<float>(eps)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare_persistent_prefill", &prepare_persistent_prefill,
          "Configure persistent prefill dynamic shared memory and cache SM count for one CUDA device",
          py::arg("device_index"));
    m.def("pack_down_neuron_major", &pack_down_neuron_major, "Pack MXFP4 down_proj into neuron-major tile layout");
    m.def("pack_down_scales_4bit", &pack_down_scales_4bit, "Pack UE8M0 down_proj scales into branchless 4-bit delta layout",
          py::arg("src"), py::arg("s_base"), py::arg("s_delta"), py::arg("clamp_stats") = c10::nullopt);
    m.def("run_sparse_down_decode", &run_sparse_down_decode, "Sparse 1D-TMA down_proj + post-expert RMSNorm + combine (T <= 32)");
    m.def("run_sparse_down_decode_pdl", &run_sparse_down_decode_pdl, "Pipelined PDL persistent sparse 1D-TMA down_proj + post-expert RMSNorm + combine (T <= 32)");
    m.def("run_prefill_down", &run_prefill_down, "Zero-skipped Tensor Core down_proj + post-expert RMSNorm + combine (T > 32)",
          py::arg("w_hbm"), py::arg("w_host"), py::arg("down_slot_map"), py::arg("s_base"), py::arg("s_delta"),
          py::arg("dense_act_val"), py::arg("sparse_meta"), py::arg("sparse_num_blocks"), py::arg("post_norm_w"),
          py::arg("topk_idx"), py::arg("topk_weights"), py::arg("slot_out"), py::arg("sum_sq_buf"),
          py::arg("shared_out"), py::arg("y_out"), py::arg("block_m"), py::arg("eps"),
          py::arg("v_buf") = c10::nullopt);
}
