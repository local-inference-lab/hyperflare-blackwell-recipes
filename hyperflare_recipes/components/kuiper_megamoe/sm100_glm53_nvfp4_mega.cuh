// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 chronarion
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: MIT
//
// SM103 / SM100 3-Tier NVFP4 MoE Megakernel for HyperFlare Kuiper GLM-5.3
// (H=6144, I=2048, top_k=8, M<=64 decode/verify, E_hbm<=128, E_grace<=128).
//
// Derived from chronarion/ink2 mega/include/ink2_mega/sm100_nvfp4_mega.cuh (MIT) and
// DeepGEMM sm100_nvfp4_mega_moe.cuh / sm100_fp4_fp4_mega_moe.cuh (MIT; see LICENSE.DeepGEMM).
//
// Key architectural features for HyperFlare Kuiper:
//   1. Zero duplicate weight copy: reads the exact TRT-LLM MajorK shuffled NVFP4 weights and
//      R128c4 block scales already stored in HBM (TrtllmNvfp4Experts) and Grace LPDDR5X C2C
//      (mapped host views) via 128 B/row dual-cacheline TMA fetches (256 FP4 inputs per stage).
//   2. Inline ModelOpt NVFP4 SwiGLU epilogue (glm53_exact_swiglu.cuh):
//        * FlashInfer w3_w1 ordering (up first, gate second, parameterized via kUpFirst=true).
//        * Uses per-expert calibrated scales (output1_gate_scale = w13_g/a1_g,
//          output1_scale = a2_g * w13_g/a1_g, output2_scale = w2_g/a2_g) for exact parity with
//          FlashInfer trtllm_fp4_block_scale_moe.
//        * Because a2_gscale is static-calibrated per expert, each GEMM 1 block quantizes its
//          64 activation channels (4 x 16-blocks) straight into l2_acts + l2_sf (R128c4) inside
//          the GEMM 1 epilogue — eliminating Inkling 2's intermediate BF16 act/act_bmax buffers,
//          second-pass finalize_tile, and tile_words[2*t+1] election bits (freeing bits 0..47 for
//          GLM-5.3 H=6144 and bits 0..63 for Ergo H=8192).
//   3. Two-part persistent 2-CTA cluster scheduler:
//        * Most clusters execute Tier-1 HBM tiles [0, num_tiles[0]) with kNumHbmStages=6.
//        * The last `lane_clusters` clusters form a dedicated Grace NVLink-C2C TMA lane executing
//          Tier-3 host tiles [num_tiles[0], num_tiles[0]+num_tiles[1]) with kNumPipelineStages=9,
//          then join remaining HBM tiles. Optional kMegaSteal lets idle HBM clusters help finish
//          straggler Grace tiles once their own queue is drained.
//   4. FP32 weighted combine + optional shared-expert fusion:
//        * Combine warps sum gamma[tok, slot] * float(down[tok, slot]) (+ optional
//          shared_out_bf16[tok]) in FP32 with a single final BF16 rounding.
//   5. Bounded non-hanging timeout + RCU epoch integration:
//        * Internal tile handoff waits enforce wait_timeout_ns via %globaltimer; on timeout,
//          records fault bits into MegaArgs.error_flag (.sys release) and fails closed
//          (kMegaTrapOnTimeout enabled by default in production; non-trap diagnostic mode skips
//          unfinished down buffers cleanly).
//        * Optional MegaArgs.layer_epoch pointer closes the SM103 8-SM dynamic mover's Dekker/RCU
//          epoch automatically when the last CTA completes GEMM (zero extra kernel launch).

#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

#include "glm53_exact_swiglu.cuh"

namespace kuiper_mega {

using namespace deep_gemm;

// Self-contained SM100/SM103 2-CTA block-16 NVFP4 tcgen05 MMA wrapper (matches cute SM100_MMA_MXF4_2x1SM_SS VS=16).
struct SM100_MMA_NVF4_2x1SM_SS {
    CUTLASS_DEVICE static void fma(
        uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#else
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

// MegaArgs.flags bit definitions
constexpr uint32_t kMegaSteal = 1u << 0;          // idle HBM clusters steal remaining Grace C2C tiles
constexpr uint32_t kMegaTrapOnTimeout = 1u << 1;  // trap after recording error_flag on timeout (default in production)

// MegaArgs.error_flag bit definitions (written with st/atom release.sys on fault)
constexpr uint32_t kErrL1WaitTimeout = 1u << 1;
constexpr uint32_t kErrL2WaitTimeout = 1u << 2;
constexpr uint32_t kErrBadLaneConfig = 1u << 3;

// Word indices inside MegaArgs.task_counts (uint32_t[192], zeroed per call by glm53_route_mega.cu)
constexpr uint32_t kCtrHbmL1 = 0u;
constexpr uint32_t kCtrHbmL2 = 32u;
constexpr uint32_t kCtrCombine = 64u;
constexpr uint32_t kCtrHostL1 = 96u;
constexpr uint32_t kCtrHostL2 = 128u;
constexpr uint32_t kGemmDoneCtaWord = 160u; // CTA arrival counter for RCU layer_epoch exit
constexpr uint32_t kTaskCountsWords = 192u;

// Per-call launch arguments passed by value to sm100_glm53_nvfp4_mega_impl.
// All pointers are device-accessible (plain device uint32_t* fault bitmask for error_flag).
struct MegaArgs {
    // Dynamic two-part task table written by glm53_route_mega.cu:
    //   tiles [0, num_tiles[0])                  -> Tier-1 HBM slots (tile_expert = live HBM slot)
    //   tiles [num_tiles[0], num_tiles[0]+[1])   -> Tier-3 Grace slots (tile_expert = live Grace slot)
    const int32_t* tile_expert;
    const int32_t* tile_end;
    const int32_t* num_tiles;

    // Zeroed per call by glm53_route_mega.cu:
    //   task_counts[192]: claim counters (0, 32, 64, 96, 128), kGemmDoneCtaWord (160).
    //   tile_words[2 * tiles]:
    //     [2 * t + 0] bits 0..(kNumL1BlockNs-1): finished GEMM 1 blocks (each block already quantized into l2_acts/l2_sf)
    //     [2 * t + 1] bits 0..(kNumL2BlockNs-1): finished GEMM 2 blocks (48 bits for GLM-5.3 H=6144; 64 bits for Ergo H=8192)
    uint32_t* task_counts;
    uint64_t* tile_words;

    // Routing metadata:
    //   row_pick[tiles * BLOCK_M]: pick index (token * topk + slot) for each layout row
    //   src2dst[tokens * topk]:    layout row of (token, slot) in HBM/Grace, or -1 if masked
    //   slot_gammas[tokens * topk]: FP32 routing weight for (token, slot), applied in FP32 combine
    const int32_t* row_pick;
    const int32_t* src2dst;
    const float* slot_gammas;

    // ModelOpt / FlashInfer TRT-LLM per-expert global scales (HBM slots & Grace host slots):
    //   output1_gate_scale[e] = w13_gscale[e] / a1_gscale
    //   output1_scale[e]      = a2_gscale[e] * w13_gscale[e] / a1_gscale
    //   output2_scale[e]      = w2_gscale[e] / a2_gscale[e]
    const float* output1_scale;
    const float* output1_gate_scale;
    const float* output2_scale;
    const float* output1_scale_host;
    const float* output1_gate_scale_host;
    const float* output2_scale_host;

    // Working buffers (shared across all 75 layers):
    //   l2_acts: [max_tiles * BLOCK_M, I / 2] uint8 (packed E2M1 quantized SwiGLU activations)
    //   l2_sf:   [I / 64, max_tiles * 128] uint32 (R128c4 E4M3 scales, 1 atom per tile)
    //   down:    [max_tokens * topk, H] bf16 (unweighted per-pick GEMM 2 outputs)
    uint8_t* l2_acts;
    uint8_t* l2_sf;
    nv_bfloat16* down;

    // Residual / shared-expert fusion:
    //   shared_out:  optional BF16 shared-expert output [tokens, H] fused into combine (or null)
    const nv_bfloat16* shared_out;

    // Safety & SM103 dynamic mover RCU integration:
    //   error_flag:      uint32* (plain device fault bitmask; set via release.sys on timeout/fault before fail-closed trap when kMegaTrapOnTimeout is set, or null)
    //   layer_epoch:     uint32* (SM103 dynamic mover RCU epoch; incremented by last CTA exiting GEMM, or null)
    //   wait_timeout_ns: bounded internal wait timeout in nanoseconds (0 => default 10s)
    uint32_t* error_flag;
    uint32_t* layer_epoch;
    uint64_t wait_timeout_ns;

    uint32_t num_tokens;
    uint32_t lane_clusters;
    uint32_t flags;
    uint32_t reserved;
};
static_assert(sizeof(MegaArgs) == 184, "MegaArgs ABI size mismatch");

enum class BlockPhase : uint32_t { None = 0, Linear1 = 1, Linear2 = 2 };

struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t expert_idx;
    uint32_t n_cluster_idx;
    uint32_t tile_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;
    uint32_t is_host;

    CUTLASS_DEVICE uint32_t is_valid() const { return block_phase != BlockPhase::None; }
    CUTLASS_DEVICE uint32_t get_umma_aligned_valid_m() const { return math::align(valid_m, 16u); }
};

#if defined(__CUDACC__)

// ---- Memory ordering & bounded timeout primitives -----------------------------------------------------------
CUTLASS_DEVICE uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

CUTLASS_DEVICE void bar_sync(const uint32_t& barrier_idx, const uint32_t& num_threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE uint64_t ld_acquire_gpu(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t ld_relaxed_gpu(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE void publish_bit(uint64_t* ptr, const uint64_t& bit) {
#ifdef KUIPER_MEGA_FENCED_RELEASE
    asm volatile("red.release.gpu.global.or.b64 [%0], %1;" :: "l"(ptr), "l"(bit) : "memory");
#else
    asm volatile("red.async.release.gpu.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(bit) : "memory");
#endif
}

CUTLASS_DEVICE void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

CUTLASS_DEVICE uint4 ld_l2(const void* ptr) {
    return __ldcg(reinterpret_cast<const uint4*>(ptr));
}

CUTLASS_DEVICE int32_t ld_l2_s32(const int32_t* ptr) {
    int32_t ret;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE float ld_l2_f32(const float* ptr) {
    float ret;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE void record_error_sys(const MegaArgs& args, uint32_t err_bits) {
    if (args.error_flag != nullptr) {
        asm volatile("red.release.sys.global.or.b32 [%0], %1;"
                     :: "l"(args.error_flag), "r"(err_bits) : "memory");
    }
}

constexpr uint64_t kDefaultTimeoutNs = 10000000000ULL;  // 10 seconds

#ifndef KUIPER_MEGA_SPIN_LOG2
#define KUIPER_MEGA_SPIN_LOG2 27
#endif

// Warp-uniform bounded spin helper for internal GPU tile handoffs (pred() must return a
// warp-uniform bool). Returns true on success, false on timeout (or traps if kMegaTrapOnTimeout).
template <typename pred_t>
CUTLASS_DEVICE bool spin_until_bounded(const MegaArgs& args, uint32_t err_code, const pred_t& pred) {
    if (pred())
        return true;
    const uint64_t timeout_ns = args.wait_timeout_ns != 0ULL ? args.wait_timeout_ns : kDefaultTimeoutNs;
    const uint64_t t0 = globaltimer_ns();
    uint32_t spins = 0u;
    while (not pred()) {
        ++spins;
        if ((spins & 255u) == 0u) {
            const bool timed_out = __shfl_sync(
                0xffffffffu,
                (globaltimer_ns() - t0 > timeout_ns or spins >= (1u << KUIPER_MEGA_SPIN_LOG2)) ? 1 : 0,
                0) != 0;
            if (timed_out) {
                if (ptx::get_lane_idx() == 0u)
                    record_error_sys(args, err_code | (static_cast<uint32_t>(blockIdx.x) << 16));
                __syncwarp();
                if ((args.flags & kMegaTrapOnTimeout) != 0u)
                    asm volatile("trap;");
                return false;
            }
        }
    }
    return true;
}

// ---- Two-stage cluster task queue (leader scheduling warp -> cluster consumer warps) ------------------------
struct TaskQueue {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t stage_idx = 0, phase = 0;
    Barrier* full_barriers;
    Barrier* empty_barriers;
    TaskInfo* task_infos;

    CUTLASS_DEVICE TaskQueue(Barrier* full_barriers, Barrier* empty_barriers, TaskInfo* task_infos)
        : full_barriers(full_barriers), empty_barriers(empty_barriers), task_infos(task_infos) {}

    CUTLASS_DEVICE void advance() {
        stage_idx ^= 1;
        phase ^= stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(TaskInfo& task_info) {
        full_barriers[stage_idx].wait(phase);
        task_info = task_infos[stage_idx];
        advance();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        ptx::fence_acq_rel_cta();
        empty_barriers[stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE void wait_empty() {
        empty_barriers[stage_idx].wait(phase ^ 1);
    }

    CUTLASS_DEVICE void wait_drained() {
        wait_empty();
        empty_barriers[stage_idx ^ 1].wait(stage_idx == 1 ? phase : phase ^ 1);
    }

    CUTLASS_DEVICE void publish(const TaskInfo& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            full_barriers[stage_idx].arrive_and_expect_tx(sizeof(TaskInfo), lane_idx);
            ptx::st_async_cluster(task_infos + stage_idx, task_info, lane_idx, full_barriers[stage_idx]);
        }
        __syncwarp();
        advance();
    }
};

// ---- Megakernel geometry & SharedStorage config -------------------------------------------------------------
template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    bool kStaticFirstWave,
    bool kUpFirst = true,
    uint32_t SF_BLOCK_M = 128, uint32_t SF_BLOCK_N = 128,
    uint32_t kNumNonEpilogueThreads = 128, uint32_t kNumEpilogueThreads = 256,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumSFTokens = kNumMaxTiles * SF_BLOCK_M
>
struct Glm53MegaConfig {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    static constexpr uint32_t kGranK = 16;
    static constexpr uint32_t LAYOUT_AD_M = 128;
    static constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    static constexpr uint32_t UMMA_N = BLOCK_M;
    static constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;
    static constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    static constexpr uint32_t kNumRoutedTilesPerStage = 2;
    static constexpr uint32_t ROUTED_STAGE_K = BLOCK_K * kNumRoutedTilesPerStage;  // 256 inputs = 128 B/row
    static constexpr uint32_t kNumEpilogueStages = 2;
    static constexpr uint32_t kSharedMemoryAlignment = 1024;
    static constexpr uint32_t kNumScheduleStages = 2;
    static constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;
    static constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;  // 64 activation channels per GEMM 1 CTA block
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;   // 32 for I=2048
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;   // 48 for H=6144
    static constexpr uint32_t kNumL1Clusters = kNumL1BlockNs / 2;     // 16 for I=2048
    static constexpr uint32_t kNumL2Clusters = kNumL2BlockNs / 2;     // 24 for H=6144

    // Completion mask for all GEMM 1 blocks of a tile (safe for kNumL1BlockNs <= 64).
    static constexpr uint64_t kL1DoneMask =
        (kNumL1BlockNs == 64u) ? ~0ull : ((1ull << kNumL1BlockNs) - 1ull);

    // Combine granularity: (token, 256 columns) = 1 GEMM 2 cluster = 8 columns per warp lane.
    static constexpr uint32_t kCombineCols = 2 * BLOCK_N;
    static constexpr uint32_t kNumCombineChunks = kHidden / kCombineCols;  // 24 for H=6144

    static constexpr uint32_t kRoutedABytes = LOAD_BLOCK_M * BLOCK_K / 2;
    static constexpr uint32_t kRoutedBBytes = LOAD_BLOCK_N * BLOCK_K / 2;
    static constexpr uint32_t kRoutedSFABytes = SF_BLOCK_M * (BLOCK_K / 64) * 4;
    static constexpr uint32_t kRoutedSFBBytes = SF_BLOCK_N * (BLOCK_K / 64) * 4;

    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint8_t smem_a[kNumPipelineStages][kRoutedABytes * kNumRoutedTilesPerStage];
        alignas(kSharedMemoryAlignment) uint8_t smem_b[kNumPipelineStages][kRoutedBBytes * kNumRoutedTilesPerStage];
        uint32_t smem_sfa[kNumPipelineStages][SF_BLOCK_M * (ROUTED_STAGE_K / 64)];
        uint32_t smem_sfb[kNumPipelineStages][SF_BLOCK_N * (ROUTED_STAGE_K / 64)];
        uint32_t combine_base;
        TaskInfo task_infos[kNumScheduleStages];
        Barrier full_barriers[kNumPipelineStages];
        Barrier empty_barriers[kNumPipelineStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };

    static constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    static constexpr uint32_t kNumSFSubblocks = ROUTED_STAGE_K / 64;
    static constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32 * kNumSFSubblocks;
    static constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32 * kNumSFSubblocks;
    static constexpr uint32_t kNumTmemCols =
        utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    static constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    static constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;

    static constexpr uint32_t kSmemBytes = sizeof(SharedStorage);
    static constexpr uint32_t kThreads = kNumThreads;
};

// ---- Main SM103 / SM100 persistent 3-tier NVFP4 MegaMoE kernel ----------------------------------------------
template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    bool kStaticFirstWave,
    uint32_t kNumHbmStages,
    bool kUpFirst = true,
    uint32_t SF_BLOCK_M = 128, uint32_t SF_BLOCK_N = 128,
    uint32_t kNumNonEpilogueThreads = 128, uint32_t kNumEpilogueThreads = 256,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumSFTokens = kNumMaxTiles * SF_BLOCK_M
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_glm53_nvfp4_mega_impl(
    void* y,
    const MegaArgs args,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_host,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf_host,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_host,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf_host) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
    using Config = Glm53MegaConfig<
        kHidden, kIntermediateHidden, kNumTopk, BLOCK_M, BLOCK_N, BLOCK_K,
        kNumMaxTiles, kNumPipelineStages, kStaticFirstWave, kUpFirst>;
    using Allocator = cute::TMEM::Allocator2Sm;
    using SharedStorage = typename Config::SharedStorage;
    using routed_dtype_t = cutlass::float_e2m1_t;

    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads == 256, "Two epilogue warpgroups");
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0 and BLOCK_M <= 32, "One 128-row scale atom per tile holds up to 32 rows");
    DG_STATIC_ASSERT(BLOCK_N == 128 and SF_BLOCK_M == 128 and SF_BLOCK_N == 128, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 128 and Config::kNumRoutedTilesPerStage == 2, "256-input stage = 128B/row weight load");
    DG_STATIC_ASSERT(kHidden % 256 == 0 and kIntermediateHidden % 256 == 0, "Invalid hidden sizes");
    DG_STATIC_ASSERT(Config::kNumL1BlockNs <= 64 and Config::kNumL2BlockNs <= 64, "Tile completion words are 64-bit");
    DG_STATIC_ASSERT(L1_SHAPE_K % Config::ROUTED_STAGE_K == 0 and L2_SHAPE_K % Config::ROUTED_STAGE_K == 0, "K shape");
    DG_STATIC_ASSERT(kNumPipelineStages >= 2 and kNumPipelineStages <= 32, "Invalid pipeline stages");
    DG_STATIC_ASSERT(kNumHbmStages >= 2 and kNumHbmStages <= kNumPipelineStages, "Invalid HBM pipeline stages");
    DG_STATIC_ASSERT(kHidden % Config::kCombineCols == 0 and Config::kCombineCols == 32 * 8, "Combine chunk = 256 cols");
    DG_STATIC_ASSERT(kNumTopk <= 32u, "Top-k must fit in a single warp");

    constexpr uint32_t UMMA_M = Config::UMMA_M;
    constexpr uint32_t UMMA_N = Config::UMMA_N;
    constexpr uint32_t LOAD_BLOCK_M = Config::LOAD_BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N = Config::LOAD_BLOCK_N;
    constexpr uint32_t kNumRoutedTilesPerStage = Config::kNumRoutedTilesPerStage;
    constexpr uint32_t ROUTED_STAGE_K = Config::ROUTED_STAGE_K;
    constexpr uint32_t kNumEpilogueStages = Config::kNumEpilogueStages;
    constexpr uint32_t kNumL1Clusters = Config::kNumL1Clusters;
    constexpr uint32_t kNumL2Clusters = Config::kNumL2Clusters;
    constexpr uint32_t kRoutedABytes = Config::kRoutedABytes;
    constexpr uint32_t kRoutedBBytes = Config::kRoutedBBytes;
    constexpr uint32_t kRoutedSFABytes = Config::kRoutedSFABytes;
    constexpr uint32_t kRoutedSFBBytes = Config::kRoutedSFBBytes;
    constexpr uint32_t kNumSFSubblocks = Config::kNumSFSubblocks;
    constexpr uint32_t kNumTmemCols = Config::kNumTmemCols;
    constexpr uint32_t kTmemStartColOfSFA = Config::kTmemStartColOfSFA;
    constexpr uint32_t kTmemStartColOfSFB = Config::kTmemStartColOfSFB;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const uint32_t num_clusters = num_sms / 2u;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors while waiting for cluster sync & PDL dependency.
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    } else if (warp_idx == 1) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_host);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf_host);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_host);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf_host);
    }

    extern __shared__ __align__(Config::kSharedMemoryAlignment) uint8_t smem_buffer[];
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    cute::cluster_arrive_relaxed();
    cute::cluster_wait();

    if (warp_idx == 2) {
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumPipelineStages; ++i) {
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++i) {
                shared_storage.tmem_full_barriers[i].init(1);
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < Config::kNumScheduleStages; ++i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(Config::kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for glm53_route_mega to finish writing the dynamic task table & quantized inputs.
    cudaGridDependencySynchronize();

    TaskQueue queue(
        shared_storage.task_info_full_barriers,
        shared_storage.task_info_empty_barriers,
        shared_storage.task_infos);

    // Grace lane clusters use deeper pipeline (kNumPipelineStages=9) to hide NVLink-C2C latency;
    // HBM clusters use kNumHbmStages=6 so tile handoffs release sooner.
    const uint32_t num_stages = [&]() {
        const uint32_t lane = (args.num_tiles[1] > 0 and num_clusters > 1u)
            ? cute::min(args.lane_clusters, num_clusters - 1u)
            : 0u;
        return (sm_idx / 2u) + lane >= num_clusters ? kNumPipelineStages : kNumHbmStages;
    }();

    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = (stage_idx == num_stages - 1u) ? 0u : (stage_idx + 1u);
        phase ^= (stage_idx == 0u);
    };

    constexpr uint32_t kEpilogueFullBarrierIdx = 1;
    constexpr uint32_t kNumNonEpilogueRegisters = 40;
    constexpr uint32_t kNumEpilogueRegisters = 208;
    DG_STATIC_ASSERT(
        kNumNonEpilogueRegisters * kNumNonEpilogueThreads + kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
        "Register budget exceeded");

    if (warp_idx == 0) {
        // ---- Warp 0: TMA load warp for activations & activation block scales ----
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const auto* tensor_map_a_ptr = is_l1 ? &tensor_map_l1_acts : &tensor_map_l2_acts;
            const uint32_t num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
            const uint32_t tile_idx = task_info.tile_idx;

            if (not is_l1) {
                // Wait until all GEMM 1 blocks of this tile have quantized & published l2_acts/l2_sf.
                const uint64_t* word = args.tile_words + 2 * tile_idx;
                const bool l1_ok = spin_until_bounded(args, kErrL1WaitTimeout, [&]() {
                    return __all_sync(
                        0xffffffffu,
                        (ld_acquire_gpu(word) & Config::kL1DoneMask) == Config::kL1DoneMask);
                });
                if (not l1_ok) {
                    // Fail closed: cannot issue TMA over unfinished l2_acts/l2_sf or skip
                    // full_barriers arrival without wedging the 2-CTA MMA/epilogue pipeline.
                    asm volatile("trap;");
                }
                fence_proxy_async_global();
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                uint32_t m_idx = tile_idx * BLOCK_M;
                const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K;
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumRoutedTilesPerStage; ++r) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_M, BLOCK_K / 2, routed_dtype_t>(
                            tensor_map_a_ptr,
                            &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<routed_dtype_t*>(shared_storage.smem_a[stage_idx] + r * kRoutedABytes),
                            k_idx + r * BLOCK_K,
                            m_idx,
                            2);
                        auto* sf_dst = shared_storage.smem_sfa[stage_idx] + r * SF_BLOCK_M * (BLOCK_K / 64);
                        const uint32_t sf_k_chunk = (k_block_idx * kNumRoutedTilesPerStage + r) * (BLOCK_K / 64);
                        if (is_l1) {
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                &tensor_map_l1_acts_sf,
                                reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]),
                                static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                sf_dst, 0, sf_k_chunk, tile_idx);
                        } else {
                            tma::copy<SF_BLOCK_M, BLOCK_K / 64, 0>(
                                &tensor_map_l2_acts_sf,
                                &shared_storage.full_barriers[stage_idx],
                                sf_dst,
                                tile_idx * SF_BLOCK_M,
                                sf_k_chunk,
                                2);
                        }
                    }
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kRoutedABytes + kRoutedSFABytes) * 2 * kNumRoutedTilesPerStage);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == 1) {
        // ---- Warp 1: TMA load warp for HBM and Grace C2C weights + block scales (128 B/row) ----
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

#ifdef KUIPER_MEGA_WEIGHTS_EVICT_NORMAL
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
#else
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
#endif
#ifdef KUIPER_MEGA_HOST_EVICT_NORMAL
        constexpr uint64_t kHostWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
#else
        constexpr uint64_t kHostWeightCacheHint = kWeightCacheHint;
#endif
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const uint32_t shape_n = task_info.shape_n;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const uint32_t num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
            const uint32_t n_idx = task_info.expert_idx * shape_n + n_block_idx * BLOCK_N;
            const bool is_host = task_info.is_host != 0u;
            const auto* map_w = is_l1 ? (is_host ? &tensor_map_l1_weights_host : &tensor_map_l1_weights)
                                      : (is_host ? &tensor_map_l2_weights_host : &tensor_map_l2_weights);
            const auto* map_s = is_l1 ? (is_host ? &tensor_map_l1_weights_sf_host : &tensor_map_l1_weights_sf)
                                      : (is_host ? &tensor_map_l2_weights_sf_host : &tensor_map_l2_weights_sf);

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);

                if (cute::elect_one_sync()) {
                    const uint32_t sf_row_block = n_idx / 128;
                    const uint64_t hint = is_host ? kHostWeightCacheHint : kWeightCacheHint;
                    const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K;
                    auto* b_dst = shared_storage.smem_b[stage_idx];
                    if (is_host and kHostWeightCacheHint != kWeightCacheHint) {
                        tma::copy<ROUTED_STAGE_K, LOAD_BLOCK_N, ROUTED_STAGE_K / 2, routed_dtype_t, false, kHostWeightCacheHint>(
                            map_w, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                    } else {
                        tma::copy<ROUTED_STAGE_K, LOAD_BLOCK_N, ROUTED_STAGE_K / 2, routed_dtype_t, false, kWeightCacheHint>(
                            map_w, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                    }
                    cute::SM100_TMA_2SM_LOAD_3D::copy(
                        map_s, full, hint, shared_storage.smem_sfb[stage_idx], 0, k_idx / 64, sf_row_block);

                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kRoutedBBytes + kRoutedSFBBytes) * 2 * kNumRoutedTilesPerStage);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == 2) {
        // ---- Warp 2: Leader CTA issues 2-CTA block-scaled tcgen05 MMAs ----
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (is_leader_cta) {
            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                routed_dtype_t, routed_dtype_t, float, cutlass::float_ue4m3_t,
                UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            auto routed_a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K, BLOCK_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_a[0]), 0, 0);
            auto routed_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, ROUTED_STAGE_K, ROUTED_STAGE_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_b[0]), 0, 0);
            const uint32_t routed_a_desc_lo = routed_a_desc.lo;
            const uint32_t routed_b_desc_lo = routed_b_desc.lo;

            DG_STATIC_ASSERT(UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256, "MMA shape");

            uint32_t current_iter_idx = 0;
            TaskInfo task_info;
            while (queue.get_next_task(task_info)) {
                const uint32_t num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                const uint32_t accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const uint32_t accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1u;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1u << 2) - 1u;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    if (cute::elect_one_sync()) {
                        constexpr uint32_t kNumKPerTile = BLOCK_K / 64;
                        #pragma unroll
                        for (uint32_t k = 0; k < ROUTED_STAGE_K / 64; ++k) {
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            if (k % kNumSFSubblocks == 0) {
                                #pragma unroll
                                for (uint32_t j = 0; j < kNumSFSubblocks; ++j) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < SF_BLOCK_M / 128; ++i) {
                                        mma::sm100::replace_smem_desc_addr(
                                            sf_desc,
                                            shared_storage.smem_sfa[stage_idx] + (k + j) * SF_BLOCK_M + i * 128);
                                        cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + j * (SF_BLOCK_M / 32) + i * 4);
                                    }
                                    mma::sm100::replace_smem_desc_addr(
                                        sf_desc,
                                        shared_storage.smem_sfb[stage_idx] + (k + j) * SF_BLOCK_N);
                                    cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + j * (SF_BLOCK_N / 32));
                                }
                            }
                            routed_a_desc.lo = routed_a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16 +
                                (k / kNumKPerTile) * (kRoutedABytes / 16) + (k % kNumKPerTile) * 2;
                            routed_b_desc.lo = routed_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16 + k * 2;
                            SM100_MMA_NVF4_2x1SM_SS::fma(
                                routed_b_desc, routed_a_desc, accum_stage_idx * UMMA_N,
                                k_block_idx > 0 or k > 0,
                                mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, 0, 0),
                                kTmemStartColOfSFB + (k % kNumSFSubblocks) * (SF_BLOCK_N / 32),
                                kTmemStartColOfSFA + (k % kNumSFSubblocks) * (SF_BLOCK_M / 32));
                        }
                    }
                    __syncwarp();
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1u);
                }
            }

            if (current_iter_idx > 0) {
                const uint32_t accum_phase_idx = ((current_iter_idx - 1u) / kNumEpilogueStages) & 1u;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1u) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == 3) {
        // ---- Warp 3: Leader CTA persistent two-part scheduler ----
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (is_leader_cta) {
            const uint32_t num_hbm_tiles = cute::min(static_cast<uint32_t>(args.num_tiles[0]), kNumMaxTiles);
            const uint32_t num_host_tiles = cute::min(static_cast<uint32_t>(args.num_tiles[1]), kNumMaxTiles - num_hbm_tiles);
            const uint32_t lane = (num_host_tiles > 0 and num_clusters > 1u)
                ? cute::min(args.lane_clusters, num_clusters - 1u)
                : 0u;
            if ((num_sms & 1u) != 0u or num_clusters == 0u or (num_host_tiles > 0 and lane == 0u)) {
                if (lane_idx == 0)
                    record_error_sys(args, kErrBadLaneConfig);
                asm volatile("trap;");
            }
            const uint32_t num_hbm_clusters = num_clusters - lane;
            const uint32_t cluster_idx = sm_idx / 2u;
            const bool is_lane = cluster_idx >= num_hbm_clusters;

            // Phases: 0 host GEMM1, 1 host GEMM2, 2 HBM GEMM1, 3 HBM GEMM2
            const auto num_tasks = [&](const uint32_t& ph) {
                return (ph < 2 ? num_host_tiles : num_hbm_tiles) * ((ph & 1u) ? kNumL2Clusters : kNumL1Clusters);
            };
            const auto counter = [&](const uint32_t& ph) {
                return args.task_counts + (ph == 0 ? kCtrHostL1 : ph == 1 ? kCtrHostL2 : ph == 2 ? kCtrHbmL1 : kCtrHbmL2);
            };
            const auto static_offset = [&](const uint32_t& ph) {
                return not kStaticFirstWave ? 0u : ph == 0 ? lane : ph == 2 ? num_hbm_clusters : 0u;
            };
            const uint32_t static_task = is_lane ? (cluster_idx - num_hbm_clusters) : cluster_idx;

            const bool steal = (args.flags & kMegaSteal) != 0u and num_host_tiles > 0;
            const uint32_t num_steps = is_lane ? 4u : (steal ? 4u : 2u);
            const auto phase_of = [&](const uint32_t& step) { return is_lane ? step : ((step + 2u) & 3u); };
            uint32_t step = 0, ph = phase_of(0);
            bool first = kStaticFirstWave, drained = is_lane;
            const auto claim = [&](uint32_t* count_ptr) {
                uint32_t result = 0;
                if (cute::elect_one_sync())
                    result = ptx::atomic_add(count_ptr, 1u);
                return ptx::exchange(result, 0);
            };

            while (true) {
                queue.wait_empty();

                uint32_t task_idx = 0;
                bool found = false;
                while (not found and step < num_steps) {
                    ph = phase_of(step);
                    if (num_tasks(ph) > 0) {
                        if (ph < 2 and not drained) {
                            queue.wait_drained();
                            drained = true;
                        }
                        task_idx = first ? static_task : (claim(counter(ph)) + static_offset(ph));
                        found = task_idx < num_tasks(ph);
                    }
                    first = false;
                    if (not found)
                        ++step;
                }
                if (not found)
                    break;

                const bool is_l1 = (ph == 0 or ph == 2);
                const bool is_host = (ph < 2);
                const uint32_t num_clusters_per_tile = is_l1 ? kNumL1Clusters : kNumL2Clusters;
                const uint32_t tile_idx = task_idx / num_clusters_per_tile + (is_host ? num_hbm_tiles : 0u);
                const uint32_t expert_idx = static_cast<uint32_t>(args.tile_expert[tile_idx]);
                const uint32_t valid_m = static_cast<uint32_t>(args.tile_end[tile_idx]) - tile_idx * BLOCK_M;

                TaskInfo task_info;
                task_info.block_phase = is_l1 ? BlockPhase::Linear1 : BlockPhase::Linear2;
                task_info.expert_idx = expert_idx;
                task_info.n_cluster_idx = task_idx % num_clusters_per_tile;
                task_info.tile_idx = tile_idx;
                task_info.valid_m = cute::min(valid_m, BLOCK_M);
                task_info.shape_n = is_l1 ? L1_SHAPE_N : L2_SHAPE_N;
                task_info.shape_k = is_l1 ? L1_SHAPE_K : L2_SHAPE_K;
                task_info.is_host = is_host ? 1u : 0u;
                queue.publish(task_info, lane_idx);
            }

            TaskInfo none;
            none.block_phase = BlockPhase::None;
            none.expert_idx = none.n_cluster_idx = none.tile_idx = none.valid_m = none.shape_n = none.shape_k = none.is_host = 0;
            queue.publish(none, lane_idx);
        }
    } else {
        // ---- Warps 4..11 (2 epilogue warpgroups): GEMM1 inline SwiGLU+NVFP4, GEMM2 down, and FP32 combine ----
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        const uint32_t epilogue_warp_idx = warp_idx - kNumNonEpilogueThreads / 32;
        const uint32_t epilogue_wg_idx = epilogue_warp_idx / 4;
        const uint32_t warp_idx_in_wg = epilogue_warp_idx % 4;

        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumAtoms = WG_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % ATOM_M == 0 and WG_BLOCK_M <= 32, "Invalid warpgroup block M");

        uint32_t current_iter_idx = 0;
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const uint32_t accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const uint32_t accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1u;

            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t tile_idx = task_info.tile_idx;
            const uint32_t m_idx = tile_idx * BLOCK_M;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const uint32_t n_idx = n_block_idx * BLOCK_N;
            const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
            const bool wg_row_valid = lane_idx < WG_BLOCK_M and wg_start_m + lane_idx < valid_m;
            uint64_t* l1_word = args.tile_words + 2 * tile_idx;
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const bool is_host = task_info.is_host != 0u;
            const uint32_t expert_idx = task_info.expert_idx;

            // Prefetch per-expert scales and per-row picks while UMMA is running.
            // HBM per-slot scale arrays are mutated concurrently by the 8-SM persistent mover
            // (and row_pick is produced per launch), so use L2-coherent ld.global.cg;
            // immutable Grace host scale arrays keep __ldg.
            const uint32_t row_pick_v = wg_row_valid
                ? static_cast<uint32_t>(ld_l2_s32(args.row_pick + m_idx + wg_start_m + lane_idx))
                : 0u;
            float o1_gate_scale = 0.0f, o1_up_scale = 0.0f, o2_scale = 0.0f;
            if (is_l1) {
                o1_gate_scale = is_host
                    ? __ldg(args.output1_gate_scale_host + expert_idx)
                    : ld_l2_f32(args.output1_gate_scale + expert_idx);
                o1_up_scale = is_host
                    ? __ldg(args.output1_scale_host + expert_idx)
                    : ld_l2_f32(args.output1_scale + expert_idx);
            } else {
                o2_scale = is_host
                    ? __ldg(args.output2_scale_host + expert_idx)
                    : ld_l2_f32(args.output2_scale + expert_idx);
            }

            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            queue.release_task_info();

            if (is_l1) {
                // TMEM -> registers: in TRT-LLM srcToDstBlk32RowMap shuffled layout, a lane (g = lane/4)
                // holds 2 output channels (2g, 2g+1) with paired (up, gate) [kUpFirst=true] or (gate, up).
                uint2 raw[kNumAtoms][4];
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++j) {
                    if (wg_start_m + j * ATOM_M < valid_m) {
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + wg_start_m + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr, raw[j][0].x, raw[j][0].y, raw[j][1].x, raw[j][1].y);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr | 0x00100000, raw[j][2].x, raw[j][2].y, raw[j][3].x, raw[j][3].y);
                    }
                }
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);

                // Each warp owns exactly one 16-channel block: act_block = n_block_idx * 4 + warp_idx_in_wg.
                // Inline SwiGLU + ModelOpt NVFP4 quantization directly into l2_acts and l2_sf (R128c4)!
                const uint32_t act_block = n_block_idx * (Config::L1_OUT_BLOCK_N / 16) + warp_idx_in_wg;
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++j) {
                    if (wg_start_m + j * ATOM_M >= valid_m)
                        break;
                    const uint32_t row_x = j * ATOM_M + (lane_idx % 4) * 2;
                    const uint32_t tile_row_x = wg_start_m + row_x;

                    float a[2][2];
                    #pragma unroll
                    for (uint32_t k = 0; k < 2; ++k) {
                        const float2 v0 = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 0]);
                        const float2 v1 = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 1]);
                        const float2 uv = kUpFirst ? v0 : v1;
                        const float2 gv = kUpFirst ? v1 : v0;
#ifdef KUIPER_MEGA_BF16_ACT_ROUND
                        const float g_x = __fmul_rn(gv.x, o1_gate_scale);
                        const float g_y = __fmul_rn(gv.y, o1_gate_scale);
                        const float u_x = __fmul_rn(uv.x, o1_gate_scale);
                        const float u_y = __fmul_rn(uv.y, o1_gate_scale);
                        const float a2_g = (o1_gate_scale != 0.0f) ? __fdiv_rn(o1_up_scale, o1_gate_scale) : 0.0f;
                        a[k][0] = __fmul_rn(swiglu::swiglu_bf16_round(g_x, u_x), a2_g);
                        a[k][1] = __fmul_rn(swiglu::swiglu_bf16_round(g_y, u_y), a2_g);
#else
                        const float g_x = __fmul_rn(gv.x, o1_gate_scale);
                        const float g_y = __fmul_rn(gv.y, o1_gate_scale);
                        const float u_x = __fmul_rn(uv.x, o1_up_scale);
                        const float u_y = __fmul_rn(uv.y, o1_up_scale);
                        a[k][0] = swiglu::swiglu_scaled(g_x, u_x);
                        a[k][1] = swiglu::swiglu_scaled(g_y, u_y);
#endif
                    }

                    // Reduce 16-block amax across the 8 lanes sharing (lane_idx % 4).
                    float m_x = fmaxf(fabsf(a[0][0]), fabsf(a[1][0]));
                    float m_y = fmaxf(fabsf(a[0][1]), fabsf(a[1][1]));
                    #pragma unroll
                    for (uint32_t i = 4; i < 32; i <<= 1) {
                        m_x = fmaxf(m_x, __shfl_xor_sync(0xffffffffu, m_x, i));
                        m_y = fmaxf(m_y, __shfl_xor_sync(0xffffffffu, m_y, i));
                    }

                    // ModelOpt NVFP4 block scale (a2_gscale already folded into output1_scale -> a_gscale=1.0f).
                    const swiglu::BlockQuant bq_x = swiglu::modelopt_nvfp4_block_scale(m_x, 1.0f);
                    const swiglu::BlockQuant bq_y = swiglu::modelopt_nvfp4_block_scale(m_y, 1.0f);

                    // Pack 2 channels per lane into 1 E2M1x2 byte, then gather 8 bytes across g=0..7 into lane_idx<4.
                    uint32_t bx = swiglu::e2m1_pair(__fmul_rn(a[0][0], bq_x.inv_scale), __fmul_rn(a[1][0], bq_x.inv_scale));
                    uint32_t by = swiglu::e2m1_pair(__fmul_rn(a[0][1], bq_y.inv_scale), __fmul_rn(a[1][1], bq_y.inv_scale));

                    bx |= (__shfl_xor_sync(0xffffffffu, bx, 4) << 8);
                    by |= (__shfl_xor_sync(0xffffffffu, by, 4) << 8);
                    bx |= (__shfl_xor_sync(0xffffffffu, bx, 8) << 16);
                    by |= (__shfl_xor_sync(0xffffffffu, by, 8) << 16);
                    const uint32_t bx_hi = __shfl_down_sync(0xffffffffu, bx, 16);
                    const uint32_t by_hi = __shfl_down_sync(0xffffffffu, by, 16);

                    if (lane_idx < 4u) {
                        if (tile_row_x < valid_m) {
                            *reinterpret_cast<uint2*>(
                                args.l2_acts + static_cast<uint64_t>(m_idx + tile_row_x) * (kIntermediateHidden / 2) + act_block * 8) =
                                make_uint2(bx, bx_hi);
                            args.l2_sf[(static_cast<uint64_t>(n_block_idx) * kNumSFTokens + tile_idx * 128 + tile_row_x * 4) * 4 +
                                       warp_idx_in_wg] = static_cast<uint8_t>(bq_x.scale_byte);
                        }
                        if (tile_row_x + 1u < valid_m) {
                            *reinterpret_cast<uint2*>(
                                args.l2_acts + static_cast<uint64_t>(m_idx + tile_row_x + 1u) * (kIntermediateHidden / 2) + act_block * 8) =
                                make_uint2(by, by_hi);
                            args.l2_sf[(static_cast<uint64_t>(n_block_idx) * kNumSFTokens + tile_idx * 128 + (tile_row_x + 1u) * 4) * 4 +
                                       warp_idx_in_wg] = static_cast<uint8_t>(bq_y.scale_byte);
                        }
                    }
                }

                // Make quantized l2_acts & l2_sf visible to TMA async proxy before publishing block bit.
                fence_proxy_async_global();
                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                if (epilogue_warp_idx == 0 and lane_idx == 0)
                    publish_bit(l1_word, 1ull << n_block_idx);
                __syncwarp();
            } else {
                // ---- GEMM 2 epilogue: down = bf16(S2 * output2_scale[e]), unweighted (gamma in combine) ----
                uint32_t raw[kNumAtoms][8];
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++j) {
                    if (wg_start_m + j * ATOM_M < valid_m) {
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + wg_start_m + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr, raw[j][0], raw[j][1], raw[j][2], raw[j][3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr | 0x00100000, raw[j][4], raw[j][5], raw[j][6], raw[j][7]);
                    }
                }
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);

                // In TRT-LLM srcToDstBlk32RowMap shuffled layout, a lane holds 4 consecutive output columns
                // 4*g..4*g+3 of rows 2*(lane%4) and 2*(lane%4)+1.
                const uint32_t col = n_idx + warp_idx_in_wg * 32 + (lane_idx / 4) * 4;
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++j) {
                    if (wg_start_m + j * ATOM_M >= valid_m)
                        break;
                    const uint32_t row_x = j * ATOM_M + (lane_idx % 4) * 2;
                    const uint32_t pick_x = ptx::exchange(row_pick_v, row_x);
                    const uint32_t pick_y = ptx::exchange(row_pick_v, row_x + 1u);

                    float v[8];
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i)
                        v[i] = __fmul_rn(__uint_as_float(raw[j][i]), o2_scale);
                    const __nv_bfloat162 x_lo = __floats2bfloat162_rn(v[0], v[2]);
                    const __nv_bfloat162 x_hi = __floats2bfloat162_rn(v[4], v[6]);
                    const __nv_bfloat162 y_lo = __floats2bfloat162_rn(v[1], v[3]);
                    const __nv_bfloat162 y_hi = __floats2bfloat162_rn(v[5], v[7]);
                    if (wg_start_m + row_x < valid_m) {
                        *reinterpret_cast<uint2*>(args.down + static_cast<uint64_t>(pick_x) * kHidden + col) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&x_lo), *reinterpret_cast<const uint32_t*>(&x_hi));
                    }
                    if (wg_start_m + row_x + 1u < valid_m) {
                        *reinterpret_cast<uint2*>(args.down + static_cast<uint64_t>(pick_y) * kHidden + col) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&y_lo), *reinterpret_cast<const uint32_t*>(&y_hi));
                    }
                }

                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                if (epilogue_warp_idx == 0 and lane_idx == 0)
                    publish_bit(l1_word + 1, 1ull << n_block_idx);
                __syncwarp();
            }
        }

        // All GEMM1 + GEMM2 weight reads on this CTA are complete.
        // If SM103 dynamic mover RCU epoch is bound, the last CTA exiting GEMM closes the epoch (odd -> even).
        if (args.layer_epoch != nullptr) {
            bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
            if (epilogue_warp_idx == 0 and lane_idx == 0) {
                __threadfence();
                uint32_t done_ctas = 0u;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(done_ctas)
                             : "l"(args.task_counts + kGemmDoneCtaWord)
                             : "memory");
                if (done_ctas == num_sms - 1u) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    uint32_t old_ep = 0u;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(old_ep)
                                 : "l"(args.layer_epoch)
                                 : "memory");
                }
            }
        }

        cudaTriggerProgrammaticLaunchCompletion();

        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // ---- Combine: FP32 weighted sum over HBM/Grace slots (+ optional shared_out) ----
        constexpr uint32_t kNumCombineChunks = Config::kNumCombineChunks;
        const uint32_t num_units = args.num_tokens * kNumCombineChunks;
        uint32_t* unit_counter = args.task_counts + kCtrCombine;
        if (epilogue_warp_idx == 0 and lane_idx == 0)
            shared_storage.combine_base = ptx::atomic_add(unit_counter, kNumEpilogueWarps);
        bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
        uint32_t unit = ptx::ld_shared(&shared_storage.combine_base) + epilogue_warp_idx;

        bool combine_timed_out = false;
        while (unit < num_units) {
            const uint32_t token_idx = unit / kNumCombineChunks;
            const uint32_t chunk_idx = unit - token_idx * kNumCombineChunks;
            const uint32_t col = chunk_idx * Config::kCombineCols + lane_idx * 8;

            const int32_t stored_row = lane_idx < kNumTopk ? args.src2dst[token_idx * kNumTopk + lane_idx] : -1;
            const float slot_gamma = lane_idx < kNumTopk ? args.slot_gammas[token_idx * kNumTopk + lane_idx] : 0.0f;

            // Wait for both GEMM 2 N-blocks of this 256-col chunk across all active HBM/Grace slots of token_idx.
            const uint64_t need = 3ull << (2 * chunk_idx);
            const uint64_t* l2_word = args.tile_words + 2 * (stored_row >= 0 ? static_cast<uint32_t>(stored_row) / BLOCK_M : 0u) + 1;
            bool l2_ok = false;
            if (not combine_timed_out) {
                l2_ok = spin_until_bounded(args, kErrL2WaitTimeout, [&]() {
                    return __all_sync(0xffffffffu, stored_row < 0 or (ld_acquire_gpu(l2_word) & need) == need);
                });
                if (not l2_ok)
                    combine_timed_out = true;
            }

            float acc[8];
            #pragma unroll
            for (uint32_t v = 0; v < 8; ++v)
                acc[v] = 0.0f;

            if (l2_ok) {
                uint4 rows[kNumTopk];
                #pragma unroll
                for (uint32_t slot = 0; slot < kNumTopk; ++slot) {
                    const int32_t r = __shfl_sync(0xffffffffu, stored_row, slot);
                    if (r >= 0)
                        rows[slot] = ld_l2(args.down + static_cast<uint64_t>(token_idx * kNumTopk + slot) * kHidden + col);
                }

                #pragma unroll
                for (uint32_t slot = 0; slot < kNumTopk; ++slot) {
                    const int32_t r = __shfl_sync(0xffffffffu, stored_row, slot);
                    if (r >= 0) {
                        const float g = __shfl_sync(0xffffffffu, slot_gamma, slot);
                        const uint32_t w[4] = {rows[slot].x, rows[slot].y, rows[slot].z, rows[slot].w};
                        #pragma unroll
                        for (uint32_t v = 0; v < 4; ++v) {
                            acc[2 * v] = __fmaf_rn(g, __uint_as_float(w[v] << 16), acc[2 * v]);
                            acc[2 * v + 1] = __fmaf_rn(g, __uint_as_float(w[v] & 0xffff0000u), acc[2 * v + 1]);
                        }
                    }
                }
            }

            if (args.shared_out != nullptr) {
                const uint4 sh = *reinterpret_cast<const uint4*>(
                    args.shared_out + static_cast<uint64_t>(token_idx) * kHidden + col);
                const uint32_t sw[4] = {sh.x, sh.y, sh.z, sh.w};
                #pragma unroll
                for (uint32_t v = 0; v < 4; ++v) {
                    acc[2 * v] = __fadd_rn(acc[2 * v], __uint_as_float(sw[v] << 16));
                    acc[2 * v + 1] = __fadd_rn(acc[2 * v + 1], __uint_as_float(sw[v] & 0xffff0000u));
                }
            }

            uint4 out;
            uint32_t* o = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (uint32_t v = 0; v < 4; ++v) {
                const __nv_bfloat162 pair = __floats2bfloat162_rn(acc[2 * v], acc[2 * v + 1]);
                o[v] = *reinterpret_cast<const uint32_t*>(&pair);
            }
            *reinterpret_cast<uint4*>(static_cast<nv_bfloat16*>(y) + static_cast<uint64_t>(token_idx) * kHidden + col) = out;

            uint32_t next = num_units;
            if (lane_idx == 0 and ld_relaxed_gpu(unit_counter) < num_units)
                next = ptx::atomic_add(unit_counter, 1u);
            unit = __shfl_sync(0xffffffffu, next, 0);
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "sm100_glm53_nvfp4_mega_impl requires SM100/SM103");
#endif
}

#endif  // __CUDACC__

}  // namespace kuiper_mega
