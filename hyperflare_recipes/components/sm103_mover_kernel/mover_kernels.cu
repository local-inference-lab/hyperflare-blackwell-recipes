// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 GPU-side persistent expert mover (1D TMA cp.async.bulk over NVLink-C2C
// HOST_NUMA VMM), lock-free MPSC prefetch ring buffer, and Dekker/Epoch-RCU
// layer-enter snapshot kernel.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace flare::sm103_mover {

static constexpr uint32_t kTmaChunkBytes = 16384u;     // 16 KiB x 12 stages (3 warps x 4 stages) = 192 KiB dynamic SMEM
static constexpr uint32_t kTmaWarps = 3u;
static constexpr uint32_t kTmaStagesPerWarp = 4u;
static constexpr uint32_t kTmaStages = kTmaWarps * kTmaStagesPerWarp;
static constexpr uint32_t kMoverBlockThreads = 256u;   // 8 warps (warps 0..6 drive independent TMA pipelines)
static constexpr uint32_t kMaxPredictExperts = 1024u;
static constexpr uint32_t kNumStageSlots = 4u;
static constexpr uint32_t kStageSlotMask = kNumStageSlots - 1u;
static constexpr uint32_t kPredictRingSize = 64u;
static constexpr uint32_t kPredictRingMask = kPredictRingSize - 1u;
static constexpr uint32_t kMaxPredictRoutes = 2048u; // covers up to 256 rows x 8 topk
static constexpr uint32_t kLayerFlagGlobalPool = 1u;
static constexpr uint32_t kUrgentCountShadowAdmit = 0x80000000u;

__device__ __forceinline__ int32_t pack_global_owner(uint32_t layer_idx, int32_t expert) {
    return static_cast<int32_t>((layer_idx << 16) | (static_cast<uint32_t>(expert) & 0xFFFFu));
}

__device__ __forceinline__ uint32_t unpack_global_layer(int32_t owner) {
    return static_cast<uint32_t>(owner) >> 16;
}

__device__ __forceinline__ int32_t unpack_global_expert(int32_t owner) {
    return owner & 0xFFFF;
}

struct alignas(64) LayerMoverDesc {
    uint64_t host_planes[4];     // HOST_NUMA base pointers: gate_up, gate_up_sf, down, down_sf
    uint64_t hbm_planes[4];      // HBM pool base pointers: gate_up, gate_up_sf, down, down_sf
    uint64_t plane_row_bytes[4]; // 16-byte-aligned byte stride per expert row
    uint64_t live_slot_map;      // int32_t[num_experts] in HBM (-1 = cold, >= 0 = HBM slot)
    uint64_t slot_owner;         // int32_t[num_hbm_slots] in HBM (-1 = spare/free)
    uint64_t layer_epoch;        // uint32_t* in HBM (even = idle, odd = active)
    uint32_t num_experts;
    uint32_t num_hbm_slots;
    uint32_t victim_cursor;      // clock-hand cursor in [0, num_hbm_slots)
    uint32_t num_host_experts;   // movable experts in [0, num_host_experts); [num_host_experts, num_experts) pinned HBM-only
    uint64_t predictor_state;    // PredictorLayerState* in HBM (0 if predictor not attached)
    uint64_t hbm_w13_scale;      // optional pre-expanded F8_128x4 [num_hbm_slots, scale_rows13, scale_cols13]
    uint64_t hbm_w2_scale;       // optional pre-expanded F8_128x4 [num_hbm_slots, scale_rows2, scale_cols2]
    uint32_t scale_rows13;       // 2 * intermediate_size (multiple of 128)
    uint32_t scale_cols13;       // hidden_size / 16 (multiple of 4)
    uint32_t scale_rows2;        // hidden_size (multiple of 128)
    uint32_t scale_cols2;        // intermediate_size / 16 (multiple of 4)
    uint64_t csf_scratch_mode;   // 1 if hbm_planes[3] is a 1-row scratch buffer (dst_row = 0 on swap)
    uint32_t pool_flags;         // bit 0: kLayerFlagGlobalPool (shared cross-layer HBM slot arena)
    uint32_t reserved_spares;    // 0 = 1-for-1 swap; > 0 = pure growth when free spares below limit > reserved_spares
    uint64_t warm_order;         // optional const int32_t[num_host_experts] priority list for idle elastic warm-fill (0 = off)
    uint64_t _reserved[7];
};

static_assert(sizeof(LayerMoverDesc) == 256, "LayerMoverDesc layout mismatch");
static_assert(offsetof(LayerMoverDesc, predictor_state) == 136, "LayerMoverDesc predictor_state offset mismatch");
static_assert(offsetof(LayerMoverDesc, hbm_w13_scale) == 144, "LayerMoverDesc hbm_w13_scale offset mismatch");
static_assert(offsetof(LayerMoverDesc, pool_flags) == 184, "LayerMoverDesc pool_flags offset mismatch");
static_assert(offsetof(LayerMoverDesc, reserved_spares) == 188, "LayerMoverDesc reserved_spares offset mismatch");
static_assert(offsetof(LayerMoverDesc, warm_order) == 192, "LayerMoverDesc warm_order offset mismatch");

struct alignas(16) MoverRequest {
    uint32_t layer_idx;
    int32_t  expert_in;
    int32_t  victim_expert; // -1 = choose resident victim via clock hand
    uint32_t seq;           // MPSC publication tag: queue index + 1
};

static_assert(sizeof(MoverRequest) == 16, "MoverRequest layout mismatch");

struct alignas(64) StageRequest {
    uint64_t dst_planes[4]; // HBM staging destination planes
    uint64_t staged_mask;   // min_cold >= 1: int32_t[num_host_experts] output; min_cold == 0: const int32_t* cold_src_experts list
    uint32_t layer_idx;     // layer index in LayerMoverDesc[]
    uint32_t min_cold;      // >= 1: full live_slot_map scan; 0: selective list mode
    uint32_t req_seq;       // monotonic request sequence (published with release)
    uint32_t done_seq;      // worker release-stores req_seq when copy completes
    uint32_t staged_count;     // number of cold experts copied into dst_planes (input count when min_cold == 0)
    uint32_t max_staged_rows;  // 0 = sparse dst_row=row; > 0 = compact dst_row=0..cold_count-1
};

static_assert(sizeof(StageRequest) == 64, "StageRequest layout mismatch");
static_assert(offsetof(StageRequest, staged_mask) == 32, "StageRequest staged_mask offset mismatch");
static_assert(offsetof(StageRequest, min_cold) == 44, "StageRequest min_cold offset mismatch");
static_assert(offsetof(StageRequest, req_seq) == 48, "StageRequest req_seq offset mismatch");
static_assert(offsetof(StageRequest, done_seq) == 52, "StageRequest done_seq offset mismatch");
static_assert(offsetof(StageRequest, staged_count) == 56, "StageRequest staged_count offset mismatch");
static_assert(offsetof(StageRequest, max_staged_rows) == 60, "StageRequest max_staged_rows offset mismatch");

struct alignas(64) PredictEntry {
    uint32_t seq;                       // MPSC publication tag: queue index + 1
    uint32_t layer_idx;
    uint32_t num_routes;
    uint32_t _pad;
    int16_t  routes[kMaxPredictRoutes]; // routed expert IDs (-1 = padded)
};

static_assert(sizeof(PredictEntry) == 4160, "PredictEntry layout mismatch");

struct alignas(64) MoverQueueHeader {
    uint32_t head;
    uint32_t tail;
    uint32_t mask;
    uint32_t barrier_count;
    uint32_t barrier_sense;
    uint32_t active_stop;
    uint32_t active_layer;
    int32_t  active_expert_in;
    int32_t  active_spare_slot;
    int32_t  active_victim_expert;
    int32_t  active_victim_slot;
    uint32_t active_victim_layer; // victim's owning layer (== active_layer in per-layer mode)
    uint64_t predict_hits;
    uint64_t predict_misses;
    uint64_t predict_enqueues;
    uint64_t _pad1;
    uint32_t worker_running;     // 1 while persistent worker is active on green context
    uint32_t stage_req_seq;      // monotonic prefill-stage request sequence
    uint32_t stage_head_seq;     // next prefill-stage sequence for worker to consume
    uint32_t stage_in_flight;    // active prefill-stage count (pauses decode swaps while > 0)
    uint32_t active_cmd;         // 0 = stop, 1 = decode swap, 2 = prefill stage
    uint32_t active_stage_slot;  // active slot index in stage_slots[0..3]
    uint32_t active_cold_count;  // active cold row count in stage_cold_rows[]
    uint32_t global_victim_cursor; // clock-hand cursor in [0, global_total_slots)
    uint32_t global_pool_mode;     // 1 when layers participate in shared cross-layer HBM slot pools
    uint32_t global_total_slots;   // shared slot count when all layers share one pool (else max pool slots)
    uint32_t _pad2[2];
    StageRequest stage_slots[kNumStageSlots];
    int32_t stage_cold_rows[kMaxPredictExperts];
    uint32_t predict_head;       // consumer head for worker-offloaded predictor ring
    uint32_t predict_tail;       // producer tail for worker-offloaded predictor ring
    uint32_t urgent_seq;         // even = published urgent pre-attn prefetch, odd = compute writing
    uint32_t urgent_consumed;    // last urgent_seq processed by worker
    uint32_t urgent_layer;       // MoE layer index [0, num_layers)
    uint32_t urgent_count;       // 0..4 cold experts to prefetch before MLA ends
    int32_t  urgent_experts[4];  // cold expert IDs to prefetch into spare slots
    uint32_t _pad3[6];
    PredictEntry predict_ring[kPredictRingSize];
};

static_assert(sizeof(MoverQueueHeader) == 270784, "MoverQueueHeader layout mismatch");
static_assert(offsetof(MoverQueueHeader, active_victim_layer) == 44, "MoverQueueHeader active_victim_layer offset mismatch");
static_assert(offsetof(MoverQueueHeader, worker_running) == 80, "MoverQueueHeader worker_running offset mismatch");
static_assert(offsetof(MoverQueueHeader, stage_req_seq) == 84, "MoverQueueHeader stage_req_seq offset mismatch");
static_assert(offsetof(MoverQueueHeader, stage_head_seq) == 88, "MoverQueueHeader stage_head_seq offset mismatch");
static_assert(offsetof(MoverQueueHeader, stage_in_flight) == 92, "MoverQueueHeader stage_in_flight offset mismatch");
static_assert(offsetof(MoverQueueHeader, global_victim_cursor) == 108, "MoverQueueHeader global_victim_cursor offset mismatch");
static_assert(offsetof(MoverQueueHeader, global_pool_mode) == 112, "MoverQueueHeader global_pool_mode offset mismatch");
static_assert(offsetof(MoverQueueHeader, global_total_slots) == 116, "MoverQueueHeader global_total_slots offset mismatch");
static_assert(offsetof(MoverQueueHeader, stage_slots) == 128, "MoverQueueHeader stage_slots offset mismatch");
static_assert(offsetof(MoverQueueHeader, stage_cold_rows) == 384, "MoverQueueHeader stage_cold_rows offset mismatch");
static_assert(offsetof(MoverQueueHeader, predict_ring) == 4544, "MoverQueueHeader predict_ring offset mismatch");

struct alignas(64) PredictorLayerState {
    uint64_t scores;            // uint32_t[num_host_experts] fixed-point decayed cold-miss score (1 cold miss = 256)
    uint64_t last_seen;         // uint32_t[num_host_experts] monotonic step clock of last HBM hit or physical install
    uint64_t born;              // uint32_t[num_host_experts] bit 31 = was_resident, bits 0..30 = install step clock
    uint64_t cooldown;          // uint32_t[num_host_experts] monotonic step clock of last enqueue
    uint32_t step_clock;        // initialized >= max(1, cooldown_steps, min_age_steps, interval_steps); incremented on active steps
    uint32_t last_enqueue_step; // monotonic step clock of the most recent enqueue wave for this layer
    uint32_t layer_idx;
    uint32_t decay_shift;       // e.g. 6 -> score -= score >> 6 (64-step exponential decay window)
    uint32_t promote_threshold; // fixed-point cold-miss score threshold (256 = 1.0 miss)
    uint32_t min_age_steps;     // minimum resident age in active steps before a newly installed expert is evictable
    uint32_t interval_steps;    // minimum active steps between enqueue waves for this layer
    uint32_t cooldown_steps;    // minimum active steps before re-enqueuing the same cold expert
    uint32_t max_enqueues;      // cap on swap requests enqueued per layer invocation (<= 4)
    uint32_t max_predict_rows;      // skip scoring/enqueueing when num_rows > max_predict_rows
    uint32_t num_host_experts;      // movable host-backed experts [0, num_host_experts); >= num_host_experts are pinned HBM-only
    uint32_t max_score_multiplier;  // 0 = uncapped TinyLFU (fb = sc >> 9); > 0 = bounded decayed-LRU (cap = mult * promote_threshold)
    uint64_t best_vic_keys[4];      // cached top-4 coldest eligible victim keys in this layer (~0ull = empty)
    uint32_t cur_resident_slots;    // live movable HBM slots currently owned by this layer (global-pool mode)
    uint32_t min_resident_slots;    // per-layer resident slot floor in global-pool mode (default 1)
    uint32_t _pad_tail[2];
};

static_assert(sizeof(PredictorLayerState) == 128, "PredictorLayerState layout mismatch");
static_assert(offsetof(PredictorLayerState, max_score_multiplier) == 76, "PredictorLayerState max_score_multiplier offset mismatch");
static_assert(offsetof(PredictorLayerState, best_vic_keys) == 80, "PredictorLayerState best_vic_keys offset mismatch");
static_assert(offsetof(PredictorLayerState, cur_resident_slots) == 112, "PredictorLayerState cur_resident_slots offset mismatch");
static_assert(offsetof(PredictorLayerState, min_resident_slots) == 116, "PredictorLayerState min_resident_slots offset mismatch");

__device__ __forceinline__ uint32_t predictor_max_score(uint32_t promote_threshold, uint32_t max_score_mult) {
    if (max_score_mult == 0u) return 0x7FFFFFFFu;
    return (promote_threshold <= (0x7FFFFFFFu / max_score_mult))
        ? (promote_threshold * max_score_mult)
        : 0x7FFFFFFFu;
}

__device__ __forceinline__ uint32_t predictor_victim_bucket(
    uint32_t sc, uint32_t promote_threshold, uint32_t max_score_mult
) {
    if (max_score_mult == 0u) {
        return (sc >> 9) < 0xFFFFu ? (sc >> 9) : 0xFFFFu;
    }
    return (sc < promote_threshold) ? 0u : ((sc >> 6) < 0xFFFFu ? (sc >> 6) : 0xFFFFu);
}

__device__ __forceinline__ void worker_grid_barrier(MoverQueueHeader* hdr, uint32_t& local_sense) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t target_sense = local_sense ^ 1u;
        uint32_t arrived = 0;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(arrived) : "l"(&hdr->barrier_count) : "memory");
        if (arrived + 1u == gridDim.x) {
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;"
                         :: "l"(&hdr->barrier_count) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(&hdr->barrier_sense), "r"(target_sense) : "memory");
        } else {
            uint32_t cur = 0;
            do {
                asm volatile("nanosleep.u32 32;");
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(cur) : "l"(&hdr->barrier_sense) : "memory");
            } while (cur != target_sense);
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }
        local_sense = target_sense;
    }
    __syncthreads();
}

__device__ __forceinline__ void mover_decode_csf_plane_warp(
    const uint8_t* __restrict__ row_ptr,
    uint8_t* __restrict__ output,
    uint32_t rows,
    uint32_t columns,
    uint32_t off_bases,
    uint32_t off_codes,
    uint32_t off_page_bases,
    uint32_t off_offsets,
    uint32_t off_rec_pos,
    uint32_t off_rec_val,
    int32_t dst_slot,
    uint32_t group,
    uint32_t groups,
    uint32_t lane,
    uint8_t* __restrict__ smem_group
) {
    const uint32_t col_groups = columns >> 2;
    const uint32_t row_group = group / col_groups;
    const uint32_t base_word = reinterpret_cast<const uint32_t*>(
        row_ptr + off_bases + static_cast<uint64_t>(row_group) * 128ull)[lane];
    const uint64_t packed = reinterpret_cast<const uint64_t*>(
        row_ptr + off_codes + static_cast<uint64_t>(group) * 256ull)[lane];

    uint4 out_vec;
    uint32_t* vals = reinterpret_cast<uint32_t*>(&out_vec);
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t raw16 = static_cast<uint32_t>(packed >> (q * 16u));
        const uint32_t off4 = __byte_perm(raw16, raw16 >> 4u, 0x5140u) & 0x0F0F0F0Fu;
        const uint32_t b4 = __byte_perm(base_word, base_word, q * 0x1111u);
        vals[q] = b4 + off4;
    }

    const uint32_t page = group >> 5;
    uint32_t begin = 0u, end = 0u;
    if (lane == 0u) {
        const uint32_t page_base = reinterpret_cast<const uint32_t*>(
            row_ptr + off_page_bases + static_cast<uint64_t>(page) * 4ull)[0];
        const uint16_t* pref_ptr = reinterpret_cast<const uint16_t*>(row_ptr + off_offsets);
        const uint32_t pref_idx = group + page;
        begin = page_base + static_cast<uint32_t>(pref_ptr[pref_idx]);
        end   = page_base + static_cast<uint32_t>(pref_ptr[pref_idx + 1u]);
    }
    begin = __shfl_sync(0xFFFFFFFFu, begin, 0);
    end   = __shfl_sync(0xFFFFFFFFu, end, 0);

    const uint64_t dst_group_byte =
        (static_cast<uint64_t>(dst_slot) * static_cast<uint64_t>(groups) + group) * 512ull;
    if (begin == end) {
        reinterpret_cast<uint4*>(output + dst_group_byte)[lane] = out_vec;
        return;
    }

    reinterpret_cast<uint4*>(smem_group)[lane] = out_vec;
    __syncwarp();
    const uint16_t* rec_pos = reinterpret_cast<const uint16_t*>(row_ptr + off_rec_pos);
    const uint8_t*  rec_val = row_ptr + off_rec_val;
    for (uint32_t idx = begin + lane; idx < end; idx += 32u) {
        const uint32_t pos = static_cast<uint32_t>(rec_pos[idx]);
        const uint32_t r = pos >> 2;
        const uint32_t c = pos & 3u;
        const uint32_t f8_off = ((r & 31u) << 4) | ((r >> 5) << 2) | c;
        smem_group[f8_off] = rec_val[idx];
    }
    __syncwarp();
    reinterpret_cast<uint4*>(output + dst_group_byte)[lane] =
        reinterpret_cast<const uint4*>(smem_group)[lane];
}

__device__ __forceinline__ void mover_expand_csf_row_grid(
    const LayerMoverDesc& L,
    int32_t dst_slot,
    uint8_t* __restrict__ smem_base
) {
    const uint64_t csf_row_off =
        (L.csf_scratch_mode != 0ull) ? 0ull : (static_cast<uint64_t>(dst_slot) * L.plane_row_bytes[3]);
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(L.hbm_planes[3]) + csf_row_off;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(row_ptr);
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_warp = blockIdx.x * 8u + warp_id;
    const uint32_t total_warps = gridDim.x * 8u;
    uint8_t* smem_group = smem_base + warp_id * 512u;

    const uint32_t groups13 = (L.scale_rows13 >> 7) * (L.scale_cols13 >> 2);
    uint8_t* out13 = reinterpret_cast<uint8_t*>(L.hbm_w13_scale);
    for (uint32_t g = g_warp; g < groups13; g += total_warps) {
        mover_decode_csf_plane_warp(
            row_ptr, out13, L.scale_rows13, L.scale_cols13,
            hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5],
            dst_slot, g, groups13, lane, smem_group
        );
    }

    const uint32_t groups2 = (L.scale_rows2 >> 7) * (L.scale_cols2 >> 2);
    uint8_t* out2 = reinterpret_cast<uint8_t*>(L.hbm_w2_scale);
    for (uint32_t g = g_warp; g < groups2; g += total_warps) {
        mover_decode_csf_plane_warp(
            row_ptr, out2, L.scale_rows2, L.scale_cols2,
            hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11],
            dst_slot, g, groups2, lane, smem_group
        );
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

__device__ __forceinline__ void store_metric_sys(uint64_t* metrics, uint32_t metrics_count, uint32_t idx, uint64_t value) {
    if (metrics != nullptr && idx < metrics_count) {
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(metrics + idx), "l"(value) : "memory");
    }
}

__device__ __forceinline__ void store_metric_sys_relaxed(uint64_t* metrics, uint32_t metrics_count, uint32_t idx, uint64_t value) {
    if (metrics != nullptr && idx < metrics_count) {
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(metrics + idx), "l"(value) : "memory");
    }
}

__global__ void sm103_layer_enter_kernel(
    const int32_t* __restrict__ live_slot_map,
    int32_t* __restrict__ active_slot_map,
    uint32_t* __restrict__ layer_epoch,
    uint32_t num_experts
) {
    if (blockIdx.x != 0) return;
    if (threadIdx.x == 0) {
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        int32_t slot = -1;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                     : "=r"(slot) : "l"(live_slot_map + e) : "memory");
        active_slot_map[e] = slot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

__global__ void sm103_layer_enter_snapshot_kernel(
    const int32_t* __restrict__ live_slot_map,
    int32_t* __restrict__ active_slot_map,
    uint32_t* __restrict__ layer_epoch,
    uint32_t num_experts
) {
    if (blockIdx.x != 0) return;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    __syncthreads();
    const bool vec4_ok =
        ((num_experts & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(live_slot_map) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(active_slot_map) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t num_vec4 = num_experts >> 2;
        const int4* live4 = reinterpret_cast<const int4*>(live_slot_map);
        int4* active4 = reinterpret_cast<int4*>(active_slot_map);
        for (uint32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
            int4 vals;
            asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                         : "l"(live4 + v) : "memory");
            active4[v] = vals;
        }
    } else {
        for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
            int32_t slot = -1;
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(slot) : "l"(live_slot_map + e) : "memory");
            active_slot_map[e] = slot;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

// Advance prefill-stage sequence without ever emitting 0u (the "no request" sentinel).
// Wrapping 0xFFFFFFFFu -> kNumStageSlots (4u) preserves (seq - 1u) & kStageSlotMask == 3u
// so slot indices advance +1 mod 4 across wraparound without colliding with active slot tags.
__device__ __forceinline__ uint32_t advance_stage_seq(uint32_t cur) {
    const uint32_t next = cur + 1u;
    return next == 0u ? kNumStageSlots : next;
}

__device__ __forceinline__ uint32_t try_reserve_stage_slot(MoverQueueHeader* hdr) {
    // Only advance stage_req_seq once the worker is active, FIFO depth < kNumStageSlots,
    // and the target slot has completed its prior occupant. Cancelling during backpressure
    // therefore never leaves an unpublished sequence hole in the strict FIFO.
    while (true) {
        uint32_t running = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(running) : "l"(&hdr->worker_running) : "memory");
        if (running == 0u) {
            return 0u;
        }
        uint32_t cur = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(cur) : "l"(&hdr->stage_req_seq) : "memory");
        const uint32_t next = advance_stage_seq(cur);
        uint32_t head_seq = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(head_seq) : "l"(&hdr->stage_head_seq) : "memory");
        uint32_t pending = 0u;
        uint32_t probe = head_seq;
        while (probe != cur && pending < kNumStageSlots) {
            probe = advance_stage_seq(probe);
            pending += 1u;
        }
        StageRequest* slot = &hdr->stage_slots[(next - 1u) & kStageSlotMask];
        uint32_t cur_req = 0u, cur_done = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_req) : "l"(&slot->req_seq) : "memory");
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_done) : "l"(&slot->done_seq) : "memory");
        if (probe != cur || pending >= kNumStageSlots || cur_done != cur_req) {
            asm volatile("nanosleep.u32 32;");
            continue;
        }
        uint32_t obs = 0u;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(obs)
                     : "l"(&hdr->stage_req_seq), "r"(cur), "r"(next)
                     : "memory");
        if (obs == cur) {
            return next;
        }
    }
}

__global__ void sm103_stage_request_kernel(
    MoverQueueHeader* __restrict__ hdr,
    uint32_t layer_idx,
    uint64_t dst_plane0,
    uint64_t dst_plane1,
    uint64_t dst_plane2,
    uint64_t dst_plane3,
    int32_t* __restrict__ staged_mask,
    uint32_t* __restrict__ req_seq_out,
    uint32_t num_host_experts,
    uint32_t min_cold,
    uint32_t max_staged_rows
) {
    if (blockIdx.x != 0) return;
    __shared__ uint32_t s_running;
    if (threadIdx.x == 0) {
        const uint32_t seq = try_reserve_stage_slot(hdr);
        if (seq == 0u) {
            s_running = 0u;
            *req_seq_out = 0u;
        } else {
            s_running = 1u;
            const uint32_t s = (seq - 1u) & kStageSlotMask;
            StageRequest* slot = &hdr->stage_slots[s];
            [[maybe_unused]] uint32_t dummy = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(dummy) : "l"(&hdr->stage_in_flight) : "memory");
            slot->dst_planes[0] = dst_plane0;
            slot->dst_planes[1] = dst_plane1;
            slot->dst_planes[2] = dst_plane2;
            slot->dst_planes[3] = dst_plane3;
            slot->staged_mask = reinterpret_cast<uint64_t>(staged_mask);
            slot->layer_idx = layer_idx;
            slot->min_cold = min_cold;
            slot->staged_count = 0u;
            slot->max_staged_rows = max_staged_rows;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(&slot->req_seq), "r"(seq) : "memory");
            *req_seq_out = seq;
        }
    }
    __syncthreads();
    if (s_running == 0u) {
        for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
            staged_mask[e] = 0;
        }
    }
}

__global__ void sm103_selective_stage_request_kernel(
    MoverQueueHeader* __restrict__ hdr,
    uint32_t layer_idx,
    uint64_t dst_plane0,
    uint64_t dst_plane1,
    uint64_t dst_plane2,
    uint64_t dst_plane3,
    uint64_t row_bytes0,
    uint64_t row_bytes1,
    uint64_t row_bytes2,
    uint64_t row_bytes3,
    const int32_t* __restrict__ cold_src_experts,
    const int32_t* __restrict__ cold_active_count,
    const int32_t* __restrict__ dst_offset_ptr,
    uint32_t* __restrict__ req_seq_out,
    uint32_t max_staged_rows,
    uint32_t max_list_rows
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t raw_cnt = *cold_active_count;
    const int32_t raw_off = (dst_offset_ptr != nullptr) ? *dst_offset_ptr : 0;
    const uint32_t off = (raw_off > 0) ? static_cast<uint32_t>(raw_off) : 0u;
    if (raw_cnt <= 0 || off >= max_staged_rows || max_list_rows == 0u) {
        *req_seq_out = 0u;
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint32_t rem_rows = max_staged_rows - off;
    const uint32_t list_cap = rem_rows < max_list_rows ? rem_rows : max_list_rows;
    const uint32_t capped = static_cast<uint32_t>(raw_cnt) <= list_cap
        ? static_cast<uint32_t>(raw_cnt)
        : list_cap;
    const uint32_t seq = try_reserve_stage_slot(hdr);
    if (seq == 0u) {
        *req_seq_out = 0u;
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint32_t s = (seq - 1u) & kStageSlotMask;
    StageRequest* slot = &hdr->stage_slots[s];
    [[maybe_unused]] uint32_t dummy = 0u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(dummy) : "l"(&hdr->stage_in_flight) : "memory");
    const uint64_t off64 = static_cast<uint64_t>(off);
    slot->dst_planes[0] = dst_plane0 + off64 * row_bytes0;
    slot->dst_planes[1] = dst_plane1 + off64 * row_bytes1;
    slot->dst_planes[2] = dst_plane2 + off64 * row_bytes2;
    slot->dst_planes[3] = dst_plane3 + off64 * row_bytes3;
    slot->staged_mask = reinterpret_cast<uint64_t>(cold_src_experts);
    slot->layer_idx = layer_idx;
    slot->min_cold = 0u;
    slot->staged_count = capped;
    slot->max_staged_rows = rem_rows;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(&slot->req_seq), "r"(seq) : "memory");
    *req_seq_out = seq;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_layer_enter_staged_kernel(
    const int32_t* __restrict__ live_slot_map,
    const int32_t* __restrict__ base_control,
    int32_t* __restrict__ staged_control,
    uint32_t* __restrict__ layer_epoch,
    const int32_t* __restrict__ staged_mask,
    uint64_t staged_plane0,
    uint64_t staged_plane1,
    uint64_t staged_plane2,
    uint64_t staged_plane3,
    uint32_t num_experts,
    uint32_t num_host_experts,
    uint32_t min_cold,
    uint32_t has_host_lane_counters,
    MoverQueueHeader* __restrict__ queue_hdr,
    const uint32_t* __restrict__ req_seq_ptr,
    uint32_t compact_staging
) {
    if (blockIdx.x != 0) return;

    __shared__ uint32_t s_staged_count;
    __shared__ uint32_t s_missed;
    __shared__ uint32_t s_waited_worker;

    if (threadIdx.x == 0) {
        s_staged_count = 0u;
        s_missed = 0u;
        s_waited_worker = 0u;
        if (queue_hdr != nullptr && req_seq_ptr != nullptr) {
            const uint32_t seq = *req_seq_ptr;
            if (seq != 0u) {
                s_waited_worker = 1u;
                StageRequest* slot = &queue_hdr->stage_slots[(seq - 1u) & kStageSlotMask];
                while (true) {
                    uint32_t done = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                 : "=r"(done) : "l"(&slot->done_seq) : "memory");
                    if (done == seq) break;
                    uint32_t running = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                 : "=r"(running) : "l"(&queue_hdr->worker_running) : "memory");
                    if (running == 0u) {
                        s_missed = 1u;
                        break;
                    }
                    asm volatile("nanosleep.u32 32;");
                }
            }
        }
        // Dekker half 1: mark layer ACTIVE (even -> odd) and fence SC before reading live_slot_map.
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    if (threadIdx.x < 16u) {
        staged_control[threadIdx.x] = base_control[threadIdx.x];
    }
    __syncthreads();

    const uint32_t host_limit = num_host_experts <= num_experts ? num_host_experts : num_experts;
    int32_t* active_slot_map = staged_control + 16;
    uint32_t local_staged = 0u;
    uint32_t local_missed = 0u;
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        int32_t slot = -1;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                     : "=r"(slot) : "l"(live_slot_map + e) : "memory");
        active_slot_map[e] = slot;
        if (e < host_limit) {
            const int32_t present = staged_mask[e];
            if (present != 0) {
                local_staged += 1u;
            } else if (slot < 0) {
                // Rare race: background mover evicted expert e between stager.start() and Dekker enter.
                // Fall back to mapped-host pointers for this layer invocation so output stays bit-exact.
                local_missed = 1u;
            }
        }
    }
    if (local_staged > 0u) {
        atomicAdd(&s_staged_count, local_staged);
    }
    if (local_missed != 0u) {
        atomicOr(&s_missed, 1u);
    }
    __syncthreads();

    const bool use_staged = (s_missed == 0u && s_staged_count >= min_cold);
    if (use_staged && compact_staging != 0u) {
        for (uint32_t e = threadIdx.x; e < host_limit; e += blockDim.x) {
            if (active_slot_map[e] < 0) {
                const int32_t present = staged_mask[e];
                // Compact staged row index r = present - 1 is encoded as -(r + 2) == -(present + 1) <= -2.
                active_slot_map[e] = -(present + 1);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (s_waited_worker != 0u) {
            [[maybe_unused]] uint32_t prev_in_flight = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], -1;"
                         : "=r"(prev_in_flight) : "l"(&queue_hdr->stage_in_flight) : "memory");
        }
        if (has_host_lane_counters != 0u) {
            staged_control[16u + num_experts] = 0;
            staged_control[16u + num_experts + 1u] = 0;
        }
        if (use_staged) {
            uint64_t* hdr64 = reinterpret_cast<uint64_t*>(staged_control);
            hdr64[1] = staged_plane0;
            if (staged_plane1 != 0ull) hdr64[2] = staged_plane1;
            hdr64[3] = staged_plane2;
            if (staged_plane3 != 0ull) hdr64[4] = staged_plane3;
            // Staged rows live in HBM; disable the C2C host lane so all clusters execute HBM tasks.
            staged_control[10] = 0;
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

// Lock-free multi-producer slot reservation via CAS on hdr->tail.
// Guarantees concurrent producers can never overflow the bounded ring capacity.
__device__ __forceinline__ bool mpsc_try_reserve(
    MoverQueueHeader* hdr,
    uint32_t count,
    uint32_t& base_idx
) {
    const uint32_t capacity = hdr->mask + 1u;
    uint32_t tail = 0u;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(tail) : "l"(&hdr->tail) : "memory");
    while (true) {
        uint32_t head = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(head) : "l"(&hdr->head) : "memory");
        const uint32_t used = tail - head;
        if (used >= capacity || count > capacity - used) {
            return false;
        }
        uint32_t observed = 0u;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(observed)
                     : "l"(&hdr->tail), "r"(tail), "r"(tail + count)
                     : "memory");
        if (observed == tail) {
            base_idx = tail;
            return true;
        }
        tail = observed;
    }
}

__global__ void sm103_layer_enter_predict_kernel(
    const int32_t* __restrict__ live_slot_map,
    int32_t* __restrict__ active_slot_map,
    uint32_t* __restrict__ layer_epoch,
    const int64_t* __restrict__ topk_ids,
    uint32_t num_rows,
    uint32_t num_topk,
    uint32_t num_experts,
    PredictorLayerState* __restrict__ pred,
    MoverQueueHeader* __restrict__ queue_hdr,
    MoverRequest* __restrict__ queue_ring,
    uint64_t* __restrict__ metrics,
    uint32_t metrics_count
) {
    if (blockIdx.x != 0) return;

    // 1. Dekker half 1: mark layer ACTIVE (even -> odd) and fence SC before reading live_slot_map.
    if (threadIdx.x == 0) {
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    __syncthreads();

    const bool run_predict = (pred != nullptr && topk_ids != nullptr &&
                              num_experts <= kMaxPredictExperts &&
                              num_rows <= pred->max_predict_rows);

    __shared__ int32_t  s_slot[kMaxPredictExperts];
    __shared__ uint32_t s_hits[kMaxPredictExperts];
    __shared__ uint32_t s_active_routes;
    __shared__ uint32_t s_hbm_hits;
    __shared__ uint32_t s_host_misses;

    if (run_predict && threadIdx.x == 0) {
        s_active_routes = 0u;
        s_hbm_hits = 0u;
        s_host_misses = 0u;
    }

    // 2. Snapshot live_slot_map[0..E-1] -> active_slot_map[0..E-1] (independent of router output).
    // Use 128-bit vectorized loads when 16-byte aligned and num_experts % 4 == 0, followed by a
    // single GPU-scope acquire + async-proxy fence instead of per-element acquire loads.
    const bool vec4_ok =
        ((num_experts & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(live_slot_map) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(active_slot_map) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t num_vec4 = num_experts >> 2;
        const int4* live4 = reinterpret_cast<const int4*>(live_slot_map);
        int4* active4 = reinterpret_cast<int4*>(active_slot_map);
        for (uint32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
            int4 vals;
            asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                         : "l"(live4 + v) : "memory");
            active4[v] = vals;
            if (run_predict) {
                const uint32_t base = v << 2;
                s_slot[base + 0u] = vals.x;
                s_slot[base + 1u] = vals.y;
                s_slot[base + 2u] = vals.z;
                s_slot[base + 3u] = vals.w;
                s_hits[base + 0u] = 0u;
                s_hits[base + 1u] = 0u;
                s_hits[base + 2u] = 0u;
                s_hits[base + 3u] = 0u;
            }
        }
    } else {
        for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
            int32_t slot = -1;
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(slot) : "l"(live_slot_map + e) : "memory");
            active_slot_map[e] = slot;
            if (run_predict) {
                s_slot[e] = slot;
                s_hits[e] = 0u;
            }
        }
    }
    __syncthreads();
    // Wait for predecessor (router / input stager) BEFORE releasing MegaMoE so topk_ids writes
    // are visible to both predictor enqueue and MegaMoE fast_dispatch.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        // Release MegaMoE to launch CTAs and early shared-expert loads while scoring completes.
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    __syncthreads();

    // 3. Tally active routed token-expert pairs for decode/verification batches (rows <= max_predict_rows).
    // When the 8-SM persistent worker is live, offload scoring/LRU/victim-selection off the compute stream
    // by copying only the compact int16 route list into hdr->predict_ring (~0.2 us on compute stream).
    if (run_predict) {
        const uint32_t total_routes = num_rows * num_topk;
        __shared__ uint32_t s_offload_mode; // 0 = inline fallback, 1 = offloaded, 2 = ring full drop
        __shared__ uint32_t s_offload_idx;
        if (threadIdx.x == 0) {
            s_offload_mode = 0u;
            s_offload_idx = 0u;
            if (queue_hdr != nullptr && total_routes <= kMaxPredictRoutes) {
                uint32_t running = 0u;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(running) : "l"(&queue_hdr->worker_running) : "memory");
                if (running != 0u) {
                    uint32_t ptail = 0u;
                    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                 : "=r"(ptail) : "l"(&queue_hdr->predict_tail) : "memory");
                    while (true) {
                        uint32_t phead = 0u;
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                     : "=r"(phead) : "l"(&queue_hdr->predict_head) : "memory");
                        if (ptail - phead >= kPredictRingSize) {
                            s_offload_mode = 2u;
                            break;
                        }
                        uint32_t observed = 0u;
                        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                                     : "=r"(observed)
                                     : "l"(&queue_hdr->predict_tail), "r"(ptail), "r"(ptail + 1u)
                                     : "memory");
                        if (observed == ptail) {
                            s_offload_idx = ptail;
                            s_offload_mode = 1u;
                            break;
                        }
                        ptail = observed;
                    }
                }
            }
        }
        __syncthreads();
        if (s_offload_mode == 1u) {
            PredictEntry* entry = &queue_hdr->predict_ring[s_offload_idx & kPredictRingMask];
            for (uint32_t i = threadIdx.x; i < total_routes; i += blockDim.x) {
                const int64_t e = topk_ids[i];
                entry->routes[i] = (e >= 0 && static_cast<uint64_t>(e) < static_cast<uint64_t>(num_experts))
                    ? static_cast<int16_t>(e)
                    : static_cast<int16_t>(-1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                entry->layer_idx = pred->layer_idx;
                entry->num_routes = total_routes;
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(&entry->seq), "r"(s_offload_idx + 1u) : "memory");
            }
            return;
        }
        if (s_offload_mode == 2u) {
            return;
        }
        const uint32_t lane_id = threadIdx.x & 31u;
        uint32_t local_hbm_hits = 0u;
        uint32_t local_host_misses = 0u;
        for (uint32_t base = 0u; base < total_routes; base += blockDim.x) {
            const uint32_t i = base + threadIdx.x;
            bool is_hit = false;
            bool is_miss = false;
            if (i < total_routes) {
                const int64_t e = topk_ids[i];
                if (e >= 0 && static_cast<uint64_t>(e) < static_cast<uint64_t>(num_experts)) {
                    const uint32_t ue = static_cast<uint32_t>(e);
                    atomicAdd(&s_hits[ue], 1u);
                    if (s_slot[ue] >= 0) {
                        is_hit = true;
                    } else {
                        is_miss = true;
                    }
                }
            }
            const uint32_t warp_hits = __popc(__ballot_sync(0xFFFFFFFFu, is_hit));
            const uint32_t warp_misses = __popc(__ballot_sync(0xFFFFFFFFu, is_miss));
            if (lane_id == 0u) {
                local_hbm_hits += warp_hits;
                local_host_misses += warp_misses;
            }
        }
        if (lane_id == 0u && (local_hbm_hits + local_host_misses) > 0u) {
            atomicAdd(&s_hbm_hits, local_hbm_hits);
            atomicAdd(&s_host_misses, local_host_misses);
            atomicAdd(&s_active_routes, local_hbm_hits + local_host_misses);
        }
        __syncthreads();

        // 4. Update decayed cold-miss scores, birth stamps, and HBM recency ONLY when at least one active route occurred.
        if (s_active_routes > 0u) {
            const uint32_t step_now = pred->step_clock + 1u;
            uint32_t* scores = reinterpret_cast<uint32_t*>(pred->scores);
            uint32_t* last_seen = reinterpret_cast<uint32_t*>(pred->last_seen);
            uint32_t* born = reinterpret_cast<uint32_t*>(pred->born);
            uint32_t* cooldown = reinterpret_cast<uint32_t*>(pred->cooldown);

            // Parallel decayed-miss LRU state update and candidate key evaluation across all 256 threads.
            // Cold key (maximize): ((uint64_t)sc << 32) | (uint64_t)(e + 1), 0 = ineligible.
            // Victim key (minimize): ((uint64_t)fb << 48) | ((uint64_t)rec_key << 16) | (uint64_t)e, ~0ull = ineligible.
            uint64_t my_cold_key = 0ull;
            uint64_t my_vic_key = ~0ull;
            const bool eval_swap = (s_host_misses > 0u && pred->max_enqueues > 0u &&
                                    (step_now - pred->last_enqueue_step) >= pred->interval_steps);
            const uint32_t decay_shift = pred->decay_shift;
            const uint32_t promote_threshold = pred->promote_threshold;
            const uint32_t min_age_steps = pred->min_age_steps;
            const uint32_t cooldown_steps = pred->cooldown_steps;
            const uint32_t host_limit =
                (pred->num_host_experts > 0u && pred->num_host_experts <= num_experts)
                    ? pred->num_host_experts
                    : num_experts;

            const uint32_t max_score_mult = pred->max_score_multiplier;
            const uint32_t max_score = predictor_max_score(promote_threshold, max_score_mult);
            for (uint32_t e = threadIdx.x; e < host_limit; e += blockDim.x) {
                const int32_t slot = s_slot[e];
                const uint32_t hits = s_hits[e];
                uint32_t b = born[e];
                uint32_t sc = scores[e];

                // Maintain decayed frequency score for both resident and cold experts.
                // max_score_mult == 0 selects uncapped TinyLFU; > 0 selects bounded decayed-LRU.
                if (decay_shift > 0u && decay_shift < 31u) {
                    sc = sc - (sc >> decay_shift);
                }
                if (hits > 0u) {
                    const uint32_t capped = hits < 16u ? hits : 16u;
                    const uint32_t boost = capped << 8;
                    sc = (sc + boost < max_score) ? (sc + boost) : max_score;
                }
                scores[e] = sc;

                if (slot >= 0) {
                    uint32_t ls = last_seen[e];
                    if ((b & 0x80000000u) == 0u) {
                        // Physical installation into HBM just became visible: stamp birth step and initial recency.
                        b = 0x80000000u | (step_now & 0x7FFFFFFFu);
                        born[e] = b;
                        ls = step_now;
                        last_seen[e] = ls;
                    } else if (hits > 0u) {
                        ls = step_now;
                        last_seen[e] = ls;
                    }
                    if (eval_swap && hits == 0u) {
                        const uint32_t age = (step_now - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
                        if (age >= min_age_steps) {
                            const uint32_t fb = predictor_victim_bucket(sc, promote_threshold, max_score_mult);
                            const uint32_t idle = (step_now - ls) & 0x7FFFFFFFu;
                            const uint32_t rec_key = 0x7FFFFFFFu - idle;
                            const uint64_t vk = (static_cast<uint64_t>(fb) << 48) |
                                                (static_cast<uint64_t>(rec_key) << 16) |
                                                static_cast<uint64_t>(e);
                            if (vk < my_vic_key) my_vic_key = vk;
                        }
                    }
                } else {
                    if ((b & 0x80000000u) != 0u) {
                        // Physical eviction from HBM just became visible: clear resident flag.
                        born[e] = 0u;
                    }
                    if (eval_swap && hits > 0u && sc >= promote_threshold &&
                        (step_now - cooldown[e]) >= cooldown_steps) {
                        const uint64_t ck = (static_cast<uint64_t>(sc) << 32) | static_cast<uint64_t>(e + 1u);
                        if (ck > my_cold_key) my_cold_key = ck;
                    }
                }
            }

            // 8-warp parallel reduction: each of the 8 warps produces its top cold candidate & best victim in 5 shuffles.
            __shared__ uint64_t s_warp_cold[8];
            __shared__ uint64_t s_warp_vic[8];
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5;
            if (eval_swap) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    const uint64_t other_c = __shfl_down_sync(0xFFFFFFFFu, my_cold_key, offset);
                    if (other_c > my_cold_key) my_cold_key = other_c;
                    const uint64_t other_v = __shfl_down_sync(0xFFFFFFFFu, my_vic_key, offset);
                    if (other_v < my_vic_key) my_vic_key = other_v;
                }
                if (lane == 0u && warp < 8u) {
                    s_warp_cold[warp] = my_cold_key;
                    s_warp_vic[warp] = my_vic_key;
                }
            }
            __syncthreads();

            // 5. Thread 0 inspects the 8 warp winners and updates HBM counters without host-bus traffic.
            if (threadIdx.x == 0) {
                pred->step_clock = step_now;
                if (queue_hdr != nullptr) {
                    const uint64_t tot_hits = queue_hdr->predict_hits + static_cast<uint64_t>(s_hbm_hits);
                    const uint64_t tot_misses = queue_hdr->predict_misses + static_cast<uint64_t>(s_host_misses);
                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                 :: "l"(&queue_hdr->predict_hits), "l"(tot_hits) : "memory");
                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                 :: "l"(&queue_hdr->predict_misses), "l"(tot_misses) : "memory");
                }

                if (eval_swap && queue_hdr != nullptr && queue_ring != nullptr) {
                    const uint32_t k_max = pred->max_enqueues < 4u ? pred->max_enqueues : 4u;
                    __shared__ uint64_t s_top_cold[4];
                    __shared__ uint64_t s_top_vic[4];
                    __shared__ int32_t s_enq_cold[4];
                    __shared__ int32_t s_enq_vic[4];
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        s_top_cold[p] = 0ull;
                        s_top_vic[p] = ~0ull;
                    }
                    uint32_t n_cold = 0u;
                    uint32_t n_vic = 0u;

                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        const uint64_t ck = s_warp_cold[w];
                        if (ck != 0ull) {
                            uint32_t pos = n_cold;
                            if (pos < k_max) {
                                n_cold += 1u;
                            } else if (ck <= s_top_cold[k_max - 1u]) {
                                pos = 4u;
                            } else {
                                pos = k_max - 1u;
                            }
                            if (pos < 4u) {
                                while (pos > 0u && ck > s_top_cold[pos - 1u]) {
                                    s_top_cold[pos] = s_top_cold[pos - 1u];
                                    pos -= 1u;
                                }
                                s_top_cold[pos] = ck;
                            }
                        }
                        const uint64_t vk = s_warp_vic[w];
                        if (vk != ~0ull) {
                            uint32_t pos = n_vic;
                            if (pos < k_max) {
                                n_vic += 1u;
                            } else if (vk >= s_top_vic[k_max - 1u]) {
                                pos = 4u;
                            } else {
                                pos = k_max - 1u;
                            }
                            if (pos < 4u) {
                                while (pos > 0u && vk < s_top_vic[pos - 1u]) {
                                    s_top_vic[pos] = s_top_vic[pos - 1u];
                                    pos -= 1u;
                                }
                                s_top_vic[pos] = vk;
                            }
                        }
                    }

                    uint32_t n_valid = 0u;
                    if (queue_hdr->global_pool_mode != 0u) {
                        for (uint32_t p = 0u; p < n_cold; ++p) {
                            const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                            s_enq_cold[n_valid] = ce;
                            s_enq_vic[n_valid] = -1;
                            n_valid += 1u;
                        }
                    } else {
                        const uint32_t pairs = n_cold < n_vic ? n_cold : n_vic;
                        for (uint32_t p = 0u; p < pairs; ++p) {
                            const uint32_t c_sc = static_cast<uint32_t>(s_top_cold[p] >> 32);
                            const uint32_t v_fb = static_cast<uint32_t>(s_top_vic[p] >> 48);
                            const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                            const int32_t ve = static_cast<int32_t>(s_top_vic[p] & 0xFFFFull);
                            if (v_fb == 0u || c_sc >= scores[ve]) {
                                s_enq_cold[n_valid] = ce;
                                s_enq_vic[n_valid] = ve;
                                n_valid += 1u;
                            }
                        }
                    }

                    uint32_t base_idx = 0u;
                    while (n_valid > 0u && !mpsc_try_reserve(queue_hdr, n_valid, base_idx)) {
                        n_valid -= 1u;
                    }
                    if (n_valid > 0u) {
                        const uint32_t mask = queue_hdr->mask;
                        for (uint32_t p = 0u; p < n_valid; ++p) {
                            MoverRequest* rslot = queue_ring + ((base_idx + p) & mask);
                            rslot->layer_idx = pred->layer_idx;
                            rslot->expert_in = s_enq_cold[p];
                            rslot->victim_expert = s_enq_vic[p];
                            cooldown[s_enq_cold[p]] = step_now;
                        }
                        pred->last_enqueue_step = step_now;
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        for (uint32_t p = 0u; p < n_valid; ++p) {
                            MoverRequest* rslot = queue_ring + ((base_idx + p) & mask);
                            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                                         :: "l"(&rslot->seq), "r"(base_idx + p + 1u) : "memory");
                        }
                        const uint64_t tot_enq = queue_hdr->predict_enqueues + static_cast<uint64_t>(n_valid);
                        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                     :: "l"(&queue_hdr->predict_enqueues), "l"(tot_enq) : "memory");
                    }
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
    }
}

__global__ void sm103_predict_only_kernel(
    const int32_t* __restrict__ live_slot_map,
    const int64_t* __restrict__ topk_ids,
    uint32_t num_rows,
    uint32_t num_topk,
    uint32_t num_experts,
    PredictorLayerState* __restrict__ pred,
    MoverQueueHeader* __restrict__ queue_hdr,
    MoverRequest* __restrict__ queue_ring,
    uint64_t* __restrict__ metrics,
    uint32_t metrics_count
) {
    if (blockIdx.x != 0) return;
    if (pred == nullptr || topk_ids == nullptr ||
        num_experts > kMaxPredictExperts || num_rows > pred->max_predict_rows) {
        return;
    }

    const uint32_t total_routes = num_rows * num_topk;
    __shared__ uint32_t s_offload_mode;
    __shared__ uint32_t s_offload_idx;
    if (threadIdx.x == 0) {
        s_offload_mode = 0u;
        s_offload_idx = 0u;
        if (queue_hdr != nullptr && total_routes <= kMaxPredictRoutes) {
            uint32_t running = 0u;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(running) : "l"(&queue_hdr->worker_running) : "memory");
            if (running != 0u) {
                uint32_t ptail = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(ptail) : "l"(&queue_hdr->predict_tail) : "memory");
                while (true) {
                    uint32_t phead = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                 : "=r"(phead) : "l"(&queue_hdr->predict_head) : "memory");
                    if (ptail - phead >= kPredictRingSize) {
                        s_offload_mode = 2u;
                        break;
                    }
                    uint32_t observed = 0u;
                    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                                 : "=r"(observed)
                                 : "l"(&queue_hdr->predict_tail), "r"(ptail), "r"(ptail + 1u)
                                 : "memory");
                    if (observed == ptail) {
                        s_offload_idx = ptail;
                        s_offload_mode = 1u;
                        break;
                    }
                    ptail = observed;
                }
            }
        }
    }
    __syncthreads();

    if (s_offload_mode == 1u) {
        PredictEntry* entry = &queue_hdr->predict_ring[s_offload_idx & kPredictRingMask];
        for (uint32_t i = threadIdx.x; i < total_routes; i += blockDim.x) {
            const int64_t e = topk_ids[i];
            entry->routes[i] = (e >= 0 && static_cast<uint64_t>(e) < static_cast<uint64_t>(num_experts))
                ? static_cast<int16_t>(e)
                : static_cast<int16_t>(-1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            entry->layer_idx = pred->layer_idx;
            entry->num_routes = total_routes;
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(&entry->seq), "r"(s_offload_idx + 1u) : "memory");
        }
        return;
    }
    if (s_offload_mode == 2u) {
        return;
    }

    __shared__ int32_t s_slot[kMaxPredictExperts];
    __shared__ uint32_t s_hits[kMaxPredictExperts];
    __shared__ uint32_t s_active_routes;
    __shared__ uint32_t s_hbm_hits;
    __shared__ uint32_t s_host_misses;
    if (threadIdx.x == 0) {
        s_active_routes = 0u;
        s_hbm_hits = 0u;
        s_host_misses = 0u;
    }
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        s_slot[e] = live_slot_map[e];
        s_hits[e] = 0u;
    }
    __syncthreads();

    const uint32_t lane_id = threadIdx.x & 31u;
    uint32_t local_hbm_hits = 0u;
    uint32_t local_host_misses = 0u;
    for (uint32_t base = 0u; base < total_routes; base += blockDim.x) {
        const uint32_t i = base + threadIdx.x;
        bool is_hit = false;
        bool is_miss = false;
        if (i < total_routes) {
            const int64_t e = topk_ids[i];
            if (e >= 0 && static_cast<uint64_t>(e) < static_cast<uint64_t>(num_experts)) {
                const uint32_t ue = static_cast<uint32_t>(e);
                atomicAdd(&s_hits[ue], 1u);
                if (s_slot[ue] >= 0) is_hit = true; else is_miss = true;
            }
        }
        const uint32_t warp_hits = __popc(__ballot_sync(0xFFFFFFFFu, is_hit));
        const uint32_t warp_misses = __popc(__ballot_sync(0xFFFFFFFFu, is_miss));
        if (lane_id == 0u) {
            local_hbm_hits += warp_hits;
            local_host_misses += warp_misses;
        }
    }
    if (lane_id == 0u && (local_hbm_hits + local_host_misses) > 0u) {
        atomicAdd(&s_hbm_hits, local_hbm_hits);
        atomicAdd(&s_host_misses, local_host_misses);
        atomicAdd(&s_active_routes, local_hbm_hits + local_host_misses);
    }
    __syncthreads();

    if (s_active_routes > 0u) {
        const uint32_t step_now = pred->step_clock + 1u;
        uint32_t* scores = reinterpret_cast<uint32_t*>(pred->scores);
        uint32_t* last_seen = reinterpret_cast<uint32_t*>(pred->last_seen);
        uint32_t* born = reinterpret_cast<uint32_t*>(pred->born);
        uint32_t* cooldown = reinterpret_cast<uint32_t*>(pred->cooldown);

        uint64_t my_cold_key = 0ull;
        uint64_t my_vic_key = ~0ull;
        const bool eval_swap = (s_host_misses > 0u && pred->max_enqueues > 0u &&
                                (step_now - pred->last_enqueue_step) >= pred->interval_steps);
        const uint32_t decay_shift = pred->decay_shift;
        const uint32_t promote_threshold = pred->promote_threshold;
        const uint32_t min_age_steps = pred->min_age_steps;
        const uint32_t cooldown_steps = pred->cooldown_steps;
        const uint32_t host_limit =
            (pred->num_host_experts > 0u && pred->num_host_experts <= num_experts)
                ? pred->num_host_experts
                : num_experts;

        const uint32_t max_score_mult = pred->max_score_multiplier;
        const uint32_t max_score = predictor_max_score(promote_threshold, max_score_mult);
        for (uint32_t e = threadIdx.x; e < host_limit; e += blockDim.x) {
            const int32_t slot = s_slot[e];
            const uint32_t hits = s_hits[e];
            uint32_t b = born[e];
            uint32_t sc = scores[e];

            if (decay_shift > 0u && decay_shift < 31u) {
                sc = sc - (sc >> decay_shift);
            }
            if (hits > 0u) {
                const uint32_t capped = hits < 16u ? hits : 16u;
                const uint32_t boost = capped << 8;
                sc = (sc + boost < max_score) ? (sc + boost) : max_score;
            }
            scores[e] = sc;

            if (slot >= 0) {
                uint32_t ls = last_seen[e];
                if ((b & 0x80000000u) == 0u) {
                    b = 0x80000000u | (step_now & 0x7FFFFFFFu);
                    born[e] = b;
                    ls = step_now;
                    last_seen[e] = ls;
                } else if (hits > 0u) {
                    ls = step_now;
                    last_seen[e] = ls;
                }
                if (eval_swap && hits == 0u) {
                    const uint32_t age = (step_now - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
                    if (age >= min_age_steps) {
                        const uint32_t fb = predictor_victim_bucket(sc, promote_threshold, max_score_mult);
                        const uint32_t idle = (step_now - ls) & 0x7FFFFFFFu;
                        const uint32_t rec_key = 0x7FFFFFFFu - idle;
                        const uint64_t vk = (static_cast<uint64_t>(fb) << 48) |
                                            (static_cast<uint64_t>(rec_key) << 16) |
                                            static_cast<uint64_t>(e);
                        if (vk < my_vic_key) my_vic_key = vk;
                    }
                }
            } else {
                if ((b & 0x80000000u) != 0u) {
                    born[e] = 0u;
                }
                if (eval_swap && hits > 0u && sc >= promote_threshold &&
                    (step_now - cooldown[e]) >= cooldown_steps) {
                    const uint64_t ck = (static_cast<uint64_t>(sc) << 32) | static_cast<uint64_t>(e + 1u);
                    if (ck > my_cold_key) my_cold_key = ck;
                }
            }
        }

        __shared__ uint64_t s_warp_cold[8];
        __shared__ uint64_t s_warp_vic[8];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        if (eval_swap) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const uint64_t other_c = __shfl_down_sync(0xFFFFFFFFu, my_cold_key, offset);
                if (other_c > my_cold_key) my_cold_key = other_c;
                const uint64_t other_v = __shfl_down_sync(0xFFFFFFFFu, my_vic_key, offset);
                if (other_v < my_vic_key) my_vic_key = other_v;
            }
            if (lane == 0u && warp < 8u) {
                s_warp_cold[warp] = my_cold_key;
                s_warp_vic[warp] = my_vic_key;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            pred->step_clock = step_now;
            if (queue_hdr != nullptr) {
                const uint64_t tot_hits = queue_hdr->predict_hits + static_cast<uint64_t>(s_hbm_hits);
                const uint64_t tot_misses = queue_hdr->predict_misses + static_cast<uint64_t>(s_host_misses);
                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                             :: "l"(&queue_hdr->predict_hits), "l"(tot_hits) : "memory");
                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                             :: "l"(&queue_hdr->predict_misses), "l"(tot_misses) : "memory");
            }
            if (eval_swap && queue_hdr != nullptr && queue_ring != nullptr) {
                const uint32_t k_max = pred->max_enqueues < 4u ? pred->max_enqueues : 4u;
                __shared__ uint64_t s_top_cold[4];
                __shared__ uint64_t s_top_vic[4];
                __shared__ int32_t s_enq_cold[4];
                __shared__ int32_t s_enq_vic[4];
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    s_top_cold[p] = 0ull;
                    s_top_vic[p] = ~0ull;
                }
                uint32_t n_cold = 0u, n_vic = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint64_t ck = s_warp_cold[w];
                    if (ck != 0ull) {
                        uint32_t pos = n_cold;
                        if (pos < k_max) { n_cold += 1u; }
                        else if (ck <= s_top_cold[k_max - 1u]) { pos = 4u; }
                        else { pos = k_max - 1u; }
                        if (pos < 4u) {
                            while (pos > 0u && ck > s_top_cold[pos - 1u]) {
                                s_top_cold[pos] = s_top_cold[pos - 1u];
                                pos -= 1u;
                            }
                            s_top_cold[pos] = ck;
                        }
                    }
                    const uint64_t vk = s_warp_vic[w];
                    if (vk != ~0ull) {
                        uint32_t pos = n_vic;
                        if (pos < k_max) { n_vic += 1u; }
                        else if (vk >= s_top_vic[k_max - 1u]) { pos = 4u; }
                        else { pos = k_max - 1u; }
                        if (pos < 4u) {
                            while (pos > 0u && vk < s_top_vic[pos - 1u]) {
                                s_top_vic[pos] = s_top_vic[pos - 1u];
                                pos -= 1u;
                            }
                            s_top_vic[pos] = vk;
                        }
                    }
                }
                uint32_t n_valid = 0u;
                if (queue_hdr->global_pool_mode != 0u) {
                    for (uint32_t p = 0u; p < n_cold; ++p) {
                        const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                        s_enq_cold[n_valid] = ce;
                        s_enq_vic[n_valid] = -1;
                        n_valid += 1u;
                    }
                } else {
                    const uint32_t pairs = n_cold < n_vic ? n_cold : n_vic;
                    for (uint32_t p = 0u; p < pairs; ++p) {
                        const uint32_t c_sc = static_cast<uint32_t>(s_top_cold[p] >> 32);
                        const uint32_t v_fb = static_cast<uint32_t>(s_top_vic[p] >> 48);
                        const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                        const int32_t ve = static_cast<int32_t>(s_top_vic[p] & 0xFFFFull);
                        if (v_fb == 0u || c_sc >= scores[ve]) {
                            s_enq_cold[n_valid] = ce;
                            s_enq_vic[n_valid] = ve;
                            n_valid += 1u;
                        }
                    }
                }
                uint32_t base_idx = 0u;
                while (n_valid > 0u && !mpsc_try_reserve(queue_hdr, n_valid, base_idx)) {
                    n_valid -= 1u;
                }
                if (n_valid > 0u) {
                    const uint32_t mask = queue_hdr->mask;
                    for (uint32_t p = 0u; p < n_valid; ++p) {
                        MoverRequest* rslot = queue_ring + ((base_idx + p) & mask);
                        rslot->layer_idx = pred->layer_idx;
                        rslot->expert_in = s_enq_cold[p];
                        rslot->victim_expert = s_enq_vic[p];
                        cooldown[s_enq_cold[p]] = step_now;
                    }
                    pred->last_enqueue_step = step_now;
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    for (uint32_t p = 0u; p < n_valid; ++p) {
                        MoverRequest* rslot = queue_ring + ((base_idx + p) & mask);
                        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                                     :: "l"(&rslot->seq), "r"(base_idx + p + 1u) : "memory");
                    }
                    const uint64_t tot_enq = queue_hdr->predict_enqueues + static_cast<uint64_t>(n_valid);
                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                 :: "l"(&queue_hdr->predict_enqueues), "l"(tot_enq) : "memory");
                }
            }
        }
    }
    if (metrics != nullptr && metrics_count > 7u && queue_hdr != nullptr && threadIdx.x == 0) {
        store_metric_sys(metrics, metrics_count, 5u, queue_hdr->predict_hits);
        store_metric_sys(metrics, metrics_count, 6u, queue_hdr->predict_misses);
        store_metric_sys(metrics, metrics_count, 7u, queue_hdr->predict_enqueues);
    }
}

__global__ void sm103_enqueue_swap_kernel(
    MoverQueueHeader* __restrict__ hdr,
    MoverRequest* __restrict__ ring,
    uint32_t layer_idx,
    int32_t expert_in,
    int32_t victim_expert
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t idx = 0u;
    if (!mpsc_try_reserve(hdr, 1u, idx)) {
        // Queue full: drop best-effort prefetch request rather than stalling compute.
        return;
    }
    MoverRequest* slot = ring + (idx & hdr->mask);
    slot->layer_idx = layer_idx;
    slot->expert_in = expert_in;
    slot->victim_expert = victim_expert;
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(&slot->seq), "r"(idx + 1u) : "memory");
}

__global__ void sm103_enqueue_swap_batch_kernel(
    MoverQueueHeader* __restrict__ hdr,
    MoverRequest* __restrict__ ring,
    const uint32_t* __restrict__ layers,
    const int32_t* __restrict__ experts_in,
    const int32_t* __restrict__ victims,
    uint32_t count
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t idx = 0u;
        if (!mpsc_try_reserve(hdr, 1u, idx)) {
            break;
        }
        MoverRequest* slot = ring + (idx & hdr->mask);
        slot->layer_idx = layers[i];
        slot->expert_in = experts_in[i];
        slot->victim_expert = victims[i];
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(&slot->seq), "r"(idx + 1u) : "memory");
    }
}

__device__ __forceinline__ void refresh_layer_best_victims(
    const LayerMoverDesc& L,
    PredictorLayerState* pred
) {
    const uint32_t host_limit =
        (L.num_host_experts > 0u && L.num_host_experts <= L.num_experts)
            ? L.num_host_experts
            : L.num_experts;
    const int32_t* live_map = reinterpret_cast<const int32_t*>(L.live_slot_map);
    const uint32_t* scores = reinterpret_cast<const uint32_t*>(pred->scores);
    const uint32_t* last_seen = reinterpret_cast<const uint32_t*>(pred->last_seen);
    const uint32_t* born = reinterpret_cast<const uint32_t*>(pred->born);
    const uint32_t step_now = pred->step_clock;
    const uint32_t min_age = pred->min_age_steps;
    const uint32_t promote_threshold = pred->promote_threshold;
    const uint32_t max_score_mult = pred->max_score_multiplier;

    uint64_t top4[4] = {~0ull, ~0ull, ~0ull, ~0ull};
    for (uint32_t e = 0u; e < host_limit; ++e) {
        if (live_map[e] < 0) continue;
        const uint32_t b = born[e];
        if ((b & 0x80000000u) == 0u) continue;
        const uint32_t age = (step_now - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
        if (age < min_age) continue;
        const uint32_t fb = predictor_victim_bucket(scores[e], promote_threshold, max_score_mult);
        const uint32_t idle = (step_now - last_seen[e]) & 0x7FFFFFFFu;
        const uint32_t rec_key = 0x7FFFFFFFu - idle;
        const uint64_t vk = (static_cast<uint64_t>(fb) << 48) |
                            (static_cast<uint64_t>(rec_key) << 16) |
                            static_cast<uint64_t>(e);
        if (vk < top4[3]) {
            uint32_t pos = 3u;
            while (pos > 0u && vk < top4[pos - 1u]) {
                top4[pos] = top4[pos - 1u];
                pos -= 1u;
            }
            top4[pos] = vk;
        }
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        pred->best_vic_keys[i] = top4[i];
    }
    pred->_pad_tail[0] = step_now;
    pred->_pad_tail[1] = (top4[0] == ~0ull) ? 1u : 0u;
}

__device__ __forceinline__ bool find_global_victim_predictor(
    LayerMoverDesc* layers,
    uint32_t num_layers,
    uint32_t target_layer,
    uint32_t cand_sc,
    int32_t spare_slot,
    const int32_t* urgent_exps,
    uint32_t urgent_cnt,
    bool shadow_admit,
    uint32_t& out_vic_layer,
    int32_t& out_vic_expert,
    int32_t& out_vic_slot
) {
    uint64_t best_idle_vk = ~0ull;
    uint32_t best_idle_vl = 0u;
    int32_t best_idle_ve = -1;
    int32_t best_idle_vs = -1;
    uint32_t best_idle_vsc = 0u;

    uint64_t best_act_vk = ~0ull;
    uint32_t best_act_vl = 0u;
    int32_t best_act_ve = -1;
    int32_t best_act_vs = -1;
    uint32_t best_act_vsc = 0u;

    const uint64_t target_owner_ptr = layers[target_layer].slot_owner;
    for (uint32_t vl = 0u; vl < num_layers; ++vl) {
        const LayerMoverDesc& Lv = layers[vl];
        if ((Lv.pool_flags & kLayerFlagGlobalPool) == 0u ||
            Lv.slot_owner != target_owner_ptr ||
            Lv.predictor_state == 0ull) {
            continue;
        }
        PredictorLayerState* pv = reinterpret_cast<PredictorLayerState*>(Lv.predictor_state);
        if (vl != target_layer && pv->cur_resident_slots <= pv->min_resident_slots) continue;

        const uint32_t host_limit =
            (Lv.num_host_experts > 0u && Lv.num_host_experts <= Lv.num_experts)
                ? Lv.num_host_experts
                : Lv.num_experts;
        const int32_t* live_map_v = reinterpret_cast<const int32_t*>(Lv.live_slot_map);
        const uint32_t* scores_v = reinterpret_cast<const uint32_t*>(pv->scores);
        const uint32_t* last_seen_v = reinterpret_cast<const uint32_t*>(pv->last_seen);
        const uint32_t* born_v = reinterpret_cast<const uint32_t*>(pv->born);
        const uint32_t step_v = pv->step_clock;
        const uint32_t min_age_v = pv->min_age_steps;

        auto pick_cached = [&](uint64_t& layer_vk, int32_t& layer_ve, int32_t& layer_vs, uint32_t& layer_vsc) -> bool {
            layer_vk = ~0ull;
            layer_ve = -1;
            layer_vs = -1;
            layer_vsc = 0u;
            bool any_valid_slot = false;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint64_t key = pv->best_vic_keys[i];
                if (key == ~0ull) continue;
                const uint32_t e = static_cast<uint32_t>(key & 0xFFFFull);
                if (e >= host_limit) continue;
                const int32_t s_val = live_map_v[e];
                if (s_val < 0 || s_val == spare_slot) {
                    pv->best_vic_keys[i] = ~0ull;
                    continue;
                }
                const uint32_t b = born_v[e];
                if ((b & 0x80000000u) == 0u) {
                    pv->best_vic_keys[i] = ~0ull;
                    continue;
                }
                const uint32_t age = (step_v - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
                if (age < min_age_v) continue;
                any_valid_slot = true;
                if (vl == target_layer && urgent_exps != nullptr && urgent_cnt > 0u) {
                    bool in_urgent = false;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k < urgent_cnt && urgent_exps[k] == static_cast<int32_t>(e)) in_urgent = true;
                    }
                    if (in_urgent) continue;
                }
                const uint32_t sc_e = scores_v[e];
                const uint32_t fb = predictor_victim_bucket(sc_e, pv->promote_threshold, pv->max_score_multiplier);
                const uint32_t idle = (step_v - last_seen_v[e]) & 0x7FFFFFFFu;
                const uint32_t rec_key = 0x7FFFFFFFu - idle;
                const uint64_t fresh_vk = (static_cast<uint64_t>(fb) << 48) |
                                          (static_cast<uint64_t>(rec_key) << 16) |
                                          static_cast<uint64_t>(e);
                if (fresh_vk < layer_vk) {
                    layer_vk = fresh_vk;
                    layer_ve = static_cast<int32_t>(e);
                    layer_vs = s_val;
                    layer_vsc = sc_e;
                }
            }
            return any_valid_slot;
        };

        uint64_t l_vk = ~0ull;
        int32_t l_ve = -1;
        int32_t l_vs = -1;
        uint32_t l_vsc = 0u;
        bool had_cache = pick_cached(l_vk, l_ve, l_vs, l_vsc);
        if (!had_cache && !(pv->_pad_tail[1] == 1u && pv->_pad_tail[0] == step_v)) {
            refresh_layer_best_victims(Lv, pv);
            pick_cached(l_vk, l_ve, l_vs, l_vsc);
        }
        if (l_vs < 0) continue;

        uint32_t ep_v = 0u;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(ep_v) : "l"(reinterpret_cast<const uint32_t*>(Lv.layer_epoch)) : "memory");
        if ((ep_v & 1u) == 0u) {
            if (l_vk < best_idle_vk) {
                best_idle_vk = l_vk;
                best_idle_vl = vl;
                best_idle_ve = l_ve;
                best_idle_vs = l_vs;
                best_idle_vsc = l_vsc;
            }
        } else {
            if (l_vk < best_act_vk) {
                best_act_vk = l_vk;
                best_act_vl = vl;
                best_act_ve = l_ve;
                best_act_vs = l_vs;
                best_act_vsc = l_vsc;
            }
        }
    }

    uint64_t chosen_vk = ~0ull;
    uint32_t chosen_vl = 0u;
    int32_t chosen_ve = -1;
    int32_t chosen_vs = -1;
    uint32_t chosen_vsc = 0u;
    if (best_idle_vs >= 0) {
        chosen_vk = best_idle_vk;
        chosen_vl = best_idle_vl;
        chosen_ve = best_idle_ve;
        chosen_vs = best_idle_vs;
        chosen_vsc = best_idle_vsc;
    } else if (best_act_vs >= 0) {
        chosen_vk = best_act_vk;
        chosen_vl = best_act_vl;
        chosen_ve = best_act_ve;
        chosen_vs = best_act_vs;
        chosen_vsc = best_act_vsc;
    } else {
        return false;
    }

    const uint32_t vic_fb = static_cast<uint32_t>(chosen_vk >> 48);
    if (shadow_admit) {
        // Shadow lookahead admits freely into cold/stale slots (fb <= 1), while protecting hotter core experts.
        if (vic_fb > 1u && cand_sc < chosen_vsc) {
            return false;
        }
    } else {
        // Strict TinyLFU hysteresis: incoming cold expert must beat the global coldest victim
        // by >= 25% + 1 miss (256) so transient bursts do not thrash resident working sets.
        const uint32_t req_sc = chosen_vsc + (chosen_vsc >> 2) + 256u;
        if (cand_sc < req_sc) {
            return false;
        }
    }
    out_vic_layer = chosen_vl;
    out_vic_expert = chosen_ve;
    out_vic_slot = chosen_vs;
    return true;
}

__device__ __forceinline__ bool find_global_victim_clock(
    LayerMoverDesc* layers,
    uint32_t num_layers,
    uint64_t pool_owner_ptr,
    const int32_t* global_slot_owner,
    uint32_t total_slots,
    uint32_t& cursor_ref,
    int32_t spare_slot,
    uint32_t& out_vic_layer,
    int32_t& out_vic_expert,
    int32_t& out_vic_slot
) {
    if (total_slots < 2u) return false;
    const uint32_t cursor = cursor_ref % total_slots;
    // Pass 0 prefers an idle victim layer (even layer_epoch -> 0 RCU wait); pass 1 accepts any active layer.
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t step = 0u; step < total_slots; ++step) {
            const uint32_t cand = (cursor + step) % total_slots;
            if (static_cast<int32_t>(cand) == spare_slot) continue;
            const int32_t packed = global_slot_owner[cand];
            if (packed < 0) continue;
            const uint32_t vl = unpack_global_layer(packed);
            const int32_t ve = unpack_global_expert(packed);
            if (vl >= num_layers) continue;
            const LayerMoverDesc& Lv = layers[vl];
            if (Lv.slot_owner != pool_owner_ptr) continue;
            const uint32_t host_limit =
                (Lv.num_host_experts > 0u && Lv.num_host_experts <= Lv.num_experts)
                    ? Lv.num_host_experts
                    : Lv.num_experts;
            if (ve < 0 || static_cast<uint32_t>(ve) >= host_limit) continue;
            const int32_t* live_map_v = reinterpret_cast<const int32_t*>(Lv.live_slot_map);
            if (live_map_v[ve] != static_cast<int32_t>(cand)) continue;
            if (pass == 0u) {
                uint32_t ep_v = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(ep_v) : "l"(reinterpret_cast<const uint32_t*>(Lv.layer_epoch)) : "memory");
                if ((ep_v & 1u) != 0u) continue;
            }
            cursor_ref = (cand + 1u) % total_slots;
            out_vic_layer = vl;
            out_vic_expert = ve;
            out_vic_slot = static_cast<int32_t>(cand);
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ void invalidate_layer_victim_entry(
    PredictorLayerState* pred,
    int32_t evicted_expert
) {
    if (pred == nullptr || evicted_expert < 0) return;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint64_t k = pred->best_vic_keys[i];
        if (k != ~0ull && static_cast<int32_t>(k & 0xFFFFull) == evicted_expert) {
            pred->best_vic_keys[i] = ~0ull;
        }
    }
}

__global__ void sm103_persistent_mover_kernel(
    LayerMoverDesc* __restrict__ layers,
    uint32_t num_layers,
    MoverQueueHeader* __restrict__ hdr,
    MoverRequest* __restrict__ ring,
    volatile uint32_t* __restrict__ stop_flag,
    uint64_t* __restrict__ metrics,
    uint32_t metrics_count
) {
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mbar[kTmaStages];
    __shared__ __align__(8) uint16_t s_pred_hits[kMaxPredictExperts];
    static constexpr uint32_t kMaxTrackedPools = 128u;
    __shared__ uint32_t s_pool_free_count[kMaxTrackedPools];
    __shared__ int32_t s_pool_first_free[kMaxTrackedPools];
    __shared__ uint8_t s_layer_pool_id[kMaxTrackedPools];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    uint8_t* my_bufs[kTmaStagesPerWarp];
    #pragma unroll
    for (uint32_t s = 0u; s < kTmaStagesPerWarp; ++s) {
        my_bufs[s] = (warp_id < kTmaWarps) ? (smem + (warp_id * kTmaStagesPerWarp + s) * kTmaChunkBytes) : nullptr;
    }

    if (threadIdx.x == 0) {
        #pragma unroll
        for (uint32_t s = 0u; s < kTmaStages; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                         :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[s]))));
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();

    uint32_t phases[kTmaStagesPerWarp];
    #pragma unroll
    for (uint32_t s = 0u; s < kTmaStagesPerWarp; ++s) {
        phases[s] = 0u;
    }
    uint64_t evict_first_policy = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(evict_first_policy));
    uint32_t local_sense = 0u;
    uint64_t swaps_completed = 0ull;
    uint64_t bytes_copied = 0ull;
    uint64_t rcu_waits = 0ull;
    uint64_t skipped_resident = 0ull;
    uint64_t mirrored_hits = 0ull;
    uint64_t mirrored_misses = 0ull;
    uint64_t mirrored_enqueues = 0ull;
    uint32_t pred_offload_count = 0u;
    uint32_t urgent_active_seq = 0u;
    uint32_t urgent_next_idx = 0u;
    uint32_t warm_layer_cursor = 0u;
    bool warm_idle_done = false;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Initialize O(1) per-pool spare-slot tracking table once on worker startup.
        // Disable the fast-path cache when num_layers > kMaxTrackedPools so shared pools
        // cannot desync across tracked and untracked layers.
        if (num_layers <= kMaxTrackedPools) {
            uint64_t* const init_owner_ptrs = reinterpret_cast<uint64_t*>(smem);
            uint32_t num_pools = 0u;
            for (uint32_t l = 0u; l < num_layers; ++l) {
                const uint64_t owner_ptr = layers[l].slot_owner;
                uint32_t pid = 0xFFu;
                for (uint32_t p = 0u; p < num_pools; ++p) {
                    if (init_owner_ptrs[p] == owner_ptr) {
                        pid = p;
                        break;
                    }
                }
                if (pid == 0xFFu && num_pools < kMaxTrackedPools) {
                    pid = num_pools++;
                    init_owner_ptrs[pid] = owner_ptr;
                    const int32_t* owner_arr = reinterpret_cast<const int32_t*>(owner_ptr);
                    const uint32_t slots = layers[l].num_hbm_slots;
                    int32_t first_free = -1;
                    uint32_t free_cnt = 0u;
                    for (uint32_t s = 0u; s < slots; ++s) {
                        if (owner_arr[s] < 0) {
                            if (first_free < 0) first_free = static_cast<int32_t>(s);
                            free_cnt += 1u;
                        }
                    }
                    s_pool_free_count[pid] = free_cnt;
                    s_pool_first_free[pid] = first_free;
                }
                s_layer_pool_id[l] = static_cast<uint8_t>(pid);
            }
        } else {
            for (uint32_t l = 0u; l < kMaxTrackedPools; ++l) {
                s_layer_pool_id[l] = 0xFFu;
            }
        }

        // Reinitialize stage FIFO before advertising worker_running = 1 so a prior shutdown
        // under backpressure never strands subsequent tickets behind an abandoned slot.
        const uint32_t req_now = hdr->stage_req_seq;
        hdr->stage_head_seq = req_now;
        hdr->stage_in_flight = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < kNumStageSlots; ++s) {
            hdr->stage_slots[s].req_seq = 0u;
            hdr->stage_slots[s].done_seq = 0u;
            hdr->stage_slots[s].staged_count = 0u;
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("st.release.gpu.global.u32 [%0], 1;"
                     :: "l"(&hdr->worker_running) : "memory");
    }

    auto query_pool_spare = [&](uint32_t layer_idx_q, const LayerMoverDesc& Lq, int32_t& out_spare, uint32_t& out_free) {
        if (layer_idx_q < kMaxTrackedPools) {
            const uint8_t pid = s_layer_pool_id[layer_idx_q];
            if (pid < kMaxTrackedPools) {
                out_free = s_pool_free_count[pid];
                out_spare = s_pool_first_free[pid];
                return;
            }
        }
        const int32_t* owner_q = reinterpret_cast<const int32_t*>(Lq.slot_owner);
        const uint32_t slots_q = Lq.num_hbm_slots;
        out_spare = -1;
        out_free = 0u;
        for (uint32_t s = 0u; s < slots_q; ++s) {
            if (owner_q[s] < 0) {
                if (out_spare < 0) out_spare = static_cast<int32_t>(s);
                out_free += 1u;
            }
        }
    };

    auto mirror_predictor_metrics = [&]() {
        if (metrics == nullptr || metrics_count < 8u) return;
        uint64_t h = 0ull, m = 0ull, e = 0ull;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(h) : "l"(&hdr->predict_hits) : "memory");
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(m) : "l"(&hdr->predict_misses) : "memory");
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(e) : "l"(&hdr->predict_enqueues) : "memory");
        if (h != mirrored_hits) {
            mirrored_hits = h;
            store_metric_sys(metrics, metrics_count, 5u, h);
        }
        if (m != mirrored_misses) {
            mirrored_misses = m;
            store_metric_sys(metrics, metrics_count, 6u, m);
        }
        if (e != mirrored_enqueues) {
            mirrored_enqueues = e;
            store_metric_sys(metrics, metrics_count, 7u, e);
        }
    };

    while (true) {
        bool step_is_warm_fill = false;
        // Step 1: CTA 0 polls stop_flag, high-priority prefill stage slots, and lock-free MPSC swap ring.
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            uint32_t should_stop = 0u;
            uint32_t chosen_cmd = 0u;
            uint32_t chosen_layer = 0u;
            int32_t chosen_expert_in = -1;
            int32_t chosen_spare_slot = -1;
            uint32_t chosen_victim_layer = 0u;
            int32_t chosen_victim_expert = -1;
            int32_t chosen_victim_slot = -1;
            uint32_t chosen_stage_slot = 0u;
            uint32_t chosen_cold_count = 0u;
            const bool global_pool_mode = (hdr->global_pool_mode != 0u);

            // Step 1 uses TMA smem[0..127] exclusively on CTA 0 thread 0 (all other threads wait at Step 2 barrier)
            // to eliminate .local stack spills for small sorting/enqueue scratch arrays.
            uint64_t* const s_top_cold = reinterpret_cast<uint64_t*>(smem);
            uint64_t* const s_top_vic = reinterpret_cast<uint64_t*>(smem + 32u);
            int32_t* const s_enq_cold = reinterpret_cast<int32_t*>(smem + 64u);
            int32_t* const s_enq_vic = reinterpret_cast<int32_t*>(smem + 80u);
            int32_t* const s_u_exps = reinterpret_cast<int32_t*>(smem + 96u);

            uint32_t idle_iters = 0u;
            while (true) {
                if ((idle_iters & 1023u) == 0u) {
                    uint32_t stop = 0u;
                    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                                 : "=r"(stop) : "l"(stop_flag) : "memory");
                    if (stop != 0u) {
                        mirror_predictor_metrics();
                        store_metric_sys(metrics, metrics_count, 3u, skipped_resident);
                        should_stop = 1u;
                        break;
                    }
                }

                // Priority 1: prefill cold-expert staging (zero compute SM contention, pauses decode swaps).
                const uint32_t stage_next = advance_stage_seq(hdr->stage_head_seq);
                const uint32_t s_idx = (stage_next - 1u) & kStageSlotMask;
                StageRequest* sslot = &hdr->stage_slots[s_idx];
                uint32_t s_req = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(s_req) : "l"(&sslot->req_seq) : "memory");
                if (s_req == stage_next) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    idle_iters = 0u;
                    const uint32_t s_layer = sslot->layer_idx;
                    const uint32_t min_cold = sslot->min_cold;
                    const uint32_t max_staged = sslot->max_staged_rows;
                    const bool selective = (min_cold == 0u);
                    uint32_t cold_count = 0u;
                    uint32_t mask_limit = 0u;
                    int32_t* mask_out = nullptr;
                    bool overflow = false;
                    if (s_layer < num_layers) {
                        const LayerMoverDesc& Ls = layers[s_layer];
                        const uint32_t host_limit =
                            (Ls.num_host_experts > 0u && Ls.num_host_experts <= Ls.num_experts)
                                ? Ls.num_host_experts
                                : Ls.num_experts;
                        if (selective) {
                            const uint32_t req_count = sslot->staged_count;
                            uint32_t cap_limit = kMaxPredictExperts;
                            if (max_staged > 0u && max_staged < cap_limit) {
                                cap_limit = max_staged;
                            }
                            const uint32_t copy_limit = req_count < cap_limit ? req_count : cap_limit;
                            const int32_t* cold_list = reinterpret_cast<const int32_t*>(sslot->staged_mask);
                            if (cold_list != nullptr && copy_limit > 0u && host_limit > 0u) {
                                for (uint32_t i = 0u; i < copy_limit; ++i) {
                                    int32_t row = -1;
                                    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                                                 : "=r"(row) : "l"(cold_list + i) : "memory");
                                    // Preserve 1-to-1 compact slot alignment with sm103_selective_cold_prepare_kernel:
                                    // out-of-range entries stage dummy row 0 into unused slot i.
                                    hdr->stage_cold_rows[i] =
                                        (row >= 0 && static_cast<uint32_t>(row) < host_limit) ? row : 0;
                                }
                                cold_count = copy_limit;
                            }
                        } else {
                            mask_limit = host_limit < kMaxPredictExperts ? host_limit : kMaxPredictExperts;
                            const int32_t* live_map = reinterpret_cast<const int32_t*>(Ls.live_slot_map);
                            mask_out = reinterpret_cast<int32_t*>(sslot->staged_mask);
                            if (mask_out != nullptr) {
                                for (uint32_t e = 0u; e < mask_limit; ++e) {
                                    int32_t slot_val = -1;
                                    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                                                 : "=r"(slot_val) : "l"(live_map + e) : "memory");
                                    if (slot_val < 0) {
                                        if (max_staged > 0u && cold_count >= max_staged) {
                                            overflow = true;
                                            mask_out[e] = 0;
                                        } else {
                                            mask_out[e] = (max_staged > 0u) ? static_cast<int32_t>(cold_count + 1u) : 1;
                                            hdr->stage_cold_rows[cold_count++] = static_cast<int32_t>(e);
                                        }
                                    } else {
                                        mask_out[e] = 0;
                                    }
                                }
                            }
                        }
                    }
                    if (s_layer >= num_layers || (!selective && (overflow || cold_count < min_cold)) || (selective && cold_count == 0u)) {
                        if (!selective && mask_out != nullptr) {
                            for (uint32_t e = 0u; e < mask_limit; ++e) {
                                mask_out[e] = 0;
                            }
                        }
                        sslot->staged_count = 0u;
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                     :: "l"(&sslot->done_seq), "r"(s_req) : "memory");
                        hdr->stage_head_seq = stage_next;
                        continue;
                    }
                    sslot->staged_count = cold_count;
                    chosen_cmd = 2u;
                    chosen_layer = s_layer;
                    chosen_stage_slot = s_idx;
                    chosen_cold_count = cold_count;
                    break;
                }

                // Priority 1.5: urgent pre-attention cold-expert prefetch for the active decode/verify layer.
                // Runs while layer_epoch is even (during MLA) so TMA copy finishes before MoE enters with 0 RCU wait.
                {
                    uint32_t u_in_flight = 0u;
                    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                 : "=r"(u_in_flight) : "l"(&hdr->stage_in_flight) : "memory");
                    if (u_in_flight == 0u) {
                        uint32_t u_seq = 0u;
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                     : "=r"(u_seq) : "l"(&hdr->urgent_seq) : "memory");
                        if (u_seq != hdr->urgent_consumed && (u_seq & 1u) == 0u) {
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                            idle_iters = 0u;
                            if (u_seq != urgent_active_seq) {
                                urgent_active_seq = u_seq;
                                urgent_next_idx = 0u;
                            }
                            uint32_t u_layer = 0u;
                            uint32_t u_cnt_field = 0u;
                            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                         : "=r"(u_layer) : "l"(&hdr->urgent_layer) : "memory");
                            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                         : "=r"(u_cnt_field) : "l"(&hdr->urgent_count) : "memory");
                            const bool u_shadow_admit = (u_cnt_field & kUrgentCountShadowAdmit) != 0u;
                            const uint32_t u_cnt_raw = u_cnt_field & ~kUrgentCountShadowAdmit;
                            const uint32_t u_cnt = u_cnt_raw <= 4u ? u_cnt_raw : 4u;
                            #pragma unroll
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                int32_t ue = -1;
                                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                                             : "=r"(ue) : "l"(&hdr->urgent_experts[k]) : "memory");
                                s_u_exps[k] = ue;
                            }
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                            uint32_t u_seq2 = 0u;
                            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                         : "=r"(u_seq2) : "l"(&hdr->urgent_seq) : "memory");
                            if (u_seq2 != u_seq) {
                                continue;
                            }
                            bool found_urgent = false;
                            if (u_layer < num_layers && u_cnt > 0u && layers[u_layer].num_hbm_slots >= 2u &&
                                layers[u_layer].predictor_state != 0ull) {
                                LayerMoverDesc& Lu = layers[u_layer];
                                const bool u_is_global = global_pool_mode && ((Lu.pool_flags & kLayerFlagGlobalPool) != 0u);
                                uint32_t ep_now = 0u;
                                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                             : "=r"(ep_now) : "l"(reinterpret_cast<const uint32_t*>(Lu.layer_epoch)) : "memory");
                                if ((ep_now & 1u) == 0u) {
                                    const uint32_t host_limit =
                                        (Lu.num_host_experts > 0u && Lu.num_host_experts <= Lu.num_experts)
                                            ? Lu.num_host_experts
                                            : Lu.num_experts;
                                    int32_t* live_map = reinterpret_cast<int32_t*>(Lu.live_slot_map);
                                    PredictorLayerState* pred = reinterpret_cast<PredictorLayerState*>(Lu.predictor_state);
                                    const uint32_t* scores = reinterpret_cast<const uint32_t*>(pred->scores);
                                    const uint32_t* last_seen = reinterpret_cast<const uint32_t*>(pred->last_seen);
                                    const uint32_t* born = reinterpret_cast<const uint32_t*>(pred->born);
                                    uint32_t* cooldown = reinterpret_cast<uint32_t*>(pred->cooldown);
                                    const uint32_t step_now = pred->step_clock;
                                    const uint32_t min_age = pred->min_age_steps;
                                    const uint32_t cd_steps = pred->cooldown_steps;
                                    const uint32_t urgent_min_score = pred->promote_threshold;

                                    int32_t spare_slot = -1;
                                    uint32_t free_spares = 0u;
                                    query_pool_spare(u_layer, Lu, spare_slot, free_spares);
                                    const bool pure_grow = (Lu.reserved_spares > 0u) && (free_spares > Lu.reserved_spares);
                                    if (spare_slot >= 0) {
                                        while (urgent_next_idx < u_cnt) {
                                            const int32_t cand_e = s_u_exps[urgent_next_idx++];
                                            if (cand_e < 0 || static_cast<uint32_t>(cand_e) >= host_limit ||
                                                live_map[cand_e] >= 0) {
                                                continue;
                                            }
                                            // Cooldown admission guard: never thrash on repeated urgent triggers.
                                            if ((step_now - cooldown[cand_e]) < cd_steps) {
                                                continue;
                                            }
                                            const uint32_t cand_sc = scores[cand_e];
                                            if (!u_shadow_admit && cand_sc < urgent_min_score) {
                                                continue;
                                            }
                                            if (pure_grow) {
                                                cooldown[cand_e] = step_now;
                                                chosen_cmd = 1u;
                                                chosen_layer = u_layer;
                                                chosen_expert_in = cand_e;
                                                chosen_spare_slot = spare_slot;
                                                chosen_victim_layer = u_layer;
                                                chosen_victim_expert = -1;
                                                chosen_victim_slot = -1;
                                                found_urgent = true;
                                                break;
                                            }
                                            if (u_is_global) {
                                                uint32_t g_vl = u_layer;
                                                int32_t g_ve = -1;
                                                int32_t g_vs = -1;
                                                if (find_global_victim_predictor(
                                                        layers, num_layers, u_layer, cand_sc, spare_slot,
                                                        s_u_exps, u_cnt, u_shadow_admit,
                                                        g_vl, g_ve, g_vs)) {
                                                    cooldown[cand_e] = step_now;
                                                    chosen_cmd = 1u;
                                                    chosen_layer = u_layer;
                                                    chosen_expert_in = cand_e;
                                                    chosen_spare_slot = spare_slot;
                                                    chosen_victim_layer = g_vl;
                                                    chosen_victim_expert = g_ve;
                                                    chosen_victim_slot = g_vs;
                                                    found_urgent = true;
                                                    break;
                                                }
                                                urgent_next_idx = u_cnt;
                                                break;
                                            }
                                            // Per-layer mode: pick best TinyLFU resident movable victim (protected by min_age_steps).
                                            uint64_t best_vk = ~0ull;
                                            int32_t best_ve = -1;
                                            int32_t best_vs = -1;
                                            for (uint32_t e = 0u; e < host_limit; ++e) {
                                                const int32_t s_val = live_map[e];
                                                if (s_val < 0 || s_val == spare_slot) continue;
                                                bool in_urgent = false;
                                                #pragma unroll
                                                for (uint32_t k = 0u; k < 4u; ++k) {
                                                    if (k < u_cnt && s_u_exps[k] == static_cast<int32_t>(e)) in_urgent = true;
                                                }
                                                if (in_urgent) continue;
                                                const uint32_t b = born[e];
                                                if ((b & 0x80000000u) == 0u) continue;
                                                const uint32_t age = (step_now - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
                                                if (age < min_age) continue;
                                                const uint32_t fb = predictor_victim_bucket(
                                                    scores[e], pred->promote_threshold, pred->max_score_multiplier
                                                );
                                                const uint32_t idle = (step_now - last_seen[e]) & 0x7FFFFFFFu;
                                                const uint32_t rec_key = 0x7FFFFFFFu - idle;
                                                const uint64_t vk = (static_cast<uint64_t>(fb) << 48) |
                                                                    (static_cast<uint64_t>(rec_key) << 16) |
                                                                    static_cast<uint64_t>(e);
                                                if (vk < best_vk) {
                                                    best_vk = vk;
                                                    best_ve = static_cast<int32_t>(e);
                                                    best_vs = s_val;
                                                }
                                            }
                                            if (best_vs >= 0) {
                                                const uint32_t vic_fb = static_cast<uint32_t>(best_vk >> 48);
                                                if (u_shadow_admit) {
                                                    if (vic_fb > 1u && cand_sc < scores[best_ve]) {
                                                        continue;
                                                    }
                                                } else if (vic_fb != 0u && cand_sc < scores[best_ve]) {
                                                    continue;
                                                }
                                                cooldown[cand_e] = step_now;
                                                chosen_cmd = 1u;
                                                chosen_layer = u_layer;
                                                chosen_expert_in = cand_e;
                                                chosen_spare_slot = spare_slot;
                                                chosen_victim_layer = u_layer;
                                                chosen_victim_expert = best_ve;
                                                chosen_victim_slot = best_vs;
                                                found_urgent = true;
                                                break;
                                            }
                                            // No eligible victim for this layer right now -> stop scanning this urgent batch.
                                            urgent_next_idx = u_cnt;
                                            break;
                                        }
                                    } else {
                                        urgent_next_idx = u_cnt;
                                    }
                                } else {
                                    // MLA already finished and MoE is active on u_layer -> abandon stale urgent batch.
                                    urgent_next_idx = u_cnt;
                                }
                            } else {
                                urgent_next_idx = u_cnt;
                            }
                            if (urgent_next_idx >= u_cnt) {
                                hdr->urgent_consumed = u_seq;
                            }
                            if (found_urgent) {
                                break;
                            }
                        }
                    }
                }

                // Priority 2: worker-offloaded decode predictor scoring & swap enqueue (off compute stream).
                uint32_t ptail = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(ptail) : "l"(&hdr->predict_tail) : "memory");
                const uint32_t phead = hdr->predict_head;
                if (ptail != phead) {
                    PredictEntry* pe = &hdr->predict_ring[phead & kPredictRingMask];
                    uint32_t pseq = 0u;
                    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                 : "=r"(pseq) : "l"(&pe->seq) : "memory");
                    if (pseq == phead + 1u) {
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        idle_iters = 0u;
                        const uint32_t p_layer = pe->layer_idx;
                        const uint32_t p_routes = pe->num_routes <= kMaxPredictRoutes ? pe->num_routes : kMaxPredictRoutes;
                        if (p_layer < num_layers && layers[p_layer].predictor_state != 0ull) {
                            const LayerMoverDesc& Lp = layers[p_layer];
                            PredictorLayerState* pred = reinterpret_cast<PredictorLayerState*>(Lp.predictor_state);
                            const uint32_t num_exp = Lp.num_experts <= kMaxPredictExperts ? Lp.num_experts : kMaxPredictExperts;
                            const int32_t* live_map = reinterpret_cast<const int32_t*>(Lp.live_slot_map);
                            for (uint32_t e = 0u; e < num_exp; ++e) {
                                s_pred_hits[e] = 0u;
                            }
                            uint32_t p_hbm_hits = 0u;
                            uint32_t p_host_misses = 0u;
                            for (uint32_t r = 0u; r < p_routes; ++r) {
                                const int32_t e = static_cast<int32_t>(pe->routes[r]);
                                if (e >= 0 && static_cast<uint32_t>(e) < num_exp) {
                                    s_pred_hits[e] += 1u;
                                    if (live_map[e] >= 0) {
                                        p_hbm_hits += 1u;
                                    } else {
                                        p_host_misses += 1u;
                                    }
                                }
                            }
                            if ((p_hbm_hits + p_host_misses) > 0u) {
                                const uint32_t step_now = pred->step_clock + 1u;
                                pred->step_clock = step_now;
                                uint32_t* scores = reinterpret_cast<uint32_t*>(pred->scores);
                                uint32_t* last_seen = reinterpret_cast<uint32_t*>(pred->last_seen);
                                uint32_t* born = reinterpret_cast<uint32_t*>(pred->born);
                                uint32_t* cooldown = reinterpret_cast<uint32_t*>(pred->cooldown);

                                // Honor configured predictor cadence across all batch sizes so low-concurrency
                                // decode does not thrash movable HBM slots or starve compute with RCU waits.
                                const uint32_t eff_interval = pred->interval_steps;
                                const uint32_t eff_min_age = pred->min_age_steps;
                                const uint32_t raw_k_max = pred->max_enqueues;

                                const bool eval_swap = (p_host_misses > 0u && pred->max_enqueues > 0u &&
                                                        (step_now - pred->last_enqueue_step) >= eff_interval);
                                const uint32_t decay_shift = pred->decay_shift;
                                const uint32_t promote_threshold = pred->promote_threshold;
                                const uint32_t min_age_steps = eff_min_age;
                                const uint32_t cooldown_steps = pred->cooldown_steps;
                                const uint32_t host_limit =
                                    (pred->num_host_experts > 0u && pred->num_host_experts <= num_exp)
                                        ? pred->num_host_experts
                                        : num_exp;
                                const uint32_t k_max = raw_k_max < 4u ? raw_k_max : 4u;
                                #pragma unroll
                                for (uint32_t p = 0u; p < 4u; ++p) {
                                    s_top_cold[p] = 0ull;
                                    s_top_vic[p] = ~0ull;
                                }
                                uint32_t n_cold = 0u;
                                uint32_t n_vic = 0u;

                                const uint32_t max_score_mult = pred->max_score_multiplier;
                                const uint32_t max_score = predictor_max_score(promote_threshold, max_score_mult);
                                const bool p_is_global = global_pool_mode && ((Lp.pool_flags & kLayerFlagGlobalPool) != 0u);
                                const uint32_t k_vic_cap = p_is_global ? 4u : k_max;
                                for (uint32_t e = 0u; e < host_limit; ++e) {
                                    const int32_t slot_val = live_map[e];
                                    const uint32_t hits = static_cast<uint32_t>(s_pred_hits[e]);
                                    uint32_t b = born[e];
                                    uint32_t sc = scores[e];
                                    // max_score_mult == 0 selects uncapped TinyLFU; > 0 selects bounded decayed-LRU.
                                    if (decay_shift > 0u && decay_shift < 31u) sc = sc - (sc >> decay_shift);
                                    if (hits > 0u) {
                                        const uint32_t capped = hits < 16u ? hits : 16u;
                                        const uint32_t boost = capped << 8;
                                        sc = (sc + boost < max_score) ? (sc + boost) : max_score;
                                    }
                                    scores[e] = sc;
                                    if (slot_val >= 0) {
                                        uint32_t ls = last_seen[e];
                                        if ((b & 0x80000000u) == 0u) {
                                            b = 0x80000000u | (step_now & 0x7FFFFFFFu);
                                            born[e] = b;
                                            ls = step_now;
                                            last_seen[e] = ls;
                                        } else if (hits > 0u) {
                                            ls = step_now;
                                            last_seen[e] = ls;
                                        }
                                        if ((eval_swap || p_is_global) && hits == 0u) {
                                            const uint32_t age = (step_now - (b & 0x7FFFFFFFu)) & 0x7FFFFFFFu;
                                            if (age >= min_age_steps) {
                                                const uint32_t fb = predictor_victim_bucket(sc, promote_threshold, max_score_mult);
                                                const uint32_t idle = (step_now - ls) & 0x7FFFFFFFu;
                                                const uint32_t rec_key = 0x7FFFFFFFu - idle;
                                                const uint64_t vk = (static_cast<uint64_t>(fb) << 48) |
                                                                    (static_cast<uint64_t>(rec_key) << 16) |
                                                                    static_cast<uint64_t>(e);
                                                uint32_t pos = n_vic;
                                                if (pos < k_vic_cap) {
                                                    n_vic += 1u;
                                                } else if (vk >= s_top_vic[k_vic_cap - 1u]) {
                                                    pos = 4u;
                                                } else {
                                                    pos = k_vic_cap - 1u;
                                                }
                                                if (pos < 4u) {
                                                    while (pos > 0u && vk < s_top_vic[pos - 1u]) {
                                                        s_top_vic[pos] = s_top_vic[pos - 1u];
                                                        pos -= 1u;
                                                    }
                                                    s_top_vic[pos] = vk;
                                                }
                                            }
                                        }
                                    } else {
                                        if ((b & 0x80000000u) != 0u) born[e] = 0u;
                                        if (eval_swap && hits > 0u && sc >= promote_threshold &&
                                            (step_now - cooldown[e]) >= cooldown_steps) {
                                            const uint64_t ck = (static_cast<uint64_t>(sc) << 32) | static_cast<uint64_t>(e + 1u);
                                            uint32_t pos = n_cold;
                                            if (pos < k_max) {
                                                n_cold += 1u;
                                            } else if (ck <= s_top_cold[k_max - 1u]) {
                                                pos = 4u;
                                            } else {
                                                pos = k_max - 1u;
                                            }
                                            if (pos < 4u) {
                                                while (pos > 0u && ck > s_top_cold[pos - 1u]) {
                                                    s_top_cold[pos] = s_top_cold[pos - 1u];
                                                    pos -= 1u;
                                                }
                                                s_top_cold[pos] = ck;
                                            }
                                        }
                                    }
                                }
                                if (p_is_global) {
                                    #pragma unroll
                                    for (uint32_t p = 0u; p < 4u; ++p) {
                                        pred->best_vic_keys[p] = (p < n_vic) ? s_top_vic[p] : ~0ull;
                                    }
                                    pred->_pad_tail[0] = step_now;
                                    pred->_pad_tail[1] = (n_vic == 0u) ? 1u : 0u;
                                }

                                const uint64_t tot_hits = hdr->predict_hits + static_cast<uint64_t>(p_hbm_hits);
                                const uint64_t tot_misses = hdr->predict_misses + static_cast<uint64_t>(p_host_misses);
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                             :: "l"(&hdr->predict_hits), "l"(tot_hits) : "memory");
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                             :: "l"(&hdr->predict_misses), "l"(tot_misses) : "memory");

                                if (eval_swap) {
                                    uint32_t n_valid = 0u;
                                    if (p_is_global) {
                                        // Global-pool mode: enqueue hot cold misses with victim=-1 so Priority 3
                                        // chooses the true global coldest victim across all layers at swap time.
                                        for (uint32_t p = 0u; p < n_cold; ++p) {
                                            const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                                            s_enq_cold[n_valid] = ce;
                                            s_enq_vic[n_valid] = -1;
                                            n_valid += 1u;
                                        }
                                    } else {
                                        uint32_t p_grow_slots = 0u;
                                        if (Lp.reserved_spares > 0u && n_cold > 0u) {
                                            const uint32_t p_scan_slots = Lp.num_hbm_slots;
                                            const int32_t* p_owner = reinterpret_cast<const int32_t*>(Lp.slot_owner);
                                            uint32_t p_free = 0u;
                                            for (uint32_t s = 0u; s < p_scan_slots; ++s) {
                                                if (p_owner[s] < 0) p_free += 1u;
                                            }
                                            if (p_free > Lp.reserved_spares) {
                                                p_grow_slots = p_free - Lp.reserved_spares;
                                            }
                                        }
                                        uint32_t v_idx = 0u;
                                        for (uint32_t p = 0u; p < n_cold; ++p) {
                                            const int32_t ce = static_cast<int32_t>((s_top_cold[p] & 0xFFFFFFFFull) - 1ull);
                                            if (p < p_grow_slots) {
                                                s_enq_cold[n_valid] = ce;
                                                s_enq_vic[n_valid] = -1;
                                                n_valid += 1u;
                                            } else if (v_idx < n_vic) {
                                                const uint32_t c_sc = static_cast<uint32_t>(s_top_cold[p] >> 32);
                                                const uint32_t v_fb = static_cast<uint32_t>(s_top_vic[v_idx] >> 48);
                                                const int32_t ve = static_cast<int32_t>(s_top_vic[v_idx] & 0xFFFFull);
                                                v_idx += 1u;
                                                if (v_fb == 0u || c_sc >= scores[ve]) {
                                                    s_enq_cold[n_valid] = ce;
                                                    s_enq_vic[n_valid] = ve;
                                                    n_valid += 1u;
                                                }
                                            }
                                        }
                                    }
                                    uint32_t base_idx = 0u;
                                    while (n_valid > 0u && !mpsc_try_reserve(hdr, n_valid, base_idx)) {
                                        n_valid -= 1u;
                                    }
                                    if (n_valid > 0u) {
                                        const uint32_t mask = hdr->mask;
                                        for (uint32_t p = 0u; p < n_valid; ++p) {
                                            const int32_t cold_e = s_enq_cold[p];
                                            const int32_t vic_e = s_enq_vic[p];
                                            MoverRequest* rslot = ring + ((base_idx + p) & mask);
                                            rslot->layer_idx = p_layer;
                                            rslot->expert_in = cold_e;
                                            rslot->victim_expert = vic_e;
                                            cooldown[cold_e] = step_now;
                                        }
                                        pred->last_enqueue_step = step_now;
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        for (uint32_t p = 0u; p < n_valid; ++p) {
                                            MoverRequest* rslot = ring + ((base_idx + p) & mask);
                                            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                                                         :: "l"(&rslot->seq), "r"(base_idx + p + 1u) : "memory");
                                        }
                                        const uint64_t tot_enq = hdr->predict_enqueues + static_cast<uint64_t>(n_valid);
                                        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                     :: "l"(&hdr->predict_enqueues), "l"(tot_enq) : "memory");
                                    }
                                }
                            }
                        }
                        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                     :: "l"(&hdr->predict_head), "r"(phead + 1u) : "memory");
                        pred_offload_count += 1u;
                        if (pred_offload_count <= 256u || (pred_offload_count & 63u) == 0u) {
                            mirror_predictor_metrics();
                        }
                        continue;
                    }
                }

                // Priority 3: background decode expert swaps (paused while any prefill stage is in flight).
                uint32_t in_flight = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(in_flight) : "l"(&hdr->stage_in_flight) : "memory");
                if (in_flight != 0u) {
                    asm volatile("nanosleep.u32 384;");
                    idle_iters += 1u;
                    continue;
                }

                uint32_t tail = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(tail) : "l"(&hdr->tail) : "memory");
                const uint32_t head = hdr->head;
                if (tail == head) {
                    // Priority 4: idle background warm-fill into free slots above reserved_spares
                    // (zero eviction, zero RCU wait). Pass 0 ranks calibrated hot experts (score > 0)
                    // globally across all eligible layers so shared pools always install the highest-score
                    // boot residents first; pass 1 falls back to round-robin warm_order when uncalibrated.
                    bool found_warm = false;
                    if (!warm_idle_done && num_layers > 0u) {
                        uint32_t g_best_layer = 0u;
                        int32_t g_best_e = -1;
                        uint32_t g_best_sc = 0u;
                        int32_t g_best_spare = -1;
                        for (uint32_t step = 0u; step < num_layers; ++step) {
                            const uint32_t wl = (warm_layer_cursor + step) % num_layers;
                            const LayerMoverDesc& Lw = layers[wl];
                            if (Lw.warm_order == 0ull || Lw.reserved_spares == 0u ||
                                Lw.num_hbm_slots <= Lw.reserved_spares || Lw.predictor_state == 0ull) {
                                continue;
                            }
                            int32_t w_spare = -1;
                            uint32_t w_free = 0u;
                            query_pool_spare(wl, Lw, w_spare, w_free);
                            if (w_spare < 0 || w_free <= Lw.reserved_spares) {
                                continue;
                            }
                            const uint32_t w_host_limit =
                                (Lw.num_host_experts > 0u && Lw.num_host_experts <= Lw.num_experts)
                                    ? Lw.num_host_experts
                                    : Lw.num_experts;
                            const int32_t* w_live = reinterpret_cast<const int32_t*>(Lw.live_slot_map);
                            const int32_t* w_order = reinterpret_cast<const int32_t*>(Lw.warm_order);
                            const uint32_t* w_scores = reinterpret_cast<const uint32_t*>(
                                reinterpret_cast<const PredictorLayerState*>(Lw.predictor_state)->scores
                            );
                            for (uint32_t idx = 0u; idx < w_host_limit; ++idx) {
                                const int32_t e = w_order[idx];
                                if (e < 0 || static_cast<uint32_t>(e) >= w_host_limit) continue;
                                if (w_live[e] >= 0) continue;
                                const uint32_t sc = w_scores[e];
                                if (sc == 0u) continue;
                                if (g_best_e < 0 || sc > g_best_sc) {
                                    g_best_layer = wl;
                                    g_best_e = e;
                                    g_best_sc = sc;
                                    g_best_spare = w_spare;
                                }
                            }
                        }
                        if (g_best_e >= 0) {
                            warm_layer_cursor = (g_best_layer + 1u) % num_layers;
                            chosen_cmd = 1u;
                            chosen_layer = g_best_layer;
                            chosen_expert_in = g_best_e;
                            chosen_spare_slot = g_best_spare;
                            chosen_victim_layer = g_best_layer;
                            chosen_victim_expert = -1;
                            chosen_victim_slot = -1;
                            step_is_warm_fill = true;
                            found_warm = true;
                            idle_iters = 0u;
                        }
                        if (!found_warm) {
                            for (uint32_t step = 0u; step < num_layers; ++step) {
                                const uint32_t wl = (warm_layer_cursor + step) % num_layers;
                                const LayerMoverDesc& Lw = layers[wl];
                                if (Lw.warm_order == 0ull || Lw.reserved_spares == 0u ||
                                    Lw.num_hbm_slots <= Lw.reserved_spares) {
                                    continue;
                                }
                                int32_t w_spare = -1;
                                uint32_t w_free = 0u;
                                query_pool_spare(wl, Lw, w_spare, w_free);
                                if (w_spare < 0 || w_free <= Lw.reserved_spares) {
                                    continue;
                                }
                                const uint32_t w_host_limit =
                                    (Lw.num_host_experts > 0u && Lw.num_host_experts <= Lw.num_experts)
                                        ? Lw.num_host_experts
                                        : Lw.num_experts;
                                const int32_t* w_live = reinterpret_cast<const int32_t*>(Lw.live_slot_map);
                                const int32_t* w_order = reinterpret_cast<const int32_t*>(Lw.warm_order);
                                int32_t best_e = -1;
                                for (uint32_t idx = 0u; idx < w_host_limit; ++idx) {
                                    const int32_t e = w_order[idx];
                                    if (e < 0 || static_cast<uint32_t>(e) >= w_host_limit) continue;
                                    if (w_live[e] >= 0) continue;
                                    best_e = e;
                                    break;
                                }
                                if (best_e >= 0) {
                                    warm_layer_cursor = (wl + 1u) % num_layers;
                                    chosen_cmd = 1u;
                                    chosen_layer = wl;
                                    chosen_expert_in = best_e;
                                    chosen_spare_slot = w_spare;
                                    chosen_victim_layer = wl;
                                    chosen_victim_expert = -1;
                                    chosen_victim_slot = -1;
                                    step_is_warm_fill = true;
                                    found_warm = true;
                                    idle_iters = 0u;
                                    break;
                                }
                            }
                        }
                        if (!found_warm) {
                            warm_idle_done = true;
                        }
                    }
                    if (found_warm) {
                        break;
                    }
                    asm volatile("nanosleep.u32 384;");
                    idle_iters += 1u;
                    continue;
                }

                MoverRequest* slot = ring + (head & hdr->mask);
                uint32_t seq = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(seq) : "l"(&slot->seq) : "memory");
                if (seq != head + 1u) {
                    // Producer reserved tail and is still writing payload fields.
                    asm volatile("nanosleep.u32 64;");
                    idle_iters += 1u;
                    continue;
                }
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                idle_iters = 0u;

                const uint32_t layer_idx = slot->layer_idx;
                const int32_t expert_in = slot->expert_in;
                const int32_t req_victim = slot->victim_expert;
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(&hdr->head), "r"(head + 1u) : "memory");

                if (layer_idx >= num_layers) {
                    continue;
                }
                LayerMoverDesc& L = layers[layer_idx];
                const uint32_t host_limit =
                    (L.num_host_experts > 0u && L.num_host_experts <= L.num_experts)
                        ? L.num_host_experts
                        : L.num_experts;
                if (expert_in < 0 || static_cast<uint32_t>(expert_in) >= host_limit || L.num_hbm_slots < 2u) {
                    continue;
                }
                int32_t* live_map = reinterpret_cast<int32_t*>(L.live_slot_map);
                int32_t* slot_owner = reinterpret_cast<int32_t*>(L.slot_owner);

                if (live_map[expert_in] >= 0) {
                    skipped_resident += 1ull;
                    if ((skipped_resident & 255ull) == 0ull) {
                        store_metric_sys(metrics, metrics_count, 3u, skipped_resident);
                    }
                    continue;
                }

                // Locate an unmapped spare HBM slot in O(1) via per-pool spare tracker.
                const bool l_is_global = global_pool_mode && ((L.pool_flags & kLayerFlagGlobalPool) != 0u);
                const uint32_t scan_slots = L.num_hbm_slots;
                int32_t spare_slot = -1;
                uint32_t free_spares = 0u;
                query_pool_spare(layer_idx, L, spare_slot, free_spares);
                if (spare_slot < 0) {
                    continue;
                }

                // Pure-growth promotion into free elastic slots (no eviction, 0 RCU waits) when spares exceed reserve.
                const bool pure_grow = (L.reserved_spares > 0u) && (free_spares > L.reserved_spares);
                uint32_t victim_layer = layer_idx;
                int32_t victim_expert = -1;
                int32_t victim_slot = -1;
                if (!pure_grow) {
                    if (req_victim >= 0 && static_cast<uint32_t>(req_victim) < host_limit) {
                        int32_t s = live_map[req_victim];
                        if (s >= 0 && s != spare_slot && static_cast<uint32_t>(s) < scan_slots) {
                            victim_layer = layer_idx;
                            victim_expert = req_victim;
                            victim_slot = s;
                        }
                    }
                    if (victim_slot < 0) {
                        if (l_is_global) {
                            if (L.predictor_state != 0ull) {
                                const PredictorLayerState* p_in = reinterpret_cast<const PredictorLayerState*>(L.predictor_state);
                                const uint32_t cand_sc = reinterpret_cast<const uint32_t*>(p_in->scores)[expert_in];
                                find_global_victim_predictor(
                                    layers, num_layers, layer_idx, cand_sc, spare_slot,
                                    nullptr, 0u, false,
                                    victim_layer, victim_expert, victim_slot
                                );
                            } else {
                                find_global_victim_clock(
                                    layers, num_layers, L.slot_owner, slot_owner, scan_slots,
                                    L.victim_cursor, spare_slot,
                                    victim_layer, victim_expert, victim_slot
                                );
                            }
                        } else if (scan_slots >= 2u) {
                            uint32_t cursor = L.victim_cursor % scan_slots;
                            for (uint32_t step = 0u; step < scan_slots; ++step) {
                                const uint32_t cand = (cursor + step) % scan_slots;
                                const int32_t owner = slot_owner[cand];
                                if (owner >= 0 && static_cast<uint32_t>(owner) < host_limit && static_cast<int32_t>(cand) != spare_slot) {
                                    victim_layer = layer_idx;
                                    victim_expert = owner;
                                    victim_slot = static_cast<int32_t>(cand);
                                    L.victim_cursor = (cand + 1u) % scan_slots;
                                    break;
                                }
                            }
                        }
                    }
                    if (victim_slot < 0) {
                        continue;
                    }
                }

                chosen_cmd = 1u;
                chosen_layer = layer_idx;
                chosen_expert_in = expert_in;
                chosen_spare_slot = spare_slot;
                chosen_victim_layer = victim_layer;
                chosen_victim_expert = victim_expert;
                chosen_victim_slot = victim_slot;
                break;
            }

            hdr->active_stop = should_stop;
            hdr->active_cmd = chosen_cmd;
            hdr->active_layer = chosen_layer;
            hdr->active_expert_in = chosen_expert_in;
            hdr->active_spare_slot = chosen_spare_slot;
            hdr->active_victim_layer = chosen_victim_layer;
            hdr->active_victim_expert = chosen_victim_expert;
            hdr->active_victim_slot = chosen_victim_slot;
            hdr->active_stage_slot = chosen_stage_slot;
            hdr->active_cold_count = chosen_cold_count;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }

        // Step 2: Inter-CTA Barrier #1 broadcasts command (or stop) to all worker CTAs.
        worker_grid_barrier(hdr, local_sense);
        uint32_t stop_cmd = 0u;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(stop_cmd) : "l"(&hdr->active_stop) : "memory");
        if (stop_cmd != 0u) {
            break;
        }

        uint32_t active_cmd = 0u;
        uint32_t layer_idx = 0u;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(active_cmd) : "l"(&hdr->active_cmd) : "memory");
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(layer_idx) : "l"(&hdr->active_layer) : "memory");
        const LayerMoverDesc& L = layers[layer_idx];

        // Step 3: Parallel 8-SM x 7-warp 2-stage pipelined 16 KiB 1D TMA copy across all 4 MXFP4 planes.
        // 56 independent TMA pipelines sustain ~367 GB/s idle and ~276 GB/s under concurrent HBM/GEMM load.
        if (warp_id < kTmaWarps && lane_id == 0u) {
            // Each TMA warp owns a 64-byte slice of s_pred_hits (unused during Step 3) to avoid .local spills.
            uint64_t* const warp_scratch64 = reinterpret_cast<uint64_t*>(s_pred_hits) + warp_id * 8u;
            uint64_t* const dst_bases = warp_scratch64;
            uint32_t* const plane_prefix = reinterpret_cast<uint32_t*>(warp_scratch64 + 4u);
            plane_prefix[0] = 0u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t rb = L.plane_row_bytes[p];
                const uint32_t pc = rb == 0ull ? 0u : static_cast<uint32_t>((rb + kTmaChunkBytes - 1ull) / kTmaChunkBytes);
                plane_prefix[p + 1] = plane_prefix[p] + pc;
            }
            const uint32_t chunks_per_expert = plane_prefix[4];
            uint32_t num_rows_copy = 1u;
            int32_t swap_src_row = 0;
            int32_t swap_dst_row = 0;
            bool is_compact = false;
            if (active_cmd == 2u) {
                uint32_t s_idx = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(s_idx) : "l"(&hdr->active_stage_slot) : "memory");
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(num_rows_copy) : "l"(&hdr->active_cold_count) : "memory");
                const StageRequest& sslot = hdr->stage_slots[s_idx];
                is_compact = (sslot.max_staged_rows > 0u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) dst_bases[p] = sslot.dst_planes[p];
            } else {
                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(swap_src_row) : "l"(&hdr->active_expert_in) : "memory");
                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(swap_dst_row) : "l"(&hdr->active_spare_slot) : "memory");
                #pragma unroll
                for (int p = 0; p < 4; ++p) dst_bases[p] = L.hbm_planes[p];
            }
            const uint32_t total_chunks = num_rows_copy * chunks_per_expert;
            const uint32_t chunk_stride = gridDim.x * kTmaWarps;
            const uint32_t chunk_start = blockIdx.x * kTmaWarps + warp_id;
            uint64_t* const my_mbar = mbar + warp_id * kTmaStagesPerWarp;

            uint8_t* pending_dst[kTmaStagesPerWarp];
            uint32_t pending_bytes[kTmaStagesPerWarp];
            #pragma unroll
            for (uint32_t s = 0u; s < kTmaStagesPerWarp; ++s) {
                pending_dst[s] = nullptr;
                pending_bytes[s] = 0u;
            }
            uint32_t iter = 0u;
            uint32_t st = 0u;
            uint32_t store_st = 0u;

            auto issue_store = [&](uint32_t stage) {
                const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&my_mbar[stage]));
                uint32_t cur_phase = phases[stage];
                uint32_t done = 0u;
                do {
                    asm volatile(
                        "{ .reg .pred p; "
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2; "
                        "selp.b32 %0, 1, 0, p; }"
                        : "=r"(done) : "r"(b_addr), "r"(cur_phase) : "memory"
                    );
                } while (!done);
                phases[stage] ^= 1u;
                asm volatile("fence.proxy.async.shared::cta;");
                uint8_t* const stage_buf = my_bufs[stage];
                uint8_t* const stage_dst = pending_dst[stage];
                const uint32_t stage_bytes = pending_bytes[stage];
                const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(stage_buf));
                asm volatile(
                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
                    "cp.async.bulk.commit_group;\n"
                    :: "l"(stage_dst), "r"(s_addr), "r"(stage_bytes) : "memory"
                );
            };

            for (uint32_t gch = chunk_start; gch < total_chunks; gch += chunk_stride) {
                uint32_t expert_ch = gch;
                int32_t src_row = swap_src_row;
                int32_t dst_row = swap_dst_row;
                if (active_cmd == 2u) {
                    const uint32_t r_idx = gch / chunks_per_expert;
                    expert_ch = gch - r_idx * chunks_per_expert;
                    const int32_t row = hdr->stage_cold_rows[r_idx];
                    src_row = row;
                    dst_row = is_compact ? static_cast<int32_t>(r_idx) : row;
                }
                int p = 0;
                if (expert_ch >= plane_prefix[2]) {
                    p = (expert_ch >= plane_prefix[3]) ? 3 : 2;
                } else {
                    p = (expert_ch >= plane_prefix[1]) ? 1 : 0;
                }
                if (active_cmd == 1u && p == 3 && L.csf_scratch_mode != 0ull) {
                    dst_row = 0;
                }
                const uint32_t local_ch = expert_ch - plane_prefix[p];
                const uint64_t row_bytes = L.plane_row_bytes[p];
                const uint64_t off = static_cast<uint64_t>(local_ch) * kTmaChunkBytes;
                const uint64_t rem = row_bytes - off;
                const uint32_t chunk_bytes = static_cast<uint32_t>(rem < kTmaChunkBytes ? rem : kTmaChunkBytes);
                const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(L.host_planes[p]) +
                                         static_cast<uint64_t>(src_row) * row_bytes + off;
                uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(dst_bases[p]) +
                                   static_cast<uint64_t>(dst_row) * row_bytes + off;

                if (iter >= kTmaStagesPerWarp) {
                    // With kTmaStagesPerWarp=4 and lead=2, keep 1 newer HBM store in flight
                    // while guaranteeing the oldest store from my_bufs[st] has completed.
                    asm volatile("cp.async.bulk.wait_group.read 1;");
                }
                uint8_t* const st_buf = my_bufs[st];
                const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(st_buf));
                const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&my_mbar[st]));
                pending_dst[st] = dst_ptr;
                pending_bytes[st] = chunk_bytes;
                asm volatile(
                    "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%2], [%3], %1, [%0], %4;\n"
                    :: "r"(b_addr), "r"(chunk_bytes), "r"(s_addr), "l"(src_ptr), "l"(evict_first_policy) : "memory"
                );
                if (iter >= kTmaStagesPerWarp - 2u) {
                    issue_store(store_st);
                    store_st = (store_st + 1u == kTmaStagesPerWarp) ? 0u : (store_st + 1u);
                }
                st = (st + 1u == kTmaStagesPerWarp) ? 0u : (st + 1u);
                iter += 1u;
            }
            const uint32_t drain = (iter < (kTmaStagesPerWarp - 2u)) ? iter : (kTmaStagesPerWarp - 2u);
            for (uint32_t d = 0u; d < drain; ++d) {
                issue_store(store_st);
                store_st = (store_st + 1u == kTmaStagesPerWarp) ? 0u : (store_st + 1u);
            }
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }

        // Step 4: Inter-CTA Barrier #2 ensures all 4 planes are committed in HBM.
        worker_grid_barrier(hdr, local_sense);

        // Step 4.5: Optional inline CSF -> F8_128x4 scale expansion into pre-expanded HBM scale pools.
        if (active_cmd == 1u && L.hbm_w13_scale != 0ull && L.hbm_w2_scale != 0ull && L.hbm_planes[3] != 0ull) {
            int32_t exp_spare_slot = 0;
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(exp_spare_slot) : "l"(&hdr->active_spare_slot) : "memory");
            if (exp_spare_slot >= 0) {
                mover_expand_csf_row_grid(L, exp_spare_slot, smem);
            }
            worker_grid_barrier(hdr, local_sense);
        }

        // Step 5: CTA 0 publishes completion (prefill stage done_seq or decode swap + Dekker RCU).
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (active_cmd == 2u) {
                const uint32_t s_idx = hdr->active_stage_slot;
                StageRequest* sslot = &hdr->stage_slots[s_idx];
                const uint32_t done_val = sslot->req_seq;
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(&sslot->done_seq), "r"(done_val) : "memory");
                hdr->stage_head_seq = done_val;
            } else {
                const int32_t expert_in = hdr->active_expert_in;
                const int32_t spare_slot = hdr->active_spare_slot;
                const bool step_global = (hdr->global_pool_mode != 0u) && ((L.pool_flags & kLayerFlagGlobalPool) != 0u);
                const uint32_t victim_layer = step_global ? hdr->active_victim_layer : layer_idx;
                const int32_t victim_expert = hdr->active_victim_expert;
                const int32_t victim_slot = hdr->active_victim_slot;
                const LayerMoverDesc& Lv = layers[victim_layer];
                int32_t* live_map_in = reinterpret_cast<int32_t*>(L.live_slot_map);
                int32_t* live_map_vic = reinterpret_cast<int32_t*>(Lv.live_slot_map);
                int32_t* slot_owner = reinterpret_cast<int32_t*>(L.slot_owner);
                uint32_t* vic_epoch_ptr = reinterpret_cast<uint32_t*>(Lv.layer_epoch);

                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                if (victim_slot >= 0 && victim_expert >= 0) {
                    asm volatile("st.release.gpu.global.s32 [%0], %1;"
                                 :: "l"(live_map_vic + victim_expert), "r"(-1) : "memory");
                }
                asm volatile("st.release.gpu.global.s32 [%0], %1;"
                             :: "l"(live_map_in + expert_in), "r"(spare_slot) : "memory");
                if (victim_slot >= 0 && victim_expert >= 0) {
                    // Dekker half 2: order unmap of victim_expert before reading victim layer's layer_epoch.
                    asm volatile("fence.sc.gpu;" ::: "memory");

                    uint32_t ep = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                 : "=r"(ep) : "l"(vic_epoch_ptr) : "memory");
                    if (ep & 1u) {
                        rcu_waits += 1ull;
                        uint32_t cur = ep;
                        uint32_t rcu_iters = 0u;
                        while (cur == ep) {
                            if ((rcu_iters & 1023u) == 0u) {
                                uint32_t stop = 0u;
                                asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                                             : "=r"(stop) : "l"(stop_flag) : "memory");
                                if (stop != 0u) break;
                            }
                            rcu_iters += 1u;
                            asm volatile("nanosleep.u32 32;");
                            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                         : "=r"(cur) : "l"(vic_epoch_ptr) : "memory");
                        }
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    }
                }

                // Victim slot (if any) is now guaranteed unused by any active invocation on victim_layer.
                slot_owner[spare_slot] = step_global
                    ? pack_global_owner(layer_idx, expert_in)
                    : expert_in;
                if (victim_slot >= 0) {
                    slot_owner[victim_slot] = -1;
                }
                // Maintain O(1) per-pool free count and next available spare slot.
                if (layer_idx < kMaxTrackedPools) {
                    const uint8_t pid = s_layer_pool_id[layer_idx];
                    if (pid < kMaxTrackedPools) {
                        if (victim_slot >= 0) {
                            s_pool_first_free[pid] = victim_slot;
                        } else {
                            const uint32_t rem = s_pool_free_count[pid] > 0u ? (s_pool_free_count[pid] - 1u) : 0u;
                            s_pool_free_count[pid] = rem;
                            if (rem == 0u) {
                                s_pool_first_free[pid] = -1;
                            } else {
                                const uint32_t slots_p = L.num_hbm_slots;
                                int32_t next_free = -1;
                                for (uint32_t off = 1u; off < slots_p; ++off) {
                                    const uint32_t cand = (static_cast<uint32_t>(spare_slot) + off) % slots_p;
                                    if (slot_owner[cand] < 0) {
                                        next_free = static_cast<int32_t>(cand);
                                        break;
                                    }
                                }
                                s_pool_first_free[pid] = next_free;
                            }
                        }
                    }
                }

                if (L.predictor_state != 0ull) {
                    PredictorLayerState* pred_in = reinterpret_cast<PredictorLayerState*>(L.predictor_state);
                    if (step_global && ((victim_slot < 0) || (victim_layer != layer_idx))) {
                        pred_in->cur_resident_slots += 1u;
                    }
                    uint32_t* born_in = reinterpret_cast<uint32_t*>(pred_in->born);
                    uint32_t* ls_in = reinterpret_cast<uint32_t*>(pred_in->last_seen);
                    if (step_is_warm_fill) {
                        // Speculative idle warm-fills start immediately evictable (matching initial
                        // base residency) so live TinyLFU demand is never blocked for min_age_steps.
                        const uint32_t warm_born = (pred_in->step_clock > pred_in->min_age_steps)
                            ? (pred_in->step_clock - pred_in->min_age_steps)
                            : 0u;
                        born_in[expert_in] = 0x80000000u | (warm_born & 0x7FFFFFFFu);
                        ls_in[expert_in] = 0u;
                    } else {
                        born_in[expert_in] = 0x80000000u | (pred_in->step_clock & 0x7FFFFFFFu);
                        ls_in[expert_in] = pred_in->step_clock;
                    }
                }
                if (victim_slot >= 0 && victim_expert >= 0 && Lv.predictor_state != 0ull) {
                    PredictorLayerState* pred_vic = reinterpret_cast<PredictorLayerState*>(Lv.predictor_state);
                    if (step_global && victim_layer != layer_idx && pred_vic->cur_resident_slots > 0u) {
                        pred_vic->cur_resident_slots -= 1u;
                    }
                    uint32_t* born_vic = reinterpret_cast<uint32_t*>(pred_vic->born);
                    born_vic[victim_expert] = 0u;
                    if (step_global) {
                        invalidate_layer_victim_entry(pred_vic, victim_expert);
                    }
                }

                swaps_completed += 1ull;
                bytes_copied += L.plane_row_bytes[0] + L.plane_row_bytes[1] + L.plane_row_bytes[2] + L.plane_row_bytes[3];
                store_metric_sys(metrics, metrics_count, 0u, swaps_completed);
                store_metric_sys(metrics, metrics_count, 1u, bytes_copied);
                store_metric_sys(metrics, metrics_count, 2u, rcu_waits);
                store_metric_sys(metrics, metrics_count, 4u,
                                 (static_cast<uint64_t>(layer_idx) << 32) | static_cast<uint32_t>(expert_in));
                mirror_predictor_metrics();
            }
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], 0;"
                     :: "l"(&hdr->worker_running) : "memory");
    }
}

void launch_layer_enter(
    torch::Tensor live_slot_map,
    torch::Tensor control,
    torch::Tensor layer_epoch,
    int num_experts
) {
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(control.is_cuda() && control.scalar_type() == torch::kInt && control.is_contiguous());
    TORCH_CHECK(layer_epoch.is_cuda() && layer_epoch.is_contiguous() && layer_epoch.numel() >= 1);
    TORCH_CHECK(num_experts > 0 && live_slot_map.numel() >= num_experts && control.numel() >= 16 + num_experts);
    const c10::cuda::CUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_layer_enter_kernel<<<1, 256, 0, stream>>>(
        live_slot_map.data_ptr<int32_t>(),
        control.data_ptr<int32_t>() + 16,
        reinterpret_cast<uint32_t*>(layer_epoch.data_ptr()),
        static_cast<uint32_t>(num_experts)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_layer_enter_predict(
    torch::Tensor live_slot_map,
    torch::Tensor control,
    torch::Tensor layer_epoch,
    torch::Tensor topk_ids,
    int num_rows,
    int num_topk,
    int num_experts,
    torch::Tensor predictor_state,
    torch::Tensor queue_header,
    torch::Tensor queue_ring,
    uint64_t metrics_ptr,
    int metrics_count
) {
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(control.is_cuda() && control.scalar_type() == torch::kInt && control.is_contiguous());
    TORCH_CHECK(layer_epoch.is_cuda() && layer_epoch.is_contiguous() && layer_epoch.numel() >= 1);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == torch::kLong && topk_ids.is_contiguous());
    TORCH_CHECK(predictor_state.is_cuda() && predictor_state.is_contiguous());
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_ring.is_cuda() && queue_ring.is_contiguous());
    TORCH_CHECK(num_rows > 0 && num_topk > 0 && num_experts > 0);
    TORCH_CHECK(live_slot_map.numel() >= num_experts && control.numel() >= 16 + num_experts);
    TORCH_CHECK(predictor_state.numel() * predictor_state.element_size() >= static_cast<int64_t>(sizeof(PredictorLayerState)));
    const c10::cuda::CUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(1u, 1u, 1u);
    config.blockDim = dim3(256u, 1u, 1u);
    config.dynamicSmemBytes = 0u;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_layer_enter_predict_kernel,
        live_slot_map.data_ptr<int32_t>(),
        control.data_ptr<int32_t>() + 16,
        reinterpret_cast<uint32_t*>(layer_epoch.data_ptr()),
        topk_ids.data_ptr<int64_t>(),
        static_cast<uint32_t>(num_rows),
        static_cast<uint32_t>(num_topk),
        static_cast<uint32_t>(num_experts),
        reinterpret_cast<PredictorLayerState*>(predictor_state.data_ptr()),
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<MoverRequest*>(queue_ring.data_ptr()),
        reinterpret_cast<uint64_t*>(metrics_ptr),
        static_cast<uint32_t>(metrics_count)
    );
    TORCH_CHECK(err == cudaSuccess, "launch_layer_enter_predict failed: ", cudaGetErrorString(err));
}

void launch_layer_enter_snapshot(
    torch::Tensor live_slot_map,
    torch::Tensor control,
    torch::Tensor layer_epoch,
    int num_experts
) {
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(control.is_cuda() && control.scalar_type() == torch::kInt && control.is_contiguous());
    TORCH_CHECK(layer_epoch.is_cuda() && layer_epoch.is_contiguous() && layer_epoch.numel() >= 1);
    TORCH_CHECK(num_experts > 0 && live_slot_map.numel() >= num_experts && control.numel() >= 16 + num_experts);
    const c10::cuda::CUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(1u, 1u, 1u);
    config.blockDim = dim3(256u, 1u, 1u);
    config.dynamicSmemBytes = 0u;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_layer_enter_snapshot_kernel,
        live_slot_map.data_ptr<int32_t>(),
        control.data_ptr<int32_t>() + 16,
        reinterpret_cast<uint32_t*>(layer_epoch.data_ptr()),
        static_cast<uint32_t>(num_experts)
    );
    TORCH_CHECK(err == cudaSuccess, "launch_layer_enter_snapshot failed: ", cudaGetErrorString(err));
}

void launch_predict_only(
    torch::Tensor live_slot_map,
    torch::Tensor topk_ids,
    int num_rows,
    int num_topk,
    int num_experts,
    torch::Tensor predictor_state,
    torch::Tensor queue_header,
    torch::Tensor queue_ring,
    uint64_t metrics_ptr,
    int metrics_count
) {
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == torch::kLong && topk_ids.is_contiguous());
    TORCH_CHECK(predictor_state.is_cuda() && predictor_state.is_contiguous());
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_ring.is_cuda() && queue_ring.is_contiguous());
    TORCH_CHECK(num_rows > 0 && num_topk > 0 && num_experts > 0);
    TORCH_CHECK(live_slot_map.numel() >= num_experts);
    TORCH_CHECK(predictor_state.numel() * predictor_state.element_size() >= static_cast<int64_t>(sizeof(PredictorLayerState)));
    const c10::cuda::CUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_predict_only_kernel<<<1u, 256u, 0u, stream>>>(
        live_slot_map.data_ptr<int32_t>(),
        topk_ids.data_ptr<int64_t>(),
        static_cast<uint32_t>(num_rows),
        static_cast<uint32_t>(num_topk),
        static_cast<uint32_t>(num_experts),
        reinterpret_cast<PredictorLayerState*>(predictor_state.data_ptr()),
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<MoverRequest*>(queue_ring.data_ptr()),
        reinterpret_cast<uint64_t*>(metrics_ptr),
        static_cast<uint32_t>(metrics_count)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_stage_request(
    torch::Tensor queue_header,
    int layer_idx,
    torch::Tensor plane0,
    torch::Tensor plane1,
    torch::Tensor plane2,
    torch::Tensor plane3,
    torch::Tensor staged_mask,
    torch::Tensor req_seq_out,
    int num_host_experts,
    int min_cold,
    int max_staged_rows = 0
) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_header.numel() * queue_header.element_size() >= static_cast<int64_t>(sizeof(MoverQueueHeader)));
    TORCH_CHECK(plane0.is_cuda() && plane1.is_cuda() && plane2.is_cuda() && plane3.is_cuda());
    TORCH_CHECK(staged_mask.is_cuda() && staged_mask.scalar_type() == torch::kInt && staged_mask.is_contiguous());
    TORCH_CHECK(req_seq_out.is_cuda() && req_seq_out.scalar_type() == torch::kInt && req_seq_out.is_contiguous() && req_seq_out.numel() >= 1);
    TORCH_CHECK(layer_idx >= 0 && num_host_experts > 0 && staged_mask.numel() >= num_host_experts && min_cold >= 1 && max_staged_rows >= 0);
    const c10::cuda::CUDAGuard device_guard(queue_header.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_stage_request_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        static_cast<uint32_t>(layer_idx),
        plane0.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane0.data_ptr()),
        plane1.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane1.data_ptr()),
        plane2.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane2.data_ptr()),
        plane3.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane3.data_ptr()),
        staged_mask.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(req_seq_out.data_ptr()),
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(min_cold),
        static_cast<uint32_t>(max_staged_rows)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_selective_stage_request(
    torch::Tensor queue_header,
    int layer_idx,
    torch::Tensor plane0,
    torch::Tensor plane1,
    torch::Tensor plane2,
    torch::Tensor plane3,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_active_count,
    torch::Tensor req_seq_out,
    int max_staged_rows,
    c10::optional<torch::Tensor> dst_offset = c10::nullopt,
    int64_t csf_row_bytes = -1
) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous() &&
                reinterpret_cast<uintptr_t>(queue_header.data_ptr()) % 64 == 0);
    TORCH_CHECK(queue_header.numel() * queue_header.element_size() >= static_cast<int64_t>(sizeof(MoverQueueHeader)));
    const auto dev = queue_header.device();
    TORCH_CHECK(layer_idx >= 0 && max_staged_rows >= 1);
    for (const auto* p : {&plane0, &plane1, &plane2, &plane3}) {
        TORCH_CHECK(p->is_cuda() && p->device() == dev && p->is_contiguous() &&
                    p->dim() >= 1 && p->size(0) >= max_staged_rows &&
                    reinterpret_cast<uintptr_t>(p->data_ptr()) % 16 == 0,
                    "selective stage destination planes must be 16-byte-aligned contiguous CUDA tensors with >= max_staged_rows rows");
    }
    TORCH_CHECK(cold_src_experts.is_cuda() && cold_src_experts.device() == dev &&
                cold_src_experts.scalar_type() == torch::kInt &&
                cold_src_experts.is_contiguous() && cold_src_experts.numel() >= 1);
    TORCH_CHECK(cold_active_count.is_cuda() && cold_active_count.device() == dev &&
                cold_active_count.scalar_type() == torch::kInt &&
                cold_active_count.is_contiguous() && cold_active_count.numel() >= 1);
    TORCH_CHECK(req_seq_out.is_cuda() && req_seq_out.device() == dev &&
                req_seq_out.scalar_type() == torch::kInt &&
                req_seq_out.is_contiguous() && req_seq_out.numel() >= 1);
    if (dst_offset.has_value()) {
        TORCH_CHECK(dst_offset->is_cuda() && dst_offset->device() == dev &&
                    dst_offset->scalar_type() == torch::kInt &&
                    dst_offset->is_contiguous() && dst_offset->numel() >= 1);
    }
    const uint64_t rb0 = static_cast<uint64_t>(plane0.stride(0) * plane0.element_size());
    const uint64_t rb1 = static_cast<uint64_t>(plane1.stride(0) * plane1.element_size());
    const uint64_t rb2 = static_cast<uint64_t>(plane2.stride(0) * plane2.element_size());
    const uint64_t rb3 = csf_row_bytes > 0
        ? static_cast<uint64_t>(csf_row_bytes)
        : static_cast<uint64_t>(plane3.stride(0) * plane3.element_size());
    TORCH_CHECK((rb0 % 16ull == 0ull) && (rb1 % 16ull == 0ull) && (rb2 % 16ull == 0ull) && (rb3 % 16ull == 0ull));
    const uint32_t max_list_rows = static_cast<uint32_t>(std::min<int64_t>(
        max_staged_rows,
        cold_src_experts.numel()
    ));
    const c10::cuda::CUDAGuard device_guard(queue_header.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(1u, 1u, 1u);
    config.blockDim = dim3(1u, 1u, 1u);
    config.dynamicSmemBytes = 0u;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_selective_stage_request_kernel,
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        static_cast<uint32_t>(layer_idx),
        reinterpret_cast<uint64_t>(plane0.data_ptr()),
        reinterpret_cast<uint64_t>(plane1.data_ptr()),
        reinterpret_cast<uint64_t>(plane2.data_ptr()),
        reinterpret_cast<uint64_t>(plane3.data_ptr()),
        rb0, rb1, rb2, rb3,
        cold_src_experts.data_ptr<int32_t>(),
        cold_active_count.data_ptr<int32_t>(),
        dst_offset.has_value() ? dst_offset->data_ptr<int32_t>() : nullptr,
        reinterpret_cast<uint32_t*>(req_seq_out.data_ptr()),
        static_cast<uint32_t>(max_staged_rows),
        max_list_rows
    );
    TORCH_CHECK(err == cudaSuccess, "launch_selective_stage_request failed: ", cudaGetErrorString(err));
}

static void launch_layer_enter_staged_impl(
    torch::Tensor live_slot_map,
    torch::Tensor base_control,
    torch::Tensor staged_control,
    torch::Tensor layer_epoch,
    torch::Tensor staged_mask,
    torch::Tensor plane0,
    torch::Tensor plane1,
    torch::Tensor plane2,
    torch::Tensor plane3,
    int num_experts,
    int num_host_experts,
    int min_cold,
    MoverQueueHeader* queue_hdr,
    const uint32_t* req_seq_ptr,
    int compact_staging
) {
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(base_control.is_cuda() && base_control.scalar_type() == torch::kInt && base_control.is_contiguous());
    TORCH_CHECK(staged_control.is_cuda() && staged_control.scalar_type() == torch::kInt && staged_control.is_contiguous());
    TORCH_CHECK(layer_epoch.is_cuda() && layer_epoch.is_contiguous() && layer_epoch.numel() >= 1);
    TORCH_CHECK(staged_mask.is_cuda() && staged_mask.scalar_type() == torch::kInt && staged_mask.is_contiguous());
    TORCH_CHECK(plane0.is_cuda() && plane1.is_cuda() && plane2.is_cuda() && plane3.is_cuda());
    TORCH_CHECK(num_experts > 0 && num_host_experts > 0 && num_host_experts <= num_experts && min_cold >= 1);
    TORCH_CHECK(live_slot_map.numel() >= num_experts && base_control.numel() >= 16 + num_experts &&
                staged_control.numel() >= 16 + num_experts && staged_mask.numel() >= num_host_experts);
    const uint32_t has_host_lane_counters = staged_control.numel() >= 16 + num_experts + 2 ? 1u : 0u;
    const c10::cuda::CUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_layer_enter_staged_kernel<<<1, 256, 0, stream>>>(
        live_slot_map.data_ptr<int32_t>(),
        base_control.data_ptr<int32_t>(),
        staged_control.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(layer_epoch.data_ptr()),
        staged_mask.data_ptr<int32_t>(),
        plane0.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane0.data_ptr()),
        plane1.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane1.data_ptr()),
        plane2.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane2.data_ptr()),
        plane3.numel() == 0 ? 0ull : reinterpret_cast<uint64_t>(plane3.data_ptr()),
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(min_cold),
        has_host_lane_counters,
        queue_hdr,
        req_seq_ptr,
        compact_staging != 0 ? 1u : 0u
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_layer_enter_staged(
    torch::Tensor live_slot_map,
    torch::Tensor base_control,
    torch::Tensor staged_control,
    torch::Tensor layer_epoch,
    torch::Tensor staged_mask,
    torch::Tensor plane0,
    torch::Tensor plane1,
    torch::Tensor plane2,
    torch::Tensor plane3,
    int num_experts,
    int num_host_experts,
    int min_cold,
    int compact_staging = 0
) {
    launch_layer_enter_staged_impl(
        live_slot_map, base_control, staged_control, layer_epoch, staged_mask,
        plane0, plane1, plane2, plane3, num_experts, num_host_experts, min_cold,
        nullptr, nullptr, compact_staging
    );
}

void launch_layer_enter_staged_worker(
    torch::Tensor live_slot_map,
    torch::Tensor base_control,
    torch::Tensor staged_control,
    torch::Tensor layer_epoch,
    torch::Tensor staged_mask,
    torch::Tensor plane0,
    torch::Tensor plane1,
    torch::Tensor plane2,
    torch::Tensor plane3,
    int num_experts,
    int num_host_experts,
    int min_cold,
    torch::Tensor queue_header,
    torch::Tensor req_seq,
    int compact_staging = 0
) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_header.numel() * queue_header.element_size() >= static_cast<int64_t>(sizeof(MoverQueueHeader)));
    TORCH_CHECK(req_seq.is_cuda() && req_seq.scalar_type() == torch::kInt && req_seq.is_contiguous() && req_seq.numel() >= 1);
    launch_layer_enter_staged_impl(
        live_slot_map, base_control, staged_control, layer_epoch, staged_mask,
        plane0, plane1, plane2, plane3, num_experts, num_host_experts, min_cold,
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<const uint32_t*>(req_seq.data_ptr()),
        compact_staging
    );
}

void launch_enqueue_swap(
    torch::Tensor queue_header,
    torch::Tensor queue_ring,
    int layer_idx,
    int expert_in,
    int victim_expert
) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_ring.is_cuda() && queue_ring.is_contiguous());
    const c10::cuda::CUDAGuard device_guard(queue_header.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_enqueue_swap_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<MoverRequest*>(queue_ring.data_ptr()),
        static_cast<uint32_t>(layer_idx),
        static_cast<int32_t>(expert_in),
        static_cast<int32_t>(victim_expert)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_enqueue_swap_batch(
    torch::Tensor queue_header,
    torch::Tensor queue_ring,
    torch::Tensor layers,
    torch::Tensor experts_in,
    torch::Tensor victims
) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_ring.is_cuda() && queue_ring.is_contiguous());
    TORCH_CHECK(layers.is_cuda() && layers.scalar_type() == torch::kInt && layers.is_contiguous());
    TORCH_CHECK(experts_in.is_cuda() && experts_in.scalar_type() == torch::kInt && experts_in.is_contiguous());
    TORCH_CHECK(victims.is_cuda() && victims.scalar_type() == torch::kInt && victims.is_contiguous());
    TORCH_CHECK(layers.numel() == experts_in.numel() && layers.numel() == victims.numel());
    const c10::cuda::CUDAGuard device_guard(queue_header.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_enqueue_swap_batch_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<MoverRequest*>(queue_ring.data_ptr()),
        reinterpret_cast<const uint32_t*>(layers.data_ptr()),
        experts_in.data_ptr<int32_t>(),
        victims.data_ptr<int32_t>(),
        static_cast<uint32_t>(layers.numel())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void configure_persistent_mover() {
    const size_t smem_bytes = kTmaStages * kTmaChunkBytes;
    cudaError_t err = cudaFuncSetAttribute(
        sm103_persistent_mover_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)
    );
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
}

void launch_persistent_mover(
    torch::Tensor layer_descs,
    int num_layers,
    torch::Tensor queue_header,
    torch::Tensor queue_ring,
    uint64_t stop_flag_ptr,
    uint64_t metrics_ptr,
    int metrics_count,
    int worker_sm_count,
    uint64_t stream_handle
) {
    TORCH_CHECK(layer_descs.is_cuda() && layer_descs.is_contiguous());
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(queue_ring.is_cuda() && queue_ring.is_contiguous());
    TORCH_CHECK(num_layers > 0 && worker_sm_count > 0 && stop_flag_ptr != 0);
    TORCH_CHECK(layer_descs.numel() * layer_descs.element_size() >= static_cast<int64_t>(num_layers) * static_cast<int64_t>(sizeof(LayerMoverDesc)));
    TORCH_CHECK(queue_header.numel() * queue_header.element_size() >= static_cast<int64_t>(sizeof(MoverQueueHeader)));
    const c10::cuda::CUDAGuard device_guard(layer_descs.device());
    cudaStream_t stream = stream_handle != 0
        ? reinterpret_cast<cudaStream_t>(stream_handle)
        : c10::cuda::getCurrentCUDAStream().stream();
    const size_t smem_bytes = kTmaStages * kTmaChunkBytes;
    sm103_persistent_mover_kernel<<<static_cast<uint32_t>(worker_sm_count), kMoverBlockThreads, smem_bytes, stream>>>(
        reinterpret_cast<LayerMoverDesc*>(layer_descs.data_ptr()),
        static_cast<uint32_t>(num_layers),
        reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
        reinterpret_cast<MoverRequest*>(queue_ring.data_ptr()),
        reinterpret_cast<volatile uint32_t*>(stop_flag_ptr),
        reinterpret_cast<uint64_t*>(metrics_ptr),
        static_cast<uint32_t>(metrics_count)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int layer_desc_bytes() { return static_cast<int>(sizeof(LayerMoverDesc)); }
int queue_header_bytes() { return static_cast<int>(sizeof(MoverQueueHeader)); }
int queue_request_bytes() { return static_cast<int>(sizeof(MoverRequest)); }
int predictor_state_bytes() { return static_cast<int>(sizeof(PredictorLayerState)); }

template <typename LogitT>
__device__ __forceinline__ float load_shadow_logit(const LogitT* ptr, uint64_t idx);

template <>
__device__ __forceinline__ float load_shadow_logit<float>(const float* ptr, uint64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_shadow_logit<__nv_bfloat16>(const __nv_bfloat16* ptr, uint64_t idx) {
    return __bfloat162float(ptr[idx]);
}

// Model-agnostic shadow-router lookahead publisher (1 CTA x 256 threads, CUDA-graph-capturable).
// Consumes BF16 or FP32 logits predicted for target_layer_idx (e.g. L+1 or L+2), filters to
// cold movable experts via target_live_slot_map, and publishes top max_prefetch (<= 4) cold
// experts into MoverQueueHeader's lock-free urgent seqlock.
// Specialized by MAX_CHUNKS (8/16/32 for <=256/<=512/<=1024 experts) so per-thread arrays stay
// register-resident without local-memory stack spills.
template <typename LogitT, uint32_t MAX_CHUNKS>
__global__ void sm103_shadow_lookahead_publish_kernel(
    const LogitT* __restrict__ shadow_logits,
    const float* __restrict__ correction_bias,
    const int32_t* __restrict__ target_live_slot_map,
    const int64_t* __restrict__ positions,
    const bool* __restrict__ valid_mask,
    MoverQueueHeader* __restrict__ queue_hdr,
    uint32_t target_layer_idx,
    uint32_t num_rows,
    uint32_t num_experts,
    uint32_t num_host_experts,
    uint32_t top_k,
    uint32_t max_prefetch,
    uint32_t router_kind,   // 0 = sigmoid(x) + bias, 1 = raw/softmax(x) + optional bias, 2 = sqrt(softplus(x)) + bias
    uint32_t shadow_admit   // 1 = set kUrgentCountShadowAdmit for proactive topic-shift prefetch
) {
    if (blockIdx.x != 0) return;

    static constexpr uint32_t kMaxLocalExperts = MAX_CHUNKS * 32u;
    __shared__ uint32_t s_active;
    __shared__ int32_t  s_slot[kMaxLocalExperts];
    __shared__ float    s_bias[kMaxLocalExperts];
    __shared__ uint32_t s_cold_score[kMaxLocalExperts];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        uint32_t running = 0u, in_flight = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(running) : "l"(&queue_hdr->worker_running) : "memory");
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(in_flight) : "l"(&queue_hdr->stage_in_flight) : "memory");
        s_active = (running != 0u && in_flight == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_active == 0u) return;

    for (uint32_t e = tid; e < kMaxLocalExperts; e += blockDim.x) {
        s_cold_score[e] = 0u;
        if (e < num_host_experts) {
            int32_t slot = -1;
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(slot) : "l"(target_live_slot_map + e) : "memory");
            s_slot[e] = slot;
        } else {
            s_slot[e] = 0;
        }
        s_bias[e] = (correction_bias != nullptr && e < num_experts) ? correction_bias[e] : 0.0f;
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t eff_topk = top_k <= 32u ? top_k : 32u;

    for (uint32_t t = warp; t < num_rows; t += 8u) {
        if ((positions != nullptr && positions[t] < 0) ||
            (valid_mask != nullptr && !valid_mask[t])) continue;
        float choices[MAX_CHUNKS];
        float raw_x[MAX_CHUNKS];
        uint32_t alive_mask = 0u;
        const uint64_t row_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(num_experts);
        #pragma unroll
        for (uint32_t i = 0u; i < MAX_CHUNKS; ++i) {
            const uint32_t e = lane + (i << 5);
            if (e < num_experts) {
                const float x = load_shadow_logit<LogitT>(shadow_logits, row_off + e);
                float base;
                if (router_kind == 0u) {
                    base = 1.0f / (1.0f + expf(-x));
                } else if (router_kind == 2u) {
                    const float sp = x > 20.0f ? x : log1pf(expf(x));
                    base = sqrtf(sp);
                } else {
                    base = x;
                }
                choices[i] = base + s_bias[e];
                raw_x[i] = x;
                alive_mask |= 1u << i;
            } else {
                choices[i] = -1e30f;
                raw_x[i] = -1e30f;
            }
        }

        uint32_t my_top_id = 0xFFFFFFFFu;
        float my_top_val = 0.0f;
        for (uint32_t k = 0u; k < eff_topk; ++k) {
            float v = -1e30f;
            float rx = -1e30f;
            uint32_t idx = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t i = 0u; i < MAX_CHUNKS; ++i) {
                if ((alive_mask & (1u << i)) != 0u) {
                    const uint32_t e = lane + (i << 5);
                    if (idx == 0xFFFFFFFFu || choices[i] > v ||
                        (choices[i] == v && (raw_x[i] > rx || (raw_x[i] == rx && e < idx)))) {
                        v = choices[i];
                        rx = raw_x[i];
                        idx = e;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const float orx = __shfl_xor_sync(0xFFFFFFFFu, rx, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                if (oi != 0xFFFFFFFFu &&
                    (idx == 0xFFFFFFFFu || ov > v ||
                     (ov == v && (orx > rx || (orx == rx && oi < idx))))) {
                    v = ov;
                    rx = orx;
                    idx = oi;
                }
            }
            if (idx == 0xFFFFFFFFu) break;
            if (lane == (idx & 31u)) {
                alive_mask &= ~(1u << (idx >> 5));
            }
            if (lane == k) {
                my_top_id = idx;
                my_top_val = v;
            }
        }

        if (lane < eff_topk && my_top_id < num_host_experts && s_slot[my_top_id] < 0) {
            // Rank-weighted + probability-weighted score so top-ranked cold experts beat tail candidates.
            const float rank_bonus = static_cast<float>(eff_topk - lane) * 64.0f;
            float prob_approx;
            if (router_kind == 0u) {
                prob_approx = fminf(fmaxf(my_top_val - s_bias[my_top_id], 0.0f), 1.0f);
            } else if (router_kind == 2u) {
                const float u = fmaxf(my_top_val - s_bias[my_top_id], 0.0f);
                prob_approx = u / (1.0f + u);
            } else {
                prob_approx = 1.0f / (1.0f + expf(-fminf(fmaxf(my_top_val, -10.0f), 10.0f)));
            }
            const uint32_t sc_q = 1024u + static_cast<uint32_t>(rank_bonus) +
                                  static_cast<uint32_t>(prob_approx * 1023.0f);
            atomicAdd(&s_cold_score[my_top_id], sc_q);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const uint32_t k_cap = max_prefetch <= 4u ? max_prefetch : 4u;
        uint32_t best_sc[4] = {0u, 0u, 0u, 0u};
        int32_t best_e[4] = {-1, -1, -1, -1};
        uint32_t cnt = 0u;
        for (uint32_t e = 0u; e < num_host_experts; ++e) {
            const uint32_t sc = s_cold_score[e];
            if (sc == 0u) continue;
            uint32_t pos = cnt;
            if (pos < k_cap) {
                cnt += 1u;
            } else if (sc <= best_sc[k_cap - 1u]) {
                continue;
            } else {
                pos = k_cap - 1u;
            }
            while (pos > 0u && sc > best_sc[pos - 1u]) {
                best_sc[pos] = best_sc[pos - 1u];
                best_e[pos] = best_e[pos - 1u];
                pos -= 1u;
            }
            best_sc[pos] = sc;
            best_e[pos] = static_cast<int32_t>(e);
        }
        if (cnt > 0u) {
            // Atomically claim exclusive writer ownership (even -> odd) so concurrent
            // side-stream shadow lookahead and pre-attention prefetch never interleave fields.
            uint32_t cur = 0u;
            while (true) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(cur) : "l"(&queue_hdr->urgent_seq) : "memory");
                if ((cur & 1u) != 0u) {
                    asm volatile("nanosleep.u32 32;");
                    continue;
                }
                uint32_t obs = 0u;
                asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                             : "=r"(obs)
                             : "l"(&queue_hdr->urgent_seq), "r"(cur), "r"(cur + 1u)
                             : "memory");
                if (obs == cur) {
                    break;
                }
            }
            const uint32_t published = cur + 2u;
            const uint32_t cnt_field = cnt | (shadow_admit != 0u ? kUrgentCountShadowAdmit : 0u);
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                         :: "l"(&queue_hdr->urgent_layer), "r"(target_layer_idx) : "memory");
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                         :: "l"(&queue_hdr->urgent_count), "r"(cnt_field) : "memory");
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const int32_t ue = i < cnt ? best_e[i] : -1;
                asm volatile("st.relaxed.gpu.global.s32 [%0], %1;"
                             :: "l"(&queue_hdr->urgent_experts[i]), "r"(ue) : "memory");
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(&queue_hdr->urgent_seq), "r"(published) : "memory");
        }
    }
}

template <typename LogitT>
static void dispatch_shadow_lookahead_publish(
    const LogitT* shadow_logits,
    const float* bias_ptr,
    const int32_t* target_live_slot_map,
    const int64_t* pos_ptr,
    const bool* valid_ptr,
    MoverQueueHeader* queue_hdr,
    uint32_t target_layer_idx,
    uint32_t num_rows,
    uint32_t num_experts,
    uint32_t num_host_experts,
    uint32_t top_k,
    uint32_t max_prefetch,
    uint32_t router_kind,
    uint32_t shadow_admit,
    cudaStream_t stream
) {
    if (num_experts <= 256u) {
        sm103_shadow_lookahead_publish_kernel<LogitT, 8u><<<1u, 256u, 0u, stream>>>(
            shadow_logits, bias_ptr, target_live_slot_map, pos_ptr, valid_ptr, queue_hdr,
            target_layer_idx, num_rows, num_experts, num_host_experts, top_k, max_prefetch,
            router_kind, shadow_admit
        );
    } else if (num_experts <= 512u) {
        sm103_shadow_lookahead_publish_kernel<LogitT, 16u><<<1u, 256u, 0u, stream>>>(
            shadow_logits, bias_ptr, target_live_slot_map, pos_ptr, valid_ptr, queue_hdr,
            target_layer_idx, num_rows, num_experts, num_host_experts, top_k, max_prefetch,
            router_kind, shadow_admit
        );
    } else {
        sm103_shadow_lookahead_publish_kernel<LogitT, 32u><<<1u, 256u, 0u, stream>>>(
            shadow_logits, bias_ptr, target_live_slot_map, pos_ptr, valid_ptr, queue_hdr,
            target_layer_idx, num_rows, num_experts, num_host_experts, top_k, max_prefetch,
            router_kind, shadow_admit
        );
    }
}

void launch_shadow_lookahead_publish(
    torch::Tensor shadow_logits,
    c10::optional<torch::Tensor> correction_bias,
    torch::Tensor target_live_slot_map,
    torch::Tensor queue_header,
    int target_layer_idx,
    int num_host_experts,
    int top_k,
    int max_prefetch,
    int router_kind,
    bool shadow_admit,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    c10::optional<torch::Tensor> valid_mask = c10::nullopt
) {
    TORCH_CHECK(shadow_logits.is_cuda() && shadow_logits.is_contiguous() && shadow_logits.dim() == 2);
    TORCH_CHECK(shadow_logits.scalar_type() == torch::kBFloat16 || shadow_logits.scalar_type() == torch::kFloat,
                "shadow_logits must be BF16 or FP32");
    const auto dev = shadow_logits.device();
    const int64_t num_rows = shadow_logits.size(0);
    const int64_t num_experts = shadow_logits.size(1);
    TORCH_CHECK(num_rows > 0 && num_experts > 0 && num_experts <= static_cast<int64_t>(kMaxPredictExperts));
    TORCH_CHECK(target_layer_idx >= 0 && num_host_experts > 0 && num_host_experts <= num_experts);
    TORCH_CHECK(top_k >= 1 && top_k <= 32 && top_k <= num_experts);
    TORCH_CHECK(max_prefetch >= 1 && max_prefetch <= 4);
    TORCH_CHECK(router_kind == 0 || router_kind == 1 || router_kind == 2,
                "router_kind must be 0 (sigmoid+bias), 1 (softmax/raw), or 2 (sqrtsoftplus+bias)");
    TORCH_CHECK(target_live_slot_map.is_cuda() && target_live_slot_map.device() == dev &&
                target_live_slot_map.scalar_type() == torch::kInt &&
                target_live_slot_map.is_contiguous() && target_live_slot_map.numel() >= num_experts);
    TORCH_CHECK(queue_header.is_cuda() && queue_header.device() == dev && queue_header.is_contiguous() &&
                queue_header.numel() * queue_header.element_size() >= static_cast<int64_t>(sizeof(MoverQueueHeader)));
    const float* bias_ptr = nullptr;
    if (correction_bias.has_value()) {
        TORCH_CHECK(correction_bias->is_cuda() && correction_bias->device() == dev &&
                    correction_bias->scalar_type() == torch::kFloat &&
                    correction_bias->is_contiguous() && correction_bias->numel() >= num_experts);
        bias_ptr = correction_bias->data_ptr<float>();
    }
    const int64_t* pos_ptr = nullptr;
    if (positions.has_value()) {
        TORCH_CHECK(positions->is_cuda() && positions->device() == dev &&
                    positions->scalar_type() == torch::kLong &&
                    positions->is_contiguous() && positions->numel() >= num_rows);
        pos_ptr = positions->data_ptr<int64_t>();
    }
    const bool* valid_ptr = nullptr;
    if (valid_mask.has_value()) {
        TORCH_CHECK(valid_mask->is_cuda() && valid_mask->device() == dev &&
                    valid_mask->scalar_type() == torch::kBool &&
                    valid_mask->is_contiguous() && valid_mask->numel() >= num_rows);
        valid_ptr = valid_mask->data_ptr<bool>();
    }
    const c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (shadow_logits.scalar_type() == torch::kBFloat16) {
        dispatch_shadow_lookahead_publish<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(shadow_logits.data_ptr()),
            bias_ptr,
            target_live_slot_map.data_ptr<int32_t>(),
            pos_ptr,
            valid_ptr,
            reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
            static_cast<uint32_t>(target_layer_idx),
            static_cast<uint32_t>(num_rows),
            static_cast<uint32_t>(num_experts),
            static_cast<uint32_t>(num_host_experts),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(max_prefetch),
            static_cast<uint32_t>(router_kind),
            shadow_admit ? 1u : 0u,
            stream
        );
    } else {
        dispatch_shadow_lookahead_publish<float>(
            shadow_logits.data_ptr<float>(),
            bias_ptr,
            target_live_slot_map.data_ptr<int32_t>(),
            pos_ptr,
            valid_ptr,
            reinterpret_cast<MoverQueueHeader*>(queue_header.data_ptr()),
            static_cast<uint32_t>(target_layer_idx),
            static_cast<uint32_t>(num_rows),
            static_cast<uint32_t>(num_experts),
            static_cast<uint32_t>(num_host_experts),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(max_prefetch),
            static_cast<uint32_t>(router_kind),
            shadow_admit ? 1u : 0u,
            stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_stop_flag_release(uint64_t stop_flag_ptr, uint32_t value) {
    TORCH_CHECK(stop_flag_ptr != 0);
    __atomic_store_n(reinterpret_cast<uint32_t*>(stop_flag_ptr), value, __ATOMIC_RELEASE);
}

} // namespace flare::sm103_mover

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("configure_persistent_mover", &flare::sm103_mover::configure_persistent_mover);
    m.def("launch_layer_enter", &flare::sm103_mover::launch_layer_enter);
    m.def("launch_layer_enter_snapshot", &flare::sm103_mover::launch_layer_enter_snapshot);
    m.def("launch_predict_only", &flare::sm103_mover::launch_predict_only);
    m.def("launch_layer_enter_predict", &flare::sm103_mover::launch_layer_enter_predict);
    m.def("launch_stage_request", &flare::sm103_mover::launch_stage_request,
          py::arg("queue_header"), py::arg("layer_idx"),
          py::arg("plane0"), py::arg("plane1"), py::arg("plane2"), py::arg("plane3"),
          py::arg("staged_mask"), py::arg("req_seq_out"),
          py::arg("num_host_experts"), py::arg("min_cold"),
          py::arg("max_staged_rows") = 0);
    m.def("launch_selective_stage_request", &flare::sm103_mover::launch_selective_stage_request,
          py::arg("queue_header"), py::arg("layer_idx"),
          py::arg("plane0"), py::arg("plane1"), py::arg("plane2"), py::arg("plane3"),
          py::arg("cold_src_experts"), py::arg("cold_active_count"),
          py::arg("req_seq_out"), py::arg("max_staged_rows"),
          py::arg("dst_offset") = py::none(), py::arg("csf_row_bytes") = -1);
    m.def("launch_layer_enter_staged", &flare::sm103_mover::launch_layer_enter_staged,
          py::arg("live_slot_map"), py::arg("base_control"), py::arg("staged_control"),
          py::arg("layer_epoch"), py::arg("staged_mask"),
          py::arg("plane0"), py::arg("plane1"), py::arg("plane2"), py::arg("plane3"),
          py::arg("num_experts"), py::arg("num_host_experts"), py::arg("min_cold"),
          py::arg("compact_staging") = 0);
    m.def("launch_layer_enter_staged_worker", &flare::sm103_mover::launch_layer_enter_staged_worker,
          py::arg("live_slot_map"), py::arg("base_control"), py::arg("staged_control"),
          py::arg("layer_epoch"), py::arg("staged_mask"),
          py::arg("plane0"), py::arg("plane1"), py::arg("plane2"), py::arg("plane3"),
          py::arg("num_experts"), py::arg("num_host_experts"), py::arg("min_cold"),
          py::arg("queue_header"), py::arg("req_seq"),
          py::arg("compact_staging") = 0);
    m.def("launch_enqueue_swap", &flare::sm103_mover::launch_enqueue_swap);
    m.def("launch_enqueue_swap_batch", &flare::sm103_mover::launch_enqueue_swap_batch);
    m.def("launch_persistent_mover", &flare::sm103_mover::launch_persistent_mover);
    m.def("launch_shadow_lookahead_publish", &flare::sm103_mover::launch_shadow_lookahead_publish,
          py::arg("shadow_logits"), py::arg("correction_bias"),
          py::arg("target_live_slot_map"), py::arg("queue_header"),
          py::arg("target_layer_idx"), py::arg("num_host_experts"),
          py::arg("top_k") = 16, py::arg("max_prefetch") = 2,
          py::arg("router_kind") = 0, py::arg("shadow_admit") = true,
          py::arg("positions") = py::none(), py::arg("valid_mask") = py::none());
    m.def("layer_desc_bytes", &flare::sm103_mover::layer_desc_bytes);
    m.def("queue_header_bytes", &flare::sm103_mover::queue_header_bytes);
    m.def("queue_request_bytes", &flare::sm103_mover::queue_request_bytes);
    m.def("predictor_state_bytes", &flare::sm103_mover::predictor_state_bytes);
    m.def("store_stop_flag_release", &flare::sm103_mover::store_stop_flag_release);
}
