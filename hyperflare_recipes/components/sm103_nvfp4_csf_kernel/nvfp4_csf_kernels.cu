// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 NVFP4-CSF compact active-expert scale expansion (native F8_128x4 layout),
// fused GLM sigmoid-bias router + Dekker epoch-RCU snapshot + dual-tier split +
// predictor offload, and BF16 3-way accumulation + epoch release kernels.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace flare::sm103_nvfp4_csf {

// Must stay binary-compatible with flare::sm103_mover::MoverQueueHeader / PredictEntry
// in hyperflare_recipes/components/sm103_mover_kernel/mover_kernels.cu.
static constexpr uint32_t kMaxPredictExperts = 1024u;
static constexpr uint32_t kNumStageSlots = 4u;
static constexpr uint32_t kStageSlotMask = kNumStageSlots - 1u;
static constexpr uint32_t kPredictRingSize = 64u;
static constexpr uint32_t kPredictRingMask = kPredictRingSize - 1u;
static constexpr uint32_t kMaxPredictRoutes = 2048u;

struct alignas(64) StageRequestMirror {
    uint64_t dst_planes[4];
    uint64_t staged_mask;
    uint32_t layer_idx;
    uint32_t min_cold;
    uint32_t req_seq;
    uint32_t done_seq;
    uint32_t staged_count;
    uint32_t max_staged_rows;
};

struct alignas(64) PredictEntryMirror {
    uint32_t seq;
    uint32_t layer_idx;
    uint32_t num_routes;
    uint32_t _pad;
    int16_t  routes[kMaxPredictRoutes];
};

struct alignas(64) MoverQueueHeaderMirror {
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
    uint32_t _pad0;
    uint64_t predict_hits;
    uint64_t predict_misses;
    uint64_t predict_enqueues;
    uint64_t _pad1;
    uint32_t worker_running;
    uint32_t stage_req_seq;
    uint32_t stage_head_seq;
    uint32_t stage_in_flight;
    uint32_t active_cmd;
    uint32_t active_stage_slot;
    uint32_t active_cold_count;
    uint32_t _pad2[5];
    StageRequestMirror stage_slots[kNumStageSlots];
    int32_t stage_cold_rows[kMaxPredictExperts];
    uint32_t predict_head;
    uint32_t predict_tail;
    uint32_t urgent_seq;
    uint32_t urgent_consumed;
    uint32_t urgent_layer;
    uint32_t urgent_count;
    int32_t  urgent_experts[4];
    uint32_t _pad3[6];
    PredictEntryMirror predict_ring[kPredictRingSize];
};

static_assert(sizeof(StageRequestMirror) == 64, "StageRequestMirror layout mismatch");
static_assert(offsetof(StageRequestMirror, staged_mask) == 32, "StageRequestMirror staged_mask offset mismatch");
static_assert(offsetof(StageRequestMirror, min_cold) == 44, "StageRequestMirror min_cold offset mismatch");
static_assert(offsetof(StageRequestMirror, req_seq) == 48, "StageRequestMirror req_seq offset mismatch");
static_assert(offsetof(StageRequestMirror, done_seq) == 52, "StageRequestMirror done_seq offset mismatch");
static_assert(offsetof(StageRequestMirror, staged_count) == 56, "StageRequestMirror staged_count offset mismatch");
static_assert(offsetof(StageRequestMirror, max_staged_rows) == 60, "StageRequestMirror max_staged_rows offset mismatch");
static_assert(sizeof(PredictEntryMirror) == 4160, "PredictEntryMirror layout mismatch");
static_assert(sizeof(MoverQueueHeaderMirror) == 270784, "MoverQueueHeaderMirror layout mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, worker_running) == 80, "MoverQueueHeaderMirror worker_running offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, stage_req_seq) == 84, "MoverQueueHeaderMirror stage_req_seq offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, stage_head_seq) == 88, "MoverQueueHeaderMirror stage_head_seq offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, stage_in_flight) == 92, "MoverQueueHeaderMirror stage_in_flight offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, stage_slots) == 128, "MoverQueueHeaderMirror stage_slots offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, stage_cold_rows) == 384, "MoverQueueHeaderMirror stage_cold_rows offset mismatch");
static_assert(offsetof(MoverQueueHeaderMirror, predict_ring) == 4544, "MoverQueueHeaderMirror predict_ring offset mismatch");

// -----------------------------------------------------------------------------
// 1. Compact Active-Expert NVFP4-CSF Expander (F8_128x4 output, 3-byte records)
// -----------------------------------------------------------------------------
// Reads b12x CsfBlockPayload (native_codes=True, group_record_bytes=3, destination=0)
// for a compact active-expert list (src_experts[i] -> dst_slots[i]).
// Each CTA has 8 warps (256 threads); each warp expands 1 native 128x4 group (512B)
// using uint64 code loads, uint32 base loads, __byte_perm nibble unpack, SMEM
// exception patching (zero global RMW), and coalesced uint4 (16B) global stores.

struct CsfPlaneDesc {
    const uint8_t* storage;
    uint8_t* output;
    uint32_t rows;            // multiple of 128
    uint32_t columns;         // multiple of 4
    uint32_t groups;          // (rows / 128) * (columns / 4)
    uint32_t pages;           // (groups + 31) / 32
    uint32_t prefixes;        // groups + pages
    uint32_t tasks;           // (groups + 7) / 8
    uint64_t code_bytes;      // rows * columns / 2
    uint64_t off_bases;
    uint64_t off_codes;
    uint64_t off_page_bases;
    uint64_t off_offsets;
    uint64_t off_rec_pos;
    uint64_t off_rec_val;
};

__device__ __forceinline__ void decode_csf_group_warp(
    const CsfPlaneDesc& P,
    int32_t src_expert,
    int32_t dst_slot,
    uint32_t group,
    uint32_t lane,
    uint8_t* __restrict__ smem_group
) {
    const uint32_t col_groups = P.columns >> 2;
    const uint32_t row_group = group / col_groups;

    // 1. Load 4 row bases for (lane + 0, lane + 32, lane + 64, lane + 96)
    const uint64_t bases_byte =
        P.off_bases + static_cast<uint64_t>(src_expert) * static_cast<uint64_t>(P.rows) +
        static_cast<uint64_t>(row_group) * 128ull;
    const uint32_t base_word =
        reinterpret_cast<const uint32_t*>(P.storage + bases_byte)[lane];

    // 2. Load 16 packed 4-bit offsets (64 bits) for this lane's 4x4 subtile
    const uint64_t codes_byte =
        P.off_codes + static_cast<uint64_t>(src_expert) * P.code_bytes +
        static_cast<uint64_t>(group) * 256ull;
    const uint64_t packed =
        reinterpret_cast<const uint64_t*>(P.storage + codes_byte)[lane];

    // 3. Unpack nibbles via prmt.b32 and add row bases -> 16 contiguous F8_128x4 bytes
    uint4 out_vec;
    uint32_t* vals = reinterpret_cast<uint32_t*>(&out_vec);
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t raw16 = static_cast<uint32_t>(packed >> (q * 16u));
        uint32_t off4 = __byte_perm(raw16, raw16 >> 4u, 0x5140u) & 0x0F0F0F0Fu;
        const uint32_t b4 = __byte_perm(base_word, base_word, q * 0x1111u);
        vals[q] = b4 + off4;
    }

    // 4. Read exception slice bounds for this group (lane 0 broadcasts to warp).
    const uint32_t page = group >> 5;
    uint32_t begin = 0u, end = 0u;
    if (lane == 0u) {
        const uint32_t page_base = reinterpret_cast<const uint32_t*>(
            P.storage + P.off_page_bases +
            (static_cast<uint64_t>(src_expert) * static_cast<uint64_t>(P.pages) + page) * 4ull)[0];
        const uint64_t pref_idx =
            static_cast<uint64_t>(src_expert) * static_cast<uint64_t>(P.prefixes) +
            static_cast<uint64_t>(group + page);
        const uint16_t* pref_ptr = reinterpret_cast<const uint16_t*>(P.storage + P.off_offsets);
        begin = page_base + static_cast<uint32_t>(pref_ptr[pref_idx]);
        end   = page_base + static_cast<uint32_t>(pref_ptr[pref_idx + 1ull]);
    }
    begin = __shfl_sync(0xFFFFFFFFu, begin, 0);
    end   = __shfl_sync(0xFFFFFFFFu, end, 0);

    const uint64_t dst_group_byte =
        (static_cast<uint64_t>(dst_slot) * static_cast<uint64_t>(P.groups) + group) * 512ull;

    // Fast path: no exceptions in this 512B group -> direct coalesced uint4 global store (skip SMEM).
    if (begin == end) {
        reinterpret_cast<uint4*>(P.output + dst_group_byte)[lane] = out_vec;
        return;
    }

    // Exception path: stage in warp-private SMEM, patch exceptions, then single coalesced uint4 store.
    reinterpret_cast<uint4*>(smem_group)[lane] = out_vec;
    __syncwarp();
    const uint16_t* rec_pos = reinterpret_cast<const uint16_t*>(P.storage + P.off_rec_pos);
    const uint8_t*  rec_val = P.storage + P.off_rec_val;
    for (uint32_t idx = begin + lane; idx < end; idx += 32u) {
        const uint32_t pos = static_cast<uint32_t>(rec_pos[idx]);
        const uint32_t r = pos >> 2;
        const uint32_t c = pos & 3u;
        const uint32_t f8_off = ((r & 31u) << 4) | ((r >> 5) << 2) | c;
        smem_group[f8_off] = rec_val[idx];
    }
    __syncwarp();
    reinterpret_cast<uint4*>(P.output + dst_group_byte)[lane] =
        reinterpret_cast<const uint4*>(smem_group)[lane];
}

static constexpr uint32_t kCsfGroupsPerWarp = 4u;
static constexpr uint32_t kCsfGroupsPerCta  = 8u * kCsfGroupsPerWarp; // 32 groups per CTA

__global__ void sm103_expand_nvfp4_csf_pair_kernel(
    CsfPlaneDesc P13,
    CsfPlaneDesc P2,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_experts,
    const int32_t* __restrict__ dst_slots,
    int32_t static_count,
    bool expand_all
) {
    const uint32_t total_tasks = P13.tasks + P2.tasks;
    const uint32_t active_idx = blockIdx.x / total_tasks;
    const uint32_t task_idx = blockIdx.x - active_idx * total_tasks;

    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t count = expand_all ? static_count : *active_count_ptr;
    if (count <= 0 || static_cast<int32_t>(active_idx) >= count) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }

    const int32_t src_e = expand_all ? static_cast<int32_t>(active_idx) : src_experts[active_idx];
    const int32_t dst_s = expand_all ? static_cast<int32_t>(active_idx) : dst_slots[active_idx];
    if (src_e < 0 || dst_s < 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }

    __shared__ __align__(16) uint8_t s_groups[8][512];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (task_idx < P13.tasks) {
        const uint32_t base_g = task_idx * kCsfGroupsPerCta + warp * kCsfGroupsPerWarp;
        #pragma unroll
        for (uint32_t i = 0u; i < kCsfGroupsPerWarp; ++i) {
            const uint32_t group = base_g + i;
            if (group < P13.groups) {
                decode_csf_group_warp(P13, src_e, dst_s, group, lane, s_groups[warp]);
            }
        }
    } else {
        const uint32_t base_g = (task_idx - P13.tasks) * kCsfGroupsPerCta + warp * kCsfGroupsPerWarp;
        #pragma unroll
        for (uint32_t i = 0u; i < kCsfGroupsPerWarp; ++i) {
            const uint32_t group = base_g + i;
            if (group < P2.groups) {
                decode_csf_group_warp(P2, src_e, dst_s, group, lane, s_groups[warp]);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Per-expert self-contained fixed-stride CSF row expander (Tier-Split plane 3).
// Row header layout (64 bytes = 16 x uint32):
//   [0..6):  w13 offsets (bases, codes, page_bases, offsets, rec_pos, rec_val)
//   [6..12): w2  offsets (bases, codes, page_bases, offsets, rec_pos, rec_val)
//   [12..16): reserved (0)
__global__ void sm103_expand_nvfp4_csf_rows_kernel(
    const uint8_t* __restrict__ csf_rows_base,
    uint64_t csf_row_stride,
    CsfPlaneDesc P13_tpl,
    CsfPlaneDesc P2_tpl,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ slot_offset_ptr,
    int32_t static_count,
    bool expand_all
) {
    const uint32_t total_tasks = P13_tpl.tasks + P2_tpl.tasks;

    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t raw_count = expand_all ? static_count : *active_count_ptr;
    const int32_t off = (!expand_all && slot_offset_ptr != nullptr && *slot_offset_ptr > 0) ? *slot_offset_ptr : 0;
    const int32_t max_rem = static_count > off ? (static_count - off) : 0;
    const int32_t count = raw_count < max_rem ? raw_count : max_rem;
    if (count <= 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }

    const uint32_t total_work = static_cast<uint32_t>(count) * total_tasks;
    __shared__ __align__(16) uint8_t s_groups[8][512];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t flat = blockIdx.x; flat < total_work; flat += gridDim.x) {
        const uint32_t active_idx = flat / total_tasks;
        const uint32_t task_idx = flat - active_idx * total_tasks;
        const int32_t src_r = (expand_all || src_rows == nullptr)
            ? (off + static_cast<int32_t>(active_idx))
            : src_rows[active_idx];
        const int32_t dst_s = (expand_all || dst_slots == nullptr)
            ? (off + static_cast<int32_t>(active_idx))
            : dst_slots[active_idx];
        if (src_r < 0 || dst_s < 0) continue;

        const uint8_t* row_ptr = csf_rows_base + static_cast<uint64_t>(src_r) * csf_row_stride;
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(row_ptr);

        if (task_idx < P13_tpl.tasks) {
            CsfPlaneDesc P13 = P13_tpl;
            P13.storage = row_ptr;
            P13.off_bases      = hdr[0];
            P13.off_codes      = hdr[1];
            P13.off_page_bases = hdr[2];
            P13.off_offsets    = hdr[3];
            P13.off_rec_pos    = hdr[4];
            P13.off_rec_val    = hdr[5];
            const uint32_t base_g = task_idx * kCsfGroupsPerCta + warp * kCsfGroupsPerWarp;
            #pragma unroll
            for (uint32_t i = 0u; i < kCsfGroupsPerWarp; ++i) {
                const uint32_t group = base_g + i;
                if (group < P13.groups) {
                    decode_csf_group_warp(P13, 0, dst_s, group, lane, s_groups[warp]);
                }
            }
        } else {
            CsfPlaneDesc P2 = P2_tpl;
            P2.storage = row_ptr;
            P2.off_bases      = hdr[6];
            P2.off_codes      = hdr[7];
            P2.off_page_bases = hdr[8];
            P2.off_offsets    = hdr[9];
            P2.off_rec_pos    = hdr[10];
            P2.off_rec_val    = hdr[11];
            const uint32_t base_g = (task_idx - P13_tpl.tasks) * kCsfGroupsPerCta + warp * kCsfGroupsPerWarp;
            #pragma unroll
            for (uint32_t i = 0u; i < kCsfGroupsPerWarp; ++i) {
                const uint32_t group = base_g + i;
                if (group < P2.groups) {
                    decode_csf_group_warp(P2, 0, dst_s, group, lane, s_groups[warp]);
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// -----------------------------------------------------------------------------
// 2. Fused GLM Sigmoid-Bias Router + Dekker Epoch-RCU + Dual-Tier Split + Active Compaction
// -----------------------------------------------------------------------------
// One warp selects a token's routes; eight warps share an expert snapshot.
// Large batches use separate snapshot, routing, and publication kernels.
struct RouteSplitParams {
    const float* router_logits;
    const float* correction_bias;
    const int32_t* live_slot_map;
    const float* scalars_hbm;
    float* hbm_o1;
    float* hbm_o1g;
    float* hbm_o2;
    const int32_t* staged_mask;
    const float* scalars_cold;
    float* cold_o1;
    float* cold_o1g;
    float* cold_o2;
    uint32_t* layer_epoch;
    int32_t* hbm_ids;
    float* hbm_weights;
    int32_t* cold_ids;
    float* cold_weights;
    int32_t* hbm_active_count;
    int32_t* hbm_src_experts;
    int32_t* hbm_dst_slots;
    int32_t* cold_active_count;
    int32_t* cold_src_experts;
    int32_t* cold_dst_slots;
    MoverQueueHeaderMirror* queue_hdr;
    const int64_t* positions;
    uint32_t layer_idx;
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t num_host_experts;
    uint32_t num_cold_local_experts;
    uint32_t num_hbm_slots;
    uint32_t top_k;
    float scaling_factor;
    uint32_t max_active_hbm;
    uint32_t max_active_cold;
    uint32_t selective_stage;
    int32_t* active_slot_map_out;
    uint32_t cold_skip_sentinel;
};

// Thread zero reserves the ring entry before any warp writes its routes.
__device__ __forceinline__ void route_enter(
    const RouteSplitParams& p, uint32_t* offload_state
) {
    if (p.layer_epoch != nullptr) {
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(p.layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    offload_state[0] = 0u;
    offload_state[1] = 0u;
    if (p.queue_hdr == nullptr || static_cast<uint64_t>(p.num_tokens) * p.top_k > kMaxPredictRoutes) return;
    uint32_t running;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(running) : "l"(&p.queue_hdr->worker_running) : "memory");
    if (running == 0u) return;
    uint32_t tail;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                 : "=r"(tail) : "l"(&p.queue_hdr->predict_tail) : "memory");
    while (true) {
        uint32_t head;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(head) : "l"(&p.queue_hdr->predict_head) : "memory");
        if (tail - head >= kPredictRingSize) return;
        uint32_t observed;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(observed)
                     : "l"(&p.queue_hdr->predict_tail), "r"(tail), "r"(tail + 1u)
                     : "memory");
        if (observed == tail) {
            offload_state[0] = 1u;
            offload_state[1] = tail;
            return;
        }
        tail = observed;
    }
}

static constexpr uint32_t kRouteMaxExperts = 512u;
static constexpr uint32_t kRouteMaskWords = 16u;
static constexpr uint32_t kRouteScratchHbmMask = 512u;
static constexpr uint32_t kRouteScratchColdMask = 528u;
static constexpr uint32_t kRouteScratchOffload = 544u;
static constexpr uint32_t kRouteScratchStaged = 546u;
static constexpr uint32_t kRouteScratchDoneCount = 1058u;

__device__ __forceinline__ void route_snapshot(const RouteSplitParams& p, int32_t* slot_map, int32_t* staged_map) {
    const uint32_t tid = threadIdx.x;
    const bool slot_vec4 =
        ((p.num_experts & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(p.live_slot_map) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(slot_map) & 15u) == 0u) &&
        (p.active_slot_map_out == nullptr || ((reinterpret_cast<uintptr_t>(p.active_slot_map_out) & 15u) == 0u));
    if (slot_vec4) {
        constexpr uint32_t kMaxVec4 = kRouteMaxExperts >> 2;
        const uint32_t num_vec4 = p.num_experts >> 2;
        const int4* live4 = reinterpret_cast<const int4*>(p.live_slot_map);
        int4* slot4 = reinterpret_cast<int4*>(slot_map);
        int4* out4 = reinterpret_cast<int4*>(p.active_slot_map_out);
        for (uint32_t v = tid; v < kMaxVec4; v += blockDim.x) {
            int4 vals = make_int4(-1, -1, -1, -1);
            if (v < num_vec4) {
                asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                             : "l"(live4 + v) : "memory");
                if (out4 != nullptr) {
                    out4[v] = vals;
                }
            }
            slot4[v] = vals;
        }
    } else {
        for (uint32_t e = tid; e < kRouteMaxExperts; e += blockDim.x) {
            int32_t slot = -1;
            if (e < p.num_experts) {
                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                             : "=r"(slot) : "l"(p.live_slot_map + e) : "memory");
                if (p.active_slot_map_out != nullptr) {
                    p.active_slot_map_out[e] = slot;
                }
            }
            slot_map[e] = slot;
        }
    }
    if (staged_map != nullptr) {
        const bool staged_vec4 =
            (p.staged_mask != nullptr) &&
            ((p.num_host_experts & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(p.staged_mask) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(staged_map) & 15u) == 0u);
        if (staged_vec4) {
            constexpr uint32_t kMaxVec4 = kRouteMaxExperts >> 2;
            const uint32_t host_vec4 = p.num_host_experts >> 2;
            const int4* sm4 = reinterpret_cast<const int4*>(p.staged_mask);
            int4* dst4 = reinterpret_cast<int4*>(staged_map);
            for (uint32_t v = tid; v < kMaxVec4; v += blockDim.x) {
                int4 vals = make_int4(0, 0, 0, 0);
                if (v < host_vec4) {
                    asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                                 : "l"(sm4 + v) : "memory");
                }
                dst4[v] = vals;
            }
        } else {
            for (uint32_t e = tid; e < kRouteMaxExperts; e += blockDim.x) {
                int32_t sm = 0;
                if (p.staged_mask != nullptr && e < p.num_host_experts) {
                    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                                 : "=r"(sm) : "l"(p.staged_mask + e) : "memory");
                }
                staged_map[e] = sm;
            }
        }
    }
    if (p.scalars_hbm != nullptr) {
        const float4* scalars_hbm4 = reinterpret_cast<const float4*>(p.scalars_hbm);
        for (uint32_t s = tid; s < p.num_hbm_slots; s += blockDim.x) {
            float4 sv;
            asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w)
                         : "l"(scalars_hbm4 + s) : "memory");
            p.hbm_o1[s] = sv.x;
            p.hbm_o1g[s] = sv.y;
            p.hbm_o2[s] = sv.z;
        }
    }
    if (p.scalars_cold != nullptr) {
        const float4* scalars_cold4 = reinterpret_cast<const float4*>(p.scalars_cold);
        for (uint32_t s = tid; s < p.num_cold_local_experts; s += blockDim.x) {
            float4 scv;
            asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(scv.x), "=f"(scv.y), "=f"(scv.z), "=f"(scv.w)
                         : "l"(scalars_cold4 + s) : "memory");
            p.cold_o1[s] = scv.x;
            p.cold_o1g[s] = scv.y;
            p.cold_o2[s] = scv.z;
        }
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
}

template <uint32_t STATIC_TOP_K>
__device__ __forceinline__ void route_token(
    const RouteSplitParams& p, uint32_t t, const int32_t* slot_map, const int32_t* staged_map,
    const float* bias, uint32_t* hbm_mask, uint32_t* cold_mask,
    PredictEntryMirror* pentry
) {
    const uint32_t top_k = STATIC_TOP_K != 0u ? STATIC_TOP_K : p.top_k;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t out_off = static_cast<uint64_t>(t) * top_k + lane;
    if (p.positions != nullptr && p.positions[t] < 0) {
        if (lane < top_k) {
            p.hbm_ids[out_off] = static_cast<int32_t>(
                p.active_slot_map_out != nullptr ? p.num_experts : p.num_hbm_slots
            );
            p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
            p.hbm_weights[out_off] = 0.0f;
            p.cold_weights[out_off] = 0.0f;
            if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(-1);
        }
        return;
    }

    float scores[16];
    float choices[16];
    uint32_t alive_mask = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t e = lane + i * 32u;
        scores[i] = 0.0f;
        choices[i] = 0.0f;
        if (e < p.num_experts) {
            const float x = p.router_logits[static_cast<uint64_t>(t) * p.num_experts + e];
            scores[i] = 1.0f / (1.0f + expf(-x));
            choices[i] = scores[i] + bias[e];
            alive_mask |= 1u << i;
        }
    }

    uint32_t my_top_id = 0u;
    float my_top_sc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < top_k; ++k) {
        float v = 0.0f;
        uint32_t idx = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t e = lane + i * 32u;
            if ((alive_mask & (1u << i)) != 0u &&
                (idx == 0xFFFFFFFFu || choices[i] > v || (choices[i] == v && e < idx))) {
                v = choices[i];
                idx = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            // Validity is separate from the score, including +/- infinity.
            if (oi != 0xFFFFFFFFu &&
                (idx == 0xFFFFFFFFu || ov > v || (ov == v && oi < idx))) {
                v = ov;
                idx = oi;
            }
        }
        const uint32_t target_i = idx >> 5;
        float lane_sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (i == target_i) lane_sc = scores[i];
        }
        const float top_sc = __shfl_sync(0xFFFFFFFFu, lane_sc, idx & 31u);
        if (lane == (idx & 31u)) alive_mask &= ~(1u << (idx >> 5));
        if (lane == k) {
            my_top_id = idx;
            my_top_sc = top_sc;
        }
    }
    // Preserve the router's sequential FP32 denominator reduction order.
    float denom = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < top_k; ++k) {
        denom += __shfl_sync(0xFFFFFFFFu, my_top_sc, k);
    }
    if (lane < top_k) {
        const float w = (my_top_sc / (denom + 1.0e-20f)) * p.scaling_factor;
        const uint32_t e = my_top_id;
        const int32_t slot = slot_map[e];
        if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(e);
        if (p.active_slot_map_out != nullptr) {
            p.hbm_ids[out_off] = static_cast<int32_t>(e);
            p.hbm_weights[out_off] = w;
            p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
            p.cold_weights[out_off] = 0.0f;
        } else if (slot >= 0) {
            p.hbm_ids[out_off] = slot;
            p.hbm_weights[out_off] = w;
            p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
            p.cold_weights[out_off] = 0.0f;
            atomicOr(hbm_mask + (e >> 5), 1u << (e & 31u));
        } else {
            p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
            p.hbm_weights[out_off] = 0.0f;
            if (p.staged_mask != nullptr && staged_map != nullptr) {
                const int32_t sm = staged_map[e];
                if (sm > 0 && static_cast<uint32_t>(sm - 1) < p.num_cold_local_experts) {
                    p.cold_ids[out_off] = sm - 1;
                    p.cold_weights[out_off] = w;
                    atomicOr(cold_mask + (e >> 5), 1u << (e & 31u));
                } else {
                    p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
                    p.cold_weights[out_off] = 0.0f;
                }
            } else {
                p.cold_ids[out_off] = (p.selective_stage != 0u)
                    ? (-static_cast<int32_t>(e) - 1)
                    : static_cast<int32_t>(e);
                p.cold_weights[out_off] = w;
                atomicOr(cold_mask + (e >> 5), 1u << (e & 31u));
            }
        }
    }
}

__device__ __forceinline__ void route_token(
    const RouteSplitParams& p, uint32_t t, const int32_t* slot_map, const int32_t* staged_map,
    const float* bias, uint32_t* hbm_mask, uint32_t* cold_mask,
    PredictEntryMirror* pentry
) {
    if (p.top_k == 8u) {
        route_token<8u>(p, t, slot_map, staged_map, bias, hbm_mask, cold_mask, pentry);
    } else {
        route_token<0u>(p, t, slot_map, staged_map, bias, hbm_mask, cold_mask, pentry);
    }
}

__device__ __forceinline__ void route_compact_publish_body(
    const RouteSplitParams& p, const int32_t* slot_map, const int32_t* staged_map,
    const uint32_t* hbm_mask, const uint32_t* cold_mask, const uint32_t* offload_state
) {
    uint32_t h_cnt = 0u;
    uint32_t c_cnt = 0u;
    const uint32_t num_words = (p.num_experts + 31u) >> 5;
    for (uint32_t w = 0u; w < num_words; ++w) {
        uint32_t hm = hbm_mask[w];
        while (hm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(hm)) - 1);
            hm &= hm - 1u;
            const int32_t e = static_cast<int32_t>((w << 5) | bit);
            if (h_cnt < p.max_active_hbm) {
                p.hbm_src_experts[h_cnt] = e;
                p.hbm_dst_slots[h_cnt++] = slot_map[e];
            }
        }
        uint32_t cm = cold_mask[w];
        while (cm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
            cm &= cm - 1u;
            const int32_t e = static_cast<int32_t>((w << 5) | bit);
            if (c_cnt < p.max_active_cold) {
                p.cold_src_experts[c_cnt] = e;
                const int32_t dst_slot = (p.staged_mask != nullptr && staged_map != nullptr)
                    ? (staged_map[e] - 1)
                    : ((p.selective_stage != 0u) ? static_cast<int32_t>(c_cnt) : e);
                p.cold_dst_slots[c_cnt++] = dst_slot;
            }
        }
    }
    *p.hbm_active_count = static_cast<int32_t>(h_cnt);
    *p.cold_active_count = static_cast<int32_t>(c_cnt);
    if (offload_state[0] != 0u) {
        PredictEntryMirror* entry = &p.queue_hdr->predict_ring[offload_state[1] & kPredictRingMask];
        entry->layer_idx = p.layer_idx;
        entry->num_routes = p.num_tokens * p.top_k;
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(&entry->seq), "r"(offload_state[1] + 1u) : "memory");
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void route_compact_publish(
    const RouteSplitParams& p, const int32_t* slot_map, const int32_t* staged_map,
    const uint32_t* hbm_mask, const uint32_t* cold_mask, const uint32_t* offload_state
) {
    route_compact_publish_body(p, slot_map, staged_map, hbm_mask, cold_mask, offload_state);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_glm_route_split_kernel(RouteSplitParams p) {
    __shared__ __align__(16) int32_t s_slot[kRouteMaxExperts];
    __shared__ __align__(16) int32_t s_staged[kRouteMaxExperts];
    __shared__ float s_bias[kRouteMaxExperts];
    __shared__ uint32_t s_hbm_mask[kRouteMaskWords], s_cold_mask[kRouteMaskWords], s_offload_state[2];
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) route_enter(p, s_offload_state);
    if (tid < kRouteMaskWords) {
        s_hbm_mask[tid] = 0u;
        s_cold_mask[tid] = 0u;
    }
    // Dekker entry precedes every thread's live-slot load.
    __syncthreads();
    route_snapshot(p, s_slot, p.staged_mask != nullptr ? s_staged : nullptr);
    for (uint32_t e = tid; e < p.num_experts; e += blockDim.x) s_bias[e] = p.correction_bias[e];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    PredictEntryMirror* entry = s_offload_state[0] != 0u
        ? &p.queue_hdr->predict_ring[s_offload_state[1] & kPredictRingMask] : nullptr;
    const int32_t* staged_ptr = p.staged_mask != nullptr ? s_staged : nullptr;
    for (uint32_t t = tid >> 5; t < p.num_tokens; t += 8u) {
        route_token(p, t, s_slot, staged_ptr, s_bias, s_hbm_mask, s_cold_mask, entry);
    }
    __syncthreads();
    if (tid == 0u) route_compact_publish(p, s_slot, staged_ptr, s_hbm_mask, s_cold_mask, s_offload_state);
}

// A normal stream launch waits for the router GEMM before starting this kernel.
__global__ void sm103_glm_route_enter_kernel(RouteSplitParams p, int32_t* scratch) {
    const uint32_t tid = threadIdx.x;
    auto* words = reinterpret_cast<uint32_t*>(scratch);
    if (tid == 0u) route_enter(p, words + kRouteScratchOffload);
    __syncthreads();
    route_snapshot(p, scratch, p.staged_mask != nullptr ? (scratch + kRouteScratchStaged) : nullptr);
    if (tid < 2u * kRouteMaskWords) words[kRouteScratchHbmMask + tid] = 0u;
    __syncthreads();
    if (tid == 0u) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

__global__ void sm103_glm_route_parallel_kernel(RouteSplitParams p, int32_t* scratch) {
    __shared__ __align__(16) int32_t s_slot[kRouteMaxExperts];
    __shared__ __align__(16) int32_t s_staged[kRouteMaxExperts];
    __shared__ float s_bias[kRouteMaxExperts];
    __shared__ uint32_t s_hbm_mask[kRouteMaskWords], s_cold_mask[kRouteMaskWords], s_offload_state[2];
    const uint32_t tid = threadIdx.x;
    auto* words = reinterpret_cast<uint32_t*>(scratch);
    for (uint32_t e = tid; e < kRouteMaxExperts; e += blockDim.x) {
        s_slot[e] = scratch[e];
        if (p.staged_mask != nullptr) s_staged[e] = scratch[kRouteScratchStaged + e];
        if (e < p.num_experts) s_bias[e] = p.correction_bias[e];
    }
    if (tid < 2u) s_offload_state[tid] = words[kRouteScratchOffload + tid];
    if (tid < kRouteMaskWords) {
        s_hbm_mask[tid] = 0u;
        s_cold_mask[tid] = 0u;
    }
    __syncthreads();
    PredictEntryMirror* entry = s_offload_state[0] != 0u
        ? &p.queue_hdr->predict_ring[s_offload_state[1] & kPredictRingMask] : nullptr;
    const int32_t* staged_ptr = p.staged_mask != nullptr ? s_staged : nullptr;
    const uint32_t t = blockIdx.x * 8u + (tid >> 5);
    if (t < p.num_tokens) route_token(p, t, s_slot, staged_ptr, s_bias, s_hbm_mask, s_cold_mask, entry);
    __syncthreads();
    if (tid < kRouteMaskWords) {
        if (s_hbm_mask[tid] != 0u) atomicOr(words + kRouteScratchHbmMask + tid, s_hbm_mask[tid]);
        if (s_cold_mask[tid] != 0u) atomicOr(words + kRouteScratchColdMask + tid, s_cold_mask[tid]);
    }
}

__global__ void sm103_glm_route_publish_kernel(RouteSplitParams p, const int32_t* scratch) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0u) {
        const auto* words = reinterpret_cast<const uint32_t*>(scratch);
        const int32_t* staged_ptr = p.staged_mask != nullptr ? (scratch + kRouteScratchStaged) : nullptr;
        route_compact_publish(
            p, scratch, staged_ptr,
            words + kRouteScratchHbmMask, words + kRouteScratchColdMask, words + kRouteScratchOffload
        );
    }
}

// -----------------------------------------------------------------------------
// 2a. Fused SM103 PDL BF16 Split-K Router + Dekker Snapshot (M <= 32, K=4608, E=384, top_k=8)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float router_redux_max_f32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    const uint32_t ord = u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    const uint32_t best_ord = __reduce_max_sync(0xffffffffu, ord);
    const uint32_t best_u = best_ord ^ ((best_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return __uint_as_float(best_u);
}

__device__ __forceinline__ void router_compare_swap_best_first(
    float& lhs_s, int& lhs_i, float& rhs_s, int& rhs_i
) {
    if (rhs_s > lhs_s || (rhs_s == lhs_s && rhs_i < lhs_i)) {
        const float ts = lhs_s; const int ti = lhs_i;
        lhs_s = rhs_s; lhs_i = rhs_i;
        rhs_s = ts; rhs_i = ti;
    }
}

__device__ __forceinline__ uint32_t router_sort4_best_first(
    float& s0, float& s1, float& s2, float& s3
) {
    int i0 = 0, i1 = 1, i2 = 2, i3 = 3;
    router_compare_swap_best_first(s0, i0, s1, i1);
    router_compare_swap_best_first(s2, i2, s3, i3);
    router_compare_swap_best_first(s0, i0, s2, i2);
    router_compare_swap_best_first(s1, i1, s3, i3);
    router_compare_swap_best_first(s1, i1, s2, i2);
    return static_cast<uint32_t>(i0 | (i1 << 2) | (i2 << 4) | (i3 << 6));
}

__device__ __forceinline__ void router_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void router_cp_async16(void* dst, const void* src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src) : "memory");
}

template <int E, int K, int N_TILE, int K_SPLIT, int M_MAX_TILE>
constexpr size_t inkling2_router_smem_bytes() {
    constexpr int K_STRIDE = 136;
    const size_t pipe = (4 * N_TILE * K_STRIDE + 4 * M_MAX_TILE * K_STRIDE) * sizeof(__nv_bfloat16);
    const size_t red = 8 * M_MAX_TILE * N_TILE * sizeof(float);
    return pipe > red ? pipe : red;
}

template <int E, int K, int N_TILE, int K_SPLIT, int M_MAX_TILE>
__global__ void __launch_bounds__(256, 2)
sm103_inkling2_router_gemm_enter_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ part_buf,
    RouteSplitParams p,
    int32_t* __restrict__ scratch
) {
    constexpr int N_TILES = E / N_TILE;
    constexpr int GEMM_BLOCKS = N_TILES * K_SPLIT;
    constexpr int N_SUB = N_TILE / 16;
    constexpr int K_PER_SPLIT = K / K_SPLIT;
    constexpr int NUM_STAGES = K_PER_SPLIT / 128;
    static_assert(NUM_STAGES == 4, "router GEMM expects K_PER_SPLIT == 512");
    constexpr int M_GROUPS = M_MAX_TILE / 8;
    constexpr int K_STRIDE = 136;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Dedicated CTA GEMM_BLOCKS executes Dekker route_enter + vectorized route_snapshot
    // in parallel with the 108 Split-K BF16 GEMM CTAs so snapshot latency is hidden.
    if (bid == GEMM_BLOCKS) {
        auto* words = reinterpret_cast<uint32_t*>(scratch);
        if (tid == 0) route_enter(p, words + kRouteScratchOffload);
        if (static_cast<uint32_t>(tid) < 2u * kRouteMaskWords) {
            words[kRouteScratchHbmMask + static_cast<uint32_t>(tid)] = 0u;
        }
        if (tid == 0) words[kRouteScratchDoneCount] = 0u;
        asm volatile("griddepcontrol.wait;" ::: "memory");
        __syncthreads();
        route_snapshot(p, scratch, p.staged_mask != nullptr ? (scratch + kRouteScratchStaged) : nullptr);
        if (tid == 0) {
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }

    const int M = static_cast<int>(p.num_tokens);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tile = bid % N_TILES;
    const int sk = bid / N_TILES;
    const int e_base = n_tile * N_TILE;
    const int k_base = sk * K_PER_SPLIT;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_w = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_x = s_w + 4 * N_TILE * K_STRIDE;

    auto issue_w_stage = [&](int st) {
        const int k_off = k_base + st * 128;
        #pragma unroll
        for (int idx = tid; idx < N_TILE * 16; idx += 256) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            router_cp_async16(
                s_w + (st * N_TILE + r) * K_STRIDE + c8 * 8,
                W + static_cast<size_t>(e_base + r) * K + k_off + c8 * 8
            );
        }
    };

    auto issue_x_stage = [&](int st) {
        const int k_off = k_base + st * 128;
        #pragma unroll
        for (int idx = tid; idx < M_MAX_TILE * 16; idx += 256) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            if (r < M) {
                router_cp_async16(
                    s_x + (st * M_MAX_TILE + r) * K_STRIDE + c8 * 8,
                    X + static_cast<size_t>(r) * K + k_off + c8 * 8
                );
            } else {
                *reinterpret_cast<uint4*>(s_x + (st * M_MAX_TILE + r) * K_STRIDE + c8 * 8) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto issue_stage = [&](int st) {
        issue_w_stage(st);
        issue_x_stage(st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Preload static weights for stage 0 before waiting on predecessor-produced X.
    issue_w_stage(0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    issue_x_stage(0);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    issue_stage(1);
    issue_stage(2);
    issue_stage(3);

    float acc[N_SUB][M_GROUPS][4];
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        #pragma unroll
        for (int mg = 0; mg < M_GROUPS; ++mg) {
            acc[ns][mg][0] = 0.0f;
            acc[ns][mg][1] = 0.0f;
            acc[ns][mg][2] = 0.0f;
            acc[ns][mg][3] = 0.0f;
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_k = warp * 16;

    auto consume_stage = [&](int st) {
        const __nv_bfloat16* x_base_s = s_x + st * M_MAX_TILE * K_STRIDE + warp_k;
        uint32_t b_frag[M_GROUPS][2];
        #pragma unroll
        for (int mg = 0; mg < M_GROUPS; ++mg) {
            const __nv_bfloat16* xm = x_base_s + (mg * 8 + group_id) * K_STRIDE;
            b_frag[mg][0] = *reinterpret_cast<const uint32_t*>(xm + tid_in_grp * 2);
            b_frag[mg][1] = *reinterpret_cast<const uint32_t*>(xm + tid_in_grp * 2 + 8);
        }
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const __nv_bfloat16* w_base_s = s_w + (st * N_TILE + ns * 16) * K_STRIDE + warp_k;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(w_base_s + group_id * K_STRIDE + tid_in_grp * 2);
            a[1] = *reinterpret_cast<const uint32_t*>(w_base_s + (group_id + 8) * K_STRIDE + tid_in_grp * 2);
            a[2] = *reinterpret_cast<const uint32_t*>(w_base_s + group_id * K_STRIDE + tid_in_grp * 2 + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(w_base_s + (group_id + 8) * K_STRIDE + tid_in_grp * 2 + 8);
            #pragma unroll
            for (int mg = 0; mg < M_GROUPS; ++mg) {
                router_mma_m16n8k16_bf16(acc[ns][mg], a, b_frag[mg]);
            }
        }
    };

    asm volatile("cp.async.wait_group 3;\n" ::: "memory");
    __syncthreads();
    consume_stage(0);
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncthreads();
    consume_stage(1);
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    consume_stage(2);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    consume_stage(3);

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(smem_raw);
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        #pragma unroll
        for (int mg = 0; mg < M_GROUPS; ++mg) {
            const int m0 = mg * 8 + tid_in_grp * 2;
            const int e0 = ns * 16 + group_id;
            s_red[(warp * M_MAX_TILE + m0) * N_TILE + e0] = acc[ns][mg][0];
            s_red[(warp * M_MAX_TILE + m0 + 1) * N_TILE + e0] = acc[ns][mg][1];
            s_red[(warp * M_MAX_TILE + m0) * N_TILE + e0 + 8] = acc[ns][mg][2];
            s_red[(warp * M_MAX_TILE + m0 + 1) * N_TILE + e0 + 8] = acc[ns][mg][3];
        }
    }
    __syncthreads();

    const int total_out = M * N_TILE;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int m = idx / N_TILE;
        const int el = idx % N_TILE;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += s_red[(w * M_MAX_TILE + m) * N_TILE + el];
        }
        part_buf[(static_cast<size_t>(sk) * M + m) * E + e_base + el] = sum;
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int E, int TOPK, int K_SPLIT>
__global__ void __launch_bounds__((E / 128) * 32, 4)
sm103_inkling2_router_topk_split_kernel(
    const float* __restrict__ part_buf,
    RouteSplitParams p,
    int32_t* __restrict__ scratch
) {
    constexpr int WAVES = E / 128;
    const uint32_t m = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ float s_u[E];
    __shared__ float s_cand_s[WAVES * TOPK];
    __shared__ int s_cand_e[WAVES * TOPK];

    const bool is_valid = (p.positions == nullptr) || (p.positions[m] >= 0);
    const uint32_t base = warp * 128u + lane * 4u;
    const float4 b_reg = *reinterpret_cast<const float4*>(p.correction_bias + base);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    auto* words = reinterpret_cast<uint32_t*>(scratch);
    const uint32_t offload_active = words[kRouteScratchOffload];
    const uint32_t offload_idx = words[kRouteScratchOffload + 1u];
    PredictEntryMirror* pentry = offload_active != 0u
        ? &p.queue_hdr->predict_ring[offload_idx & kPredictRingMask]
        : nullptr;
    const uint64_t out_off = static_cast<uint64_t>(m) * TOPK + lane;

    if (!is_valid) {
        if (warp != 0u) {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            return;
        }
        if (lane < TOPK) {
            p.hbm_ids[out_off] = static_cast<int32_t>(
                p.active_slot_map_out != nullptr ? p.num_experts : p.num_hbm_slots
            );
            p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
            p.hbm_weights[out_off] = 0.0f;
            p.cold_weights[out_off] = 0.0f;
            if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(-1);
        }
    } else {
        float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(
                part_buf + (static_cast<size_t>(s) * p.num_tokens + m) * E + base
            );
            acc4.x += pv.x;
            acc4.y += pv.y;
            acc4.z += pv.z;
            acc4.w += pv.w;
        }
        const float u0 = 1.0f / (1.0f + expf(-acc4.x));
        const float u1 = 1.0f / (1.0f + expf(-acc4.y));
        const float u2 = 1.0f / (1.0f + expf(-acc4.z));
        const float u3 = 1.0f / (1.0f + expf(-acc4.w));
        *reinterpret_cast<float4*>(s_u + base) = make_float4(u0, u1, u2, u3);

        float b0 = u0 + b_reg.x;
        float b1 = u1 + b_reg.y;
        float b2 = u2 + b_reg.z;
        float b3 = u3 + b_reg.w;
        const uint32_t perm = router_sort4_best_first(b0, b1, b2, b3);

        uint32_t cursor = 0u;
        float local_top_s = -INFINITY;
        int local_top_e = -1;
        #pragma unroll
        for (uint32_t k = 0u; k < TOPK; ++k) {
            const float cs = cursor == 4u ? -INFINITY :
                             (cursor & 2u ? (cursor & 1u ? b3 : b2) : (cursor & 1u ? b1 : b0));
            const int ce = static_cast<int>(base + ((perm >> (cursor * 2u)) & 3u));
            const float win_s = router_redux_max_f32(cs);
            const uint32_t tied = (cs == win_s) ? static_cast<uint32_t>(ce) : 0xffffffffu;
            const int win_e = static_cast<int>(__reduce_min_sync(0xffffffffu, tied));
            if (ce == win_e) ++cursor;
            if (lane == k) {
                local_top_s = win_s;
                local_top_e = win_e;
            }
        }

        if (lane < TOPK) {
            s_cand_s[warp * TOPK + lane] = local_top_s;
            s_cand_e[warp * TOPK + lane] = local_top_e;
        }
        __syncthreads();
        if (warp != 0u) {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            return;
        }

        int sel_expert = local_top_e;
        if constexpr (WAVES > 1) {
            constexpr int TOTAL_CAND = WAVES * TOPK;
            float my_s = (lane < TOTAL_CAND) ? s_cand_s[lane] : -INFINITY;
            int my_e = (lane < TOTAL_CAND) ? s_cand_e[lane] : -1;
            #pragma unroll
            for (uint32_t k = 0u; k < TOPK; ++k) {
                const float win_s = router_redux_max_f32(my_s);
                const uint32_t tied = (my_s == win_s && my_e >= 0) ? static_cast<uint32_t>(my_e) : 0xffffffffu;
                const int win_e = static_cast<int>(__reduce_min_sync(0xffffffffu, tied));
                if (my_e == win_e) {
                    my_s = -INFINITY;
                    my_e = -1;
                }
                if (lane == k) sel_expert = win_e;
            }
        } else {
            __syncwarp();
        }

        const bool valid_sel = (lane < TOPK && sel_expert >= 0 && sel_expert < E);
        const float sel_u = valid_sel ? s_u[sel_expert] : 0.0f;
        // Preserve sequential FP32 denominator reduction order matching route_token<8u>.
        float denom = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < TOPK; ++k) {
            denom += __shfl_sync(0xffffffffu, sel_u, k);
        }
        if (lane < TOPK) {
            if (!valid_sel) {
                p.hbm_ids[out_off] = static_cast<int32_t>(
                    p.active_slot_map_out != nullptr ? p.num_experts : p.num_hbm_slots
                );
                p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
                p.hbm_weights[out_off] = 0.0f;
                p.cold_weights[out_off] = 0.0f;
                if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(-1);
            } else {
                const float w = (sel_u / (denom + 1.0e-20f)) * p.scaling_factor;
                const uint32_t e = static_cast<uint32_t>(sel_expert);
                const int32_t slot = scratch[e];
                if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(e);
                if (p.active_slot_map_out != nullptr) {
                    p.hbm_ids[out_off] = static_cast<int32_t>(e);
                    p.hbm_weights[out_off] = w;
                    p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
                    p.cold_weights[out_off] = 0.0f;
                } else if (slot >= 0) {
                    p.hbm_ids[out_off] = slot;
                    p.hbm_weights[out_off] = w;
                    p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
                    p.cold_weights[out_off] = 0.0f;
                    atomicOr(words + kRouteScratchHbmMask + (e >> 5), 1u << (e & 31u));
                } else {
                    p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
                    p.hbm_weights[out_off] = 0.0f;
                    if (p.staged_mask != nullptr) {
                        const int32_t sm = scratch[kRouteScratchStaged + e];
                        if (sm > 0 && static_cast<uint32_t>(sm - 1) < p.num_cold_local_experts) {
                            p.cold_ids[out_off] = sm - 1;
                            p.cold_weights[out_off] = w;
                            atomicOr(words + kRouteScratchColdMask + (e >> 5), 1u << (e & 31u));
                        } else {
                            p.cold_ids[out_off] = static_cast<int32_t>(p.cold_skip_sentinel);
                            p.cold_weights[out_off] = 0.0f;
                        }
                    } else {
                        p.cold_ids[out_off] = (p.selective_stage != 0u)
                            ? (-static_cast<int32_t>(e) - 1)
                            : static_cast<int32_t>(e);
                        p.cold_weights[out_off] = w;
                        atomicOr(words + kRouteScratchColdMask + (e >> 5), 1u << (e & 31u));
                    }
                }
            }
        }
    }

    __syncwarp();
    if (lane == 0u) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        uint32_t arrived = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(arrived) : "l"(words + kRouteScratchDoneCount) : "memory");
        if (arrived + 1u == p.num_tokens) {
            const int32_t* staged_ptr = p.staged_mask != nullptr ? (scratch + kRouteScratchStaged) : nullptr;
            route_compact_publish_body(
                p, scratch, staged_ptr,
                words + kRouteScratchHbmMask, words + kRouteScratchColdMask, words + kRouteScratchOffload
            );
        }
    }
    __syncwarp();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// -----------------------------------------------------------------------------
// 2b. Pre-Attention Speculative Urgent Cold Prefetch (Decode/Verify M <= 16)
// -----------------------------------------------------------------------------
// Predicts top-k cold experts BEFORE MLA runs and publishes up to max_prefetch (1..4)
// cold expert IDs into queue_hdr->urgent_* via lock-free odd/even sequence stamping.
__global__ void sm103_pre_attn_urgent_prefetch_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ correction_bias,
    const int32_t* __restrict__ live_slot_map,
    MoverQueueHeaderMirror* __restrict__ queue_hdr,
    const int64_t* __restrict__ positions,
    uint32_t layer_idx,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t num_host_experts,
    uint32_t top_k,
    uint32_t max_prefetch
) {
    if (blockIdx.x != 0 || queue_hdr == nullptr || max_prefetch == 0u) return;
    __shared__ uint32_t s_active;
    __shared__ int32_t s_slot[kRouteMaxExperts];
    __shared__ float s_bias[kRouteMaxExperts];
    __shared__ uint32_t s_cold_score[kRouteMaxExperts];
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

    for (uint32_t e = tid; e < kRouteMaxExperts; e += blockDim.x) {
        s_cold_score[e] = 0u;
        if (e < num_host_experts) {
            int32_t slot = -1;
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(slot) : "l"(live_slot_map + e) : "memory");
            s_slot[e] = slot;
        } else {
            s_slot[e] = 0;
        }
        s_bias[e] = e < num_experts ? correction_bias[e] : 0.0f;
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    for (uint32_t t = tid >> 5; t < num_tokens; t += 8u) {
        if (positions != nullptr && positions[t] < 0) continue;
        float scores[16];
        float choices[16];
        uint32_t alive_mask = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t e = lane + i * 32u;
            scores[i] = 0.0f;
            choices[i] = 0.0f;
            if (e < num_experts) {
                const float x = router_logits[static_cast<uint64_t>(t) * num_experts + e];
                scores[i] = 1.0f / (1.0f + expf(-x));
                choices[i] = scores[i] + s_bias[e];
                alive_mask |= 1u << i;
            }
        }
        uint32_t my_top_id = 0u;
        float my_top_sc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float v = 0.0f;
            uint32_t idx = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t e = lane + i * 32u;
                if ((alive_mask & (1u << i)) != 0u &&
                    (idx == 0xFFFFFFFFu || choices[i] > v || (choices[i] == v && e < idx))) {
                    v = choices[i];
                    idx = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                if (oi != 0xFFFFFFFFu &&
                    (idx == 0xFFFFFFFFu || ov > v || (ov == v && oi < idx))) {
                    v = ov;
                    idx = oi;
                }
            }
            const uint32_t target_i = idx >> 5;
            float lane_sc = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                if (i == target_i) lane_sc = scores[i];
            }
            const float top_sc = __shfl_sync(0xFFFFFFFFu, lane_sc, idx & 31u);
            if (lane == (idx & 31u)) alive_mask &= ~(1u << (idx >> 5));
            if (lane == k) {
                my_top_id = idx;
                my_top_sc = top_sc;
            }
        }
        if (lane < top_k && my_top_id < num_host_experts && s_slot[my_top_id] < 0) {
            const uint32_t sc_q = static_cast<uint32_t>(fminf(fmaxf(my_top_sc, 0.0f), 1.0f) * 1023.0f);
            atomicAdd(&s_cold_score[my_top_id], 1024u + sc_q);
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
            // Atomically acquire exclusive writer ownership (even -> odd) so concurrent
            // pre-attention prefetch and side-stream shadow lookahead never interleave fields.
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
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                         :: "l"(&queue_hdr->urgent_layer), "r"(layer_idx) : "memory");
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                         :: "l"(&queue_hdr->urgent_count), "r"(cnt) : "memory");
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

// -----------------------------------------------------------------------------
// 3. Dekker Epoch-RCU Layer Exit & Vectorized BF16 2/3-Way Combine
// -----------------------------------------------------------------------------

__global__ void sm103_layer_exit_kernel(uint32_t* __restrict__ layer_epoch) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        [[maybe_unused]] uint32_t old_ep = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(layer_epoch) : "memory");
        // Non-PDL entry (ACQBULK=0) guarantees prior HBM MoE CTAs retire before epoch flips;
        // PREEXIT allows dependent norm/combine kernels to overlap exit retirement.
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

__global__ void sm103_add2_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t numel_vec8
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel_vec8) return;
    const uint4 va = reinterpret_cast<const uint4*>(a)[idx];
    const uint4 vb = reinterpret_cast<const uint4*>(b)[idx];
    uint4 vo;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a2[i]);
        const float2 fb = __bfloat1622float2(b2[i]);
        o2[i] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    }
    reinterpret_cast<uint4*>(out)[idx] = vo;
}

__global__ void sm103_add3_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int64_t numel_vec8
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (idx >= numel_vec8) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint4 va = reinterpret_cast<const uint4*>(a)[idx];
    const uint4 vb = reinterpret_cast<const uint4*>(b)[idx];
    const uint4 vc = reinterpret_cast<const uint4*>(c)[idx];
    uint4 vo;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
    const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a2[i]);
        const float2 fb = __bfloat1622float2(b2[i]);
        const float2 fc = __bfloat1622float2(c2[i]);
        // Match trtllm-gen + shared order: BF16(BF16(hbm + cold) + shared)
        const __nv_bfloat162 routed = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        const float2 fr = __bfloat1622float2(routed);
        o2[i] = __float22bfloat162_rn(make_float2(fr.x + fc.x, fr.y + fc.y));
    }
    reinterpret_cast<uint4*>(out)[idx] = vo;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_accum_cold_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ cold_out,
    const int32_t* __restrict__ cold_active_count,
    int64_t vec8
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (*cold_active_count <= 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec8) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint4 va = reinterpret_cast<const uint4*>(out)[idx];
    const uint4 vb = reinterpret_cast<const uint4*>(cold_out)[idx];
    uint4 vo;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a2[i]);
        const float2 fb = __bfloat1622float2(b2[i]);
        o2[i] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    }
    reinterpret_cast<uint4*>(out)[idx] = vo;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_selective_cold_prepare_kernel(
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_experts,
    int32_t* __restrict__ dst_slots,
    int32_t* __restrict__ cold_ids,
    float* __restrict__ cold_weights,
    const float* __restrict__ layer_cold_o1,
    const float* __restrict__ layer_cold_o1g,
    const float* __restrict__ layer_cold_o2,
    float* __restrict__ out_cold_o1,
    float* __restrict__ out_cold_o1g,
    float* __restrict__ out_cold_o2,
    int32_t* __restrict__ active_slot_map_out,
    uint32_t num_host_experts,
    uint32_t cold_local_experts,
    uint32_t max_active_cold,
    uint64_t num_routes
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t raw_cnt = *active_count_ptr;
    if (raw_cnt <= 0) {
        if (active_slot_map_out != nullptr && blockIdx.x == 0u) {
            for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
                active_slot_map_out[e] = -1;
            }
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint32_t c_cnt = static_cast<uint32_t>(raw_cnt) <= max_active_cold
        ? static_cast<uint32_t>(raw_cnt)
        : max_active_cold;

    __shared__ int32_t s_compact[kRouteMaxExperts];
    for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
        s_compact[e] = -1;
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < c_cnt; i += blockDim.x) {
        const int32_t e = src_experts[i];
        const bool valid_e = (e >= 0 && static_cast<uint32_t>(e) < num_host_experts);
        if (valid_e) {
            s_compact[e] = static_cast<int32_t>(i);
        }
        if (blockIdx.x == 0u) {
            dst_slots[i] = valid_e ? static_cast<int32_t>(i) : -1;
            if (active_slot_map_out == nullptr && out_cold_o1 != nullptr) {
                if (valid_e) {
                    out_cold_o1[i] = layer_cold_o1[e];
                    out_cold_o1g[i] = layer_cold_o1g[e];
                    out_cold_o2[i] = layer_cold_o2[e];
                } else {
                    out_cold_o1[i] = 1.0f;
                    out_cold_o1g[i] = 1.0f;
                    out_cold_o2[i] = 1.0f;
                }
            }
        }
    }
    __syncthreads();

    if (active_slot_map_out != nullptr && blockIdx.x == 0u) {
        for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
            active_slot_map_out[e] = s_compact[e];
        }
    }

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < num_routes;
         idx += stride) {
        const int32_t raw_id = cold_ids[idx];
        if (raw_id < 0) {
            const uint32_t e = ~static_cast<uint32_t>(raw_id);
            if (active_slot_map_out != nullptr) {
                // Dual-tier inline-CSF mode preserves logical expert IDs and full route weights
                // so any overflow cold expert falls through to mapped host weights (slot = -1).
                if (e < num_host_experts) {
                    cold_ids[idx] = static_cast<int32_t>(e);
                } else {
                    cold_ids[idx] = static_cast<int32_t>(num_host_experts);
                    cold_weights[idx] = 0.0f;
                }
            } else {
                const int32_t mapped = (e < num_host_experts)
                    ? s_compact[e]
                    : -1;
                if (mapped >= 0) {
                    cold_ids[idx] = mapped;
                } else {
                    cold_ids[idx] = static_cast<int32_t>(cold_local_experts);
                    cold_weights[idx] = 0.0f;
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_prefill_predict_cold_set_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ correction_bias,
    const int32_t* __restrict__ live_slot_map,
    const int64_t* __restrict__ positions,
    int32_t* __restrict__ pred_count_out,
    int32_t* __restrict__ pred_src_experts,
    int32_t* __restrict__ pred_slot_map,
    uint32_t* __restrict__ pred_scratch,
    uint32_t num_rows,
    uint32_t num_experts,
    uint32_t num_host_experts,
    uint32_t top_k,
    uint32_t max_pred,
    uint32_t row_stride,
    uint32_t positions_len
) {
    const bool multi_cta = (pred_scratch != nullptr && gridDim.x > 1u);
    if (!multi_cta && blockIdx.x != 0u) return;
    __shared__ int32_t s_slot[kRouteMaxExperts];
    __shared__ float s_bias[kRouteMaxExperts];
    __shared__ uint32_t s_cold_mask[kRouteMaskWords];
    __shared__ uint32_t s_is_last;
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
        int32_t slot = -1;
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                     : "=r"(slot) : "l"(live_slot_map + e) : "memory");
        s_slot[e] = slot;
        s_bias[e] = correction_bias[e];
        if (!multi_cta && e < num_host_experts) pred_slot_map[e] = -1;
    }
    if (tid < kRouteMaskWords) s_cold_mask[tid] = 0u;
    if (tid == 0u) s_is_last = 0u;
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_start = multi_cta ? (blockIdx.x * 8u + warp) : warp;
    const uint32_t row_step = multi_cta ? (gridDim.x * 8u) : 8u;
    for (uint32_t s = row_start; s < num_rows; s += row_step) {
        const uint32_t orig_t = s * row_stride;
        if (positions != nullptr && orig_t < positions_len && positions[orig_t] < 0) {
            continue;
        }
        float choices[16];
        uint32_t alive_mask = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t e = lane + i * 32u;
            choices[i] = 0.0f;
            if (e < num_experts) {
                const float x = router_logits[static_cast<uint64_t>(s) * num_experts + e];
                choices[i] = (1.0f / (1.0f + expf(-x))) + s_bias[e];
                alive_mask |= 1u << i;
            }
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            float v = 0.0f;
            uint32_t idx = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t e = lane + i * 32u;
                if ((alive_mask & (1u << i)) != 0u &&
                    (idx == 0xFFFFFFFFu || choices[i] > v || (choices[i] == v && e < idx))) {
                    v = choices[i];
                    idx = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                if (oi != 0xFFFFFFFFu &&
                    (idx == 0xFFFFFFFFu || ov > v || (ov == v && oi < idx))) {
                    v = ov;
                    idx = oi;
                }
            }
            if (idx < num_experts) {
                if (lane == (idx & 31u)) alive_mask &= ~(1u << (idx >> 5));
                if (lane == 0u && idx < num_host_experts && s_slot[idx] < 0) {
                    atomicOr(s_cold_mask + (idx >> 5), 1u << (idx & 31u));
                }
            }
        }
    }
    __syncthreads();

    if (multi_cta) {
        if (tid < kRouteMaskWords) {
            const uint32_t wv = s_cold_mask[tid];
            if (wv != 0u) atomicOr(pred_scratch + tid, wv);
        }
        __syncthreads();
        if (tid == 0u) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            uint32_t arrived = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(arrived) : "l"(pred_scratch + kRouteMaskWords) : "memory");
            if (arrived + 1u == gridDim.x) {
                s_is_last = 1u;
            }
        }
        __syncthreads();
        if (s_is_last == 0u) return;
        for (uint32_t e = tid; e < num_host_experts; e += blockDim.x) {
            pred_slot_map[e] = -1;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cnt = 0u;
            const uint32_t num_words = (num_host_experts + 31u) >> 5;
            for (uint32_t w = 0u; w < kRouteMaskWords; ++w) {
                uint32_t cm = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(cm) : "l"(pred_scratch + w) : "memory");
                pred_scratch[w] = 0u;
                if (w < num_words) {
                    while (cm != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
                        cm &= cm - 1u;
                        const uint32_t e = (w << 5) | bit;
                        if (e < num_host_experts && cnt < max_pred) {
                            pred_src_experts[cnt] = static_cast<int32_t>(e);
                            pred_slot_map[e] = static_cast<int32_t>(cnt);
                            cnt += 1u;
                        }
                    }
                }
            }
            pred_scratch[kRouteMaskWords] = 0u;
            *pred_count_out = static_cast<int32_t>(cnt);
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        return;
    }

    if (tid == 0u) {
        uint32_t cnt = 0u;
        const uint32_t num_words = (num_host_experts + 31u) >> 5;
        for (uint32_t w = 0u; w < num_words; ++w) {
            uint32_t cm = s_cold_mask[w];
            while (cm != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
                cm &= cm - 1u;
                const uint32_t e = (w << 5) | bit;
                if (e < num_host_experts && cnt < max_pred) {
                    pred_src_experts[cnt] = static_cast<int32_t>(e);
                    pred_slot_map[e] = static_cast<int32_t>(cnt);
                    cnt += 1u;
                }
            }
        }
        *pred_count_out = static_cast<int32_t>(cnt);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

__global__ void sm103_prefill_delta_cold_prepare_kernel(
    const int32_t* __restrict__ pred_count_ptr,
    const int32_t* __restrict__ pred_slot_map,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_experts,
    int32_t* __restrict__ dst_slots,
    int32_t* __restrict__ delta_count_out,
    int32_t* __restrict__ delta_src_experts_out,
    int32_t* __restrict__ cold_ids,
    float* __restrict__ cold_weights,
    const float* __restrict__ layer_cold_o1,
    const float* __restrict__ layer_cold_o1g,
    const float* __restrict__ layer_cold_o2,
    float* __restrict__ out_cold_o1,
    float* __restrict__ out_cold_o1g,
    float* __restrict__ out_cold_o2,
    int32_t* __restrict__ delta_dst_offset_out,
    int32_t* __restrict__ active_slot_map_out,
    uint32_t num_host_experts,
    uint32_t cold_local_experts,
    uint32_t max_active_cold,
    uint64_t num_routes
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t raw_cnt = *active_count_ptr;
    if (raw_cnt <= 0) {
        if (blockIdx.x == 0u) {
            if (threadIdx.x == 0u) {
                *delta_count_out = 0;
                if (delta_dst_offset_out != nullptr) *delta_dst_offset_out = 0;
            }
            if (active_slot_map_out != nullptr) {
                for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
                    active_slot_map_out[e] = -1;
                }
            }
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const int32_t raw_pred = *pred_count_ptr;
    const uint32_t n_pred = (raw_pred > 0)
        ? (static_cast<uint32_t>(raw_pred) <= cold_local_experts ? static_cast<uint32_t>(raw_pred) : cold_local_experts)
        : 0u;
    const uint32_t c_cnt = static_cast<uint32_t>(raw_cnt) <= max_active_cold
        ? static_cast<uint32_t>(raw_cnt)
        : max_active_cold;

    __shared__ int32_t s_compact[kRouteMaxExperts];
    for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
        s_compact[e] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        // Count unpredicted misses first; if unused predictions occupy slots needed by actual misses
        // and delta_dst_offset_out is provided, reclaim slots starting at offset 0 (strict FIFO
        // executes the reclaimed request strictly after the earlier prediction request completes).
        uint32_t needed_delta = 0u;
        for (uint32_t i = 0u; i < c_cnt; ++i) {
            const int32_t e = src_experts[i];
            if (e >= 0 && static_cast<uint32_t>(e) < num_host_experts) {
                const int32_t ps = pred_slot_map[e];
                if (!(ps >= 0 && static_cast<uint32_t>(ps) < n_pred)) {
                    needed_delta += 1u;
                }
            }
        }
        const bool reclaim_preds = (delta_dst_offset_out != nullptr) && (n_pred + needed_delta > cold_local_experts);
        uint32_t d_cnt = 0u;
        for (uint32_t i = 0u; i < c_cnt; ++i) {
            const int32_t e = src_experts[i];
            int32_t slot = -1;
            if (e >= 0 && static_cast<uint32_t>(e) < num_host_experts) {
                if (reclaim_preds) {
                    if (d_cnt < cold_local_experts) {
                        slot = static_cast<int32_t>(d_cnt);
                        if (blockIdx.x == 0u) {
                            delta_src_experts_out[d_cnt] = e;
                        }
                        d_cnt += 1u;
                    }
                } else {
                    const int32_t ps = pred_slot_map[e];
                    if (ps >= 0 && static_cast<uint32_t>(ps) < n_pred) {
                        slot = ps;
                    } else if (n_pred + d_cnt < cold_local_experts) {
                        slot = static_cast<int32_t>(n_pred + d_cnt);
                        if (blockIdx.x == 0u) {
                            delta_src_experts_out[d_cnt] = e;
                        }
                        d_cnt += 1u;
                    }
                }
                s_compact[e] = slot;
            }
            if (blockIdx.x == 0u) {
                dst_slots[i] = slot;
                if (slot >= 0 && active_slot_map_out == nullptr && out_cold_o1 != nullptr) {
                    out_cold_o1[slot] = layer_cold_o1[e];
                    out_cold_o1g[slot] = layer_cold_o1g[e];
                    out_cold_o2[slot] = layer_cold_o2[e];
                }
            }
        }
        if (blockIdx.x == 0u) {
            *delta_count_out = static_cast<int32_t>(d_cnt);
            if (delta_dst_offset_out != nullptr) {
                *delta_dst_offset_out = reclaim_preds ? 0 : static_cast<int32_t>(n_pred);
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }
    }
    __syncthreads();

    if (active_slot_map_out != nullptr && blockIdx.x == 0u) {
        for (uint32_t e = threadIdx.x; e < num_host_experts; e += blockDim.x) {
            active_slot_map_out[e] = s_compact[e];
        }
    }

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < num_routes;
         idx += stride) {
        const int32_t raw_id = cold_ids[idx];
        if (raw_id < 0) {
            const uint32_t e = ~static_cast<uint32_t>(raw_id);
            if (active_slot_map_out != nullptr) {
                // Dual-tier inline-CSF mode preserves logical expert IDs and full route weights
                // so any overflow cold expert executes from mapped host weights (slot = -1).
                if (e < num_host_experts) {
                    cold_ids[idx] = static_cast<int32_t>(e);
                } else {
                    cold_ids[idx] = static_cast<int32_t>(num_host_experts);
                    cold_weights[idx] = 0.0f;
                }
            } else {
                const int32_t mapped = (e < num_host_experts) ? s_compact[e] : -1;
                if (mapped >= 0) {
                    cold_ids[idx] = mapped;
                } else {
                    cold_ids[idx] = static_cast<int32_t>(cold_local_experts);
                    cold_weights[idx] = 0.0f;
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_selective_cold_fallback_copy_kernel(
    const uint32_t* __restrict__ req_seq_ptr,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_experts,
    const int32_t* __restrict__ dst_offset_ptr,
    const uint8_t* __restrict__ src_w13,
    const uint8_t* __restrict__ src_w2,
    const uint8_t* __restrict__ src_csf,
    uint8_t* __restrict__ dst_w13,
    uint8_t* __restrict__ dst_w2,
    uint8_t* __restrict__ dst_csf,
    uint64_t w13_row_bytes,
    uint64_t w2_row_bytes,
    uint64_t csf_row_bytes,
    uint32_t num_host_experts,
    uint32_t max_list_rows,
    uint32_t max_dst_rows
) {
    if (*req_seq_ptr != 0u) return;
    const int32_t raw_cnt = *active_count_ptr;
    const int32_t raw_off = (dst_offset_ptr != nullptr) ? *dst_offset_ptr : 0;
    const uint32_t off = (raw_off > 0) ? static_cast<uint32_t>(raw_off) : 0u;
    if (raw_cnt <= 0 || off >= max_dst_rows) return;
    const uint32_t rem_rows = max_dst_rows - off;
    const uint32_t list_cap = rem_rows < max_list_rows ? rem_rows : max_list_rows;
    const uint32_t c_cnt = static_cast<uint32_t>(raw_cnt) <= list_cap
        ? static_cast<uint32_t>(raw_cnt)
        : list_cap;
    const uint32_t r = blockIdx.x;
    if (r >= c_cnt) return;
    const int32_t src_e = src_experts[r];
    if (src_e < 0 || static_cast<uint32_t>(src_e) >= num_host_experts) return;
    const uint64_t dst_r = static_cast<uint64_t>(off + r);

    const auto copy_vec16 = [](const uint8_t* src, uint8_t* dst, uint64_t nbytes) {
        const uint64_t vec16 = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = threadIdx.x; i < vec16; i += blockDim.x) {
            d4[i] = s4[i];
        }
    };
    copy_vec16(
        src_w13 + static_cast<uint64_t>(src_e) * w13_row_bytes,
        dst_w13 + dst_r * w13_row_bytes,
        w13_row_bytes
    );
    copy_vec16(
        src_w2 + static_cast<uint64_t>(src_e) * w2_row_bytes,
        dst_w2 + dst_r * w2_row_bytes,
        w2_row_bytes
    );
    copy_vec16(
        src_csf + static_cast<uint64_t>(src_e) * csf_row_bytes,
        dst_csf + dst_r * csf_row_bytes,
        csf_row_bytes
    );
}

__global__ void sm103_scatter_active_alphas_kernel(
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ src_experts,
    const int32_t* __restrict__ dst_slots,
    const float* __restrict__ all_w13_alpha,
    const float* __restrict__ all_w2_alpha,
    float* __restrict__ hbm_w13_alpha,
    float* __restrict__ hbm_w2_alpha,
    const float* __restrict__ all_norm_const,
    float* __restrict__ hbm_norm_const,
    uint32_t num_experts,
    uint32_t num_hbm_slots,
    uint32_t max_active_hbm
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int32_t raw_cnt = *active_count_ptr;
    const uint32_t cnt = (raw_cnt > 0)
        ? (static_cast<uint32_t>(raw_cnt) <= max_active_hbm ? static_cast<uint32_t>(raw_cnt) : max_active_hbm)
        : 0u;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        const int32_t e = src_experts[i];
        const int32_t s = dst_slots[i];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts &&
            s >= 0 && static_cast<uint32_t>(s) < num_hbm_slots) {
            hbm_w13_alpha[s] = all_w13_alpha[e];
            hbm_w2_alpha[s] = all_w2_alpha[e];
            if (all_norm_const != nullptr && hbm_norm_const != nullptr) {
                hbm_norm_const[s] = all_norm_const[e];
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// -----------------------------------------------------------------------------
// Host Launch Wrappers
// -----------------------------------------------------------------------------

static inline cudaLaunchConfig_t make_pdl_launch_config(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    cudaLaunchAttribute& attr
) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return config;
}

static inline uint64_t align16_u64(uint64_t v) { return (v + 15ull) & ~15ull; }

static CsfPlaneDesc make_csf_desc(
    torch::Tensor storage,
    torch::Tensor output,
    int rows,
    int columns,
    int num_experts,
    uint64_t values_byte_offset
) {
    CsfPlaneDesc d{};
    d.storage = storage.data_ptr<uint8_t>();
    d.output = reinterpret_cast<uint8_t*>(output.data_ptr());
    d.rows = static_cast<uint32_t>(rows);
    d.columns = static_cast<uint32_t>(columns);
    const uint32_t col_groups = d.columns >> 2;
    d.groups = (d.rows >> 7) * col_groups;
    d.pages = (d.groups + 31u) >> 5;
    d.prefixes = d.groups + d.pages;
    d.tasks = (d.groups + kCsfGroupsPerCta - 1u) / kCsfGroupsPerCta;
    d.code_bytes = (static_cast<uint64_t>(d.rows) * static_cast<uint64_t>(d.columns)) >> 1;
    const uint64_t E = static_cast<uint64_t>(num_experts);
    d.off_bases = 1024ull;
    d.off_codes = align16_u64(d.off_bases + E * d.rows);
    d.off_page_bases = align16_u64(d.off_codes + E * d.code_bytes);
    d.off_offsets = align16_u64(d.off_page_bases + E * d.pages * 4ull);
    d.off_rec_pos = align16_u64(d.off_offsets + E * d.prefixes * 2ull);
    d.off_rec_val = values_byte_offset;
    return d;
}

void launch_expand_nvfp4_csf_pair(
    torch::Tensor storage13,
    torch::Tensor out13,
    int rows13,
    int cols13,
    uint64_t val_off13,
    torch::Tensor storage2,
    torch::Tensor out2,
    int rows2,
    int cols2,
    uint64_t val_off2,
    int num_experts,
    torch::Tensor active_count,
    torch::Tensor src_experts,
    torch::Tensor dst_slots,
    int max_active,
    bool expand_all
) {
    TORCH_CHECK(storage13.is_cuda() && storage13.scalar_type() == torch::kByte && storage13.is_contiguous());
    TORCH_CHECK(storage2.is_cuda() && storage2.scalar_type() == torch::kByte && storage2.is_contiguous());
    TORCH_CHECK(out13.is_cuda() && out13.is_contiguous());
    TORCH_CHECK(out2.is_cuda() && out2.is_contiguous());
    TORCH_CHECK(rows13 % 128 == 0 && cols13 % 4 == 0 && rows2 % 128 == 0 && cols2 % 4 == 0);
    TORCH_CHECK(max_active > 0);
    const c10::cuda::CUDAGuard guard(storage13.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    CsfPlaneDesc d13 = make_csf_desc(storage13, out13, rows13, cols13, num_experts, val_off13);
    CsfPlaneDesc d2  = make_csf_desc(storage2, out2, rows2, cols2, num_experts, val_off2);
    const uint32_t total_tasks = d13.tasks + d2.tasks;
    const uint32_t count_cap = expand_all
        ? static_cast<uint32_t>(std::min(max_active, num_experts))
        : static_cast<uint32_t>(max_active);
    const dim3 grid(count_cap * total_tasks, 1u, 1u);
    const dim3 block(256u, 1u, 1u);

    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(grid, block, 0u, stream, attr);
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_expand_nvfp4_csf_pair_kernel,
        d13, d2,
        expand_all ? nullptr : active_count.data_ptr<int32_t>(),
        expand_all ? nullptr : src_experts.data_ptr<int32_t>(),
        expand_all ? nullptr : dst_slots.data_ptr<int32_t>(),
        static_cast<int32_t>(count_cap),
        expand_all
    );
    TORCH_CHECK(err == cudaSuccess, "launch_expand_nvfp4_csf_pair failed: ", cudaGetErrorString(err));
}

void launch_expand_nvfp4_csf_rows(
    torch::Tensor csf_rows,
    int64_t csf_row_stride,
    torch::Tensor out13,
    int rows13,
    int cols13,
    torch::Tensor out2,
    int rows2,
    int cols2,
    torch::Tensor active_count,
    c10::optional<torch::Tensor> src_rows,
    c10::optional<torch::Tensor> dst_slots,
    int max_active,
    bool expand_all,
    c10::optional<torch::Tensor> slot_offset = c10::nullopt
) {
    TORCH_CHECK(csf_rows.is_cuda() && csf_rows.scalar_type() == torch::kByte && csf_rows.is_contiguous());
    TORCH_CHECK(csf_row_stride > 0 && (csf_row_stride % 16) == 0);
    TORCH_CHECK(out13.is_cuda() && out13.is_contiguous());
    TORCH_CHECK(out2.is_cuda() && out2.is_contiguous());
    TORCH_CHECK(rows13 % 128 == 0 && cols13 % 4 == 0 && rows2 % 128 == 0 && cols2 % 4 == 0);
    TORCH_CHECK(max_active > 0);
    if (slot_offset.has_value()) {
        TORCH_CHECK(slot_offset->is_cuda() && slot_offset->device() == csf_rows.device() &&
                    slot_offset->scalar_type() == torch::kInt && slot_offset->is_contiguous() &&
                    slot_offset->numel() >= 1);
    }
    const c10::cuda::CUDAGuard guard(csf_rows.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    CsfPlaneDesc d13 = make_csf_desc(csf_rows, out13, rows13, cols13, 1, 0ull);
    CsfPlaneDesc d2  = make_csf_desc(csf_rows, out2, rows2, cols2, 1, 0ull);
    const uint32_t total_tasks = d13.tasks + d2.tasks;
    const uint32_t count_cap = static_cast<uint32_t>(max_active);
    const uint32_t max_work = count_cap * total_tasks;
    const uint32_t cta_cap = (!expand_all && count_cap <= 64u) ? 64u : 144u;
    const dim3 grid(max_work < cta_cap ? max_work : cta_cap, 1u, 1u);
    const dim3 block(256u, 1u, 1u);

    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(grid, block, 0u, stream, attr);
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_expand_nvfp4_csf_rows_kernel,
        csf_rows.data_ptr<uint8_t>(),
        static_cast<uint64_t>(csf_row_stride),
        d13, d2,
        expand_all ? nullptr : active_count.data_ptr<int32_t>(),
        (expand_all || !src_rows.has_value()) ? nullptr : src_rows->data_ptr<int32_t>(),
        (expand_all || !dst_slots.has_value()) ? nullptr : dst_slots->data_ptr<int32_t>(),
        (expand_all || !slot_offset.has_value()) ? nullptr : slot_offset->data_ptr<int32_t>(),
        static_cast<int32_t>(count_cap),
        expand_all
    );
    TORCH_CHECK(err == cudaSuccess, "launch_expand_nvfp4_csf_rows failed: ", cudaGetErrorString(err));
}

void launch_pre_attn_urgent_prefetch(
    torch::Tensor router_logits,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    torch::Tensor queue_header,
    int layer_idx,
    int num_host_experts,
    int top_k,
    int max_prefetch,
    c10::optional<torch::Tensor> positions = c10::nullopt
) {
    TORCH_CHECK(router_logits.is_cuda() && router_logits.scalar_type() == torch::kFloat && router_logits.is_contiguous());
    TORCH_CHECK(correction_bias.is_cuda() && correction_bias.scalar_type() == torch::kFloat && correction_bias.is_contiguous());
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous() &&
                queue_header.nbytes() >= sizeof(MoverQueueHeaderMirror) &&
                reinterpret_cast<uintptr_t>(queue_header.data_ptr()) % 64 == 0);
    const uint32_t M = static_cast<uint32_t>(router_logits.size(0));
    const uint32_t E = static_cast<uint32_t>(router_logits.size(1));
    TORCH_CHECK(E >= 1u && E <= kRouteMaxExperts && top_k >= 1 && top_k <= 16 && top_k <= static_cast<int>(E));
    TORCH_CHECK(num_host_experts >= 1 && num_host_experts <= static_cast<int>(E));
    TORCH_CHECK(correction_bias.numel() == E && live_slot_map.numel() >= num_host_experts);
    if (positions.has_value()) {
        TORCH_CHECK(positions->is_cuda() && positions->scalar_type() == torch::kLong &&
                    positions->is_contiguous() && positions->numel() == M);
    }
    const c10::cuda::CUDAGuard guard(router_logits.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_pre_attn_urgent_prefetch_kernel<<<1, 256, 0, stream>>>(
        router_logits.data_ptr<float>(),
        correction_bias.data_ptr<float>(),
        live_slot_map.data_ptr<int32_t>(),
        reinterpret_cast<MoverQueueHeaderMirror*>(queue_header.data_ptr()),
        positions.has_value() ? positions->data_ptr<int64_t>() : nullptr,
        static_cast<uint32_t>(layer_idx),
        M,
        E,
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(std::max(0, std::min(max_prefetch, 4)))
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static RouteSplitParams build_route_split_params(
    const c10::Device& dev,
    uint32_t M,
    uint32_t E,
    const float* router_logits_ptr,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    c10::optional<torch::Tensor> scalars_hbm,
    c10::optional<torch::Tensor> hbm_o1,
    c10::optional<torch::Tensor> hbm_o1g,
    c10::optional<torch::Tensor> hbm_o2,
    c10::optional<torch::Tensor> layer_epoch,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_experts,
    torch::Tensor hbm_dst_slots,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_dst_slots,
    c10::optional<torch::Tensor> queue_header,
    int layer_idx,
    int num_hbm_slots,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> route_scratch,
    bool require_scratch,
    int64_t min_scratch,
    int num_host_experts,
    c10::optional<torch::Tensor> staged_mask,
    c10::optional<torch::Tensor> scalars_cold,
    c10::optional<torch::Tensor> cold_o1,
    c10::optional<torch::Tensor> cold_o1g,
    c10::optional<torch::Tensor> cold_o2,
    int num_cold_local_experts,
    bool selective_stage,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt,
    int cold_skip_sentinel = -1
) {
    if (selective_stage) {
        TORCH_CHECK(!staged_mask.has_value(), "selective_stage requires staged_mask to be None");
    }
    TORCH_CHECK(correction_bias.is_cuda() && correction_bias.scalar_type() == torch::kFloat && correction_bias.is_contiguous());
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    const uint32_t host_E = num_host_experts < 0 ? E : static_cast<uint32_t>(num_host_experts);
    const uint32_t cold_local_E = num_cold_local_experts < 0 ? host_E : static_cast<uint32_t>(num_cold_local_experts);
    const uint32_t skip_sentinel = cold_skip_sentinel < 0 ? cold_local_E : static_cast<uint32_t>(cold_skip_sentinel);
    TORCH_CHECK(E >= 1u && E <= kRouteMaxExperts && top_k >= 1 && top_k <= 16 && static_cast<uint32_t>(top_k) <= E,
                "routing requires 1 <= top_k <= min(16, E) and E <= 512");
    TORCH_CHECK(host_E >= 1u && host_E <= E, "num_host_experts must be in [1, E]");
    TORCH_CHECK(cold_local_E >= 1u && cold_local_E <= E, "num_cold_local_experts must be in [1, E]");
    TORCH_CHECK(skip_sentinel >= 1u && skip_sentinel <= E, "cold_skip_sentinel must be in [1, E]");
    TORCH_CHECK(num_hbm_slots >= 0 && static_cast<uint32_t>(num_hbm_slots) <= 65535u,
                "num_hbm_slots must be in [0, 65535]");
    TORCH_CHECK(correction_bias.numel() == E && live_slot_map.numel() == E &&
                correction_bias.device() == dev && live_slot_map.device() == dev,
                "correction_bias and live_slot_map must contain E elements on the router device");
    if (positions.has_value()) {
        TORCH_CHECK(positions->is_cuda() && positions->device() == dev &&
                    positions->scalar_type() == torch::kLong && positions->is_contiguous() &&
                    positions->dim() == 1 && positions->numel() == M,
                    "positions must be a contiguous CUDA int64 tensor of shape [M] on the router device");
    }
    if (require_scratch) {
        TORCH_CHECK(route_scratch.has_value(), "route_scratch is required for multi-block routing");
        TORCH_CHECK(route_scratch->is_cuda() && route_scratch->device() == dev &&
                    route_scratch->scalar_type() == torch::kInt && route_scratch->is_contiguous() &&
                    route_scratch->numel() >= min_scratch,
                    "route_scratch must be contiguous CUDA int32 storage with required capacity on the router device");
    }
    const auto check_output = [&](const torch::Tensor& tensor, torch::ScalarType dtype,
                                  int64_t count, const char* name) {
        TORCH_CHECK(tensor.device() == dev && tensor.scalar_type() == dtype &&
                    tensor.is_contiguous() && tensor.numel() >= count,
                    name, " must be contiguous storage on the router device with the required dtype and capacity");
    };
    const int64_t routes = static_cast<int64_t>(M) * top_k;
    check_output(hbm_ids, torch::kInt, routes, "hbm_ids");
    check_output(cold_ids, torch::kInt, routes, "cold_ids");
    check_output(hbm_weights, torch::kFloat, routes, "hbm_weights");
    check_output(cold_weights, torch::kFloat, routes, "cold_weights");
    check_output(hbm_active_count, torch::kInt, 1, "hbm_active_count");
    check_output(cold_active_count, torch::kInt, 1, "cold_active_count");
    check_output(hbm_src_experts, torch::kInt, std::min<int64_t>(routes, std::min<int64_t>(E, num_hbm_slots)), "hbm_src_experts");
    check_output(cold_src_experts, torch::kInt, std::min<int64_t>(routes, cold_local_E), "cold_src_experts");
    check_output(hbm_dst_slots, torch::kInt, hbm_src_experts.numel(), "hbm_dst_slots");
    check_output(cold_dst_slots, torch::kInt, cold_src_experts.numel(), "cold_dst_slots");
    const uint32_t max_active_hbm = static_cast<uint32_t>(hbm_src_experts.numel());
    const uint32_t max_active_cold = static_cast<uint32_t>(cold_src_experts.numel());
    if (scalars_hbm.has_value()) {
        TORCH_CHECK(hbm_o1.has_value() && hbm_o1g.has_value() && hbm_o2.has_value(),
                    "scalars_hbm requires all three HBM scalar outputs");
        check_output(*scalars_hbm, torch::kFloat, num_hbm_slots * 4, "scalars_hbm");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(scalars_hbm->data_ptr()) % 16 == 0,
                    "scalars_hbm must be 16-byte aligned");
        check_output(*hbm_o1, torch::kFloat, num_hbm_slots, "hbm_o1");
        check_output(*hbm_o1g, torch::kFloat, num_hbm_slots, "hbm_o1g");
        check_output(*hbm_o2, torch::kFloat, num_hbm_slots, "hbm_o2");
    }
    if (staged_mask.has_value()) {
        check_output(*staged_mask, torch::kInt, host_E, "staged_mask");
    }
    if (scalars_cold.has_value()) {
        TORCH_CHECK(cold_o1.has_value() && cold_o1g.has_value() && cold_o2.has_value(),
                    "scalars_cold requires all three cold scalar outputs");
        check_output(*scalars_cold, torch::kFloat, cold_local_E * 4, "scalars_cold");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(scalars_cold->data_ptr()) % 16 == 0,
                    "scalars_cold must be 16-byte aligned");
        check_output(*cold_o1, torch::kFloat, cold_local_E, "cold_o1");
        check_output(*cold_o1g, torch::kFloat, cold_local_E, "cold_o1g");
        check_output(*cold_o2, torch::kFloat, cold_local_E, "cold_o2");
    }
    if (layer_epoch.has_value()) {
        TORCH_CHECK(layer_epoch->device() == dev && layer_epoch->is_contiguous() &&
                    layer_epoch->numel() == 1 &&
                    (layer_epoch->scalar_type() == torch::kInt || layer_epoch->scalar_type() == torch::kUInt32),
                    "layer_epoch must be one contiguous int32 or uint32 element on the router device");
    }
    if (queue_header.has_value()) {
        TORCH_CHECK(queue_header->device() == dev && queue_header->is_contiguous() &&
                    queue_header->nbytes() >= sizeof(MoverQueueHeaderMirror) &&
                    reinterpret_cast<uintptr_t>(queue_header->data_ptr()) % 64 == 0,
                    "queue_header must hold a 64-byte-aligned mover queue header on the router device");
    }
    if (active_slot_map_out.has_value()) {
        check_output(*active_slot_map_out, torch::kInt, E, "active_slot_map_out");
    }

    return RouteSplitParams{
        router_logits_ptr,
        correction_bias.data_ptr<float>(),
        live_slot_map.data_ptr<int32_t>(),
        scalars_hbm.has_value() ? scalars_hbm->data_ptr<float>() : nullptr,
        hbm_o1.has_value()  ? hbm_o1->data_ptr<float>()  : nullptr,
        hbm_o1g.has_value() ? hbm_o1g->data_ptr<float>() : nullptr,
        hbm_o2.has_value()  ? hbm_o2->data_ptr<float>()  : nullptr,
        staged_mask.has_value() ? staged_mask->data_ptr<int32_t>() : nullptr,
        scalars_cold.has_value() ? scalars_cold->data_ptr<float>() : nullptr,
        cold_o1.has_value()  ? cold_o1->data_ptr<float>()  : nullptr,
        cold_o1g.has_value() ? cold_o1g->data_ptr<float>() : nullptr,
        cold_o2.has_value()  ? cold_o2->data_ptr<float>()  : nullptr,
        layer_epoch.has_value() ? reinterpret_cast<uint32_t*>(layer_epoch->data_ptr()) : nullptr,
        hbm_ids.data_ptr<int32_t>(),
        hbm_weights.data_ptr<float>(),
        cold_ids.data_ptr<int32_t>(),
        cold_weights.data_ptr<float>(),
        hbm_active_count.data_ptr<int32_t>(),
        hbm_src_experts.data_ptr<int32_t>(),
        hbm_dst_slots.data_ptr<int32_t>(),
        cold_active_count.data_ptr<int32_t>(),
        cold_src_experts.data_ptr<int32_t>(),
        cold_dst_slots.data_ptr<int32_t>(),
        queue_header.has_value() ? reinterpret_cast<MoverQueueHeaderMirror*>(queue_header->data_ptr()) : nullptr,
        positions.has_value() ? positions->data_ptr<int64_t>() : nullptr,
        static_cast<uint32_t>(layer_idx),
        M,
        E,
        host_E,
        cold_local_E,
        static_cast<uint32_t>(num_hbm_slots),
        static_cast<uint32_t>(top_k),
        static_cast<float>(scaling_factor),
        max_active_hbm,
        max_active_cold,
        selective_stage ? 1u : 0u,
        active_slot_map_out.has_value() ? active_slot_map_out->data_ptr<int32_t>() : nullptr,
        skip_sentinel
    };
}

void launch_glm_route_split(
    torch::Tensor router_logits,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    c10::optional<torch::Tensor> scalars_hbm,
    c10::optional<torch::Tensor> hbm_o1,
    c10::optional<torch::Tensor> hbm_o1g,
    c10::optional<torch::Tensor> hbm_o2,
    c10::optional<torch::Tensor> layer_epoch,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_experts,
    torch::Tensor hbm_dst_slots,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_dst_slots,
    c10::optional<torch::Tensor> queue_header,
    int layer_idx,
    int num_hbm_slots,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    c10::optional<torch::Tensor> route_scratch = c10::nullopt,
    int num_host_experts = -1,
    c10::optional<torch::Tensor> staged_mask = c10::nullopt,
    c10::optional<torch::Tensor> scalars_cold = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1 = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1g = c10::nullopt,
    c10::optional<torch::Tensor> cold_o2 = c10::nullopt,
    int num_cold_local_experts = -1,
    bool selective_stage = false,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt,
    int cold_skip_sentinel = -1
) {
    TORCH_CHECK(router_logits.is_cuda() && router_logits.scalar_type() == torch::kFloat && router_logits.is_contiguous());
    TORCH_CHECK(router_logits.dim() == 2 && router_logits.size(0) >= 1 &&
                router_logits.size(0) <= UINT32_MAX, "router_logits must have shape [M, E] with 1 <= M <= UINT32_MAX");
    const uint32_t M = static_cast<uint32_t>(router_logits.size(0));
    const uint32_t E = static_cast<uint32_t>(router_logits.size(1));
    const int64_t min_scratch = staged_mask.has_value() ? 1058 : 546;
    RouteSplitParams params = build_route_split_params(
        router_logits.device(), M, E, router_logits.data_ptr<float>(),
        correction_bias, live_slot_map, scalars_hbm, hbm_o1, hbm_o1g, hbm_o2, layer_epoch,
        hbm_ids, hbm_weights, cold_ids, cold_weights,
        hbm_active_count, hbm_src_experts, hbm_dst_slots,
        cold_active_count, cold_src_experts, cold_dst_slots,
        queue_header, layer_idx, num_hbm_slots, top_k, scaling_factor,
        positions, route_scratch, M >= 32u, min_scratch,
        num_host_experts, staged_mask, scalars_cold, cold_o1, cold_o1g, cold_o2,
        num_cold_local_experts, selective_stage, active_slot_map_out, cold_skip_sentinel
    );
    const c10::cuda::CUDAGuard guard(router_logits.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, stream, attr);
    cudaError_t err;
    if (M < 32u) {
        err = cudaLaunchKernelEx(&config, sm103_glm_route_split_kernel, params);
    } else {
        int32_t* scratch = route_scratch->data_ptr<int32_t>();
        sm103_glm_route_enter_kernel<<<1, 256, 0, stream>>>(params, scratch);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        sm103_glm_route_parallel_kernel<<<(static_cast<uint64_t>(M) + 7u) / 8u, 256, 0, stream>>>(params, scratch);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        err = cudaLaunchKernelEx(&config, sm103_glm_route_publish_kernel, params, static_cast<const int32_t*>(scratch));
    }
    TORCH_CHECK(err == cudaSuccess, "launch_glm_route_split failed: ", cudaGetErrorString(err));
}

template <int M_MAX_TILE>
static void configure_inkling2_gemm_tile() {
    constexpr size_t smem = inkling2_router_smem_bytes<384, 4608, 32, 9, M_MAX_TILE>();
    if constexpr (smem > 48 * 1024) {
        cudaError_t err = cudaFuncSetAttribute(
            sm103_inkling2_router_gemm_enter_kernel<384, 4608, 32, 9, M_MAX_TILE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        TORCH_CHECK(err == cudaSuccess, "sm103 inkling2 router smem opt-in failed: ", cudaGetErrorString(err));
    }
}

void configure_inkling2_fused_router() {
    configure_inkling2_gemm_tile<8>();
    configure_inkling2_gemm_tile<16>();
    configure_inkling2_gemm_tile<32>();
}

template <int M_MAX_TILE>
static void launch_inkling2_fused_router_tile(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    float* part_buf_ptr,
    const RouteSplitParams& params,
    int32_t* scratch_ptr,
    cudaStream_t stream
) {
    constexpr int E = 384;
    constexpr int K = 4608;
    constexpr int TOPK = 8;
    constexpr int N_TILE = 32;
    constexpr int K_SPLIT = 9;
    constexpr size_t smem = inkling2_router_smem_bytes<E, K, N_TILE, K_SPLIT, M_MAX_TILE>();
    constexpr unsigned int grid1 = (E / N_TILE) * K_SPLIT + 1u;

    cudaLaunchAttribute attr1;
    cudaLaunchConfig_t cfg1 = make_pdl_launch_config(dim3(grid1, 1u, 1u), dim3(256u, 1u, 1u), smem, stream, attr1);
    cudaError_t e1 = cudaLaunchKernelEx(
        &cfg1,
        sm103_inkling2_router_gemm_enter_kernel<E, K, N_TILE, K_SPLIT, M_MAX_TILE>,
        x_ptr, w_ptr, part_buf_ptr, params, scratch_ptr
    );
    TORCH_CHECK(e1 == cudaSuccess, "launch_inkling2_bf16_router_split GEMM+enter failed: ", cudaGetErrorString(e1));

    cudaLaunchAttribute attr2;
    cudaLaunchConfig_t cfg2 = make_pdl_launch_config(
        dim3(params.num_tokens, 1u, 1u),
        dim3(static_cast<unsigned int>((E / 128) * 32), 1u, 1u),
        0u, stream, attr2
    );
    cudaError_t e2 = cudaLaunchKernelEx(
        &cfg2,
        sm103_inkling2_router_topk_split_kernel<E, TOPK, K_SPLIT>,
        part_buf_ptr, params, scratch_ptr
    );
    TORCH_CHECK(e2 == cudaSuccess, "launch_inkling2_bf16_router_split topk+split failed: ", cudaGetErrorString(e2));
}

void launch_inkling2_bf16_router_split(
    torch::Tensor x_bf16,
    torch::Tensor router_weight,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    c10::optional<torch::Tensor> scalars_hbm,
    c10::optional<torch::Tensor> hbm_o1,
    c10::optional<torch::Tensor> hbm_o1g,
    c10::optional<torch::Tensor> hbm_o2,
    c10::optional<torch::Tensor> layer_epoch,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_experts,
    torch::Tensor hbm_dst_slots,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_dst_slots,
    c10::optional<torch::Tensor> queue_header,
    torch::Tensor part_buf,
    torch::Tensor route_scratch,
    int layer_idx,
    int num_hbm_slots,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    int num_host_experts = -1,
    c10::optional<torch::Tensor> staged_mask = c10::nullopt,
    c10::optional<torch::Tensor> scalars_cold = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1 = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1g = c10::nullopt,
    c10::optional<torch::Tensor> cold_o2 = c10::nullopt,
    int num_cold_local_experts = -1,
    bool selective_stage = false,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt,
    int cold_skip_sentinel = -1
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.is_contiguous());
    TORCH_CHECK(router_weight.is_cuda() && router_weight.scalar_type() == torch::kBFloat16 && router_weight.is_contiguous());
    TORCH_CHECK(x_bf16.dim() == 2 && router_weight.dim() == 2);
    const uint32_t M = static_cast<uint32_t>(x_bf16.size(0));
    const uint32_t K = static_cast<uint32_t>(x_bf16.size(1));
    const uint32_t E = static_cast<uint32_t>(router_weight.size(0));
    TORCH_CHECK(M >= 1u && M <= 32u && K == 4608u && E == 384u && router_weight.size(1) == 4608 && top_k == 8,
                "inkling2 fused BF16 router requires 1 <= M <= 32, K=4608, E=384, top_k=8");
    TORCH_CHECK(router_weight.device() == x_bf16.device(), "router_weight and x_bf16 must share the CUDA device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(router_weight.data_ptr()) % 16 == 0,
                "x_bf16 and router_weight must be 16-byte aligned");
    TORCH_CHECK(part_buf.is_cuda() && part_buf.device() == x_bf16.device() &&
                part_buf.scalar_type() == torch::kFloat && part_buf.is_contiguous() &&
                part_buf.numel() >= 9LL * static_cast<int64_t>(M) * 384LL,
                "part_buf must hold at least 9 * M * 384 float32 elements");

    RouteSplitParams params = build_route_split_params(
        x_bf16.device(), M, E, nullptr,
        correction_bias, live_slot_map, scalars_hbm, hbm_o1, hbm_o1g, hbm_o2, layer_epoch,
        hbm_ids, hbm_weights, cold_ids, cold_weights,
        hbm_active_count, hbm_src_experts, hbm_dst_slots,
        cold_active_count, cold_src_experts, cold_dst_slots,
        queue_header, layer_idx, num_hbm_slots, top_k, scaling_factor,
        positions, route_scratch, true, 1059,
        num_host_experts, staged_mask, scalars_cold, cold_o1, cold_o1g, cold_o2,
        num_cold_local_experts, selective_stage, active_slot_map_out, cold_skip_sentinel
    );
    const c10::cuda::CUDAGuard guard(x_bf16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(router_weight.data_ptr());
    float* pb_ptr = part_buf.data_ptr<float>();
    int32_t* scratch_ptr = route_scratch.data_ptr<int32_t>();

    if (M <= 8u) {
        launch_inkling2_fused_router_tile<8>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    } else if (M <= 16u) {
        launch_inkling2_fused_router_tile<16>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    } else {
        launch_inkling2_fused_router_tile<32>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    }
}

template <int M_MAX_TILE>
static void configure_bf16_router_256x6144_tile() {
    constexpr size_t smem = inkling2_router_smem_bytes<256, 6144, 32, 12, M_MAX_TILE>();
    if constexpr (smem > 48 * 1024) {
        cudaError_t err = cudaFuncSetAttribute(
            sm103_inkling2_router_gemm_enter_kernel<256, 6144, 32, 12, M_MAX_TILE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        TORCH_CHECK(err == cudaSuccess, "sm103 bf16 router 256x6144 smem opt-in failed: ", cudaGetErrorString(err));
    }
}

void configure_bf16_router_256x6144() {
    configure_bf16_router_256x6144_tile<8>();
    configure_bf16_router_256x6144_tile<16>();
    configure_bf16_router_256x6144_tile<32>();
}

template <int M_MAX_TILE>
static void launch_bf16_router_256x6144_tile(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    float* part_buf_ptr,
    const RouteSplitParams& params,
    int32_t* scratch_ptr,
    cudaStream_t stream
) {
    constexpr int E = 256;
    constexpr int K = 6144;
    constexpr int TOPK = 8;
    constexpr int N_TILE = 32;
    constexpr int K_SPLIT = 12;
    constexpr size_t smem = inkling2_router_smem_bytes<E, K, N_TILE, K_SPLIT, M_MAX_TILE>();
    constexpr unsigned int grid1 = (E / N_TILE) * K_SPLIT + 1u;

    cudaLaunchAttribute attr1;
    cudaLaunchConfig_t cfg1 = make_pdl_launch_config(dim3(grid1, 1u, 1u), dim3(256u, 1u, 1u), smem, stream, attr1);
    cudaError_t e1 = cudaLaunchKernelEx(
        &cfg1,
        sm103_inkling2_router_gemm_enter_kernel<E, K, N_TILE, K_SPLIT, M_MAX_TILE>,
        x_ptr, w_ptr, part_buf_ptr, params, scratch_ptr
    );
    TORCH_CHECK(e1 == cudaSuccess, "launch_bf16_router_256x6144_split GEMM+enter failed: ", cudaGetErrorString(e1));

    cudaLaunchAttribute attr2;
    cudaLaunchConfig_t cfg2 = make_pdl_launch_config(
        dim3(params.num_tokens, 1u, 1u),
        dim3(static_cast<unsigned int>((E / 128) * 32), 1u, 1u),
        0u, stream, attr2
    );
    cudaError_t e2 = cudaLaunchKernelEx(
        &cfg2,
        sm103_inkling2_router_topk_split_kernel<E, TOPK, K_SPLIT>,
        part_buf_ptr, params, scratch_ptr
    );
    TORCH_CHECK(e2 == cudaSuccess, "launch_bf16_router_256x6144_split topk+split failed: ", cudaGetErrorString(e2));
}

void launch_bf16_router_256x6144_split(
    torch::Tensor x_bf16,
    torch::Tensor router_weight,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    c10::optional<torch::Tensor> scalars_hbm,
    c10::optional<torch::Tensor> hbm_o1,
    c10::optional<torch::Tensor> hbm_o1g,
    c10::optional<torch::Tensor> hbm_o2,
    c10::optional<torch::Tensor> layer_epoch,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_experts,
    torch::Tensor hbm_dst_slots,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_dst_slots,
    c10::optional<torch::Tensor> queue_header,
    torch::Tensor part_buf,
    torch::Tensor route_scratch,
    int layer_idx,
    int num_hbm_slots,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    int num_host_experts = -1,
    c10::optional<torch::Tensor> staged_mask = c10::nullopt,
    c10::optional<torch::Tensor> scalars_cold = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1 = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1g = c10::nullopt,
    c10::optional<torch::Tensor> cold_o2 = c10::nullopt,
    int num_cold_local_experts = -1,
    bool selective_stage = false,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt,
    int cold_skip_sentinel = -1
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.is_contiguous());
    TORCH_CHECK(router_weight.is_cuda() && router_weight.scalar_type() == torch::kBFloat16 && router_weight.is_contiguous());
    TORCH_CHECK(x_bf16.dim() == 2 && router_weight.dim() == 2);
    const uint32_t M = static_cast<uint32_t>(x_bf16.size(0));
    const uint32_t K = static_cast<uint32_t>(x_bf16.size(1));
    const uint32_t E = static_cast<uint32_t>(router_weight.size(0));
    TORCH_CHECK(M >= 1u && M <= 32u && K == 6144u && E == 256u && router_weight.size(1) == 6144 && top_k == 8,
                "fused BF16 router 256x6144 requires 1 <= M <= 32, K=6144, E=256, top_k=8");
    TORCH_CHECK(router_weight.device() == x_bf16.device(), "router_weight and x_bf16 must share the CUDA device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(router_weight.data_ptr()) % 16 == 0,
                "x_bf16 and router_weight must be 16-byte aligned");
    TORCH_CHECK(part_buf.is_cuda() && part_buf.device() == x_bf16.device() &&
                part_buf.scalar_type() == torch::kFloat && part_buf.is_contiguous() &&
                part_buf.numel() >= 12LL * static_cast<int64_t>(M) * 256LL,
                "part_buf must hold at least 12 * M * 256 float32 elements");

    RouteSplitParams params = build_route_split_params(
        x_bf16.device(), M, E, nullptr,
        correction_bias, live_slot_map, scalars_hbm, hbm_o1, hbm_o1g, hbm_o2, layer_epoch,
        hbm_ids, hbm_weights, cold_ids, cold_weights,
        hbm_active_count, hbm_src_experts, hbm_dst_slots,
        cold_active_count, cold_src_experts, cold_dst_slots,
        queue_header, layer_idx, num_hbm_slots, top_k, scaling_factor,
        positions, route_scratch, true, 1059,
        num_host_experts, staged_mask, scalars_cold, cold_o1, cold_o1g, cold_o2,
        num_cold_local_experts, selective_stage, active_slot_map_out, cold_skip_sentinel
    );
    const c10::cuda::CUDAGuard guard(x_bf16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(router_weight.data_ptr());
    float* pb_ptr = part_buf.data_ptr<float>();
    int32_t* scratch_ptr = route_scratch.data_ptr<int32_t>();

    if (M <= 8u) {
        launch_bf16_router_256x6144_tile<8>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    } else if (M <= 16u) {
        launch_bf16_router_256x6144_tile<16>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    } else {
        launch_bf16_router_256x6144_tile<32>(x_ptr, w_ptr, pb_ptr, params, scratch_ptr, stream);
    }
}

__global__ void sm103_wait_stage_complete_kernel(
    MoverQueueHeaderMirror* __restrict__ queue_hdr,
    uint32_t* __restrict__ req_seq_ptr
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (queue_hdr == nullptr || req_seq_ptr == nullptr) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint32_t seq = *req_seq_ptr;
    if (seq == 0u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    StageRequestMirror* slot = &queue_hdr->stage_slots[(seq - 1u) & kStageSlotMask];
    while (true) {
        uint32_t done = 0u;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(done) : "l"(&slot->done_seq) : "memory");
        if (done == seq) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            break;
        }
        uint32_t running = 0u;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(running) : "l"(&queue_hdr->worker_running) : "memory");
        if (running == 0u) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            uint32_t done_final = 0u;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(done_final) : "l"(&slot->done_seq) : "memory");
            if (done_final != seq) {
                // Worker stopped before populating this request; clear req_seq to 0 so the
                // device-conditioned fallback copy populates the staging buffer.
                *req_seq_ptr = 0u;
            }
            break;
        }
        asm volatile("nanosleep.u32 32;");
    }
    // Saturating decrement avoids uint32 underflow if a restarted worker reset stage_in_flight.
    uint32_t cur_in_flight = 0u;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                 : "=r"(cur_in_flight) : "l"(&queue_hdr->stage_in_flight) : "memory");
    while (cur_in_flight > 0u) {
        uint32_t obs = 0u;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(obs)
                     : "l"(&queue_hdr->stage_in_flight), "r"(cur_in_flight), "r"(cur_in_flight - 1u)
                     : "memory");
        if (obs == cur_in_flight) break;
        cur_in_flight = obs;
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

void launch_wait_stage_complete(torch::Tensor queue_header, torch::Tensor req_seq) {
    TORCH_CHECK(queue_header.is_cuda() && queue_header.is_contiguous());
    TORCH_CHECK(req_seq.is_cuda() && req_seq.scalar_type() == torch::kInt && req_seq.is_contiguous() && req_seq.numel() >= 1);
    const c10::cuda::CUDAGuard guard(queue_header.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(dim3(1u, 1u, 1u), dim3(1u, 1u, 1u), 0u, stream, attr);
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_wait_stage_complete_kernel,
        reinterpret_cast<MoverQueueHeaderMirror*>(queue_header.data_ptr()),
        reinterpret_cast<uint32_t*>(req_seq.data_ptr())
    );
    TORCH_CHECK(err == cudaSuccess, "launch_wait_stage_complete failed: ", cudaGetErrorString(err));
}

void launch_layer_exit(torch::Tensor layer_epoch) {
    TORCH_CHECK(layer_epoch.is_cuda() && layer_epoch.is_contiguous() && layer_epoch.numel() >= 1);
    const c10::cuda::CUDAGuard guard(layer_epoch.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_layer_exit_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(layer_epoch.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_add2_bf16(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && out.is_cuda());
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16
                && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous());
    const int64_t n = a.numel();
    TORCH_CHECK(b.numel() == n && out.numel() == n && (n % 8 == 0));
    const c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int64_t vec8 = n / 8;
    const int threads = 256;
    const int blocks = static_cast<int>((vec8 + threads - 1) / threads);
    sm103_add2_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        vec8
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_add3_bf16(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor out) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda() && out.is_cuda());
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16
                && c.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && c.is_contiguous() && out.is_contiguous());
    const int64_t n = a.numel();
    TORCH_CHECK(b.numel() == n && c.numel() == n && out.numel() == n && (n % 8 == 0));
    const c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int64_t vec8 = n / 8;
    const int threads = 256;
    const int blocks = static_cast<int>((vec8 + threads - 1) / threads);
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(
        dim3(static_cast<unsigned int>(blocks), 1u, 1u),
        dim3(static_cast<unsigned int>(threads), 1u, 1u),
        0u, stream, attr
    );
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_add3_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(c.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        vec8
    );
    TORCH_CHECK(err == cudaSuccess, "launch_add3_bf16 failed: ", cudaGetErrorString(err));
}

void launch_accum_cold_bf16(
    torch::Tensor out,
    torch::Tensor cold_out,
    torch::Tensor cold_active_count
) {
    TORCH_CHECK(out.is_cuda() && cold_out.is_cuda() && cold_active_count.is_cuda());
    TORCH_CHECK(out.device() == cold_out.device() && out.device() == cold_active_count.device());
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && cold_out.scalar_type() == torch::kBFloat16
                && cold_active_count.scalar_type() == torch::kInt);
    TORCH_CHECK(out.is_contiguous() && cold_out.is_contiguous() && cold_active_count.is_contiguous());
    const int64_t n = out.numel();
    TORCH_CHECK(cold_out.numel() == n && (n % 8 == 0) && cold_active_count.numel() >= 1);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(cold_out.data_ptr()) % 16 == 0,
                "out and cold_out must be 16-byte aligned");
    const int64_t vec8 = n / 8;
    if (vec8 == 0) return;
    const c10::cuda::CUDAGuard guard(out.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int threads = 256;
    const int blocks = static_cast<int>((vec8 + threads - 1) / threads);
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned int>(blocks), 1u, 1u);
    config.blockDim = dim3(static_cast<unsigned int>(threads), 1u, 1u);
    config.dynamicSmemBytes = 0u;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_accum_cold_bf16_kernel,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cold_out.data_ptr()),
        cold_active_count.data_ptr<int32_t>(),
        vec8
    );
    TORCH_CHECK(err == cudaSuccess, "launch_accum_cold_bf16 failed: ", cudaGetErrorString(err));
}

void launch_selective_cold_prepare(
    torch::Tensor active_count,
    torch::Tensor src_experts,
    torch::Tensor dst_slots,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    c10::optional<torch::Tensor> layer_cold_o1,
    c10::optional<torch::Tensor> layer_cold_o1g,
    c10::optional<torch::Tensor> layer_cold_o2,
    c10::optional<torch::Tensor> out_cold_o1,
    c10::optional<torch::Tensor> out_cold_o1g,
    c10::optional<torch::Tensor> out_cold_o2,
    int num_host_experts,
    int cold_local_experts,
    int max_active_cold,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt
) {
    TORCH_CHECK(cold_ids.is_cuda() && cold_ids.scalar_type() == torch::kInt && cold_ids.is_contiguous());
    const auto dev = cold_ids.device();
    const auto check_t = [&](const torch::Tensor& t, torch::ScalarType dt, int64_t min_numel, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == dt &&
                    t.is_contiguous() && t.numel() >= min_numel,
                    name, " has invalid device/dtype/contiguity/capacity");
    };
    TORCH_CHECK(num_host_experts > 0 && num_host_experts <= static_cast<int>(kRouteMaxExperts));
    TORCH_CHECK(cold_local_experts >= 1 && max_active_cold >= 1 && max_active_cold <= cold_local_experts);
    TORCH_CHECK(cold_ids.dim() == 2 && cold_weights.dim() == 2 && cold_ids.sizes() == cold_weights.sizes());
    const uint64_t num_routes = static_cast<uint64_t>(cold_ids.numel());
    check_t(active_count, torch::kInt, 1, "active_count");
    check_t(src_experts, torch::kInt, max_active_cold, "src_experts");
    check_t(dst_slots, torch::kInt, max_active_cold, "dst_slots");
    check_t(cold_weights, torch::kFloat, static_cast<int64_t>(num_routes), "cold_weights");
    const float* l_o1 = nullptr;
    const float* l_o1g = nullptr;
    const float* l_o2 = nullptr;
    float* o_o1 = nullptr;
    float* o_o1g = nullptr;
    float* o_o2 = nullptr;
    if (!active_slot_map_out.has_value()) {
        TORCH_CHECK(
            layer_cold_o1.has_value() && layer_cold_o1g.has_value() && layer_cold_o2.has_value() &&
            out_cold_o1.has_value() && out_cold_o1g.has_value() && out_cold_o2.has_value(),
            "launch_selective_cold_prepare requires cold alpha tensors when active_slot_map_out is None"
        );
        check_t(*layer_cold_o1, torch::kFloat, num_host_experts, "layer_cold_o1");
        check_t(*layer_cold_o1g, torch::kFloat, num_host_experts, "layer_cold_o1g");
        check_t(*layer_cold_o2, torch::kFloat, num_host_experts, "layer_cold_o2");
        check_t(*out_cold_o1, torch::kFloat, cold_local_experts, "out_cold_o1");
        check_t(*out_cold_o1g, torch::kFloat, cold_local_experts, "out_cold_o1g");
        check_t(*out_cold_o2, torch::kFloat, cold_local_experts, "out_cold_o2");
        l_o1 = layer_cold_o1->data_ptr<float>();
        l_o1g = layer_cold_o1g->data_ptr<float>();
        l_o2 = layer_cold_o2->data_ptr<float>();
        o_o1 = out_cold_o1->data_ptr<float>();
        o_o1g = out_cold_o1g->data_ptr<float>();
        o_o2 = out_cold_o2->data_ptr<float>();
    } else {
        check_t(*active_slot_map_out, torch::kInt, num_host_experts, "active_slot_map_out");
    }
    if (num_routes == 0ull) return;
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int blocks = static_cast<int>(std::min<uint64_t>(256ull, std::max<uint64_t>(1ull, (num_routes + 255ull) / 256ull)));
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(
        dim3(static_cast<unsigned int>(blocks), 1u, 1u),
        dim3(256u, 1u, 1u),
        0u, stream, attr
    );
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_selective_cold_prepare_kernel,
        active_count.data_ptr<int32_t>(),
        src_experts.data_ptr<int32_t>(),
        dst_slots.data_ptr<int32_t>(),
        cold_ids.data_ptr<int32_t>(),
        cold_weights.data_ptr<float>(),
        l_o1,
        l_o1g,
        l_o2,
        o_o1,
        o_o1g,
        o_o2,
        active_slot_map_out.has_value() ? active_slot_map_out->data_ptr<int32_t>() : nullptr,
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(cold_local_experts),
        static_cast<uint32_t>(max_active_cold),
        num_routes
    );
    TORCH_CHECK(err == cudaSuccess, "launch_selective_cold_prepare failed: ", cudaGetErrorString(err));
}

void launch_prefill_predict_cold_set(
    torch::Tensor router_logits,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    torch::Tensor pred_count_out,
    torch::Tensor pred_src_experts,
    torch::Tensor pred_slot_map,
    int num_host_experts,
    int top_k,
    int max_pred,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    int row_stride = 1,
    c10::optional<torch::Tensor> pred_scratch = c10::nullopt
) {
    TORCH_CHECK(router_logits.is_cuda() && router_logits.scalar_type() == torch::kFloat && router_logits.is_contiguous());
    TORCH_CHECK(router_logits.dim() == 2 && router_logits.size(0) >= 1 && router_logits.size(1) >= 1);
    const auto dev = router_logits.device();
    const uint32_t S = static_cast<uint32_t>(router_logits.size(0));
    const uint32_t E = static_cast<uint32_t>(router_logits.size(1));
    TORCH_CHECK(E <= kRouteMaxExperts && num_host_experts >= 1 && static_cast<uint32_t>(num_host_experts) <= E);
    TORCH_CHECK(top_k >= 1 && top_k <= 16 && static_cast<uint32_t>(top_k) <= E && max_pred >= 1 && row_stride >= 1);
    TORCH_CHECK(correction_bias.is_cuda() && correction_bias.device() == dev &&
                correction_bias.scalar_type() == torch::kFloat && correction_bias.is_contiguous() &&
                correction_bias.numel() >= E);
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.device() == dev &&
                live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous() &&
                live_slot_map.numel() >= E);
    TORCH_CHECK(pred_count_out.is_cuda() && pred_count_out.device() == dev &&
                pred_count_out.scalar_type() == torch::kInt && pred_count_out.is_contiguous() &&
                pred_count_out.numel() >= 1);
    TORCH_CHECK(pred_src_experts.is_cuda() && pred_src_experts.device() == dev &&
                pred_src_experts.scalar_type() == torch::kInt && pred_src_experts.is_contiguous() &&
                pred_src_experts.numel() >= max_pred);
    TORCH_CHECK(pred_slot_map.is_cuda() && pred_slot_map.device() == dev &&
                pred_slot_map.scalar_type() == torch::kInt && pred_slot_map.is_contiguous() &&
                pred_slot_map.numel() >= num_host_experts);
    uint32_t pos_len = 0u;
    if (positions.has_value()) {
        TORCH_CHECK(positions->is_cuda() && positions->device() == dev &&
                    positions->scalar_type() == torch::kLong && positions->is_contiguous());
        pos_len = static_cast<uint32_t>(positions->numel());
    }
    uint32_t* scratch_ptr = nullptr;
    uint32_t grid_x = 1u;
    if (pred_scratch.has_value()) {
        TORCH_CHECK(pred_scratch->is_cuda() && pred_scratch->device() == dev &&
                    pred_scratch->scalar_type() == torch::kInt && pred_scratch->is_contiguous() &&
                    pred_scratch->numel() >= static_cast<int64_t>(kRouteMaskWords + 1u));
        scratch_ptr = reinterpret_cast<uint32_t*>(pred_scratch->data_ptr<int32_t>());
        const uint32_t blocks = (S + 7u) / 8u;
        grid_x = blocks < 64u ? (blocks > 0u ? blocks : 1u) : 64u;
    }
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(dim3(grid_x, 1u, 1u), dim3(256u, 1u, 1u), 0u, stream, attr);
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_prefill_predict_cold_set_kernel,
        router_logits.data_ptr<float>(),
        correction_bias.data_ptr<float>(),
        live_slot_map.data_ptr<int32_t>(),
        positions.has_value() ? positions->data_ptr<int64_t>() : nullptr,
        pred_count_out.data_ptr<int32_t>(),
        pred_src_experts.data_ptr<int32_t>(),
        pred_slot_map.data_ptr<int32_t>(),
        scratch_ptr,
        S,
        E,
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(max_pred),
        static_cast<uint32_t>(row_stride),
        pos_len
    );
    TORCH_CHECK(err == cudaSuccess, "launch_prefill_predict_cold_set failed: ", cudaGetErrorString(err));
}

void launch_prefill_delta_cold_prepare(
    torch::Tensor pred_count,
    torch::Tensor pred_slot_map,
    torch::Tensor active_count,
    torch::Tensor src_experts,
    torch::Tensor dst_slots,
    torch::Tensor delta_count_out,
    torch::Tensor delta_src_experts_out,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    c10::optional<torch::Tensor> layer_cold_o1,
    c10::optional<torch::Tensor> layer_cold_o1g,
    c10::optional<torch::Tensor> layer_cold_o2,
    c10::optional<torch::Tensor> out_cold_o1,
    c10::optional<torch::Tensor> out_cold_o1g,
    c10::optional<torch::Tensor> out_cold_o2,
    int num_host_experts,
    int cold_local_experts,
    int max_active_cold,
    c10::optional<torch::Tensor> delta_dst_offset_out = c10::nullopt,
    c10::optional<torch::Tensor> active_slot_map_out = c10::nullopt
) {
    TORCH_CHECK(cold_ids.is_cuda() && cold_ids.scalar_type() == torch::kInt && cold_ids.is_contiguous());
    const auto dev = cold_ids.device();
    const auto check_t = [&](const torch::Tensor& t, torch::ScalarType dt, int64_t min_numel, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == dt &&
                    t.is_contiguous() && t.numel() >= min_numel,
                    name, " has invalid device/dtype/contiguity/capacity");
    };
    TORCH_CHECK(num_host_experts > 0 && num_host_experts <= static_cast<int>(kRouteMaxExperts));
    TORCH_CHECK(cold_local_experts >= 1 && max_active_cold >= 1 && max_active_cold <= cold_local_experts);
    TORCH_CHECK(cold_ids.dim() == 2 && cold_weights.dim() == 2 && cold_ids.sizes() == cold_weights.sizes());
    const uint64_t num_routes = static_cast<uint64_t>(cold_ids.numel());
    check_t(pred_count, torch::kInt, 1, "pred_count");
    check_t(pred_slot_map, torch::kInt, num_host_experts, "pred_slot_map");
    check_t(active_count, torch::kInt, 1, "active_count");
    check_t(src_experts, torch::kInt, max_active_cold, "src_experts");
    check_t(dst_slots, torch::kInt, max_active_cold, "dst_slots");
    check_t(delta_count_out, torch::kInt, 1, "delta_count_out");
    check_t(delta_src_experts_out, torch::kInt, max_active_cold, "delta_src_experts_out");
    check_t(cold_weights, torch::kFloat, static_cast<int64_t>(num_routes), "cold_weights");
    const float* l_o1 = nullptr;
    const float* l_o1g = nullptr;
    const float* l_o2 = nullptr;
    float* o_o1 = nullptr;
    float* o_o1g = nullptr;
    float* o_o2 = nullptr;
    if (!active_slot_map_out.has_value()) {
        TORCH_CHECK(
            layer_cold_o1.has_value() && layer_cold_o1g.has_value() && layer_cold_o2.has_value() &&
            out_cold_o1.has_value() && out_cold_o1g.has_value() && out_cold_o2.has_value(),
            "launch_prefill_delta_cold_prepare requires cold alpha tensors when active_slot_map_out is None"
        );
        check_t(*layer_cold_o1, torch::kFloat, num_host_experts, "layer_cold_o1");
        check_t(*layer_cold_o1g, torch::kFloat, num_host_experts, "layer_cold_o1g");
        check_t(*layer_cold_o2, torch::kFloat, num_host_experts, "layer_cold_o2");
        check_t(*out_cold_o1, torch::kFloat, cold_local_experts, "out_cold_o1");
        check_t(*out_cold_o1g, torch::kFloat, cold_local_experts, "out_cold_o1g");
        check_t(*out_cold_o2, torch::kFloat, cold_local_experts, "out_cold_o2");
        l_o1 = layer_cold_o1->data_ptr<float>();
        l_o1g = layer_cold_o1g->data_ptr<float>();
        l_o2 = layer_cold_o2->data_ptr<float>();
        o_o1 = out_cold_o1->data_ptr<float>();
        o_o1g = out_cold_o1g->data_ptr<float>();
        o_o2 = out_cold_o2->data_ptr<float>();
    } else {
        check_t(*active_slot_map_out, torch::kInt, num_host_experts, "active_slot_map_out");
    }
    if (delta_dst_offset_out.has_value()) {
        check_t(*delta_dst_offset_out, torch::kInt, 1, "delta_dst_offset_out");
    }
    if (num_routes == 0ull) return;
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int blocks = static_cast<int>(std::min<uint64_t>(256ull, std::max<uint64_t>(1ull, (num_routes + 255ull) / 256ull)));
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t config = make_pdl_launch_config(
        dim3(static_cast<unsigned int>(blocks), 1u, 1u),
        dim3(256u, 1u, 1u),
        0u, stream, attr
    );
    cudaError_t err = cudaLaunchKernelEx(
        &config,
        sm103_prefill_delta_cold_prepare_kernel,
        pred_count.data_ptr<int32_t>(),
        pred_slot_map.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(),
        src_experts.data_ptr<int32_t>(),
        dst_slots.data_ptr<int32_t>(),
        delta_count_out.data_ptr<int32_t>(),
        delta_src_experts_out.data_ptr<int32_t>(),
        cold_ids.data_ptr<int32_t>(),
        cold_weights.data_ptr<float>(),
        l_o1,
        l_o1g,
        l_o2,
        o_o1,
        o_o1g,
        o_o2,
        delta_dst_offset_out.has_value() ? delta_dst_offset_out->data_ptr<int32_t>() : nullptr,
        active_slot_map_out.has_value() ? active_slot_map_out->data_ptr<int32_t>() : nullptr,
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(cold_local_experts),
        static_cast<uint32_t>(max_active_cold),
        num_routes
    );
    TORCH_CHECK(err == cudaSuccess, "launch_prefill_delta_cold_prepare failed: ", cudaGetErrorString(err));
}

void launch_selective_cold_fallback_copy(
    torch::Tensor req_seq,
    torch::Tensor active_count,
    torch::Tensor src_experts,
    torch::Tensor src_w13,
    torch::Tensor src_w2,
    torch::Tensor src_csf,
    torch::Tensor dst_w13,
    torch::Tensor dst_w2,
    torch::Tensor dst_csf,
    int64_t csf_row_bytes,
    int num_host_experts,
    int max_list_rows,
    c10::optional<torch::Tensor> dst_offset = c10::nullopt,
    int max_dst_rows = -1
) {
    const int dst_cap = max_dst_rows < 0 ? max_list_rows : max_dst_rows;
    TORCH_CHECK(src_w13.is_cuda() && src_w13.is_contiguous() && src_w13.dim() >= 2);
    const auto dev = src_w13.device();
    TORCH_CHECK(num_host_experts > 0 && max_list_rows >= 1 && dst_cap >= 1);
    TORCH_CHECK(req_seq.is_cuda() && req_seq.device() == dev && req_seq.scalar_type() == torch::kInt &&
                req_seq.is_contiguous() && req_seq.numel() >= 1);
    TORCH_CHECK(active_count.is_cuda() && active_count.device() == dev && active_count.scalar_type() == torch::kInt &&
                active_count.is_contiguous() && active_count.numel() >= 1);
    TORCH_CHECK(src_experts.is_cuda() && src_experts.device() == dev && src_experts.scalar_type() == torch::kInt &&
                src_experts.is_contiguous() && src_experts.numel() >= max_list_rows);
    if (dst_offset.has_value()) {
        TORCH_CHECK(dst_offset->is_cuda() && dst_offset->device() == dev && dst_offset->scalar_type() == torch::kInt &&
                    dst_offset->is_contiguous() && dst_offset->numel() >= 1);
    }
    TORCH_CHECK(src_w2.is_cuda() && src_w2.device() == dev && src_w2.is_contiguous() && src_w2.dim() >= 2);
    TORCH_CHECK(src_csf.is_cuda() && src_csf.device() == dev && src_csf.is_contiguous() && src_csf.dim() >= 2);
    TORCH_CHECK(dst_w13.is_cuda() && dst_w13.device() == dev && dst_w13.is_contiguous() && dst_w13.dim() >= 2);
    TORCH_CHECK(dst_w2.is_cuda() && dst_w2.device() == dev && dst_w2.is_contiguous() && dst_w2.dim() >= 2);
    TORCH_CHECK(dst_csf.is_cuda() && dst_csf.device() == dev && dst_csf.is_contiguous() && dst_csf.dim() >= 2);

    TORCH_CHECK(src_w13.size(0) == num_host_experts && dst_w13.size(0) >= dst_cap);
    TORCH_CHECK(src_w2.size(0) == num_host_experts && dst_w2.size(0) >= dst_cap);
    TORCH_CHECK(src_csf.size(0) == num_host_experts);
    const int64_t w13_row_bytes = src_w13.stride(0) * src_w13.element_size();
    const int64_t w2_row_bytes = src_w2.stride(0) * src_w2.element_size();
    TORCH_CHECK(dst_w13.stride(0) * dst_w13.element_size() == w13_row_bytes && (w13_row_bytes % 16) == 0);
    TORCH_CHECK(dst_w2.stride(0) * dst_w2.element_size() == w2_row_bytes && (w2_row_bytes % 16) == 0);
    TORCH_CHECK(csf_row_bytes > 0 && (csf_row_bytes % 16) == 0 &&
                src_csf.stride(0) * src_csf.element_size() == csf_row_bytes &&
                static_cast<int64_t>(dst_csf.numel()) * dst_csf.element_size() >= static_cast<int64_t>(dst_cap) * csf_row_bytes);
    for (const auto* t : {&src_w13, &src_w2, &src_csf, &dst_w13, &dst_w2, &dst_csf}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "fallback copy planes must be 16-byte aligned");
    }
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    sm103_selective_cold_fallback_copy_kernel<<<static_cast<uint32_t>(max_list_rows), 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(req_seq.data_ptr()),
        active_count.data_ptr<int32_t>(),
        src_experts.data_ptr<int32_t>(),
        dst_offset.has_value() ? dst_offset->data_ptr<int32_t>() : nullptr,
        reinterpret_cast<const uint8_t*>(src_w13.data_ptr()),
        reinterpret_cast<const uint8_t*>(src_w2.data_ptr()),
        reinterpret_cast<const uint8_t*>(src_csf.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_w13.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_w2.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_csf.data_ptr()),
        static_cast<uint64_t>(w13_row_bytes),
        static_cast<uint64_t>(w2_row_bytes),
        static_cast<uint64_t>(csf_row_bytes),
        static_cast<uint32_t>(num_host_experts),
        static_cast<uint32_t>(max_list_rows),
        static_cast<uint32_t>(dst_cap)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_scatter_active_alphas(
    torch::Tensor active_count,
    torch::Tensor src_experts,
    torch::Tensor dst_slots,
    torch::Tensor all_w13_alpha,
    torch::Tensor all_w2_alpha,
    torch::Tensor hbm_w13_alpha,
    torch::Tensor hbm_w2_alpha,
    int num_experts,
    int num_hbm_slots,
    int max_active_hbm,
    c10::optional<torch::Tensor> all_norm_const = c10::nullopt,
    c10::optional<torch::Tensor> hbm_norm_const = c10::nullopt
) {
    TORCH_CHECK(active_count.is_cuda() && active_count.is_contiguous() && active_count.scalar_type() == torch::kInt &&
                active_count.numel() >= 1);
    const auto dev = active_count.device();
    TORCH_CHECK(num_experts > 0 && num_hbm_slots > 0 && max_active_hbm >= 1);
    auto check_t = [&](const torch::Tensor& t, torch::ScalarType dt, int64_t n, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() &&
                    t.scalar_type() == dt && t.numel() >= n, name);
    };
    check_t(src_experts, torch::kInt, max_active_hbm, "src_experts");
    check_t(dst_slots, torch::kInt, max_active_hbm, "dst_slots");
    check_t(all_w13_alpha, torch::kFloat, num_experts, "all_w13_alpha");
    check_t(all_w2_alpha, torch::kFloat, num_experts, "all_w2_alpha");
    check_t(hbm_w13_alpha, torch::kFloat, num_hbm_slots, "hbm_w13_alpha");
    check_t(hbm_w2_alpha, torch::kFloat, num_hbm_slots, "hbm_w2_alpha");
    TORCH_CHECK(all_norm_const.has_value() == hbm_norm_const.has_value(),
                "all_norm_const and hbm_norm_const must both be provided or both omitted");
    const float* all_nc_ptr = nullptr;
    float* hbm_nc_ptr = nullptr;
    if (all_norm_const.has_value()) {
        check_t(*all_norm_const, torch::kFloat, num_experts, "all_norm_const");
        check_t(*hbm_norm_const, torch::kFloat, num_hbm_slots, "hbm_norm_const");
        all_nc_ptr = all_norm_const->data_ptr<float>();
        hbm_nc_ptr = hbm_norm_const->data_ptr<float>();
    }

    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr = {};
    cudaLaunchConfig_t cfg = make_pdl_launch_config(dim3(1u), dim3(128u), 0, stream, attr);
    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_scatter_active_alphas_kernel,
        active_count.data_ptr<int32_t>(),
        src_experts.data_ptr<int32_t>(),
        dst_slots.data_ptr<int32_t>(),
        all_w13_alpha.data_ptr<float>(),
        all_w2_alpha.data_ptr<float>(),
        hbm_w13_alpha.data_ptr<float>(),
        hbm_w2_alpha.data_ptr<float>(),
        all_nc_ptr,
        hbm_nc_ptr,
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(num_hbm_slots),
        static_cast<uint32_t>(max_active_hbm)
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_scatter_active_alphas_kernel failed: ", cudaGetErrorString(err));
}

// -----------------------------------------------------------------------------
// 4. Kuiper 3-Tier Split-MoE Routing, MappedHost BF16 Exchange, & Scatter-Add
// -----------------------------------------------------------------------------
// tier_slot_map[e] encoding:
//   val >= 0     -> Tier 1 (Rank 0 GB300 HBM) slot = val
//   val <= -1000 -> Tier 2 (Rank 1 RTX 6000 GDDR7 peer) slot = -val - 1000
//   -1000 < val < 0 -> Tier 3 (Rank 0 Grace Host) slot = -val - 1

struct KuiperRouteSplitParams {
    const __nv_bfloat16* x_bf16;
    const float* router_logits;
    const float* correction_bias;
    const int32_t* tier_slot_map;
    const int64_t* positions;
    const int32_t* frame_ptr;
    const int64_t* seq_ptr;
    int32_t* hbm_ids;
    float* hbm_weights;
    int32_t* host_ids;
    float* host_weights;
    int32_t* hbm_active_count;
    int32_t* hbm_src_slots;
    int32_t* hbm_dst_slots;
    int32_t* host_active_count;
    int32_t* host_src_slots;
    int32_t* host_dst_slots;
    int64_t* host_headers;          // [2, num_layers, 4]
    __nv_bfloat16* host_x_bf16;     // [2, max_tokens, H]
    int32_t* host_peer_ids;         // [2, max_tokens, top_k]
    float* host_peer_weights;       // [2, max_tokens, top_k]
    int32_t* peer_token_idx;        // [M]
    int32_t* peer_row_count;        // [1]
    uint32_t* route_scratch;        // [16]: [0..8) hbm_mask, [8..16) host_mask
    uint32_t layer_idx;
    uint32_t num_layers;
    uint32_t max_tokens;
    uint32_t hidden_size;
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t num_hbm_slots;
    uint32_t num_host_slots;
    uint32_t top_k;
    float scaling_factor;
};

__global__ void sm103_kuiper_route_reset_kernel(uint32_t* __restrict__ route_scratch, int32_t* __restrict__ peer_row_count) {
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) route_scratch[tid] = 0u;
    if (tid == 0u) *peer_row_count = 0;
}

__global__ void sm103_kuiper_route_tokens_kernel(KuiperRouteSplitParams p) {
    __shared__ int32_t s_slot[256];
    __shared__ float s_bias[256];
    __shared__ uint32_t s_hbm_mask[8];
    __shared__ uint32_t s_host_mask[8];
    const uint32_t tid = threadIdx.x;
    if (tid < p.num_experts) {
        s_slot[tid] = p.tier_slot_map[tid];
        s_bias[tid] = p.correction_bias[tid];
    } else {
        s_slot[tid] = -1;
        s_bias[tid] = 0.0f;
    }
    if (tid < 8u) {
        s_hbm_mask[tid] = 0u;
        s_host_mask[tid] = 0u;
    }
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = blockIdx.x * 8u + warp;
    if (t < p.num_tokens) {
        const uint32_t top_k = p.top_k;
        const uint64_t out_off = static_cast<uint64_t>(t) * top_k + lane;
        if (p.positions != nullptr && p.positions[t] < 0) {
            if (lane < top_k) {
                p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
                p.hbm_weights[out_off] = 0.0f;
                p.host_ids[out_off] = static_cast<int32_t>(p.num_host_slots);
                p.host_weights[out_off] = 0.0f;
            }
        } else {
            float scores[8];
            float choices[8];
            uint32_t alive_mask = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t e = lane + i * 32u;
                scores[i] = 0.0f;
                choices[i] = 0.0f;
                if (e < p.num_experts) {
                    const float x = p.router_logits[static_cast<uint64_t>(t) * p.num_experts + e];
                    scores[i] = 1.0f / (1.0f + expf(-x));
                    choices[i] = scores[i] + s_bias[e];
                    alive_mask |= 1u << i;
                }
            }
            uint32_t my_top_id = 0u;
            float my_top_sc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float v = 0.0f;
                uint32_t idx = 0xFFFFFFFFu;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t e = lane + i * 32u;
                    if ((alive_mask & (1u << i)) != 0u &&
                        (idx == 0xFFFFFFFFu || choices[i] > v || (choices[i] == v && e < idx))) {
                        v = choices[i];
                        idx = e;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                    if (oi != 0xFFFFFFFFu &&
                        (idx == 0xFFFFFFFFu || ov > v || (ov == v && oi < idx))) {
                        v = ov;
                        idx = oi;
                    }
                }
                const uint32_t target_i = idx >> 5;
                float lane_sc = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i == target_i) lane_sc = scores[i];
                }
                const float top_sc = __shfl_sync(0xFFFFFFFFu, lane_sc, idx & 31u);
                if (lane == (idx & 31u)) alive_mask &= ~(1u << (idx >> 5));
                if (lane == k) {
                    my_top_id = idx;
                    my_top_sc = top_sc;
                }
            }
            float denom = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                denom += __shfl_sync(0xFFFFFFFFu, my_top_sc, k);
            }
            int32_t peer_id = -1;
            float peer_w = 0.0f;
            int is_peer = 0;
            if (lane < top_k) {
                const float w = (my_top_sc / (denom + 1.0e-20f)) * p.scaling_factor;
                const int32_t enc = s_slot[my_top_id];
                if (enc >= 0) {
                    p.hbm_ids[out_off] = enc;
                    p.hbm_weights[out_off] = w;
                    p.host_ids[out_off] = static_cast<int32_t>(p.num_host_slots);
                    p.host_weights[out_off] = 0.0f;
                    atomicOr(s_hbm_mask + (static_cast<uint32_t>(enc) >> 5), 1u << (static_cast<uint32_t>(enc) & 31u));
                } else if (enc <= -1000) {
                    const int32_t pslot = -enc - 1000;
                    p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
                    p.hbm_weights[out_off] = 0.0f;
                    p.host_ids[out_off] = static_cast<int32_t>(p.num_host_slots);
                    p.host_weights[out_off] = 0.0f;
                    peer_id = pslot;
                    peer_w = w;
                    is_peer = 1;
                } else {
                    const int32_t hslot = -enc - 1;
                    p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
                    p.hbm_weights[out_off] = 0.0f;
                    p.host_ids[out_off] = hslot;
                    p.host_weights[out_off] = w;
                    atomicOr(s_host_mask + (static_cast<uint32_t>(hslot) >> 5), 1u << (static_cast<uint32_t>(hslot) & 31u));
                }
            }
            const uint32_t peer_ballot = __ballot_sync(0xFFFFFFFFu, is_peer != 0);
            if (peer_ballot != 0u) {
                int32_t row = 0;
                uint32_t frame = 0u;
                if (lane == 0u) {
                    row = atomicAdd(p.peer_row_count, 1);
                    p.peer_token_idx[row] = static_cast<int32_t>(t);
                    frame = static_cast<uint32_t>(p.frame_ptr[0] & 1);
                }
                row = __shfl_sync(0xFFFFFFFFu, row, 0);
                frame = __shfl_sync(0xFFFFFFFFu, frame, 0);
                const uint64_t f_tok = static_cast<uint64_t>(frame) * p.max_tokens + static_cast<uint64_t>(row);
                if (lane < top_k) {
                    p.host_peer_ids[f_tok * top_k + lane] = peer_id;
                    p.host_peer_weights[f_tok * top_k + lane] = peer_w;
                }
                // Vectorized 128-bit BF16 activation copy into MappedHost slab.
                const uint32_t vec8 = p.hidden_size >> 3;
                const uint4* src_v = reinterpret_cast<const uint4*>(p.x_bf16 + static_cast<uint64_t>(t) * p.hidden_size);
                uint4* dst_v = reinterpret_cast<uint4*>(p.host_x_bf16 + f_tok * p.hidden_size);
                for (uint32_t idx = lane; idx < vec8; idx += 32u) {
                    dst_v[idx] = src_v[idx];
                }
            }
        }
    }
    __syncthreads();
    if (tid < 8u) {
        if (s_hbm_mask[tid] != 0u) atomicOr(p.route_scratch + tid, s_hbm_mask[tid]);
        if (s_host_mask[tid] != 0u) atomicOr(p.route_scratch + 8u + tid, s_host_mask[tid]);
    }
}

__global__ void sm103_kuiper_route_publish_kernel(KuiperRouteSplitParams p) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t h_cnt = 0u;
    uint32_t c_cnt = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) {
        uint32_t hm = p.route_scratch[w];
        while (hm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(hm)) - 1);
            hm &= hm - 1u;
            const int32_t slot = static_cast<int32_t>((w << 5) | bit);
            if (h_cnt < p.num_hbm_slots) {
                p.hbm_src_slots[h_cnt] = slot;
                p.hbm_dst_slots[h_cnt++] = slot;
            }
        }
        uint32_t cm = p.route_scratch[8u + w];
        while (cm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
            cm &= cm - 1u;
            const int32_t slot = static_cast<int32_t>((w << 5) | bit);
            if (c_cnt < p.num_host_slots) {
                p.host_src_slots[c_cnt] = slot;
                p.host_dst_slots[c_cnt++] = slot;
            }
        }
    }
    *p.hbm_active_count = static_cast<int32_t>(h_cnt);
    *p.host_active_count = static_cast<int32_t>(c_cnt);

    // Publish peer row count + system-scope sequence release for Rank 1 (SM120).
    const uint64_t frame = static_cast<uint64_t>(p.frame_ptr[0] & 1);
    const uint64_t seq = static_cast<uint64_t>(p.seq_ptr[0]);
    const int64_t rows = static_cast<int64_t>(*p.peer_row_count);
    int64_t* hdr = p.host_headers + (frame * p.num_layers + p.layer_idx) * 4ull;
    hdr[1] = rows;
    asm volatile("fence.sc.sys;" ::: "memory");
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(hdr), "l"(seq) : "memory");
}

__global__ void sm103_kuiper_wait_done_kernel(
    const int32_t* __restrict__ frame_ptr,
    const int64_t* __restrict__ seq_ptr,
    const int64_t* __restrict__ host_headers,
    uint32_t num_layers,
    uint32_t layer_idx
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const uint64_t frame = static_cast<uint64_t>(frame_ptr[0] & 1);
    const uint64_t seq = static_cast<uint64_t>(seq_ptr[0]);
    const uint64_t* done_ptr = reinterpret_cast<const uint64_t*>(
        host_headers + (frame * num_layers + layer_idx) * 4ull + 2ull
    );
    while (true) {
        uint64_t obs = 0ull;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(obs) : "l"(done_ptr) : "memory");
        if (obs >= seq) break;
    }
}

__global__ void sm103_kuiper_scatter_add_bf16_kernel(
    const int32_t* __restrict__ frame_ptr,
    const int32_t* __restrict__ peer_row_count,
    const int32_t* __restrict__ peer_token_idx,
    const __nv_bfloat16* __restrict__ host_out_bf16,
    __nv_bfloat16* __restrict__ mlp_out,
    uint32_t max_tokens,
    uint32_t hidden_size
) {
    const uint32_t row = blockIdx.x;
    if (static_cast<int32_t>(row) >= *peer_row_count) return;
    const uint32_t frame = static_cast<uint32_t>(frame_ptr[0] & 1);
    const int32_t t = peer_token_idx[row];
    const uint64_t src_row_off = (static_cast<uint64_t>(frame) * max_tokens + row) * hidden_size;
    const uint64_t dst_row_off = static_cast<uint64_t>(t) * hidden_size;
    const uint4* src_v = reinterpret_cast<const uint4*>(host_out_bf16 + src_row_off);
    uint4* dst_v = reinterpret_cast<uint4*>(mlp_out + dst_row_off);
    const uint32_t vec8 = hidden_size >> 3;
    for (uint32_t idx = threadIdx.x; idx < vec8; idx += blockDim.x) {
        uint4 vpeer;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(vpeer.x), "=r"(vpeer.y), "=r"(vpeer.z), "=r"(vpeer.w)
                     : "l"(src_v + idx) : "memory");
        const uint4 vcur = dst_v[idx];
        uint4 vout;
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&vpeer);
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vcur);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fp = __bfloat1622float2(p2[i]);
            const float2 fc = __bfloat1622float2(c2[i]);
            o2[i] = __float22bfloat162_rn(make_float2(fc.x + fp.x, fc.y + fp.y));
        }
        dst_v[idx] = vout;
    }
}

void launch_glm_route_split_kuiper(
    torch::Tensor x_bf16,
    torch::Tensor router_logits,
    torch::Tensor correction_bias,
    torch::Tensor tier_slot_map,
    torch::Tensor frame,
    torch::Tensor sequence,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor host_ids,
    torch::Tensor host_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_slots,
    torch::Tensor hbm_dst_slots,
    torch::Tensor host_active_count,
    torch::Tensor host_src_slots,
    torch::Tensor host_dst_slots,
    torch::Tensor host_headers,
    torch::Tensor host_x_bf16,
    torch::Tensor host_peer_ids,
    torch::Tensor host_peer_weights,
    torch::Tensor peer_token_idx,
    torch::Tensor peer_row_count,
    torch::Tensor route_scratch,
    int layer_idx,
    int num_hbm_slots,
    int num_host_slots,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.is_contiguous());
    TORCH_CHECK(router_logits.is_cuda() && router_logits.scalar_type() == torch::kFloat && router_logits.is_contiguous());
    const uint32_t M = static_cast<uint32_t>(x_bf16.size(0));
    const uint32_t H = static_cast<uint32_t>(x_bf16.size(1));
    const uint32_t E = static_cast<uint32_t>(router_logits.size(1));
    TORCH_CHECK(E <= 256u && (H % 8u == 0u) && top_k > 0 && top_k <= 32);
    TORCH_CHECK(route_scratch.numel() >= 16);
    const c10::cuda::CUDAGuard guard(x_bf16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    KuiperRouteSplitParams params{
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        router_logits.data_ptr<float>(),
        correction_bias.data_ptr<float>(),
        tier_slot_map.data_ptr<int32_t>(),
        positions.has_value() ? positions->data_ptr<int64_t>() : nullptr,
        frame.data_ptr<int32_t>(),
        sequence.data_ptr<int64_t>(),
        hbm_ids.data_ptr<int32_t>(),
        hbm_weights.data_ptr<float>(),
        host_ids.data_ptr<int32_t>(),
        host_weights.data_ptr<float>(),
        hbm_active_count.data_ptr<int32_t>(),
        hbm_src_slots.data_ptr<int32_t>(),
        hbm_dst_slots.data_ptr<int32_t>(),
        host_active_count.data_ptr<int32_t>(),
        host_src_slots.data_ptr<int32_t>(),
        host_dst_slots.data_ptr<int32_t>(),
        host_headers.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(host_x_bf16.data_ptr()),
        host_peer_ids.data_ptr<int32_t>(),
        host_peer_weights.data_ptr<float>(),
        peer_token_idx.data_ptr<int32_t>(),
        peer_row_count.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(route_scratch.data_ptr()),
        static_cast<uint32_t>(layer_idx),
        static_cast<uint32_t>(host_headers.size(1)),
        static_cast<uint32_t>(host_x_bf16.size(1)),
        H,
        M,
        E,
        static_cast<uint32_t>(num_hbm_slots),
        static_cast<uint32_t>(num_host_slots),
        static_cast<uint32_t>(top_k),
        static_cast<float>(scaling_factor)
    };
    sm103_kuiper_route_reset_kernel<<<1, 32, 0, stream>>>(params.route_scratch, params.peer_row_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    sm103_kuiper_route_tokens_kernel<<<(M + 7u) / 8u, 256, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    sm103_kuiper_route_publish_kernel<<<1, 1, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void sm103_kuiper_scatter_add_fp8_kernel(
    const int32_t* __restrict__ frame_ptr,
    const int32_t* __restrict__ peer_row_count,
    const int32_t* __restrict__ peer_token_idx,
    const uint8_t* __restrict__ host_out_u8,
    __nv_bfloat16* __restrict__ mlp_out,
    uint32_t max_tokens,
    uint32_t hidden_size
) {
    const uint32_t row = blockIdx.x;
    if (static_cast<int32_t>(row) >= *peer_row_count) return;
    const uint32_t frame = static_cast<uint32_t>(frame_ptr[0] & 1);
    const int32_t t = peer_token_idx[row];
    const uint64_t row_stride_bytes = static_cast<uint64_t>(hidden_size) + 16ull;
    const uint8_t* src_row = host_out_u8 + (static_cast<uint64_t>(frame) * max_tokens + row) * row_stride_bytes;
    float scale = 0.0f;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(scale) : "l"(src_row + hidden_size) : "memory");
    const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_v = reinterpret_cast<uint4*>(mlp_out + static_cast<uint64_t>(t) * hidden_size);
    const uint32_t vec16 = hidden_size >> 4; // 16 FP8 bytes -> 2 uint4 BF16 outputs
    for (uint32_t idx = threadIdx.x; idx < vec16; idx += blockDim.x) {
        uint4 vfp8;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(vfp8.x), "=r"(vfp8.y), "=r"(vfp8.z), "=r"(vfp8.w)
                     : "l"(src_v + idx) : "memory");
        const uint8_t* fbytes = reinterpret_cast<const uint8_t*>(&vfp8);
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint4 vcur = dst_v[idx * 2u + half_idx];
            uint4 vout;
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vcur);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int b0 = half_idx * 8 + i * 2;
                __nv_fp8_e4m3 e0, e1;
                e0.__x = fbytes[b0];
                e1.__x = fbytes[b0 + 1];
                const float fp0 = static_cast<float>(e0) * scale;
                const float fp1 = static_cast<float>(e1) * scale;
                const float2 fc = __bfloat1622float2(c2[i]);
                o2[i] = __float22bfloat162_rn(make_float2(fc.x + fp0, fc.y + fp1));
            }
            dst_v[idx * 2u + half_idx] = vout;
        }
    }
}

void launch_kuiper_wait_and_add(
    torch::Tensor frame,
    torch::Tensor sequence,
    torch::Tensor peer_row_count,
    torch::Tensor peer_token_idx,
    torch::Tensor host_headers,
    torch::Tensor host_out_bf16,
    torch::Tensor mlp_out,
    int layer_idx,
    bool compressed_fp8 = false
) {
    TORCH_CHECK(mlp_out.is_cuda() && mlp_out.scalar_type() == torch::kBFloat16 && mlp_out.is_contiguous());
    const uint32_t M = static_cast<uint32_t>(mlp_out.size(0));
    const uint32_t H = static_cast<uint32_t>(mlp_out.size(1));
    TORCH_CHECK(H % 16u == 0u);
    const c10::cuda::CUDAGuard guard(mlp_out.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    sm103_kuiper_wait_done_kernel<<<1, 1, 0, stream>>>(
        frame.data_ptr<int32_t>(),
        sequence.data_ptr<int64_t>(),
        host_headers.data_ptr<int64_t>(),
        static_cast<uint32_t>(host_headers.size(1)),
        static_cast<uint32_t>(layer_idx)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (compressed_fp8) {
        sm103_kuiper_scatter_add_fp8_kernel<<<M, 256, 0, stream>>>(
            frame.data_ptr<int32_t>(),
            peer_row_count.data_ptr<int32_t>(),
            peer_token_idx.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(host_out_bf16.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(mlp_out.data_ptr()),
            static_cast<uint32_t>(host_out_bf16.size(1)),
            H
        );
    } else {
        sm103_kuiper_scatter_add_bf16_kernel<<<M, 256, 0, stream>>>(
            frame.data_ptr<int32_t>(),
            peer_row_count.data_ptr<int32_t>(),
            peer_token_idx.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(host_out_bf16.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(mlp_out.data_ptr()),
            static_cast<uint32_t>(host_out_bf16.size(1)),
            H
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// -----------------------------------------------------------------------------
// 5. Hybrid Kuiper + Parallax Dynamic 3-Tier Router (Dekker RCU + Mover + Peer)
// -----------------------------------------------------------------------------
// Canonical expert partitioning across E = 256 experts:
//   [0, num_host_experts):            movable Rank-0 experts (live_slot_map >= 0 -> Tier 1 HBM, < 0 -> Tier 3 Grace/Staged)
//   [num_host_experts, rank0_experts): pinned Rank-0 HBM experts (live_slot_map >= 0 always)
//   [rank0_experts, num_experts):     static Rank-1 RTX PRO 6000 Tier-2 peer experts (pslot = e - rank0_experts)

struct HybridKuiperRouteParams {
    const __nv_bfloat16* x_bf16;
    const uint8_t* x_fp4;              // [M, H/2] uint8 when compressed_exchange != 0
    const uint8_t* x_sf;               // [M, H/16] uint8 linear row-major when compressed_exchange != 0
    const float* input_global_scale;   // [1] float32 when compressed_exchange != 0
    const float* router_logits;
    const float* correction_bias;
    const int32_t* live_slot_map;      // [rank0_experts]
    const float* scalars_hbm;          // [num_hbm_slots, 4]
    float* hbm_o1;
    float* hbm_o1g;
    float* hbm_o2;
    const int32_t* staged_mask;        // [num_host_experts] or nullptr
    const float* scalars_cold;         // [num_cold_local_experts, 4] or nullptr
    float* cold_o1;
    float* cold_o1g;
    float* cold_o2;
    uint32_t* layer_epoch;
    int32_t* hbm_ids;
    float* hbm_weights;
    int32_t* cold_ids;
    float* cold_weights;
    int32_t* hbm_active_count;
    int32_t* hbm_src_experts;
    int32_t* hbm_dst_slots;
    int32_t* cold_active_count;
    int32_t* cold_src_experts;
    int32_t* cold_dst_slots;
    MoverQueueHeaderMirror* queue_hdr;
    const int64_t* positions;
    const int32_t* frame_ptr;
    const int64_t* seq_ptr;
    int64_t* host_headers;             // [2, num_layers, 4]
    __nv_bfloat16* host_x_bf16;        // [2, max_tokens, H]
    int32_t* host_peer_ids;            // [2, max_tokens, top_k]
    float* host_peer_weights;          // [2, max_tokens, top_k]
    int32_t* peer_token_idx;           // [M]
    int32_t* peer_row_count;           // [1]
    uint32_t layer_idx;
    uint32_t num_layers;
    uint32_t max_tokens;
    uint32_t hidden_size;
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t rank0_experts;
    uint32_t num_host_experts;
    uint32_t num_cold_local_experts;
    uint32_t num_hbm_slots;
    uint32_t top_k;
    float scaling_factor;
    uint32_t max_active_hbm;
    uint32_t max_active_cold;
    uint32_t compressed_exchange;
};

__device__ __forceinline__ void hybrid_route_enter(
    const HybridKuiperRouteParams& p, uint32_t* offload_state
) {
    if (p.layer_epoch != nullptr) {
        [[maybe_unused]] uint32_t old_ep;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ep) : "l"(p.layer_epoch) : "memory");
        asm volatile("fence.sc.gpu;" ::: "memory");
    }
    *p.peer_row_count = 0;
    offload_state[0] = 0u;
    offload_state[1] = 0u;
    if (p.queue_hdr == nullptr || static_cast<uint64_t>(p.num_tokens) * p.top_k > kMaxPredictRoutes) return;
    uint32_t running;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(running) : "l"(&p.queue_hdr->worker_running) : "memory");
    if (running == 0u) return;
    uint32_t tail;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                 : "=r"(tail) : "l"(&p.queue_hdr->predict_tail) : "memory");
    while (true) {
        uint32_t head;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(head) : "l"(&p.queue_hdr->predict_head) : "memory");
        if (tail - head >= kPredictRingSize) return;
        uint32_t observed;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(observed)
                     : "l"(&p.queue_hdr->predict_tail), "r"(tail), "r"(tail + 1u)
                     : "memory");
        if (observed == tail) {
            offload_state[0] = 1u;
            offload_state[1] = tail;
            return;
        }
        tail = observed;
    }
}

__device__ __forceinline__ void hybrid_route_snapshot(
    const HybridKuiperRouteParams& p, int32_t* slot_map, int32_t* staged_map
) {
    const uint32_t tid = threadIdx.x;
    const bool slot_vec4 =
        ((p.rank0_experts & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(p.live_slot_map) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(slot_map) & 15u) == 0u);
    if (slot_vec4) {
        if (tid < 64u) {
            const uint32_t r0_vec4 = p.rank0_experts >> 2;
            int4 vals = make_int4(-1, -1, -1, -1);
            if (tid < r0_vec4) {
                asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                             : "l"(reinterpret_cast<const int4*>(p.live_slot_map) + tid) : "memory");
            }
            reinterpret_cast<int4*>(slot_map)[tid] = vals;
        }
    } else {
        int32_t slot = -1;
        if (tid < p.rank0_experts) {
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                         : "=r"(slot) : "l"(p.live_slot_map + tid) : "memory");
        }
        slot_map[tid] = slot;
    }
    if (staged_map != nullptr) {
        const bool staged_vec4 =
            (p.staged_mask != nullptr) &&
            ((p.num_host_experts & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(p.staged_mask) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(staged_map) & 15u) == 0u);
        if (staged_vec4) {
            if (tid < 64u) {
                const uint32_t host_vec4 = p.num_host_experts >> 2;
                int4 vals = make_int4(0, 0, 0, 0);
                if (tid < host_vec4) {
                    asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(vals.x), "=r"(vals.y), "=r"(vals.z), "=r"(vals.w)
                                 : "l"(reinterpret_cast<const int4*>(p.staged_mask) + tid) : "memory");
                }
                reinterpret_cast<int4*>(staged_map)[tid] = vals;
            }
        } else {
            int32_t sm = 0;
            if (p.staged_mask != nullptr && tid < p.num_host_experts) {
                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                             : "=r"(sm) : "l"(p.staged_mask + tid) : "memory");
            }
            staged_map[tid] = sm;
        }
    }
    if (p.scalars_hbm != nullptr) {
        for (uint32_t s = tid; s < p.num_hbm_slots; s += blockDim.x) {
            float4 sv;
            asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w)
                         : "l"(reinterpret_cast<const float4*>(p.scalars_hbm) + s) : "memory");
            p.hbm_o1[s] = sv.x;
            p.hbm_o1g[s] = sv.y;
            p.hbm_o2[s] = sv.z;
        }
    }
    if (p.scalars_cold != nullptr && tid < p.num_cold_local_experts) {
        float4 scv;
        asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(scv.x), "=f"(scv.y), "=f"(scv.z), "=f"(scv.w)
                     : "l"(reinterpret_cast<const float4*>(p.scalars_cold) + tid) : "memory");
        p.cold_o1[tid] = scv.x;
        p.cold_o1g[tid] = scv.y;
        p.cold_o2[tid] = scv.z;
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
}

template <uint32_t STATIC_TOP_K>
__device__ __forceinline__ void hybrid_route_token(
    const HybridKuiperRouteParams& p, uint32_t t, const int32_t* slot_map, const int32_t* staged_map,
    const float* bias, uint32_t* hbm_mask, uint32_t* cold_mask,
    PredictEntryMirror* pentry
) {
    const uint32_t top_k = STATIC_TOP_K != 0u ? STATIC_TOP_K : p.top_k;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t out_off = static_cast<uint64_t>(t) * top_k + lane;
    if (p.positions != nullptr && p.positions[t] < 0) {
        if (lane < top_k) {
            p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
            p.cold_ids[out_off] = static_cast<int32_t>(p.num_cold_local_experts);
            p.hbm_weights[out_off] = 0.0f;
            p.cold_weights[out_off] = 0.0f;
            if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(-1);
        }
        return;
    }

    float scores[8];
    float choices[8];
    uint32_t alive_mask = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        scores[i] = 0.0f;
        choices[i] = 0.0f;
        if (e < p.num_experts) {
            const float x = p.router_logits[static_cast<uint64_t>(t) * p.num_experts + e];
            scores[i] = 1.0f / (1.0f + expf(-x));
            choices[i] = scores[i] + bias[e];
            alive_mask |= 1u << i;
        }
    }

    uint32_t my_top_id = 0u;
    float my_top_sc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < top_k; ++k) {
        float v = 0.0f;
        uint32_t idx = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            if ((alive_mask & (1u << i)) != 0u &&
                (idx == 0xFFFFFFFFu || choices[i] > v || (choices[i] == v && e < idx))) {
                v = choices[i];
                idx = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (oi != 0xFFFFFFFFu &&
                (idx == 0xFFFFFFFFu || ov > v || (ov == v && oi < idx))) {
                v = ov;
                idx = oi;
            }
        }
        const uint32_t target_i = idx >> 5;
        float lane_sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i == target_i) lane_sc = scores[i];
        }
        const float top_sc = __shfl_sync(0xFFFFFFFFu, lane_sc, idx & 31u);
        if (lane == (idx & 31u)) alive_mask &= ~(1u << (idx >> 5));
        if (lane == k) {
            my_top_id = idx;
            my_top_sc = top_sc;
        }
    }
    float denom = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < top_k; ++k) {
        denom += __shfl_sync(0xFFFFFFFFu, my_top_sc, k);
    }

    int32_t peer_id = -1;
    float peer_w = 0.0f;
    int is_peer = 0;
    if (lane < top_k) {
        const float w = (my_top_sc / (denom + 1.0e-20f)) * p.scaling_factor;
        const uint32_t e = my_top_id;
        if (e >= p.rank0_experts) {
            // Tier 2: static RTX PRO 6000 peer expert.
            p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
            p.hbm_weights[out_off] = 0.0f;
            p.cold_ids[out_off] = static_cast<int32_t>(p.num_cold_local_experts);
            p.cold_weights[out_off] = 0.0f;
            if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(-1);
            peer_id = static_cast<int32_t>(e - p.rank0_experts);
            peer_w = w;
            is_peer = 1;
        } else {
            const int32_t slot = slot_map[e];
            if (pentry != nullptr) pentry->routes[out_off] = static_cast<int16_t>(e);
            if (slot >= 0) {
                // Tier 1: GB300 HBM (pinned or dynamically resident movable).
                p.hbm_ids[out_off] = slot;
                p.hbm_weights[out_off] = w;
                p.cold_ids[out_off] = static_cast<int32_t>(p.num_cold_local_experts);
                p.cold_weights[out_off] = 0.0f;
                atomicOr(hbm_mask + (e >> 5), 1u << (e & 31u));
            } else {
                // Tier 3: Grace HOST_NUMA (or compact TMA-staged HBM during prefill).
                p.hbm_ids[out_off] = static_cast<int32_t>(p.num_hbm_slots);
                p.hbm_weights[out_off] = 0.0f;
                if (p.staged_mask != nullptr && staged_map != nullptr) {
                    const int32_t sm = staged_map[e];
                    if (sm > 0 && static_cast<uint32_t>(sm - 1) < p.num_cold_local_experts) {
                        p.cold_ids[out_off] = sm - 1;
                        p.cold_weights[out_off] = w;
                        atomicOr(cold_mask + (e >> 5), 1u << (e & 31u));
                    } else {
                        p.cold_ids[out_off] = static_cast<int32_t>(p.num_cold_local_experts);
                        p.cold_weights[out_off] = 0.0f;
                    }
                } else {
                    p.cold_ids[out_off] = static_cast<int32_t>(e);
                    p.cold_weights[out_off] = w;
                    atomicOr(cold_mask + (e >> 5), 1u << (e & 31u));
                }
            }
        }
    }

    const uint32_t peer_ballot = __ballot_sync(0xFFFFFFFFu, is_peer != 0);
    if (peer_ballot != 0u) {
        int32_t row = 0;
        uint32_t frame = 0u;
        if (lane == 0u) {
            row = atomicAdd(p.peer_row_count, 1);
            p.peer_token_idx[row] = static_cast<int32_t>(t);
            frame = static_cast<uint32_t>(p.frame_ptr[0] & 1);
        }
        row = __shfl_sync(0xFFFFFFFFu, row, 0);
        frame = __shfl_sync(0xFFFFFFFFu, frame, 0);
        const uint64_t f_tok = static_cast<uint64_t>(frame) * p.max_tokens + static_cast<uint64_t>(row);
        if (lane < top_k) {
            p.host_peer_ids[f_tok * top_k + lane] = peer_id;
            p.host_peer_weights[f_tok * top_k + lane] = peer_w;
        }
        if (p.compressed_exchange != 0u) {
            // Compact NVFP4 uplink: [x_fp4 (H/2 B), x_sf (H/16 B)] -> 3456 B/row for H=6144 (3.56x smaller than BF16).
            const uint32_t fp4_bytes = p.hidden_size >> 1;
            const uint32_t sf_bytes = p.hidden_size >> 4;
            const uint64_t row_stride_bytes = static_cast<uint64_t>(fp4_bytes) + static_cast<uint64_t>(sf_bytes);
            uint8_t* dst_row = reinterpret_cast<uint8_t*>(p.host_x_bf16) + f_tok * row_stride_bytes;
            const uint4* src_fp4 = reinterpret_cast<const uint4*>(p.x_fp4 + static_cast<uint64_t>(t) * fp4_bytes);
            uint4* dst_fp4 = reinterpret_cast<uint4*>(dst_row);
            const uint32_t fp4_vec16 = fp4_bytes >> 4;
            for (uint32_t idx = lane; idx < fp4_vec16; idx += 32u) {
                dst_fp4[idx] = src_fp4[idx];
            }
            const uint4* src_sf = reinterpret_cast<const uint4*>(p.x_sf + static_cast<uint64_t>(t) * sf_bytes);
            uint4* dst_sf = reinterpret_cast<uint4*>(dst_row + fp4_bytes);
            const uint32_t sf_vec16 = sf_bytes >> 4;
            for (uint32_t idx = lane; idx < sf_vec16; idx += 32u) {
                dst_sf[idx] = src_sf[idx];
            }
        } else {
            const uint32_t vec8 = p.hidden_size >> 3;
            const uint4* src_v = reinterpret_cast<const uint4*>(p.x_bf16 + static_cast<uint64_t>(t) * p.hidden_size);
            uint4* dst_v = reinterpret_cast<uint4*>(p.host_x_bf16 + f_tok * p.hidden_size);
            for (uint32_t idx = lane; idx < vec8; idx += 32u) {
                dst_v[idx] = src_v[idx];
            }
        }
    }
}

__device__ __forceinline__ void hybrid_route_token(
    const HybridKuiperRouteParams& p, uint32_t t, const int32_t* slot_map, const int32_t* staged_map,
    const float* bias, uint32_t* hbm_mask, uint32_t* cold_mask,
    PredictEntryMirror* pentry
) {
    if (p.top_k == 8u) {
        hybrid_route_token<8u>(p, t, slot_map, staged_map, bias, hbm_mask, cold_mask, pentry);
    } else {
        hybrid_route_token<0u>(p, t, slot_map, staged_map, bias, hbm_mask, cold_mask, pentry);
    }
}

__device__ __forceinline__ void hybrid_route_compact_publish(
    const HybridKuiperRouteParams& p, const int32_t* slot_map, const int32_t* staged_map,
    const uint32_t* hbm_mask, const uint32_t* cold_mask, const uint32_t* offload_state
) {
    // 1. Release Rank 1 (RTX PRO 6000) IMMEDIATELY so PCIe wakeup overlaps local compaction & FP4 quant.
    const uint64_t frame = static_cast<uint64_t>(p.frame_ptr[0] & 1);
    const uint64_t seq = static_cast<uint64_t>(p.seq_ptr[0]);
    const int64_t rows = static_cast<int64_t>(*p.peer_row_count);
    int64_t* hdr = p.host_headers + (frame * p.num_layers + p.layer_idx) * 4ull;
    hdr[1] = rows;
    if (p.compressed_exchange != 0u && p.input_global_scale != nullptr) {
        const float inv_gs = 1.0f / p.input_global_scale[0];
        hdr[3] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(inv_gs)));
    }
    asm volatile("fence.sc.sys;" ::: "memory");
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(hdr), "l"(seq) : "memory");

    // 2. Compact active HBM and Cold expert lists for CSF scale expansion.
    uint32_t h_cnt = 0u;
    uint32_t c_cnt = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) {
        uint32_t hm = hbm_mask[w];
        while (hm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(hm)) - 1);
            hm &= hm - 1u;
            const int32_t e = static_cast<int32_t>((w << 5) | bit);
            if (h_cnt < p.max_active_hbm) {
                p.hbm_src_experts[h_cnt] = e;
                p.hbm_dst_slots[h_cnt++] = slot_map[e];
            }
        }
        uint32_t cm = cold_mask[w];
        while (cm != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
            cm &= cm - 1u;
            const int32_t e = static_cast<int32_t>((w << 5) | bit);
            if (c_cnt < p.max_active_cold) {
                p.cold_src_experts[c_cnt] = e;
                p.cold_dst_slots[c_cnt++] = (p.staged_mask != nullptr && staged_map != nullptr)
                    ? (staged_map[e] - 1)
                    : e;
            }
        }
    }
    *p.hbm_active_count = static_cast<int32_t>(h_cnt);
    *p.cold_active_count = static_cast<int32_t>(c_cnt);
    if (offload_state[0] != 0u) {
        PredictEntryMirror* entry = &p.queue_hdr->predict_ring[offload_state[1] & kPredictRingMask];
        entry->layer_idx = p.layer_idx;
        entry->num_routes = p.num_tokens * p.top_k;
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(&entry->seq), "r"(offload_state[1] + 1u) : "memory");
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void sm103_glm_route_split_hybrid_kernel(HybridKuiperRouteParams p) {
    __shared__ __align__(16) int32_t s_slot[256];
    __shared__ __align__(16) int32_t s_staged[256];
    __shared__ float s_bias[256];
    __shared__ uint32_t s_hbm_mask[8], s_cold_mask[8], s_offload_state[2];
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) hybrid_route_enter(p, s_offload_state);
    if (tid < 8u) {
        s_hbm_mask[tid] = 0u;
        s_cold_mask[tid] = 0u;
    }
    __syncthreads();
    hybrid_route_snapshot(p, s_slot, p.staged_mask != nullptr ? s_staged : nullptr);
    if (tid < p.num_experts) s_bias[tid] = p.correction_bias[tid];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    PredictEntryMirror* entry = s_offload_state[0] != 0u
        ? &p.queue_hdr->predict_ring[s_offload_state[1] & kPredictRingMask] : nullptr;
    const int32_t* staged_ptr = p.staged_mask != nullptr ? s_staged : nullptr;
    for (uint32_t t = tid >> 5; t < p.num_tokens; t += 8u) {
        hybrid_route_token(p, t, s_slot, staged_ptr, s_bias, s_hbm_mask, s_cold_mask, entry);
    }
    __syncthreads();
    if (tid == 0u) hybrid_route_compact_publish(p, s_slot, staged_ptr, s_hbm_mask, s_cold_mask, s_offload_state);
}

__global__ void sm103_glm_route_hybrid_enter_kernel(HybridKuiperRouteParams p, int32_t* scratch) {
    const uint32_t tid = threadIdx.x;
    auto* words = reinterpret_cast<uint32_t*>(scratch);
    if (tid == 0u) hybrid_route_enter(p, words + 272);
    __syncthreads();
    hybrid_route_snapshot(p, scratch, p.staged_mask != nullptr ? (scratch + 274) : nullptr);
    if (tid < 16u) words[256u + tid] = 0u;
    __syncthreads();
    if (tid == 0u) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

__global__ void sm103_glm_route_hybrid_parallel_kernel(HybridKuiperRouteParams p, int32_t* scratch) {
    __shared__ int32_t s_slot[256];
    __shared__ int32_t s_staged[256];
    __shared__ float s_bias[256];
    __shared__ uint32_t s_hbm_mask[8], s_cold_mask[8], s_offload_state[2];
    const uint32_t tid = threadIdx.x;
    auto* words = reinterpret_cast<uint32_t*>(scratch);
    s_slot[tid] = scratch[tid];
    if (p.staged_mask != nullptr) s_staged[tid] = scratch[274u + tid];
    if (tid < p.num_experts) s_bias[tid] = p.correction_bias[tid];
    if (tid < 2u) s_offload_state[tid] = words[272u + tid];
    if (tid < 8u) {
        s_hbm_mask[tid] = 0u;
        s_cold_mask[tid] = 0u;
    }
    __syncthreads();
    PredictEntryMirror* entry = s_offload_state[0] != 0u
        ? &p.queue_hdr->predict_ring[s_offload_state[1] & kPredictRingMask] : nullptr;
    const int32_t* staged_ptr = p.staged_mask != nullptr ? s_staged : nullptr;
    const uint32_t t = blockIdx.x * 8u + (tid >> 5);
    if (t < p.num_tokens) hybrid_route_token(p, t, s_slot, staged_ptr, s_bias, s_hbm_mask, s_cold_mask, entry);
    __syncthreads();
    if (tid < 8u) {
        if (s_hbm_mask[tid] != 0u) atomicOr(words + 256u + tid, s_hbm_mask[tid]);
        if (s_cold_mask[tid] != 0u) atomicOr(words + 264u + tid, s_cold_mask[tid]);
    }
}

__global__ void sm103_glm_route_hybrid_publish_kernel(HybridKuiperRouteParams p, const int32_t* scratch) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0u) {
        const auto* words = reinterpret_cast<const uint32_t*>(scratch);
        const int32_t* staged_ptr = p.staged_mask != nullptr ? (scratch + 274) : nullptr;
        hybrid_route_compact_publish(p, scratch, staged_ptr, words + 256, words + 264, words + 272);
    }
}

void launch_glm_route_split_hybrid(
    torch::Tensor x_bf16,
    torch::Tensor router_logits,
    torch::Tensor correction_bias,
    torch::Tensor live_slot_map,
    c10::optional<torch::Tensor> scalars_hbm,
    c10::optional<torch::Tensor> hbm_o1,
    c10::optional<torch::Tensor> hbm_o1g,
    c10::optional<torch::Tensor> hbm_o2,
    c10::optional<torch::Tensor> layer_epoch,
    torch::Tensor frame,
    torch::Tensor sequence,
    torch::Tensor hbm_ids,
    torch::Tensor hbm_weights,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor hbm_active_count,
    torch::Tensor hbm_src_experts,
    torch::Tensor hbm_dst_slots,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor cold_dst_slots,
    torch::Tensor host_headers,
    torch::Tensor host_x_bf16,
    torch::Tensor host_peer_ids,
    torch::Tensor host_peer_weights,
    torch::Tensor peer_token_idx,
    torch::Tensor peer_row_count,
    c10::optional<torch::Tensor> queue_header,
    int layer_idx,
    int rank0_experts,
    int num_hbm_slots,
    int num_host_experts,
    int top_k,
    double scaling_factor,
    c10::optional<torch::Tensor> positions = c10::nullopt,
    c10::optional<torch::Tensor> route_scratch = c10::nullopt,
    c10::optional<torch::Tensor> staged_mask = c10::nullopt,
    c10::optional<torch::Tensor> scalars_cold = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1 = c10::nullopt,
    c10::optional<torch::Tensor> cold_o1g = c10::nullopt,
    c10::optional<torch::Tensor> cold_o2 = c10::nullopt,
    int num_cold_local_experts = -1,
    c10::optional<torch::Tensor> x_fp4 = c10::nullopt,
    c10::optional<torch::Tensor> x_sf = c10::nullopt,
    c10::optional<torch::Tensor> input_global_scale = c10::nullopt,
    bool compressed_exchange = false
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.is_contiguous());
    TORCH_CHECK(router_logits.is_cuda() && router_logits.scalar_type() == torch::kFloat && router_logits.is_contiguous());
    TORCH_CHECK(correction_bias.is_cuda() && correction_bias.scalar_type() == torch::kFloat && correction_bias.is_contiguous());
    TORCH_CHECK(live_slot_map.is_cuda() && live_slot_map.scalar_type() == torch::kInt && live_slot_map.is_contiguous());
    const uint32_t M = static_cast<uint32_t>(router_logits.size(0));
    const uint32_t E = static_cast<uint32_t>(router_logits.size(1));
    const uint32_t H = static_cast<uint32_t>(x_bf16.size(1));
    const uint32_t r0_E = static_cast<uint32_t>(rank0_experts);
    const uint32_t host_E = static_cast<uint32_t>(num_host_experts);
    const uint32_t cold_local_E = num_cold_local_experts < 0 ? host_E : static_cast<uint32_t>(num_cold_local_experts);
    TORCH_CHECK(E >= 1u && E <= 256u && (H % 256u == 0u) && top_k >= 1 && top_k <= 16 && static_cast<uint32_t>(top_k) <= E);
    TORCH_CHECK(r0_E >= 1u && r0_E <= E && host_E >= 1u && host_E <= r0_E && cold_local_E >= 1u && cold_local_E <= r0_E);
    TORCH_CHECK(num_hbm_slots >= 0 && static_cast<uint32_t>(num_hbm_slots) <= r0_E);
    TORCH_CHECK(correction_bias.numel() == E && live_slot_map.numel() >= r0_E);
    if (scalars_hbm.has_value()) {
        TORCH_CHECK(hbm_o1.has_value() && hbm_o1g.has_value() && hbm_o2.has_value(),
                    "scalars_hbm requires all three HBM scalar outputs");
        TORCH_CHECK(scalars_hbm->is_contiguous() && scalars_hbm->numel() >= static_cast<int64_t>(num_hbm_slots) * 4 &&
                    reinterpret_cast<uintptr_t>(scalars_hbm->data_ptr()) % 16 == 0,
                    "scalars_hbm must be 16-byte aligned");
    }
    if (scalars_cold.has_value()) {
        TORCH_CHECK(cold_o1.has_value() && cold_o1g.has_value() && cold_o2.has_value(),
                    "scalars_cold requires all three cold scalar outputs");
        TORCH_CHECK(scalars_cold->is_contiguous() && scalars_cold->numel() >= static_cast<int64_t>(cold_local_E) * 4 &&
                    reinterpret_cast<uintptr_t>(scalars_cold->data_ptr()) % 16 == 0,
                    "scalars_cold must be 16-byte aligned");
    }
    if (compressed_exchange) {
        TORCH_CHECK(x_fp4.has_value() && x_sf.has_value() && input_global_scale.has_value(),
                    "compressed_exchange requires x_fp4, x_sf, and input_global_scale");
    }
    if (M >= 32u) {
        const int64_t min_scratch = staged_mask.has_value() ? 530 : 274;
        TORCH_CHECK(route_scratch.has_value() && route_scratch->numel() >= min_scratch);
    }
    const c10::cuda::CUDAGuard guard(router_logits.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    HybridKuiperRouteParams params = {
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        compressed_exchange ? x_fp4->data_ptr<uint8_t>() : nullptr,
        compressed_exchange ? x_sf->data_ptr<uint8_t>() : nullptr,
        compressed_exchange ? input_global_scale->data_ptr<float>() : nullptr,
        router_logits.data_ptr<float>(),
        correction_bias.data_ptr<float>(),
        live_slot_map.data_ptr<int32_t>(),
        scalars_hbm.has_value() ? scalars_hbm->data_ptr<float>() : nullptr,
        hbm_o1.has_value() ? hbm_o1->data_ptr<float>() : nullptr,
        hbm_o1g.has_value() ? hbm_o1g->data_ptr<float>() : nullptr,
        hbm_o2.has_value() ? hbm_o2->data_ptr<float>() : nullptr,
        staged_mask.has_value() ? staged_mask->data_ptr<int32_t>() : nullptr,
        scalars_cold.has_value() ? scalars_cold->data_ptr<float>() : nullptr,
        cold_o1.has_value() ? cold_o1->data_ptr<float>() : nullptr,
        cold_o1g.has_value() ? cold_o1g->data_ptr<float>() : nullptr,
        cold_o2.has_value() ? cold_o2->data_ptr<float>() : nullptr,
        layer_epoch.has_value() ? reinterpret_cast<uint32_t*>(layer_epoch->data_ptr()) : nullptr,
        hbm_ids.data_ptr<int32_t>(),
        hbm_weights.data_ptr<float>(),
        cold_ids.data_ptr<int32_t>(),
        cold_weights.data_ptr<float>(),
        hbm_active_count.data_ptr<int32_t>(),
        hbm_src_experts.data_ptr<int32_t>(),
        hbm_dst_slots.data_ptr<int32_t>(),
        cold_active_count.data_ptr<int32_t>(),
        cold_src_experts.data_ptr<int32_t>(),
        cold_dst_slots.data_ptr<int32_t>(),
        queue_header.has_value() ? reinterpret_cast<MoverQueueHeaderMirror*>(queue_header->data_ptr()) : nullptr,
        positions.has_value() ? positions->data_ptr<int64_t>() : nullptr,
        frame.data_ptr<int32_t>(),
        sequence.data_ptr<int64_t>(),
        host_headers.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(host_x_bf16.data_ptr()),
        host_peer_ids.data_ptr<int32_t>(),
        host_peer_weights.data_ptr<float>(),
        peer_token_idx.data_ptr<int32_t>(),
        peer_row_count.data_ptr<int32_t>(),
        static_cast<uint32_t>(layer_idx),
        static_cast<uint32_t>(host_headers.size(1)),
        static_cast<uint32_t>(host_x_bf16.size(1)),
        H,
        M,
        E,
        r0_E,
        host_E,
        cold_local_E,
        static_cast<uint32_t>(num_hbm_slots),
        static_cast<uint32_t>(top_k),
        static_cast<float>(scaling_factor),
        static_cast<uint32_t>(hbm_src_experts.numel()),
        static_cast<uint32_t>(cold_src_experts.numel()),
        compressed_exchange ? 1u : 0u
    };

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

    cudaError_t err;
    if (M < 32u) {
        err = cudaLaunchKernelEx(&config, sm103_glm_route_split_hybrid_kernel, params);
    } else {
        int32_t* scratch = route_scratch->data_ptr<int32_t>();
        sm103_glm_route_hybrid_enter_kernel<<<1, 256, 0, stream>>>(params, scratch);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        sm103_glm_route_hybrid_parallel_kernel<<<(static_cast<uint64_t>(M) + 7u) / 8u, 256, 0, stream>>>(params, scratch);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        config.blockDim = dim3(1u, 1u, 1u);
        err = cudaLaunchKernelEx(&config, sm103_glm_route_hybrid_publish_kernel, params, static_cast<const int32_t*>(scratch));
    }
    TORCH_CHECK(err == cudaSuccess, "launch_glm_route_split_hybrid failed: ", cudaGetErrorString(err));
}

// ============================================================================
// Low/Mid-M (M <= 128) 2-stage 1D-TMA (cp.async.bulk) fused GraceCold SiTU
// NVFP4 MoE for H=4608, I=2304. Packs active (expert, token) pairs tightly
// into [max_pairs, 2304], reads pre-expanded Grace HOST_NUMA weights and
// F8_128x4 scales with L2::evict_first, exits in < 1.5 us when nc == 0, and
// saturates Grace C2C bandwidth concurrently behind HBM MoE.
// ============================================================================

namespace {

constexpr int kGraceColdMaxM = 128;
constexpr int kGraceColdMaxExperts = 384;
constexpr int kGraceColdH = 4608;
constexpr int kGraceColdI = 2304;
constexpr int kGraceColdTiles128 = 36;  // 4608 / 128
constexpr size_t kGraceColdFc1Smem = 147456;
constexpr size_t kGraceColdFc2Smem = 73728;

__device__ __forceinline__ uint32_t gc_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void gc_mbar_init(uint64_t* mbar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(gc_smem_u32(mbar)), "r"(count) : "memory");
}

__device__ __forceinline__ void gc_mbar_wait(uint64_t* mbar, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "GC_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra GC_WAIT_%=;\n"
        "}\n"
        :: "r"(gc_smem_u32(mbar)), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void gc_tma_copy_1d_ef(
    void* dst_smem, const void* src_gmem, uint32_t nbytes, uint64_t* mbar, uint64_t policy
) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%2], [%3], %1, [%0], %4;\n"
        :: "r"(gc_smem_u32(mbar)), "r"(nbytes), "r"(gc_smem_u32(dst_smem)), "l"(src_gmem), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ float2 gc_e4m3x2_to_f32x2(uint16_t raw2) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

struct GcUnpacked16H2 {
    __half2 w[8];
};

__device__ __forceinline__ GcUnpacked16H2 gc_unpack16_e2m1(uint32_t p0, uint32_t p1) {
    GcUnpacked16H2 u;
    const __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p0 & 0xFFu), __NV_E2M1);
    const __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p0 >> 8) & 0xFFu), __NV_E2M1);
    const __half2_raw r2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p0 >> 16) & 0xFFu), __NV_E2M1);
    const __half2_raw r3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p0 >> 24) & 0xFFu), __NV_E2M1);
    const __half2_raw r4 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p1 & 0xFFu), __NV_E2M1);
    const __half2_raw r5 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 8) & 0xFFu), __NV_E2M1);
    const __half2_raw r6 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 16) & 0xFFu), __NV_E2M1);
    const __half2_raw r7 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 24) & 0xFFu), __NV_E2M1);
    u.w[0] = *reinterpret_cast<const __half2*>(&r0);
    u.w[1] = *reinterpret_cast<const __half2*>(&r1);
    u.w[2] = *reinterpret_cast<const __half2*>(&r2);
    u.w[3] = *reinterpret_cast<const __half2*>(&r3);
    u.w[4] = *reinterpret_cast<const __half2*>(&r4);
    u.w[5] = *reinterpret_cast<const __half2*>(&r5);
    u.w[6] = *reinterpret_cast<const __half2*>(&r6);
    u.w[7] = *reinterpret_cast<const __half2*>(&r7);
    return u;
}

__device__ __forceinline__ float gc_dot16_h2(const GcUnpacked16H2& u, const __half2* a8, float scale) {
    __half2 acc = __hmul2(u.w[0], a8[0]);
    acc = __hfma2(u.w[1], a8[1], acc);
    acc = __hfma2(u.w[2], a8[2], acc);
    acc = __hfma2(u.w[3], a8[3], acc);
    acc = __hfma2(u.w[4], a8[4], acc);
    acc = __hfma2(u.w[5], a8[5], acc);
    acc = __hfma2(u.w[6], a8[6], acc);
    acc = __hfma2(u.w[7], a8[7], acc);
    const float2 f = __half22float2(acc);
    return (f.x + f.y) * scale;
}

__device__ __forceinline__ float gc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gc_situ_act(float u, float g, float gate_beta, float linear_beta) {
    const float u_cap = linear_beta * tanhf(u * (1.0f / linear_beta));
    const float g_cap = gate_beta * tanhf(g * (1.0f / gate_beta)) * (1.0f / (1.0f + __expf(-g)));
    return u_cap * g_cap;
}

__device__ __forceinline__ void gc_bf16_to_h2_vec8(const uint4* src, __half2* dst) {
    const uint4 v = *src;
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b[i]);
        f.x = fminf(fmaxf(f.x, -65000.0f), 65000.0f);
        f.y = fminf(fmaxf(f.y, -65000.0f), 65000.0f);
        dst[i] = __float22half2_rn(f);
    }
}

} // namespace

__global__ void __launch_bounds__(256, 1)
sm103_grace_cold_route_pack_kernel(
    const int32_t* __restrict__ cold_ids,
    const float* __restrict__ cold_weights,
    const int32_t* __restrict__ cold_active_count,
    const int32_t* __restrict__ cold_src_experts,
    int32_t* __restrict__ route_tok_idx,
    float* __restrict__ route_tok_wt,
    int32_t* __restrict__ route_tok_off,
    int M,
    int top_k,
    int max_pairs
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int nc = *cold_active_count;
    if (nc <= 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    if (nc > kGraceColdMaxExperts) nc = kGraceColdMaxExperts;

    __shared__ int32_t s_e2ci[kGraceColdMaxExperts];
    __shared__ int32_t s_cnt[kGraceColdMaxExperts];
    __shared__ int32_t s_off[kGraceColdMaxExperts + 1];

    const int tid = threadIdx.x;
    for (int i = tid; i < kGraceColdMaxExperts; i += 256) {
        s_e2ci[i] = -1;
        s_cnt[i] = 0;
    }
    __syncthreads();

    for (int ci = tid; ci < nc; ci += 256) {
        const int e = cold_src_experts[ci];
        if (e >= 0 && e < kGraceColdMaxExperts) {
            s_e2ci[e] = ci;
        }
    }
    __syncthreads();

    const int total_mk = M * top_k;
    for (int idx = tid; idx < total_mk; idx += 256) {
        const int e = cold_ids[idx];
        if (e >= 0 && e < kGraceColdMaxExperts) {
            const int ci = s_e2ci[e];
            if (ci >= 0) {
                atomicAdd(&s_cnt[ci], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int ci = 0; ci < nc; ++ci) {
            s_off[ci] = sum;
            route_tok_off[ci] = sum;
            int c = s_cnt[ci];
            if (c > kGraceColdMaxM) c = kGraceColdMaxM;
            if (sum + c > max_pairs) c = (max_pairs > sum) ? (max_pairs - sum) : 0;
            sum += c;
            s_cnt[ci] = 0;
        }
        s_off[nc] = sum;
        route_tok_off[nc] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < total_mk; idx += 256) {
        const int e = cold_ids[idx];
        if (e >= 0 && e < kGraceColdMaxExperts) {
            const int ci = s_e2ci[e];
            if (ci >= 0) {
                const int cap = s_off[ci + 1] - s_off[ci];
                const int pos = atomicAdd(&s_cnt[ci], 1);
                if (pos < cap) {
                    const int out_idx = s_off[ci] + pos;
                    route_tok_idx[out_idx] = idx / top_k;
                    route_tok_wt[out_idx] = cold_weights[idx];
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(256, 1)
sm103_grace_cold_fc1_situ_tma_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ cold_active_count,
    const int32_t* __restrict__ cold_src_experts,
    const uint8_t* __restrict__ w13_host,
    const uint8_t* __restrict__ w13_scale_host,
    const float* __restrict__ cold_o1g,
    const float* __restrict__ input_global_scale,
    __nv_bfloat16* __restrict__ mid_buf,
    const int32_t* __restrict__ route_tok_idx,
    const int32_t* __restrict__ route_tok_off,
    float gate_beta,
    float linear_beta
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int nc = *cold_active_count;
    if (nc <= 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    if (nc > kGraceColdMaxExperts) nc = kGraceColdMaxExperts;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __half2 (*s_x)[kGraceColdH / 2] = reinterpret_cast<__half2 (*)[kGraceColdH / 2]>(dyn_smem);
    uint8_t* s_sf = dyn_smem + 36864;
    uint8_t* s_w[2] = { dyn_smem + 73728, dyn_smem + 110592 };

    __shared__ __align__(8) uint64_t mbar_sf;
    __shared__ __align__(8) uint64_t mbar_w[2];
    __shared__ int32_t s_tok_m[kGraceColdMaxM];
    __shared__ int32_t s_tcnt;
    __shared__ int32_t s_toff;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        gc_mbar_init(&mbar_sf, 1);
        gc_mbar_init(&mbar_w[0], 1);
        gc_mbar_init(&mbar_w[1], 1);
    }
    __syncthreads();

    uint64_t ef_policy = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_policy));
    const float a1_gs = *input_global_scale;

    uint32_t phase_sf = 0u;
    uint32_t phase_w[2] = {0u, 0u};

    constexpr uint64_t kW13ExpertBytes = static_cast<uint64_t>(2 * kGraceColdI) * (kGraceColdH / 2);
    constexpr uint64_t kS13ExpertBytes = static_cast<uint64_t>(2 * kGraceColdI) * (kGraceColdH / 16);
    constexpr uint32_t kSfTileBytes = 72u * 512u;
    constexpr uint32_t kSlabBytes = 16u * (kGraceColdH / 2);

    const bool split_half = (nc == 1 && gridDim.x >= 72);
    const int total_items = split_half ? 72 : (nc * kGraceColdTiles128);
    int loaded_ci = -1;

    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int ci = split_half ? 0 : (item / kGraceColdTiles128);
        const int tile_r = split_half ? (item >> 1) : (item - ci * kGraceColdTiles128);
        const int slab_begin = split_half ? ((item & 1) * 4) : 0;
        const int slab_end = split_half ? (slab_begin + 4) : 8;

        const int e = cold_src_experts[ci];
        if (ci != loaded_ci) {
            if (tid == 0) {
                const int off = route_tok_off[ci];
                s_toff = off;
                s_tcnt = route_tok_off[ci + 1] - off;
            }
            __syncthreads();
            const int off = s_toff;
            const int cnt = s_tcnt;
            for (int t = tid; t < cnt; t += 256) {
                s_tok_m[t] = route_tok_idx[off + t];
            }
            __syncthreads();
            loaded_ci = ci;
        }
        const int tcnt = s_tcnt;
        if (tcnt <= 0) continue;

        const uint8_t* w13_e = w13_host + static_cast<uint64_t>(e) * kW13ExpertBytes;
        const uint8_t* s13_e = w13_scale_host + static_cast<uint64_t>(e) * kS13ExpertBytes;
        const float w13_gs = cold_o1g[e] * a1_gs;
        __nv_bfloat16* mid_e = mid_buf + static_cast<int64_t>(s_toff) * kGraceColdI;
        const uint8_t* tile_w_base = w13_e + static_cast<uint64_t>(tile_r) * (128ull * (kGraceColdH / 2));

        if (tid == 0) {
            gc_tma_copy_1d_ef(s_sf, s13_e + static_cast<uint64_t>(tile_r) * kSfTileBytes, kSfTileBytes, &mbar_sf, ef_policy);
            gc_tma_copy_1d_ef(s_w[0], tile_w_base + static_cast<uint64_t>(slab_begin) * kSlabBytes, kSlabBytes, &mbar_w[0], ef_policy);
        }

        for (int tb = 0; tb < tcnt; tb += 4) {
            const int bsz = (tcnt - tb) < 4 ? (tcnt - tb) : 4;
            for (int t = 0; t < bsz; ++t) {
                const uint4* src = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(s_tok_m[tb + t]) * kGraceColdH);
                __half2* dst = s_x[t];
                for (int i = tid; i < kGraceColdH / 8; i += 256) {
                    gc_bf16_to_h2_vec8(src + i, dst + i * 4);
                }
            }
            __syncthreads();

            if (tb == 0) {
                gc_mbar_wait(&mbar_sf, phase_sf);
                phase_sf ^= 1u;
            } else if (tid == 0) {
                gc_tma_copy_1d_ef(s_w[0], tile_w_base + static_cast<uint64_t>(slab_begin) * kSlabBytes, kSlabBytes, &mbar_w[0], ef_policy);
            }

            #pragma unroll 1
            for (int s_idx = 0; s_idx < (slab_end - slab_begin); ++s_idx) {
                const int slab = slab_begin + s_idx;
                const int cur = s_idx & 1;
                const int nxt = cur ^ 1;
                if (s_idx + 1 < (slab_end - slab_begin) && tid == 0) {
                    gc_tma_copy_1d_ef(
                        s_w[nxt],
                        tile_w_base + static_cast<uint64_t>(slab + 1) * kSlabBytes,
                        kSlabBytes,
                        &mbar_w[nxt],
                        ef_policy
                    );
                }
                gc_mbar_wait(&mbar_w[cur], phase_w[cur]);
                phase_w[cur] ^= 1u;

                const int r128_up = (slab << 4) + warp;
                const int r128_gt = r128_up + 8;
                const uint8_t* up_smem = s_w[cur] + warp * (kGraceColdH / 2);
                const uint8_t* gt_smem = s_w[cur] + (warp + 8) * (kGraceColdH / 2);

                const uint32_t sf_up_base = ((r128_up & 31u) << 4) | ((r128_up >> 5) << 2);
                const uint32_t sf_gt_base = ((r128_gt & 31u) << 4) | ((r128_gt >> 5) << 2);

                float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
                float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

                #pragma unroll
                for (int k32 = lane; k32 < (kGraceColdH / 32); k32 += 32) {
                    const uint4 wu = *reinterpret_cast<const uint4*>(up_smem + (k32 << 4));
                    const uint4 wg = *reinterpret_cast<const uint4*>(gt_smem + (k32 << 4));
                    const uint32_t sf_col = static_cast<uint32_t>(k32 << 1);
                    const uint32_t grp_off = (sf_col >> 2) << 9;
                    const uint32_t c4 = sf_col & 3u;
                    const float2 su = gc_e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(s_sf + grp_off + sf_up_base + c4));
                    const float2 sg = gc_e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(s_sf + grp_off + sf_gt_base + c4));

                    const GcUnpacked16H2 wu_a = gc_unpack16_e2m1(wu.x, wu.y);
                    const GcUnpacked16H2 wu_b = gc_unpack16_e2m1(wu.z, wu.w);
                    const GcUnpacked16H2 wg_a = gc_unpack16_e2m1(wg.x, wg.y);
                    const GcUnpacked16H2 wg_b = gc_unpack16_e2m1(wg.z, wg.w);

                    const int x_off = k32 << 4;
                    u0 += gc_dot16_h2(wu_a, &s_x[0][x_off], su.x) + gc_dot16_h2(wu_b, &s_x[0][x_off + 8], su.y);
                    g0 += gc_dot16_h2(wg_a, &s_x[0][x_off], sg.x) + gc_dot16_h2(wg_b, &s_x[0][x_off + 8], sg.y);
                    if (bsz > 1) {
                        u1 += gc_dot16_h2(wu_a, &s_x[1][x_off], su.x) + gc_dot16_h2(wu_b, &s_x[1][x_off + 8], su.y);
                        g1 += gc_dot16_h2(wg_a, &s_x[1][x_off], sg.x) + gc_dot16_h2(wg_b, &s_x[1][x_off + 8], sg.y);
                    }
                    if (bsz > 2) {
                        u2 += gc_dot16_h2(wu_a, &s_x[2][x_off], su.x) + gc_dot16_h2(wu_b, &s_x[2][x_off + 8], su.y);
                        g2 += gc_dot16_h2(wg_a, &s_x[2][x_off], sg.x) + gc_dot16_h2(wg_b, &s_x[2][x_off + 8], sg.y);
                    }
                    if (bsz > 3) {
                        u3 += gc_dot16_h2(wu_a, &s_x[3][x_off], su.x) + gc_dot16_h2(wu_b, &s_x[3][x_off + 8], su.y);
                        g3 += gc_dot16_h2(wg_a, &s_x[3][x_off], sg.x) + gc_dot16_h2(wg_b, &s_x[3][x_off + 8], sg.y);
                    }
                }
                u0 = gc_warp_sum(u0); g0 = gc_warp_sum(g0);
                if (bsz > 1) { u1 = gc_warp_sum(u1); g1 = gc_warp_sum(g1); }
                if (bsz > 2) { u2 = gc_warp_sum(u2); g2 = gc_warp_sum(g2); }
                if (bsz > 3) { u3 = gc_warp_sum(u3); g3 = gc_warp_sum(g3); }

                if (lane == 0) {
                    const int b32 = (tile_r << 2) + (slab >> 1);
                    const int odd = slab & 1;
                    const int logical_j = (b32 << 4) + (warp << 1) + odd;
                    mid_e[(tb + 0) * kGraceColdI + logical_j] = __float2bfloat16_rn(gc_situ_act(u0 * w13_gs, g0 * w13_gs, gate_beta, linear_beta));
                    if (bsz > 1) mid_e[(tb + 1) * kGraceColdI + logical_j] = __float2bfloat16_rn(gc_situ_act(u1 * w13_gs, g1 * w13_gs, gate_beta, linear_beta));
                    if (bsz > 2) mid_e[(tb + 2) * kGraceColdI + logical_j] = __float2bfloat16_rn(gc_situ_act(u2 * w13_gs, g2 * w13_gs, gate_beta, linear_beta));
                    if (bsz > 3) mid_e[(tb + 3) * kGraceColdI + logical_j] = __float2bfloat16_rn(gc_situ_act(u3 * w13_gs, g3 * w13_gs, gate_beta, linear_beta));
                }
                __syncthreads();
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(256, 2)
sm103_grace_cold_fc2_tma_kernel(
    const __nv_bfloat16* __restrict__ mid_buf,
    const int32_t* __restrict__ route_tok_idx,
    const float* __restrict__ route_tok_wt,
    const int32_t* __restrict__ route_tok_off,
    const int32_t* __restrict__ cold_active_count,
    const int32_t* __restrict__ cold_src_experts,
    const uint8_t* __restrict__ w2_host,
    const uint8_t* __restrict__ w2_scale_host,
    const float* __restrict__ cold_o1,
    const float* __restrict__ cold_o2,
    __nv_bfloat16* __restrict__ cold_out,
    int M
) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int nc = *cold_active_count;
    if (nc <= 0) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    if (nc > kGraceColdMaxExperts) nc = kGraceColdMaxExperts;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __half2 (*s_mid)[kGraceColdI / 2] = reinterpret_cast<__half2 (*)[kGraceColdI / 2]>(dyn_smem);
    uint8_t* s_sf = dyn_smem + 18432;
    uint8_t* s_w[2] = { dyn_smem + 36864, dyn_smem + 55296 };

    __shared__ __align__(8) uint64_t mbar_sf;
    __shared__ __align__(8) uint64_t mbar_w[2];
    __shared__ int32_t s_tok_m[kGraceColdMaxM];
    __shared__ float s_tok_w[kGraceColdMaxM];
    __shared__ int32_t s_tcnt;
    __shared__ int32_t s_toff;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        gc_mbar_init(&mbar_sf, 1);
        gc_mbar_init(&mbar_w[0], 1);
        gc_mbar_init(&mbar_w[1], 1);
    }
    __syncthreads();

    uint64_t ef_policy = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_policy));

    uint32_t phase_sf = 0u;
    uint32_t phase_w[2] = {0u, 0u};

    constexpr uint64_t kW2ExpertBytes = static_cast<uint64_t>(kGraceColdH) * (kGraceColdI / 2);
    constexpr uint64_t kS2ExpertBytes = static_cast<uint64_t>(kGraceColdH) * (kGraceColdI / 16);
    constexpr uint32_t kSfTileBytes = 36u * 512u;
    constexpr uint32_t kSlabBytes = 16u * (kGraceColdI / 2);

    const bool split_half = (gridDim.x >= 72);
    const int total_ht = split_half ? 72 : 36;

    for (int ht = blockIdx.x; ht < total_ht; ht += gridDim.x) {
        const int tile_r = split_half ? (ht >> 1) : ht;
        const int h_base = (tile_r << 7) + (split_half ? ((ht & 1) << 6) : 0);
        const int h_cnt = split_half ? 64 : 128;
        for (int idx = tid; idx < M * h_cnt; idx += 256) {
            const int m = idx / h_cnt;
            const int h_off = idx - m * h_cnt;
            cold_out[m * kGraceColdH + h_base + h_off] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();

    for (int ci = 0; ci < nc; ++ci) {
        const int e = cold_src_experts[ci];
        if (tid == 0) {
            const int off = route_tok_off[ci];
            s_toff = off;
            s_tcnt = route_tok_off[ci + 1] - off;
        }
        __syncthreads();
        const int off = s_toff;
        const int tcnt = s_tcnt;
        if (tcnt <= 0) continue;
        for (int t = tid; t < tcnt; t += 256) {
            s_tok_m[t] = route_tok_idx[off + t];
            s_tok_w[t] = route_tok_wt[off + t];
        }
        __syncthreads();

        const uint8_t* w2_e = w2_host + static_cast<uint64_t>(e) * kW2ExpertBytes;
        const uint8_t* s2_e = w2_scale_host + static_cast<uint64_t>(e) * kS2ExpertBytes;
        const float w2_gs = cold_o2[e] * cold_o1[e];
        const __nv_bfloat16* mid_e = mid_buf + static_cast<int64_t>(off) * kGraceColdI;

        for (int tb = 0; tb < tcnt; tb += 4) {
            const int bsz = (tcnt - tb) < 4 ? (tcnt - tb) : 4;
            for (int t = 0; t < bsz; ++t) {
                const uint4* src = reinterpret_cast<const uint4*>(mid_e + static_cast<int64_t>(tb + t) * kGraceColdI);
                __half2* dst = s_mid[t];
                for (int i = tid; i < kGraceColdI / 8; i += 256) {
                    gc_bf16_to_h2_vec8(src + i, dst + i * 4);
                }
            }
            __syncthreads();

            for (int ht = blockIdx.x; ht < total_ht; ht += gridDim.x) {
                const int tile_r = split_half ? (ht >> 1) : ht;
                const int slab_begin = split_half ? ((ht & 1) * 4) : 0;
                const int slab_end = split_half ? (slab_begin + 4) : 8;
                const uint8_t* tile_w_base = w2_e + static_cast<uint64_t>(tile_r) * (128ull * (kGraceColdI / 2));

                if (tid == 0) {
                    gc_tma_copy_1d_ef(s_sf, s2_e + static_cast<uint64_t>(tile_r) * kSfTileBytes, kSfTileBytes, &mbar_sf, ef_policy);
                    gc_tma_copy_1d_ef(s_w[0], tile_w_base + static_cast<uint64_t>(slab_begin) * kSlabBytes, kSlabBytes, &mbar_w[0], ef_policy);
                }
                gc_mbar_wait(&mbar_sf, phase_sf);
                phase_sf ^= 1u;

                #pragma unroll 1
                for (int s_idx = 0; s_idx < (slab_end - slab_begin); ++s_idx) {
                    const int slab = slab_begin + s_idx;
                    const int cur = s_idx & 1;
                    const int nxt = cur ^ 1;
                    if (s_idx + 1 < (slab_end - slab_begin) && tid == 0) {
                        gc_tma_copy_1d_ef(
                            s_w[nxt],
                            tile_w_base + static_cast<uint64_t>(slab + 1) * kSlabBytes,
                            kSlabBytes,
                            &mbar_w[nxt],
                            ef_policy
                        );
                    }
                    gc_mbar_wait(&mbar_w[cur], phase_w[cur]);
                    phase_w[cur] ^= 1u;

                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int local_r = sub * 8 + warp;
                        const int r128 = (slab << 4) + local_r;
                        const uint8_t* r_smem = s_w[cur] + local_r * (kGraceColdI / 2);
                        const uint32_t sf_base = ((r128 & 31u) << 4) | ((r128 >> 5) << 2);

                        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                        #pragma unroll
                        for (int k32 = lane; k32 < (kGraceColdI / 32); k32 += 32) {
                            const uint4 w = *reinterpret_cast<const uint4*>(r_smem + (k32 << 4));
                            const uint32_t sf_col = static_cast<uint32_t>(k32 << 1);
                            const uint32_t grp_off = (sf_col >> 2) << 9;
                            const uint32_t c4 = sf_col & 3u;
                            const float2 sf = gc_e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(s_sf + grp_off + sf_base + c4));
                            const GcUnpacked16H2 wa = gc_unpack16_e2m1(w.x, w.y);
                            const GcUnpacked16H2 wb = gc_unpack16_e2m1(w.z, w.w);
                            const int m_off = k32 << 4;
                            a0 += gc_dot16_h2(wa, &s_mid[0][m_off], sf.x) + gc_dot16_h2(wb, &s_mid[0][m_off + 8], sf.y);
                            if (bsz > 1) a1 += gc_dot16_h2(wa, &s_mid[1][m_off], sf.x) + gc_dot16_h2(wb, &s_mid[1][m_off + 8], sf.y);
                            if (bsz > 2) a2 += gc_dot16_h2(wa, &s_mid[2][m_off], sf.x) + gc_dot16_h2(wb, &s_mid[2][m_off + 8], sf.y);
                            if (bsz > 3) a3 += gc_dot16_h2(wa, &s_mid[3][m_off], sf.x) + gc_dot16_h2(wb, &s_mid[3][m_off + 8], sf.y);
                        }
                        a0 = gc_warp_sum(a0);
                        if (bsz > 1) a1 = gc_warp_sum(a1);
                        if (bsz > 2) a2 = gc_warp_sum(a2);
                        if (bsz > 3) a3 = gc_warp_sum(a3);
                        if (lane == 0) {
                            const int row = (tile_r << 7) + r128;
                            const int b32 = row >> 5;
                            const int in32 = row & 31;
                            const int logical_h = (b32 << 5) | ((in32 & 7) << 2) | (in32 >> 3);
                            auto add_to = [&](int t_off, float val) {
                                const int m = s_tok_m[tb + t_off];
                                const float wt = s_tok_w[tb + t_off] * w2_gs;
                                const float cur_v = __bfloat162float(cold_out[m * kGraceColdH + logical_h]);
                                cold_out[m * kGraceColdH + logical_h] = __float2bfloat16_rn(cur_v + val * wt);
                            };
                            add_to(0, a0);
                            if (bsz > 1) add_to(1, a1);
                            if (bsz > 2) add_to(2, a2);
                            if (bsz > 3) add_to(3, a3);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

void configure_grace_cold_situ_tma() {
    cudaError_t err1 = cudaFuncSetAttribute(
        sm103_grace_cold_fc1_situ_tma_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kGraceColdFc1Smem
    );
    TORCH_CHECK(err1 == cudaSuccess, "configure_grace_cold_situ_tma fc1 failed: ", cudaGetErrorString(err1));
    cudaError_t err2 = cudaFuncSetAttribute(
        sm103_grace_cold_fc2_tma_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kGraceColdFc2Smem
    );
    TORCH_CHECK(err2 == cudaSuccess, "configure_grace_cold_situ_tma fc2 failed: ", cudaGetErrorString(err2));
}

void launch_grace_cold_situ_tma(
    torch::Tensor x_bf16,
    torch::Tensor cold_ids,
    torch::Tensor cold_weights,
    torch::Tensor cold_active_count,
    torch::Tensor cold_src_experts,
    torch::Tensor w13_host,
    torch::Tensor w13_scale_host,
    torch::Tensor w2_host,
    torch::Tensor w2_scale_host,
    torch::Tensor cold_o1,
    torch::Tensor cold_o1g,
    torch::Tensor cold_o2,
    torch::Tensor input_global_scale,
    torch::Tensor mid_buf,
    torch::Tensor route_tok_idx,
    torch::Tensor route_tok_wt,
    torch::Tensor route_tok_off,
    torch::Tensor cold_out,
    int num_ctas
) {
    const int M = static_cast<int>(x_bf16.size(0));
    const int top_k = static_cast<int>(cold_ids.size(1));
    const int max_pairs = static_cast<int>(mid_buf.size(0));
    TORCH_CHECK(M >= 1 && M <= kGraceColdMaxM, "launch_grace_cold_situ_tma requires 1 <= M <= 128");
    TORCH_CHECK(x_bf16.size(1) == kGraceColdH && mid_buf.dim() == 2 && mid_buf.size(1) == kGraceColdI,
                "launch_grace_cold_situ_tma requires H=4608, mid_buf=[max_pairs, 2304]");
    TORCH_CHECK(route_tok_idx.numel() >= max_pairs && route_tok_wt.numel() >= max_pairs &&
                route_tok_off.numel() >= kGraceColdMaxExperts + 1,
                "launch_grace_cold_situ_tma route buffers too small");

    c10::cuda::CUDAGuard guard(x_bf16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg0{};
    cfg0.gridDim = dim3(1u, 1u, 1u);
    cfg0.blockDim = dim3(256u, 1u, 1u);
    cfg0.dynamicSmemBytes = 0u;
    cfg0.stream = stream;
    cfg0.attrs = &attr;
    cfg0.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg0, sm103_grace_cold_route_pack_kernel,
        cold_ids.data_ptr<int32_t>(),
        cold_weights.data_ptr<float>(),
        cold_active_count.data_ptr<int32_t>(),
        cold_src_experts.data_ptr<int32_t>(),
        route_tok_idx.data_ptr<int32_t>(),
        route_tok_wt.data_ptr<float>(),
        route_tok_off.data_ptr<int32_t>(),
        M, top_k, max_pairs
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_grace_cold_route_pack_kernel failed: ", cudaGetErrorString(err));

    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned int>(num_ctas), 1u, 1u);
    cfg1.blockDim = dim3(256u, 1u, 1u);
    cfg1.dynamicSmemBytes = kGraceColdFc1Smem;
    cfg1.stream = stream;
    cfg1.attrs = &attr;
    cfg1.numAttrs = 1;

    err = cudaLaunchKernelEx(
        &cfg1, sm103_grace_cold_fc1_situ_tma_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        cold_active_count.data_ptr<int32_t>(),
        cold_src_experts.data_ptr<int32_t>(),
        w13_host.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(w13_scale_host.data_ptr()),
        cold_o1g.data_ptr<float>(),
        input_global_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(mid_buf.data_ptr()),
        route_tok_idx.data_ptr<int32_t>(),
        route_tok_off.data_ptr<int32_t>(),
        4.0f, 25.0f
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_grace_cold_fc1_situ_tma_kernel failed: ", cudaGetErrorString(err));

    cudaLaunchConfig_t cfg2 = cfg1;
    cfg2.dynamicSmemBytes = kGraceColdFc2Smem;
    err = cudaLaunchKernelEx(
        &cfg2, sm103_grace_cold_fc2_tma_kernel,
        reinterpret_cast<const __nv_bfloat16*>(mid_buf.data_ptr()),
        route_tok_idx.data_ptr<int32_t>(),
        route_tok_wt.data_ptr<float>(),
        route_tok_off.data_ptr<int32_t>(),
        cold_active_count.data_ptr<int32_t>(),
        cold_src_experts.data_ptr<int32_t>(),
        w2_host.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(w2_scale_host.data_ptr()),
        cold_o1.data_ptr<float>(),
        cold_o2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(cold_out.data_ptr()),
        M
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_grace_cold_fc2_tma_kernel failed: ", cudaGetErrorString(err));
}

} // namespace flare::sm103_nvfp4_csf

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_expand_nvfp4_csf_pair", &flare::sm103_nvfp4_csf::launch_expand_nvfp4_csf_pair);
    m.def("launch_expand_nvfp4_csf_rows", &flare::sm103_nvfp4_csf::launch_expand_nvfp4_csf_rows,
          pybind11::arg("csf_rows"), pybind11::arg("csf_row_stride"),
          pybind11::arg("out13"), pybind11::arg("rows13"), pybind11::arg("cols13"),
          pybind11::arg("out2"), pybind11::arg("rows2"), pybind11::arg("cols2"),
          pybind11::arg("active_count"), pybind11::arg("src_rows") = pybind11::none(),
          pybind11::arg("dst_slots") = pybind11::none(), pybind11::arg("max_active"),
          pybind11::arg("expand_all") = false, pybind11::arg("slot_offset") = pybind11::none());
    m.def("launch_pre_attn_urgent_prefetch", &flare::sm103_nvfp4_csf::launch_pre_attn_urgent_prefetch,
          pybind11::arg("router_logits"), pybind11::arg("correction_bias"), pybind11::arg("live_slot_map"),
          pybind11::arg("queue_header"), pybind11::arg("layer_idx"), pybind11::arg("num_host_experts"),
          pybind11::arg("top_k"), pybind11::arg("max_prefetch"), pybind11::arg("positions") = pybind11::none());
    m.def("launch_glm_route_split", &flare::sm103_nvfp4_csf::launch_glm_route_split,
          pybind11::arg("router_logits"), pybind11::arg("correction_bias"), pybind11::arg("live_slot_map"),
          pybind11::arg("scalars_hbm"), pybind11::arg("hbm_o1"), pybind11::arg("hbm_o1g"), pybind11::arg("hbm_o2"),
          pybind11::arg("layer_epoch"), pybind11::arg("hbm_ids"), pybind11::arg("hbm_weights"),
          pybind11::arg("cold_ids"), pybind11::arg("cold_weights"), pybind11::arg("hbm_active_count"),
          pybind11::arg("hbm_src_experts"), pybind11::arg("hbm_dst_slots"), pybind11::arg("cold_active_count"),
          pybind11::arg("cold_src_experts"), pybind11::arg("cold_dst_slots"), pybind11::arg("queue_header"),
          pybind11::arg("layer_idx"), pybind11::arg("num_hbm_slots"), pybind11::arg("top_k"),
          pybind11::arg("scaling_factor"), pybind11::arg("positions") = pybind11::none(),
          pybind11::arg("route_scratch") = pybind11::none(), pybind11::arg("num_host_experts") = -1,
          pybind11::arg("staged_mask") = pybind11::none(), pybind11::arg("scalars_cold") = pybind11::none(),
          pybind11::arg("cold_o1") = pybind11::none(), pybind11::arg("cold_o1g") = pybind11::none(),
          pybind11::arg("cold_o2") = pybind11::none(), pybind11::arg("num_cold_local_experts") = -1,
          pybind11::arg("selective_stage") = false,
          pybind11::arg("active_slot_map_out") = pybind11::none(),
          pybind11::arg("cold_skip_sentinel") = -1);
    m.def("launch_glm_route_split_kuiper", &flare::sm103_nvfp4_csf::launch_glm_route_split_kuiper,
          pybind11::arg("x_bf16"), pybind11::arg("router_logits"), pybind11::arg("correction_bias"),
          pybind11::arg("tier_slot_map"), pybind11::arg("frame"), pybind11::arg("sequence"),
          pybind11::arg("hbm_ids"), pybind11::arg("hbm_weights"), pybind11::arg("host_ids"), pybind11::arg("host_weights"),
          pybind11::arg("hbm_active_count"), pybind11::arg("hbm_src_slots"), pybind11::arg("hbm_dst_slots"),
          pybind11::arg("host_active_count"), pybind11::arg("host_src_slots"), pybind11::arg("host_dst_slots"),
          pybind11::arg("host_headers"), pybind11::arg("host_x_bf16"), pybind11::arg("host_peer_ids"),
          pybind11::arg("host_peer_weights"), pybind11::arg("peer_token_idx"), pybind11::arg("peer_row_count"),
          pybind11::arg("route_scratch"), pybind11::arg("layer_idx"), pybind11::arg("num_hbm_slots"),
          pybind11::arg("num_host_slots"), pybind11::arg("top_k"), pybind11::arg("scaling_factor"),
          pybind11::arg("positions") = pybind11::none());
    m.def("launch_kuiper_wait_and_add", &flare::sm103_nvfp4_csf::launch_kuiper_wait_and_add,
          pybind11::arg("frame"), pybind11::arg("sequence"), pybind11::arg("peer_row_count"),
          pybind11::arg("peer_token_idx"), pybind11::arg("host_headers"), pybind11::arg("host_out_bf16"),
          pybind11::arg("mlp_out"), pybind11::arg("layer_idx"), pybind11::arg("compressed_fp8") = false);
    m.def("launch_glm_route_split_hybrid", &flare::sm103_nvfp4_csf::launch_glm_route_split_hybrid,
          pybind11::arg("x_bf16"), pybind11::arg("router_logits"), pybind11::arg("correction_bias"),
          pybind11::arg("live_slot_map"), pybind11::arg("scalars_hbm"), pybind11::arg("hbm_o1"),
          pybind11::arg("hbm_o1g"), pybind11::arg("hbm_o2"), pybind11::arg("layer_epoch"),
          pybind11::arg("frame"), pybind11::arg("sequence"),
          pybind11::arg("hbm_ids"), pybind11::arg("hbm_weights"), pybind11::arg("cold_ids"), pybind11::arg("cold_weights"),
          pybind11::arg("hbm_active_count"), pybind11::arg("hbm_src_experts"), pybind11::arg("hbm_dst_slots"),
          pybind11::arg("cold_active_count"), pybind11::arg("cold_src_experts"), pybind11::arg("cold_dst_slots"),
          pybind11::arg("host_headers"), pybind11::arg("host_x_bf16"), pybind11::arg("host_peer_ids"),
          pybind11::arg("host_peer_weights"), pybind11::arg("peer_token_idx"), pybind11::arg("peer_row_count"),
          pybind11::arg("queue_header"), pybind11::arg("layer_idx"), pybind11::arg("rank0_experts"),
          pybind11::arg("num_hbm_slots"), pybind11::arg("num_host_experts"), pybind11::arg("top_k"),
          pybind11::arg("scaling_factor"), pybind11::arg("positions") = pybind11::none(),
          pybind11::arg("route_scratch") = pybind11::none(), pybind11::arg("staged_mask") = pybind11::none(),
          pybind11::arg("scalars_cold") = pybind11::none(), pybind11::arg("cold_o1") = pybind11::none(),
          pybind11::arg("cold_o1g") = pybind11::none(), pybind11::arg("cold_o2") = pybind11::none(),
          pybind11::arg("num_cold_local_experts") = -1,
          pybind11::arg("x_fp4") = pybind11::none(), pybind11::arg("x_sf") = pybind11::none(),
          pybind11::arg("input_global_scale") = pybind11::none(), pybind11::arg("compressed_exchange") = false);
    m.def("launch_wait_stage_complete", &flare::sm103_nvfp4_csf::launch_wait_stage_complete);
    m.def("launch_layer_exit", &flare::sm103_nvfp4_csf::launch_layer_exit);
    m.def("launch_add2_bf16", &flare::sm103_nvfp4_csf::launch_add2_bf16);
    m.def("launch_add3_bf16", &flare::sm103_nvfp4_csf::launch_add3_bf16);
    m.def("launch_accum_cold_bf16", &flare::sm103_nvfp4_csf::launch_accum_cold_bf16);
    m.def("launch_selective_cold_prepare", &flare::sm103_nvfp4_csf::launch_selective_cold_prepare,
          pybind11::arg("active_count"), pybind11::arg("src_experts"), pybind11::arg("dst_slots"),
          pybind11::arg("cold_ids"), pybind11::arg("cold_weights"),
          pybind11::arg("layer_cold_o1"), pybind11::arg("layer_cold_o1g"), pybind11::arg("layer_cold_o2"),
          pybind11::arg("out_cold_o1"), pybind11::arg("out_cold_o1g"), pybind11::arg("out_cold_o2"),
          pybind11::arg("num_host_experts"), pybind11::arg("cold_local_experts"), pybind11::arg("max_active_cold"),
          pybind11::arg("active_slot_map_out") = pybind11::none());
    m.def("launch_prefill_predict_cold_set", &flare::sm103_nvfp4_csf::launch_prefill_predict_cold_set,
          pybind11::arg("router_logits"), pybind11::arg("correction_bias"), pybind11::arg("live_slot_map"),
          pybind11::arg("pred_count_out"), pybind11::arg("pred_src_experts"), pybind11::arg("pred_slot_map"),
          pybind11::arg("num_host_experts"), pybind11::arg("top_k"), pybind11::arg("max_pred"),
          pybind11::arg("positions") = pybind11::none(), pybind11::arg("row_stride") = 1,
          pybind11::arg("pred_scratch") = pybind11::none());
    m.def("launch_prefill_delta_cold_prepare", &flare::sm103_nvfp4_csf::launch_prefill_delta_cold_prepare,
          pybind11::arg("pred_count"), pybind11::arg("pred_slot_map"), pybind11::arg("active_count"),
          pybind11::arg("src_experts"), pybind11::arg("dst_slots"), pybind11::arg("delta_count_out"),
          pybind11::arg("delta_src_experts_out"), pybind11::arg("cold_ids"), pybind11::arg("cold_weights"),
          pybind11::arg("layer_cold_o1"), pybind11::arg("layer_cold_o1g"), pybind11::arg("layer_cold_o2"),
          pybind11::arg("out_cold_o1"), pybind11::arg("out_cold_o1g"), pybind11::arg("out_cold_o2"),
          pybind11::arg("num_host_experts"), pybind11::arg("cold_local_experts"), pybind11::arg("max_active_cold"),
          pybind11::arg("delta_dst_offset_out") = pybind11::none(),
          pybind11::arg("active_slot_map_out") = pybind11::none());
    m.def("launch_selective_cold_fallback_copy", &flare::sm103_nvfp4_csf::launch_selective_cold_fallback_copy,
          pybind11::arg("req_seq"), pybind11::arg("active_count"), pybind11::arg("src_experts"),
          pybind11::arg("src_w13"), pybind11::arg("src_w2"), pybind11::arg("src_csf"),
          pybind11::arg("dst_w13"), pybind11::arg("dst_w2"), pybind11::arg("dst_csf"),
          pybind11::arg("csf_row_bytes"), pybind11::arg("num_host_experts"), pybind11::arg("max_list_rows"),
          pybind11::arg("dst_offset") = pybind11::none(), pybind11::arg("max_dst_rows") = -1);
    m.def("launch_scatter_active_alphas", &flare::sm103_nvfp4_csf::launch_scatter_active_alphas,
          pybind11::arg("active_count"), pybind11::arg("src_experts"), pybind11::arg("dst_slots"),
          pybind11::arg("all_w13_alpha"), pybind11::arg("all_w2_alpha"),
          pybind11::arg("hbm_w13_alpha"), pybind11::arg("hbm_w2_alpha"),
          pybind11::arg("num_experts"), pybind11::arg("num_hbm_slots"), pybind11::arg("max_active_hbm"),
          pybind11::arg("all_norm_const") = pybind11::none(),
          pybind11::arg("hbm_norm_const") = pybind11::none());
    m.def("configure_inkling2_fused_router", &flare::sm103_nvfp4_csf::configure_inkling2_fused_router);
    m.def("launch_inkling2_bf16_router_split", &flare::sm103_nvfp4_csf::launch_inkling2_bf16_router_split,
          pybind11::arg("x_bf16"), pybind11::arg("router_weight"), pybind11::arg("correction_bias"),
          pybind11::arg("live_slot_map"), pybind11::arg("scalars_hbm"), pybind11::arg("hbm_o1"),
          pybind11::arg("hbm_o1g"), pybind11::arg("hbm_o2"), pybind11::arg("layer_epoch"),
          pybind11::arg("hbm_ids"), pybind11::arg("hbm_weights"), pybind11::arg("cold_ids"),
          pybind11::arg("cold_weights"), pybind11::arg("hbm_active_count"), pybind11::arg("hbm_src_experts"),
          pybind11::arg("hbm_dst_slots"), pybind11::arg("cold_active_count"), pybind11::arg("cold_src_experts"),
          pybind11::arg("cold_dst_slots"), pybind11::arg("queue_header"), pybind11::arg("part_buf"),
          pybind11::arg("route_scratch"), pybind11::arg("layer_idx"), pybind11::arg("num_hbm_slots"),
          pybind11::arg("top_k"), pybind11::arg("scaling_factor"), pybind11::arg("positions") = pybind11::none(),
          pybind11::arg("num_host_experts") = -1, pybind11::arg("staged_mask") = pybind11::none(),
          pybind11::arg("scalars_cold") = pybind11::none(), pybind11::arg("cold_o1") = pybind11::none(),
          pybind11::arg("cold_o1g") = pybind11::none(), pybind11::arg("cold_o2") = pybind11::none(),
          pybind11::arg("num_cold_local_experts") = -1, pybind11::arg("selective_stage") = false,
          pybind11::arg("active_slot_map_out") = pybind11::none(),
          pybind11::arg("cold_skip_sentinel") = -1);
    m.def("configure_bf16_router_256x6144", &flare::sm103_nvfp4_csf::configure_bf16_router_256x6144);
    m.def("launch_bf16_router_256x6144_split", &flare::sm103_nvfp4_csf::launch_bf16_router_256x6144_split,
          pybind11::arg("x_bf16"), pybind11::arg("router_weight"), pybind11::arg("correction_bias"),
          pybind11::arg("live_slot_map"), pybind11::arg("scalars_hbm"), pybind11::arg("hbm_o1"),
          pybind11::arg("hbm_o1g"), pybind11::arg("hbm_o2"), pybind11::arg("layer_epoch"),
          pybind11::arg("hbm_ids"), pybind11::arg("hbm_weights"), pybind11::arg("cold_ids"),
          pybind11::arg("cold_weights"), pybind11::arg("hbm_active_count"), pybind11::arg("hbm_src_experts"),
          pybind11::arg("hbm_dst_slots"), pybind11::arg("cold_active_count"), pybind11::arg("cold_src_experts"),
          pybind11::arg("cold_dst_slots"), pybind11::arg("queue_header"), pybind11::arg("part_buf"),
          pybind11::arg("route_scratch"), pybind11::arg("layer_idx"), pybind11::arg("num_hbm_slots"),
          pybind11::arg("top_k"), pybind11::arg("scaling_factor"), pybind11::arg("positions") = pybind11::none(),
          pybind11::arg("num_host_experts") = -1, pybind11::arg("staged_mask") = pybind11::none(),
          pybind11::arg("scalars_cold") = pybind11::none(), pybind11::arg("cold_o1") = pybind11::none(),
          pybind11::arg("cold_o1g") = pybind11::none(), pybind11::arg("cold_o2") = pybind11::none(),
          pybind11::arg("num_cold_local_experts") = -1, pybind11::arg("selective_stage") = false,
          pybind11::arg("active_slot_map_out") = pybind11::none(),
          pybind11::arg("cold_skip_sentinel") = -1);
    m.def("configure_grace_cold_situ_tma", &flare::sm103_nvfp4_csf::configure_grace_cold_situ_tma);
    m.def("launch_grace_cold_situ_tma", &flare::sm103_nvfp4_csf::launch_grace_cold_situ_tma,
          pybind11::arg("x_bf16"), pybind11::arg("cold_ids"), pybind11::arg("cold_weights"),
          pybind11::arg("cold_active_count"), pybind11::arg("cold_src_experts"),
          pybind11::arg("w13_host"), pybind11::arg("w13_scale_host"),
          pybind11::arg("w2_host"), pybind11::arg("w2_scale_host"),
          pybind11::arg("cold_o1"), pybind11::arg("cold_o1g"), pybind11::arg("cold_o2"),
          pybind11::arg("input_global_scale"), pybind11::arg("mid_buf"),
          pybind11::arg("route_tok_idx"), pybind11::arg("route_tok_wt"),
          pybind11::arg("route_tok_off"), pybind11::arg("cold_out"),
          pybind11::arg("num_ctas") = 72);
}
