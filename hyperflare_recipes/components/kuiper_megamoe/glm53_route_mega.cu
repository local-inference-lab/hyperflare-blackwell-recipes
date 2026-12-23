// SPDX-FileCopyrightText: Copyright (c) 2026 chronarion
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: MIT
//
// GLM-5.3 fused Router + ModelOpt NVFP4 Quantizer + Dynamic 2-Tier MegaMoE Task-Table
// for SM103 / SM100 (single launch).
//
// Derived from chronarion/ink2 mega/route5.cu (MIT) and HyperFlare sm103_mover_kernel/mover_kernels.cu.
//
// Target geometry (GLM-5.3):
//   H = 6144, E = 256, TOPK = 8, MAXT = 64 (decode / speculative verification),
//   MT = 16 (rows per MegaMoE tile), MAX_TILES = 288 (mathematical bound for M<=64, top_k=8: 272 <= 288),
//   KG = 1024, GROUPS = 6 (6 * 1024 = 6144), ET = 32, NT = 8, NR = 48 router blocks,
//   THREADS = 256 (8 warps: 1 thread per expert).
//
// Key adaptations for HyperFlare Kuiper:
//   1. GLM-5.3 routing math: FP32 BF16-MMA logits -> sigmoid(logit) + e_score_correction_bias ->
//      Top-8 (ties to lower expert ID) -> unbiased sigmoid sum renormalization * routed_scaling_factor.
//   2. ModelOpt NVFP4 input quantization: layer-shared calibrated a1_gscale (no per-row dynamic amax
//      reduction required); each thread quantizes block t (0..255) and block t+256 (t < 128) into
//      packed E2M1x2 + R128c4 E4M3 scales directly matching sm100_glm53_nvfp4_mega.cuh.
//   3. Dynamic tier indirection (NEVER static compile-time splits):
//      - Direct mode (default): reads live device arrays expert_to_slot[256] and slot_tier[256]
//        (0 = HBM, 2 = GRACE, -1 = disabled).
//      - Live sm103_expert_mover RCU mode (F_DYNAMIC_MOVER): token block 0 executes Dekker half 1
//        (atom.acq_rel.gpu.global.add.u32 [layer_epoch], 1; fence.sc.gpu;), snapshots live_slot_map
//        + global_to_r0_map into scratch, and offloads compact int16 routes[T*8] into
//        MoverQueueHeader::predict_ring so the 8-SM persistent mover keeps adapting with zero extra
//        launches (Dekker exit is performed by the last CTA completing GEMM inside MegaMoE).
//      - Packed dual-tier warp prefix sum (nt_hbm | (nt_grace << 16)) partitions ALL active HBM tiles
//        contiguously into [0, nh) and ALL active Grace tiles contiguously into [nh, nh + ng), writing
//        tile_expert[tile] = live_local_slot regardless of arbitrary expert permutation!
//
// Build (SM103 / SM100):
//   nvcc --cubin --gpu-architecture=sm_103a -O3 --fmad=false -std=c++20 \
//        -I<dir_with_glm53_exact_swiglu.cuh> glm53_route_mega.cu -o glm53_route_mega.cubin

#include <cstdint>
#include <cuda_bf16.h>

#include "glm53_exact_swiglu.cuh"

namespace kuiper_route {

// ---- Model & grid geometry ----------------------------------------------------------------------------------
constexpr int H = 6144;
constexpr int E = 256;
constexpr int TOPK = 8;
constexpr int MAXT = 64;
constexpr int MT = 16;
constexpr int MAX_TILES = 288;

constexpr int KG = 1024;
constexpr int GROUPS = H / KG;         // 6
constexpr int ET = 32;
constexpr int NT = E / ET;             // 8
constexpr int NR = NT * GROUPS;        // 48 router blocks
constexpr int THREADS = 256;           // 1 thread per expert
constexpr int NW = THREADS / 32;       // 8 warps
constexpr int ROWB = 2 * KG;           // 2048 B per router SMEM row
constexpr int QB = H / 2;              // 3072 B per quantized NVFP4 row
constexpr int SC = H / 16;             // 384 NVFP4 16-blocks per row
constexpr int SC_CHUNKS = SC / 4;      // 96 R128c4 4-block chunks per row
constexpr uint32_t FULL = 0xffffffffu;

// Tier codes in slot_tier[E]
constexpr int32_t TIER_HBM = 0;
constexpr int32_t TIER_GRACE = 2;

// RouteArgs.flags bits
enum : uint32_t {
    F_MEGA = 1u << 1,             // build two-part MegaMoE task table + quantize + launch_dependents
    F_DYNAMIC_MOVER = 1u << 4,    // Dekker RCU enter + snapshot live_slot_map + predict_ring offload
    F_TRAP_ON_TIMEOUT = 1u << 6,  // trap on wait timeout after setting error_flag (default in production)
};

// Error bits written to RouteArgs.error_flag on timeout/fault
constexpr uint32_t kRouteErrRdoneTimeout = 1u << 8;
constexpr uint32_t kRouteErrSdoneTimeout = 1u << 9;
constexpr uint32_t kRouteErrRcuTimeout = 1u << 10;
constexpr uint32_t kRouteErrTileOverflow = 1u << 11;

// ---- Scratch buffer layout (one per Rank-0 device, shared across all 75 layers) -----------------------------
constexpr uint32_t OFF_RDONE = 0u;                                               // 128 B line
constexpr uint32_t OFF_SDONE = 128u;                                             // 128 B line
constexpr uint32_t OFF_RCU_DONE = 256u;                                          // 128 B line
constexpr uint32_t OFF_DONE_CTAS = 384u;                                         // 128 B line (grid-exit reset counter)
constexpr uint32_t OFF_ABORT = 512u;                                             // 128 B line (per-launch error abort flag)
constexpr uint32_t OFF_ERR = 640u;                                               // 128 B line
constexpr uint32_t OFF_TIER = 768u;                                              // int32_t[256] = 1024 B (RCU snapshot)
constexpr uint32_t OFF_SLOT = 1792u;                                             // int32_t[256] = 1024 B (RCU snapshot)
constexpr uint32_t OFF_PART = 3072u;                                             // fp32 [64][256][8] = 524288 B
constexpr uint32_t OFF_SID = OFF_PART + MAXT * E * 8u * 4u;                      // int32_t [512] = 2048 B
constexpr uint32_t OFF_STAMP = OFF_SID + MAXT * TOPK * 4u;                       // int64_t [64] = 512 B
constexpr uint32_t SCRATCH_BYTES = ((OFF_STAMP + 64u * 8u + 1023u) / 1024u) * 1024u;

// ---- Binary-compatible offsets into sm103_mover_kernel/mover_kernels.cu MoverQueueHeader --------------------
// Verified against upstream inkling2/3ec245696f MoverQueueHeader (270784 B) and sizeof(PredictEntry) == 4160.
constexpr uint32_t kMoverWorkerRunningOff = 80u;
constexpr uint32_t kMoverPredictHeadOff = 4480u;
constexpr uint32_t kMoverPredictTailOff = 4484u;
constexpr uint32_t kMoverPredictRingOff = 4544u;
constexpr uint32_t kMoverPredictRingSize = 64u;
constexpr uint32_t kMoverPredictRingMask = kMoverPredictRingSize - 1u;
constexpr uint32_t kMoverPredictEntryBytes = 4160u;
constexpr uint32_t kMoverMaxPredictRoutes = 2048u;

#ifndef KUIPER_ROUTE_SPIN_MAX
#define KUIPER_ROUTE_SPIN_MAX (1u << 28)
#endif
constexpr uint32_t SPIN_MAX = KUIPER_ROUTE_SPIN_MAX;
constexpr uint64_t kDefaultWaitNs = 10000000000ULL;  // 10s

struct MegaOut {
    uint8_t* qval;            // [MAX_TILES * MT, H / 2] uint8 packed E2M1x2
    uint8_t* qsca;            // [MAX_TILES, H / 64, 512] uint8 R128c4 E4M3 scales
    float* slot_gammas;       // [MAXT * TOPK] FP32 routing weight per (token, slot)
    int32_t* row_pick;        // [MAX_TILES * MT] (token * TOPK + slot) per layout row
    int32_t* src2dst;         // [MAXT * TOPK] layout row of (token, slot), or -1 if padded / disabled
    int32_t* tile_expert;     // [MAX_TILES] live HBM slot (tiles < nh) or live Grace slot (tiles >= nh)
    int32_t* tile_end;        // [MAX_TILES] end row (tile * MT + valid_rows)
    int32_t* num_tiles;       // [2] {nh, ng}
    uint32_t* task_counts;    // [192] MegaMoE counters + kGemmDoneCtaWord (160)
    uint64_t* tile_words;     // [2 * MAX_TILES] completion bitmasks
};
static_assert(sizeof(MegaOut) == 80, "MegaOut ABI size mismatch");

struct RouteArgs {
    // Model inputs & router parameters
    const uint16_t* x;                // [T, H] BF16 hidden states
    const uint16_t* w;                // [E, H] BF16 router weight
    const float* bias;                // [E] FP32 e_score_correction_bias (nullable -> 0)
    const float* a1_gscale;           // [1] FP32 calibrated layer-shared input NVFP4 global scale
    const uint8_t* padding;           // [T] optional padding mask (nonzero = masked token), or null
    uint8_t* scratch;                 // [SCRATCH_BYTES] per-device scratch buffer

    // Direct dynamic tier indirection (used when (flags & F_DYNAMIC_MOVER) == 0)
    const int32_t* expert_to_slot;    // [E] live local slot in its assigned tier
    const int32_t* slot_tier;         // [E] 0=HBM, 2=GRACE, -1=disabled

    // Live sm103_expert_mover RCU indirection (used when (flags & F_DYNAMIC_MOVER) != 0)
    const int32_t* global_to_r0_map;  // [E] Rank-0 local expert index [0, num_r0_experts) or -1
    const int32_t* live_slot_map;     // [num_r0_experts] >=0 HBM slot, -1 Grace C2C slot r0
    uint32_t* layer_epoch;            // [1] Dekker RCU epoch (even -> odd here; odd -> even in MegaMoE)
    uint8_t* mover_queue_hdr;         // MoverQueueHeader* for predict_ring offload (nullable)

    // Safety / diagnostics
    uint32_t* error_flag;             // [1] MappedHost/device fault bitmask (nullable)
    uint64_t wait_timeout_ns;         // bounded wait timeout in ns (0 => 10s)

    // MegaMoE layout outputs
    MegaOut m;

    // Scalar call metadata
    int32_t T;                        // active batch tokens (1..64)
    int32_t layer;                    // MoE step index (0..74 for PredictEntry::layer_idx)
    int32_t num_r0_experts;           // count of Rank-0 experts in live_slot_map (256 for TP1)
    int32_t max_predict_rows;         // max T for predict_ring offload (e.g. 64)
    float route_scale;                // GLM-5.3 routed_scaling_factor (e.g. 2.5f)
    uint32_t flags;                   // F_* bitmask
};
static_assert(sizeof(RouteArgs) == 216, "RouteArgs ABI size mismatch");

#if defined(__CUDACC__)

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t su32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ uint32_t ldcg(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ldcg4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint2 ldcg2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void record_error(const RouteArgs& a, uint32_t bits) {
    *(volatile uint32_t*)(a.scratch + OFF_ERR) = bits;
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(reinterpret_cast<uint32_t*>(a.scratch + OFF_ABORT)), "r"(1u)
                 : "memory");
    if (a.error_flag != nullptr) {
        asm volatile("red.release.sys.global.or.b32 [%0], %1;"
                     :: "l"(a.error_flag), "r"(bits)
                     : "memory");
    }
    if ((a.flags & F_TRAP_ON_TIMEOUT) != 0u) {
        asm volatile("trap;" ::: "memory");
    }
}

__device__ __noinline__ bool wait_word(const RouteArgs& a, uint32_t off, uint32_t base, uint32_t n, uint32_t err_bit) {
    if (ldcg(a.scratch + off) - base >= n)
        return true;
    const uint64_t timeout_ns = a.wait_timeout_ns != 0ULL ? a.wait_timeout_ns : kDefaultWaitNs;
    const uint64_t t0 = globaltimer_ns();
    for (uint32_t i = 1u; ldcg(a.scratch + off) - base < n; ++i) {
        if ((i & 255u) == 0u) {
            if (globaltimer_ns() - t0 > timeout_ns || i >= SPIN_MAX) {
                record_error(a, err_bit | (static_cast<uint32_t>(blockIdx.x) << 16));
                return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ void mma_bf16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr)
                 : "memory");
}

// Bank-conflict-free XOR swizzle for 16-byte pieces inside 2048-byte router rows
__device__ __forceinline__ uint32_t piece(uint32_t row_base, int row, int c) {
    return row_base + ((c ^ (row & 7)) << 4);
}

// ---- Router blocks (48 blocks = 6 K-groups x 8 expert tiles of 32) ------------------------------------------
__device__ __forceinline__ void router(const RouteArgs& a, char* sm) {
    const int b = blockIdx.x;
    const int grp = b / NT;
    const int et = b % NT;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    constexpr int cpr = KG / 8;  // 128 16-byte pieces per 1024-bf16 row

    const uint32_t ws = su32(sm);                 // weights [ET=32][KG=1024] bf16 (64 KiB)
    const uint32_t xs = ws + ET * ROWB;           // inputs  [ceil8(T)][KG=1024] bf16 (up to 128 KiB)

    // Preload router weights before PDL wait (overlaps tail of preceding kernel).
    const char* wg = reinterpret_cast<const char*>(a.w + static_cast<size_t>(et) * ET * H + grp * KG);
    for (int c = t; c < ET * cpr; c += THREADS) {
        const int row = c / cpr;
        const int pc = c % cpr;
        cp16(piece(ws + row * ROWB, row, pc), wg + static_cast<size_t>(row) * (2 * H) + pc * 16);
    }
    cp_wait_all();

    pdl_wait();

    const int T = a.T;
    const char* xg = reinterpret_cast<const char*>(a.x + grp * KG);
    for (int c = t; c < T * cpr; c += THREADS) {
        const int row = c / cpr;
        const int pc = c % cpr;
        cp16(piece(xs + row * ROWB, row, pc), xg + static_cast<size_t>(row) * (2 * H) + pc * 16);
    }
    cp_wait_all();
    __syncthreads();

    // 8 warps cover 2 expert-slices (16 experts each) x up to 8 token-tiles (8 tokens each).
    // For T <= 32, each warp executes 1 pass; for 33..64, each warp executes 2 passes reusing W in SMEM.
    const int es = warp & 1;
    const int tt_base = warp >> 1;
    const int mi = lane >> 3;
    const int mr = lane & 7;
    const int ra = es * 16 + (mi & 1) * 8 + mr;
    const int ha = mi >> 1;
    const int hx = mi & 1;
    const uint32_t wa = ws + ra * ROWB;

    float* part = reinterpret_cast<float*>(a.scratch + OFF_PART);
    const int e0 = et * ET + es * 16 + (lane >> 2);

    bool wrote = false;
    for (int tt = tt_base; tt * 8 < T; tt += 4) {
        const int rx = tt * 8 + mr;
        const uint32_t xa = xs + rx * ROWB;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int c = 0; c < cpr; c += 16) {
            uint32_t fa[8][4], fb[8][2];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ldm4(piece(wa, ra, c + 2 * i + ha), fa[i][0], fa[i][1], fa[i][2], fa[i][3]);
                ldm2(piece(xa, rx, c + 2 * i + hx), fb[i][0], fb[i][1]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mma_bf16(d, fa[i][0], fa[i][1], fa[i][2], fa[i][3], fb[i][0], fb[i][1]);
            }
        }
        const int k0 = tt * 8 + 2 * (lane & 3);
        if (k0 < T) {
            part[(static_cast<size_t>(k0) * E + e0) * 8 + grp] = d[0];
            part[(static_cast<size_t>(k0) * E + e0 + 8) * 8 + grp] = d[2];
        }
        if (k0 + 1 < T) {
            part[(static_cast<size_t>(k0 + 1) * E + e0) * 8 + grp] = d[1];
            part[(static_cast<size_t>(k0 + 1) * E + e0 + 8) * 8 + grp] = d[3];
        }
        wrote = true;
    }
    if (wrote) __threadfence();
    __syncthreads();
    if (t == 0) atomicAdd(reinterpret_cast<unsigned int*>(a.scratch + OFF_RDONE), 1u);
}

// ---- Token blocks (T blocks: quantize, Dekker RCU snapshot, Top-8, dynamic 2-part task table) ---------------
__device__ __forceinline__ void token(const RouteArgs& a, char* sm) {
    const int tok = blockIdx.x - NR;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int T = a.T;
    const bool first = (tok == 0);
    const bool mega = (a.flags & F_MEGA) != 0u;
    const bool dyn_mover = (a.flags & F_DYNAMIC_MOVER) != 0u;

    // Shared memory layout (~6.5 KiB total, always <= router SMEM)
    float* sc_sm = reinterpret_cast<float*>(sm);                       // [256] sigmoid scores
    uint32_t* chi = reinterpret_cast<uint32_t*>(sc_sm + E);            // [64] warp Top-8 hi keys
    uint32_t* clo = chi + NW * TOPK;                                   // [64] warp Top-8 lo keys
    float* w8 = reinterpret_cast<float*>(clo + NW * TOPK);             // [8] Top-8 sigmoid scores
    int32_t* tier_s = reinterpret_cast<int32_t*>(w8 + TOPK);           // [256] resolved tier per global expert
    int32_t* slot_s = tier_s + E;                                      // [256] resolved local slot per global expert
    unsigned long long* mask = reinterpret_cast<unsigned long long*>(slot_s + E);  // [256] 64-bit token mask
    int32_t* pre_t = reinterpret_cast<int32_t*>(mask + E);             // [256] tile start per expert
    uint32_t* wsum = reinterpret_cast<uint32_t*>(pre_t + E);           // [8] packed warp tile sums
    int32_t* dsts = reinterpret_cast<int32_t*>(wsum + NW);             // [8] layout row per pick (-1 if not HBM/Grace)
    uint32_t* s_ok = reinterpret_cast<uint32_t*>(dsts + TOPK);         // [1] wait status

    // Read static inputs and initialize SMEM before PDL wait.
    // Barrier/abort counters (OFF_RDONE, OFF_SDONE, OFF_RCU_DONE, OFF_ABORT, OFF_DONE_CTAS) are
    // reset to 0 by the last exiting CTA of the previous launch and read strictly after pdl_wait().
    const float bias = (a.bias != nullptr) ? a.bias[t] : 0.0f;
    mask[t] = 0ull;
    if (t == 0) *s_ok = 1u;

    pdl_wait();

    // Dynamic per-step padding mask is produced by the preceding kernel on this stream; read strictly after pdl_wait().
    const bool pad = (a.padding != nullptr) && (a.padding[tok] != 0u);
    const float a1_gs = (a.a1_gscale != nullptr) ? (*a.a1_gscale) : 1.0f;

    // 1. ModelOpt NVFP4 input quantization (while router blocks run).
    //    H = 6144 = 384 blocks of 16 -> thread t handles block t (0..255) and block t+256 (t < 128).
    uint32_t q0_w0 = 0u, q0_w1 = 0u, sb0 = 0u;
    uint32_t q1_w0 = 0u, q1_w1 = 0u, sb1 = 0u;
    if (mega) {
        const uint4* src0 = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(tok) * H + 16 * t);
        const uint4 p0 = src0[0], p1 = src0[1];
        float v0[16];
        const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v0[2 * j] = __uint_as_float(pw[j] << 16);
            v0[2 * j + 1] = __uint_as_float(pw[j] & 0xffff0000u);
        }
        kuiper_mega::swiglu::quantize_block_modelopt(v0, a1_gs, q0_w0, q0_w1, sb0);
    }
    if (mega && t < SC - THREADS) {
        const int b1 = t + THREADS;
        const uint4* src1 = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(tok) * H + 16 * b1);
        const uint4 p0 = src1[0], p1 = src1[1];
        float v1[16];
        const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v1[2 * j] = __uint_as_float(pw[j] << 16);
            v1[2 * j + 1] = __uint_as_float(pw[j] & 0xffff0000u);
        }
        kuiper_mega::swiglu::quantize_block_modelopt(v1, a1_gs, q1_w0, q1_w1, sb1);
    }

    // 2. Dynamic tier snapshot (overlapped with router MMA execution!).
    if (dyn_mover) {
        if (first) {
            // Dekker half 1: mark layer ACTIVE (even -> odd) + fence.sc.gpu before reading live_slot_map.
            // Only open when paired with F_MEGA so the subsequent MegaMoE launch deterministically closes it.
            if (t == 0 && mega && a.layer_epoch != nullptr) {
                uint32_t old_ep = 0u;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(old_ep)
                             : "l"(a.layer_epoch)
                             : "memory");
                asm volatile("fence.sc.gpu;" ::: "memory");
            }
            __syncthreads();
            const int32_t r0_idx = a.global_to_r0_map[t];
            int32_t tr = -1;
            int32_t sl = -1;
            if (r0_idx >= 0 && r0_idx < a.num_r0_experts) {
                int32_t live_sl = -1;
                asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                             : "=r"(live_sl)
                             : "l"(a.live_slot_map + r0_idx)
                             : "memory");
                if (live_sl >= 0) {
                    tr = TIER_HBM;
                    sl = live_sl;
                } else {
                    tr = TIER_GRACE;
                    sl = r0_idx;
                }
            }
            tier_s[t] = tr;
            slot_s[t] = sl;
            reinterpret_cast<int32_t*>(a.scratch + OFF_TIER)[t] = tr;
            reinterpret_cast<int32_t*>(a.scratch + OFF_SLOT)[t] = sl;
            __syncthreads();
            if (t == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                atomicAdd(reinterpret_cast<unsigned int*>(a.scratch + OFF_RCU_DONE), 1u);
            }
        }
    } else {
        // Direct dynamic indirection: read live device arrays directly.
        tier_s[t] = a.slot_tier[t];
        slot_s[t] = a.expert_to_slot[t];
    }

    // 3. Wait for all 48 router blocks (and RCU snapshot for tok > 0 in F_DYNAMIC_MOVER mode).
    if (t == 0) {
        bool ok = wait_word(a, OFF_RDONE, 0u, NR, kRouteErrRdoneTimeout);
        if (ok && dyn_mover && !first) {
            ok = wait_word(a, OFF_RCU_DONE, 0u, 1u, kRouteErrRcuTimeout);
        }
        if (ok && ldcg(a.scratch + OFF_ABORT) != 0u) {
            ok = false;
        }
        *s_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    if (*s_ok == 0u) {
        return;
    }

    if (dyn_mover && !first) {
        tier_s[t] = static_cast<int32_t>(ldcg(a.scratch + OFF_TIER + t * 4u));
        slot_s[t] = static_cast<int32_t>(ldcg(a.scratch + OFF_SLOT + t * 4u));
    }

    // 4. Sum 6 K-group partials -> FP32 logit -> sigmoid score + bias -> 2-stage warp Top-8.
    const float* part = reinterpret_cast<const float*>(a.scratch + OFF_PART) + (static_cast<size_t>(tok) * E + t) * 8;
    const uint4 pv0 = ldcg4(part);
    const uint2 pv1 = ldcg2(part + 4);
    const float logit = __fadd_rn(
        __fadd_rn(
            __fadd_rn(__fadd_rn(__uint_as_float(pv0.x), __uint_as_float(pv0.y)), __uint_as_float(pv0.z)),
            __uint_as_float(pv0.w)),
        __fadd_rn(__uint_as_float(pv1.x), __uint_as_float(pv1.y)));

    const float score = kuiper_mega::swiglu::sigmoid_f32(logit);
    sc_sm[t] = score;
    const float sel = __fadd_rn(score, bias);

    // Order-preserving float key (ties broken toward lower expert index via E - t).
    uint32_t hi = __float_as_uint(sel);
    hi ^= (hi & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    uint32_t lo = static_cast<uint32_t>(E - t);

    #pragma unroll 1
    for (int r = 0; r < TOPK; ++r) {
        const uint32_t m = __reduce_max_sync(FULL, hi);
        const uint32_t l = __reduce_max_sync(FULL, (hi == m) ? lo : 0u);
        if (lane == 0) {
            chi[warp * TOPK + r] = m;
            clo[warp * TOPK + r] = l;
        }
        if (hi == m && lo == l) {
            hi = 0u;
            lo = 0u;
        }
    }
    __syncthreads();

    // Warp 0 reduces 8 warps x 8 = 64 candidates (2 per lane) to the global Top-8 for this token.
    const bool pick = (t < TOPK);
    int pos = -1;
    int tr_pick = -1;
    int sl_pick = -1;
    float wgt = 0.0f;

    if (warp == 0) {
        uint64_t k0 = (static_cast<uint64_t>(chi[lane]) << 32) | clo[lane];
        uint64_t k1 = (static_cast<uint64_t>(chi[lane + 32]) << 32) | clo[lane + 32];
        #pragma unroll 1
        for (int r = 0; r < TOPK; ++r) {
            const uint64_t best = (k0 > k1) ? k0 : k1;
            const uint32_t bh = static_cast<uint32_t>(best >> 32);
            const uint32_t m = __reduce_max_sync(FULL, bh);
            const uint32_t l = __reduce_max_sync(FULL, (bh == m) ? static_cast<uint32_t>(best) : 0u);
            const uint64_t win = (static_cast<uint64_t>(m) << 32) | l;
            if (k0 == win) k0 = 0ull;
            if (k1 == win) k1 = 0ull;
            if (lane == r) pos = E - static_cast<int>(l);
        }

        if (pick && !pad && pos >= 0 && pos < E) {
            tr_pick = tier_s[pos];
            sl_pick = slot_s[pos];
        }

        if (pick) {
            atomicExch(
                reinterpret_cast<int*>(a.scratch + OFF_SID + (tok * TOPK + lane) * 4u),
                pad ? -1 : pos);
        }
        __syncwarp();
        if (lane == 0) atomicAdd(reinterpret_cast<unsigned int*>(a.scratch + OFF_SDONE), 1u);

        // GLM-5.3 unbiased sigmoid renormalization: w_k = (score_k / (sum_score + 1e-20f)) * route_scale
        const float sc_k = (pick && !pad && pos >= 0) ? sc_sm[pos] : 0.0f;
        if (pick) w8[lane] = sc_k;
        __syncwarp();
        const float sum_sc = __fadd_rn(
            __fadd_rn(__fadd_rn(w8[0], w8[1]), __fadd_rn(w8[2], w8[3])),
            __fadd_rn(__fadd_rn(w8[4], w8[5]), __fadd_rn(w8[6], w8[7])));
        wgt = (pick && !pad) ? __fmul_rn(__fdiv_rn(sc_k, __fadd_rn(sum_sc, 1e-20f)), a.route_scale) : 0.0f;

        if (pick && mega && a.m.slot_gammas != nullptr) {
            a.m.slot_gammas[tok * TOPK + lane] = wgt;
        }

        // Wait for all token blocks to publish their Top-8 picks into OFF_SID.
        if (lane == 0) {
            if (T > 1 && !wait_word(a, OFF_SDONE, 0u, static_cast<uint32_t>(T), kRouteErrSdoneTimeout)) {
                *s_ok = 0u;
            } else if (ldcg(a.scratch + OFF_ABORT) != 0u) {
                *s_ok = 0u;
            }
        }
    }
    __syncthreads();
    if (*s_ok == 0u) {
        return;
    }

    // 5. Optional sm103_expert_mover predict_ring offload (tok 0 only, lock-free MPSC CAS, ~0.2 us).
    if (first && dyn_mover && a.mover_queue_hdr != nullptr && T <= a.max_predict_rows &&
        static_cast<uint32_t>(T * TOPK) <= kMoverMaxPredictRoutes) {
        __shared__ uint32_t s_offload_mode;
        __shared__ uint32_t s_offload_idx;
        if (t == 0) {
            s_offload_mode = 0u;
            s_offload_idx = 0u;
            uint32_t running = 0u;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(running)
                         : "l"(a.mover_queue_hdr + kMoverWorkerRunningOff)
                         : "memory");
            if (running != 0u) {
                uint32_t* phead_ptr = reinterpret_cast<uint32_t*>(a.mover_queue_hdr + kMoverPredictHeadOff);
                uint32_t* ptail_ptr = reinterpret_cast<uint32_t*>(a.mover_queue_hdr + kMoverPredictTailOff);
                uint32_t ptail = 0u;
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ptail) : "l"(ptail_ptr) : "memory");
                while (true) {
                    uint32_t phead = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(phead) : "l"(phead_ptr) : "memory");
                    if (ptail - phead >= kMoverPredictRingSize) break;
                    uint32_t observed = 0u;
                    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                                 : "=r"(observed)
                                 : "l"(ptail_ptr), "r"(ptail), "r"(ptail + 1u)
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
        __syncthreads();
        if (s_offload_mode == 1u) {
            uint8_t* entry = a.mover_queue_hdr + kMoverPredictRingOff +
                             static_cast<size_t>(s_offload_idx & kMoverPredictRingMask) * kMoverPredictEntryBytes;
            int16_t* routes = reinterpret_cast<int16_t*>(entry + 16u);
            const int total_routes = T * TOPK;
            for (int i = t; i < total_routes; i += THREADS) {
                const int32_t g = static_cast<int32_t>(ldcg(a.scratch + OFF_SID + i * 4u));
                const int32_t r0_idx = (g >= 0 && g < E) ? a.global_to_r0_map[g] : -1;
                routes[i] = static_cast<int16_t>(r0_idx);
            }
            __syncthreads();
            if (t == 0) {
                *reinterpret_cast<uint32_t*>(entry + 4u) = static_cast<uint32_t>(a.layer);
                *reinterpret_cast<uint32_t*>(entry + 8u) = static_cast<uint32_t>(total_routes);
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(reinterpret_cast<uint32_t*>(entry)), "r"(s_offload_idx + 1u)
                             : "memory");
            }
        }
    }

    if (!mega) return;

    // 6. Build 64-bit token mask per global expert (looping over all T * TOPK <= 512 picks).
    for (int idx = t; idx < T * TOPK; idx += THREADS) {
        const int p = static_cast<int32_t>(ldcg(a.scratch + OFF_SID + idx * 4u));
        if (p >= 0 && p < E) {
            const int tr = tier_s[p];
            if (tr == TIER_HBM || tr == TIER_GRACE) {
                atomicOr(&mask[p], 1ull << (idx >> 3));
            }
        }
    }
    __syncthreads();

    // 7. Packed dual-tier warp prefix sum -> HBM tiles [0, nh), Grace tiles [nh, nh + ng).
    const unsigned long long m = mask[t];
    const int cnt = __popcll(m);
    const int nt = (cnt + MT - 1) / MT;
    const int tr = tier_s[t];
    const uint32_t nt_hbm = (tr == TIER_HBM) ? static_cast<uint32_t>(nt) : 0u;
    const uint32_t nt_grace = (tr == TIER_GRACE) ? static_cast<uint32_t>(nt) : 0u;
    const uint32_t packed = nt_hbm | (nt_grace << 16);

    uint32_t sc = packed;
    #pragma unroll
    for (int dlt = 1; dlt < 32; dlt <<= 1) {
        const uint32_t up = __shfl_up_sync(FULL, sc, dlt);
        if (lane >= dlt) sc += up;
    }
    if (lane == 31) wsum[warp] = sc;
    __syncthreads();

    uint32_t wb = 0u;
    uint32_t tot_hbm = 0u, tot_grace = 0u;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        const uint32_t ws_w = wsum[w];
        if (w < warp) wb += ws_w;
        tot_hbm += (ws_w & 0xffffu);
        tot_grace += (ws_w >> 16);
    }
    const uint32_t excl = wb + sc - packed;
    const int nh = static_cast<int>(tot_hbm);
    const int ng = static_cast<int>(tot_grace);
    pre_t[t] = (tr == TIER_HBM)
        ? static_cast<int32_t>(excl & 0xffffu)
        : ((tr == TIER_GRACE) ? (nh + static_cast<int32_t>(excl >> 16)) : 0);
    __syncthreads();

    if (nh + ng > MAX_TILES) {
        if (t == 0) record_error(a, kRouteErrTileOverflow);
        return;
    }
    if (t == 0 && ldcg(a.scratch + OFF_ABORT) != 0u) {
        *s_ok = 0u;
    }
    __syncthreads();
    if (*s_ok == 0u) {
        return;
    }

    // 8. Place this token's picks into MegaMoE layout rows & write tile descriptors.
    if (pick) {
        int d = -1;
        if (!pad && (tr_pick == TIER_HBM || tr_pick == TIER_GRACE) && sl_pick >= 0) {
            const unsigned long long mm = mask[pos];
            const unsigned long long below = (1ull << tok) - 1ull;
            const int rank = __popcll(mm & below);
            const int total_e = __popcll(mm);
            const int tile = pre_t[pos] + rank / MT;
            d = tile * MT + (rank % MT);
            if ((rank % MT) == 0) {
                a.m.tile_expert[tile] = sl_pick;  // LIVE local slot in HBM or Grace!
                a.m.tile_end[tile] = tile * MT + min(MT, total_e - rank);
            }
            a.m.row_pick[d] = tok * TOPK + t;
        }
        a.m.src2dst[tok * TOPK + t] = d;
        dsts[t] = d;
    }

    // Once per call (tok 0): publish num_tiles, zero task_counts[0..191] and tile_words[0..2*(nh+ng)-1].
    if (first) {
        if (t == 0) {
            a.m.num_tiles[0] = nh;
            a.m.num_tiles[1] = ng;
        }
        if (t < 192) {
            a.m.task_counts[t] = 0u;
        }
        for (int i = t; i < 2 * (nh + ng); i += THREADS) {
            a.m.tile_words[i] = 0ull;
        }
    }
    __syncthreads();

    // 9. Scatter quantized NVFP4 row (qval) and R128c4 block scales (qsca) to every assigned HBM/Grace row.
    #pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        const int32_t row = dsts[k];
        if (row < 0) continue;
        const int tile = row / MT;
        const int r = row % MT;
        // Block b0 = t (0..255)
        *reinterpret_cast<uint2*>(a.m.qval + static_cast<size_t>(row) * QB + static_cast<size_t>(t) * 8u) =
            make_uint2(q0_w0, q0_w1);
        a.m.qsca[(static_cast<size_t>(tile) * SC_CHUNKS + (t >> 2)) * 512u + 16u * r + (t & 3)] =
            static_cast<uint8_t>(sb0);
        // Block b1 = t + 256 (t < 128 -> blocks 256..383)
        if (t < SC - THREADS) {
            const int b1 = t + THREADS;
            *reinterpret_cast<uint2*>(a.m.qval + static_cast<size_t>(row) * QB + static_cast<size_t>(b1) * 8u) =
                make_uint2(q1_w0, q1_w1);
            a.m.qsca[(static_cast<size_t>(tile) * SC_CHUNKS + (b1 >> 2)) * 512u + 16u * r + (b1 & 3)] =
                static_cast<uint8_t>(sb1);
        }
    }
}

#endif  // __CUDACC__

}  // namespace kuiper_route

#if defined(__CUDACC__)

// Grid: (NR + T, 1, 1), Block: (THREADS=256, 1, 1)
// Dynamic SMEM: (ET + ((T + 7) & ~7)) * ROWB bytes (80 KiB for T<=8, 128 KiB for T<=32, 192 KiB for T=64)
extern "C" __global__ void __launch_bounds__(kuiper_route::THREADS)
glm53_route_mega_kernel(const kuiper_route::RouteArgs a) {
    extern __shared__ __align__(16) char sm[];
    if ((a.flags & kuiper_route::F_MEGA) != 0u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if (blockIdx.x < kuiper_route::NR) {
        kuiper_route::router(a, sm);
    } else {
        kuiper_route::token(a, sm);
    }

    // Unified grid-exit epilogue reached by every CTA (normal and early-error paths, strictly after
    // pdl_wait()): once all NR + T CTAs have completed and fenced, the final exiting CTA performs
    // deterministic error cleanup (if OFF_ABORT != 0) with zero concurrent writers and resets all
    // per-launch barrier/abort counters to 0 before any subsequent launch can pass pdl_wait().
    __syncthreads();
    __threadfence();
    __shared__ uint32_t s_last_state;  // 0 = not last, 1 = last (normal), 2 = last (aborted)
    if (threadIdx.x == 0) {
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(reinterpret_cast<uint32_t*>(a.scratch + kuiper_route::OFF_DONE_CTAS))
                     : "memory");
        if (prev + 1u == static_cast<uint32_t>(kuiper_route::NR + a.T)) {
            const bool aborted = (kuiper_route::ldcg(a.scratch + kuiper_route::OFF_ABORT) != 0u);
            s_last_state = aborted ? 2u : 1u;
        } else {
            s_last_state = 0u;
        }
    }
    __syncthreads();
    if (s_last_state != 0u) {
        if (s_last_state == 2u) {
            const int t = threadIdx.x;
            if ((a.flags & kuiper_route::F_MEGA) != 0u) {
                if (t == 0 && a.m.num_tiles != nullptr) {
                    a.m.num_tiles[0] = 0;
                    a.m.num_tiles[1] = 0;
                }
                if (a.m.task_counts != nullptr && t < 192) {
                    a.m.task_counts[t] = 0u;
                }
                if (a.m.src2dst != nullptr) {
                    for (int i = t; i < a.T * kuiper_route::TOPK; i += kuiper_route::THREADS) {
                        a.m.src2dst[i] = -1;
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *reinterpret_cast<volatile uint32_t*>(a.scratch + kuiper_route::OFF_RDONE) = 0u;
            *reinterpret_cast<volatile uint32_t*>(a.scratch + kuiper_route::OFF_SDONE) = 0u;
            *reinterpret_cast<volatile uint32_t*>(a.scratch + kuiper_route::OFF_RCU_DONE) = 0u;
            *reinterpret_cast<volatile uint32_t*>(a.scratch + kuiper_route::OFF_ABORT) = 0u;
            *reinterpret_cast<volatile uint32_t*>(a.scratch + kuiper_route::OFF_DONE_CTAS) = 0u;
            __threadfence();
        }
    }
}

// Host ABI & layout verification kernel (called once during JIT load, outside CUDA graph capture).
extern "C" __global__ void glm53_route_info_kernel(uint32_t* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = static_cast<uint32_t>(sizeof(kuiper_route::RouteArgs));
        out[1] = static_cast<uint32_t>(sizeof(kuiper_route::MegaOut));
        out[2] = kuiper_route::SCRATCH_BYTES;
        out[3] = kuiper_route::NR;
        out[4] = kuiper_route::THREADS;
        out[5] = kuiper_route::ET * kuiper_route::ROWB;
        out[6] = kuiper_route::ROWB;
        out[7] = kuiper_route::MAX_TILES;
    }
}

#endif  // __CUDACC__
