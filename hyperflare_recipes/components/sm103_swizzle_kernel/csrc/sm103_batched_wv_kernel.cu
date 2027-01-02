// SPDX-License-Identifier: Apache-2.0
// SM103 PDL Batched Wv kernel v2 (L=8, N=1024, K=4096, M <= 32) using tcgen05.mma.kind::mxf8f6f4.
// Optimizations over v1:
// - Split-phase barrier.cluster.arrive (post-init) + barrier.cluster.wait (pre-DSMEM) removes startup cluster stall.
// - Preloads all wv_sf_f8 tiles for the CTA in one cp.async.bulk transfer.
// - Overlaps initial W TMA loads with x_sf preload via xsf_ready_bar (no __syncthreads before first W TMA).
// - Uses kNumStages=5 for M_TILE <= 16 (<= 92 KiB SMEM, 32 TMEM cols).
// - Uses exact UE8M0 bit-exponent inverse FMUL + packed e4m3x2 conversion in FP8 epilogue (zero FDIV).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace batched_wv {

constexpr int kGroups = 8;
constexpr int kNPerGroup = 1024;
constexpr int kNBlocksPerGroup = 8;  // 1024 / 128
constexpr int kKDim = 4096;
constexpr int kKTile = 128;
constexpr int kNumKTiles = kKDim / kKTile;  // 32
constexpr int kHiddenOut = kGroups * kNPerGroup;  // 8192

__device__ __forceinline__ uint64_t make_l2_evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t make_l2_evict_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile(
        "{\n .reg .pred p;\n BWV_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra BWV_WAIT_%=;\n}"
        ::"r"(smem_u32(bar)), "r"(phase)
        : "memory");
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t phase) {
    asm volatile(
        "{\n .reg .pred p;\n BWV_WAITC_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra BWV_WAITC_%=;\n}"
        ::"r"(smem_u32(bar)), "r"(phase)
        : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive_local(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void cluster_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ uint32_t mapa(const void* local, uint32_t rank) {
    uint32_t a;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smem_u32(local)), "r"(rank));
    return a;
}

__device__ __forceinline__ bool elect_one() {
    uint32_t pred;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(pred));
    return pred != 0;
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar, uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4}], [%2], %5;"
        ::"r"(smem_u32(dst)), "l"(tmap), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(cache_hint)
        : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar, uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;"
        ::"r"(smem_u32(dst)), "l"(tmap), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(cache_hint)
        : "memory");
}

__device__ __forceinline__ void bulk_g2s_hint(
    void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1], %2, [%3], %4;"
        ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(cache_hint)
        : "memory");
}

__device__ __forceinline__ void st_async_v4(
    uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar
) {
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
        ::"r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar)
        : "memory");
}

__device__ __forceinline__ void tc_alloc(uint32_t* smem_dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(smem_u32(smem_dst)), "r"(ncols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_dealloc(uint32_t taddr, uint32_t ncols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 ::"r"(taddr), "r"(ncols) : "memory");
}

__device__ __forceinline__ void tc_fence_after() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tc_cp_sf(uint32_t taddr, uint64_t s_desc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 ::"r"(taddr), "l"(s_desc) : "memory");
}

__device__ __forceinline__ void tc_mma_mxf8(
    uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc,
    uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate
) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
        " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
        ::"r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
        : "memory");
}

template <int N>
__device__ __forceinline__ void tc_ld_32x32b(uint32_t taddr, uint32_t (&r)[N]);

template <>
__device__ __forceinline__ void tc_ld_32x32b<8>(uint32_t taddr, uint32_t (&r)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                   "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(taddr));
}

template <>
__device__ __forceinline__ void tc_ld_32x32b<16>(uint32_t taddr, uint32_t (&r)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr));
}

template <>
__device__ __forceinline__ void tc_ld_32x32b<32>(uint32_t taddr, uint32_t (&r)[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
          "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr));
}

__device__ __forceinline__ uint64_t umma_desc_sw128(uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu);
    d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
    d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
    d |= 1ULL << 46;
    d |= 2ULL << 61;
    return d;
}

__device__ __forceinline__ uint64_t umma_desc_sf(uint32_t smem_addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu);
    d |= static_cast<uint64_t>(128u >> 4) << 32;
    d |= 1ULL << 46;
    return d;
}

__host__ __device__ constexpr uint32_t umma_idesc_mxf8(int M, int N, uint32_t sf_id) {
    return ((sf_id & 3u) << 4)
         | ((static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17)
         | (1u << 23)
         | ((static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24)
         | ((sf_id & 3u) << 29);
}

__device__ __forceinline__ float redux_max_f32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    uint32_t ord = u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    uint32_t best_ord = __reduce_max_sync(0xffffffffu, ord);
    uint32_t best_u = best_ord ^ ((best_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return __uint_as_float(best_u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

template <int M_TILE, int SPLIT_K, int NUM_STAGES>
struct SmemStorageV2 {
    static constexpr int kKIters = kNumKTiles / SPLIT_K;
    alignas(1024) uint8_t sA[NUM_STAGES][128 * 128];
    alignas(1024) uint8_t sB[NUM_STAGES][M_TILE * 128];
    alignas(128)  uint8_t sSFA[NUM_STAGES][512];
    alignas(128)  uint8_t sSFB[NUM_STAGES][512];
    alignas(16)   uint32_t sXsf_raw[kKIters][M_TILE];
    alignas(16)   uint32_t sReduce[(SPLIT_K > 1 && M_TILE <= 16 && !(SPLIT_K == 4 && M_TILE == 16))
                                   ? ((SPLIT_K - 1) * 128 * M_TILE) : 4];
    alignas(8)    uint64_t ab_full_bar[NUM_STAGES];
    alignas(8)    uint64_t ab_empty_bar[NUM_STAGES];
    alignas(8)    uint64_t xsf_ready_bar;
    alignas(8)    uint64_t tmem_bar;
    alignas(8)    uint64_t epilog_bar;
    alignas(8)    uint64_t dsmem_bar;
    alignas(4)    uint32_t tmem_base;
    alignas(4)    uint32_t s_exp[M_TILE][4];
};

template <int M_TILE, int SPLIT_K, int NUM_STAGES, bool QUANTIZE_OUT>
__global__ void __launch_bounds__(192, (M_TILE == 8 && SPLIT_K == 4) ? 2 : 1)
sm103_batched_wv_v2_kernel(
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_x,
    const uint8_t* __restrict__ wv_sf_f8,
    const int32_t* __restrict__ x_sf,
    int64_t x_sf_stride_m,
    int64_t x_sf_stride_l,
    int64_t x_sf_stride_k,
    void* __restrict__ out_ptr,
    int32_t* __restrict__ out_sf,
    int M
) {
    constexpr int kKIters = kNumKTiles / SPLIT_K;
    constexpr int kTmemCols = (M_TILE <= 16) ? 32 : 64;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<SmemStorageV2<M_TILE, SPLIT_K, NUM_STAGES>*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_idx = (SPLIT_K == 4) ? (blockIdx.x >> 2)
                       : (SPLIT_K == 2) ? (blockIdx.x >> 1) : blockIdx.x;
    const int k_split = (SPLIT_K > 1) ? static_cast<int>(cluster_rank()) : 0;
    const int l = tile_idx / kNBlocksPerGroup;
    const int nb = tile_idx % kNBlocksPerGroup;
    const int k_tile_start = k_split * kKIters;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(&smem.ab_full_bar[s], 1);
            mbar_init(&smem.ab_empty_bar[s], 1);
        }
        mbar_init(&smem.xsf_ready_bar, 128);
        mbar_init(&smem.tmem_bar, 1);
        mbar_init(&smem.epilog_bar, 1);
        if constexpr (SPLIT_K > 1) {
            mbar_init(&smem.dsmem_bar, 1);
            if (k_split == 0) {
                mbar_arrive_expect_tx(&smem.dsmem_bar, static_cast<uint32_t>((SPLIT_K - 1) * 128 * M_TILE * 4));
            }
        }
        fence_mbar_init();
    }
    __syncthreads();
    if constexpr (SPLIT_K > 1) {
        cluster_arrive();
    }

    if (warp == 4) {
        // TMA warp: launch W and SFA loads immediately while warps 0..3 preload x_sf after pdl_wait.
        constexpr uint32_t kTxBytes = 128u * 128u + static_cast<uint32_t>(M_TILE) * 128u + 512u;
        const int32_t w_n_coord = (l * kNBlocksPerGroup + nb) * 128;
        const uint8_t* sf_base = wv_sf_f8 + static_cast<int64_t>(tile_idx) * kNumKTiles * 512;
        const bool is_elected = elect_one();
        const uint64_t policy_evict_first = make_l2_evict_first();
        const uint64_t policy_evict_last = make_l2_evict_last();

        int stage = 0;
        bool xsf_waited = false;
        for (int ki = 0; ki < kKIters; ++ki) {
            if (ki >= NUM_STAGES) {
                const uint32_t empty_phase = static_cast<uint32_t>(((ki - NUM_STAGES) / NUM_STAGES) & 1);
                mbar_wait(&smem.ab_empty_bar[stage], empty_phase);
            }
            const int kt = k_tile_start + ki;
            if (is_elected) {
                tma_load_2d(smem.sA[stage], &tma_w, kt * 128, w_n_coord, &smem.ab_full_bar[stage], policy_evict_first);
                bulk_g2s_hint(smem.sSFA[stage], sf_base + static_cast<int64_t>(kt) * 512, 512u,
                              &smem.ab_full_bar[stage], policy_evict_first);
            }
            // Wait once for warps 0..3 to finish pdl_wait + x_sf preload before issuing X TMA & sSFB fill.
            if (!xsf_waited) {
                mbar_wait(&smem.xsf_ready_bar, 0);
                xsf_waited = true;
            }
            uint32_t* sfb_u32 = reinterpret_cast<uint32_t*>(smem.sSFB[stage]);
            sfb_u32[lane * 4 + 0] = (lane < M_TILE) ? smem.sXsf_raw[ki][lane] : 0x7F7F7F7Fu;
            sfb_u32[lane * 4 + 1] = 0x7F7F7F7Fu;
            sfb_u32[lane * 4 + 2] = 0x7F7F7F7Fu;
            sfb_u32[lane * 4 + 3] = 0x7F7F7F7Fu;
            __syncwarp();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if (is_elected) {
                tma_load_3d(smem.sB[stage], &tma_x, kt * 128, 0, l, &smem.ab_full_bar[stage], policy_evict_last);
                mbar_arrive_expect_tx(&smem.ab_full_bar[stage], kTxBytes);
            }
            if (++stage == NUM_STAGES) {
                stage = 0;
            }
        }
        if constexpr (SPLIT_K > 1) {
            cluster_wait();
            if constexpr (!(M_TILE <= 16 && !(SPLIT_K == 4 && M_TILE == 16))) {
                mbar_wait(&smem.epilog_bar, 0);
                cluster_arrive();
                cluster_wait();
            }
        }
    } else if (warp == 5) {
        tc_alloc(&smem.tmem_base, kTmemCols);
        const uint32_t tmem_base = smem.tmem_base;
        if (lane == 0) {
            mbar_arrive_local(&smem.tmem_bar);
        }
        const uint32_t tmem_acc = tmem_base;
        const uint32_t tmem_sfa = tmem_base + M_TILE;
        const uint32_t tmem_sfb = tmem_base + M_TILE + 4;
        const bool is_elected = elect_one();

        int stage = 0;
        uint32_t full_phase = 0;
        for (int ki = 0; ki < kKIters; ++ki) {
            mbar_wait(&smem.ab_full_bar[stage], full_phase);
            if (is_elected) {
                tc_fence_after();
                tc_cp_sf(tmem_sfa, umma_desc_sf(smem_u32(smem.sSFA[stage])));
                tc_cp_sf(tmem_sfb, umma_desc_sf(smem_u32(smem.sSFB[stage])));

                const uint32_t sa_base = smem_u32(smem.sA[stage]);
                const uint32_t sb_base = smem_u32(smem.sB[stage]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t a_desc = umma_desc_sw128(sa_base + ks * 32u, 16u, 1024u);
                    const uint64_t b_desc = umma_desc_sw128(sb_base + ks * 32u, 16u, 1024u);
                    const uint32_t idesc = umma_idesc_mxf8(128, M_TILE, static_cast<uint32_t>(ks));
                    const uint32_t acc_flag = (ki > 0 || ks > 0) ? 1u : 0u;
                    tc_mma_mxf8(tmem_acc, a_desc, b_desc, idesc, tmem_sfa, tmem_sfb, acc_flag);
                }
                if (ki < kKIters - 1) {
                    tc_commit(&smem.ab_empty_bar[stage]);
                } else {
                    tc_commit(&smem.epilog_bar);
                }
            }
            if (++stage == NUM_STAGES) {
                stage = 0;
                full_phase ^= 1;
            }
        }
        if constexpr (SPLIT_K > 1) {
            if constexpr (!(M_TILE <= 16 && !(SPLIT_K == 4 && M_TILE == 16))) {
                mbar_wait(&smem.epilog_bar, 0);
                cluster_wait();
                cluster_arrive();
                cluster_wait();
            } else {
                cluster_wait();
            }
        }
    } else if (warp < 4) {
        pdl_wait();
        {
            const int32_t* x_sf_l = x_sf + static_cast<int64_t>(l) * x_sf_stride_l;
            for (int idx = tid; idx < kKIters * M_TILE; idx += 128) {
                const int ki = idx / M_TILE;
                const int m = idx % M_TILE;
                uint32_t val = 0x7F7F7F7Fu;
                if (m < M) {
                    val = static_cast<uint32_t>(
                        x_sf_l[static_cast<int64_t>(m) * x_sf_stride_m
                               + static_cast<int64_t>(k_tile_start + ki) * x_sf_stride_k]);
                }
                smem.sXsf_raw[ki][m] = val;
            }
        }
        mbar_arrive_local(&smem.xsf_ready_bar);

        mbar_wait(&smem.tmem_bar, 0);
        const uint32_t tmem_acc = smem.tmem_base;

        mbar_wait(&smem.epilog_bar, 0);
        tc_fence_after();

        uint32_t r[M_TILE];
        tc_ld_32x32b<M_TILE>(tmem_acc + (static_cast<uint32_t>(warp * 32) << 16), r);
        tc_wait_ld();

        if constexpr (SPLIT_K > 1) {
            cluster_wait();
            constexpr bool kUseDedicatedReduce = (M_TILE <= 16 && !(SPLIT_K == 4 && M_TILE == 16));
            if constexpr (!kUseDedicatedReduce) {
                cluster_arrive();
                cluster_wait();
            }
            uint32_t* reduce_buf = kUseDedicatedReduce
                                   ? smem.sReduce
                                   : reinterpret_cast<uint32_t*>(smem.sA[0]);
            if (k_split > 0) {
                const uint32_t remote_buf = mapa(reduce_buf, 0);
                const uint32_t remote_bar = mapa(&smem.dsmem_bar, 0);
                const uint32_t slot_off = static_cast<uint32_t>((k_split - 1) * 128 * M_TILE);
                #pragma unroll
                for (int g = 0; g < M_TILE / 4; ++g) {
                    st_async_v4(
                        remote_buf + static_cast<uint32_t>((slot_off + tid * M_TILE + g * 4) * 4),
                        r[g * 4 + 0], r[g * 4 + 1], r[g * 4 + 2], r[g * 4 + 3],
                        remote_bar);
                }
                pdl_launch_dependents();
            } else {
                mbar_wait_cluster(&smem.dsmem_bar, 0);
                #pragma unroll
                for (int sk = 1; sk < SPLIT_K; ++sk) {
                    const uint32_t slot_off = static_cast<uint32_t>((sk - 1) * 128 * M_TILE);
                    #pragma unroll
                    for (int g = 0; g < M_TILE / 4; ++g) {
                        const uint4 peer = *reinterpret_cast<const uint4*>(&reduce_buf[slot_off + tid * M_TILE + g * 4]);
                        r[g * 4 + 0] = __float_as_uint(__uint_as_float(r[g * 4 + 0]) + __uint_as_float(peer.x));
                        r[g * 4 + 1] = __float_as_uint(__uint_as_float(r[g * 4 + 1]) + __uint_as_float(peer.y));
                        r[g * 4 + 2] = __float_as_uint(__uint_as_float(r[g * 4 + 2]) + __uint_as_float(peer.z));
                        r[g * 4 + 3] = __float_as_uint(__uint_as_float(r[g * 4 + 3]) + __uint_as_float(peer.w));
                    }
                }
            }
        }

        if (k_split == 0) {
            const int out_col_base = (l * kNBlocksPerGroup + nb) * 128;
            if constexpr (QUANTIZE_OUT) {
                uint8_t* y_fp8 = reinterpret_cast<uint8_t*>(out_ptr);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float xf = __uint_as_float(r[m]);
                        const float amax = redux_max_f32(fabsf(xf));
                        const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
                        const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
                        const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
                        const float inv_scale_f = __uint_as_float((254u - exp_u8) << 23);
                        const float scaled = xf * inv_scale_f;
                        const float scaled_partner = __shfl_down_sync(0xffffffffu, scaled, 1);
                        const uint32_t e2 = f32x2_to_e4m3x2(scaled, scaled_partner);
                        const uint32_t e2_hi = __shfl_down_sync(0xffffffffu, e2, 2);
                        if ((lane & 3) == 0) {
                            const uint32_t pack = e2 | (e2_hi << 16);
                            reinterpret_cast<uint32_t*>(
                                y_fp8 + static_cast<int64_t>(m) * kHiddenOut + out_col_base + warp * 32)[lane >> 2] = pack;
                        }
                        if (lane == 0) {
                            smem.s_exp[m][warp] = exp_u8;
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory");
                const int in_tile = tid;
                const int sf_off = tile_idx * 128 + (in_tile & 31) * 4 + (in_tile >> 5);
                uint32_t packed_sf = 0x7F7F7F7Fu;
                if (in_tile < M) {
                    packed_sf = smem.s_exp[in_tile][0]
                              | (smem.s_exp[in_tile][1] << 8)
                              | (smem.s_exp[in_tile][2] << 16)
                              | (smem.s_exp[in_tile][3] << 24);
                }
                out_sf[sf_off] = static_cast<int32_t>(packed_sf);
            } else {
                __nv_bfloat16* y_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float xf = __uint_as_float(r[m]);
                        const float partner = __shfl_down_sync(0xffffffffu, xf, 1);
                        if ((lane & 1) == 0) {
                            const uint32_t b2 = pack_bf16x2(xf, partner);
                            reinterpret_cast<uint32_t*>(
                                y_bf16 + static_cast<int64_t>(m) * kHiddenOut + out_col_base + warp * 32)[lane >> 1] = b2;
                        }
                    }
                }
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            if (tid == 0) {
                pdl_launch_dependents();
            }
        }
    }

    __syncthreads();
    if (warp == 5) {
        tc_dealloc(smem.tmem_base, kTmemCols);
    }
    if constexpr (SPLIT_K > 1) {
        cluster_arrive();
        cluster_wait();
    }
}

namespace {

std::mutex g_tma_mu;
std::unordered_map<const void*, CUtensorMap> g_w_tmap_cache;

CUtensorMap get_or_build_w_tmap(const void* w_ptr) {
    {
        std::lock_guard<std::mutex> lock(g_tma_mu);
        auto it = g_w_tmap_cache.find(w_ptr);
        if (it != g_w_tmap_cache.end()) {
            return it->second;
        }
    }
    CUtensorMap tmap{};
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(kKDim), static_cast<cuuint64_t>(kGroups * kNPerGroup)};
    cuuint64_t gstride[1] = {static_cast<cuuint64_t>(kKDim)};
    cuuint32_t bdim[2] = {128u, 128u};
    cuuint32_t estride[2] = {1u, 1u};
    CUresult res = cuTensorMapEncodeTiled(
        &tmap,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        const_cast<void*>(w_ptr),
        gdim,
        gstride,
        bdim,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled for W failed: ", static_cast<int>(res));
    std::lock_guard<std::mutex> lock(g_tma_mu);
    g_w_tmap_cache[w_ptr] = tmap;
    return tmap;
}

template <int M_TILE>
CUtensorMap build_x_tmap(const void* x_ptr, int M) {
    CUtensorMap tmap{};
    cuuint64_t gdim[3] = {
        static_cast<cuuint64_t>(kKDim),
        static_cast<cuuint64_t>(M),
        static_cast<cuuint64_t>(kGroups)
    };
    cuuint64_t gstride[2] = {
        static_cast<cuuint64_t>(kGroups * kKDim),
        static_cast<cuuint64_t>(kKDim)
    };
    cuuint32_t bdim[3] = {128u, static_cast<cuuint32_t>(M_TILE), 1u};
    cuuint32_t estride[3] = {1u, 1u, 1u};
    CUresult res = cuTensorMapEncodeTiled(
        &tmap,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3,
        const_cast<void*>(x_ptr),
        gdim,
        gstride,
        bdim,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled for X failed: ", static_cast<int>(res));
    return tmap;
}

constexpr int kMaxCachedDevices = 64;

template <int SPLIT_K, typename KernelFn>
void configure_batched_wv_attrs_for_device(
    std::atomic<bool> (&configured)[kMaxCachedDevices],
    KernelFn fn,
    size_t smem_bytes,
    int dev
) {
    if (dev >= 0 && dev < kMaxCachedDevices && configured[dev].load(std::memory_order_acquire)) {
        return;
    }
    cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    TORCH_CHECK(err == cudaSuccess, "batched_wv smem opt-in failed: ", cudaGetErrorString(err));
    if constexpr (SPLIT_K > 1) {
        err = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        TORCH_CHECK(err == cudaSuccess, "batched_wv cluster opt-in failed: ", cudaGetErrorString(err));
    }
    if (dev >= 0 && dev < kMaxCachedDevices) {
        configured[dev].store(true, std::memory_order_release);
    }
}

template <int M_TILE, int SPLIT_K, int NUM_STAGES, bool QUANTIZE_OUT>
void launch_impl(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_sf,
    const torch::Tensor& wv_weight,
    const torch::Tensor& wv_sf_f8,
    torch::Tensor& out,
    const c10::optional<torch::Tensor>& out_sf,
    int M,
    int dev,
    cudaStream_t stream
) {
    const CUtensorMap tma_w = get_or_build_w_tmap(wv_weight.data_ptr());
    const CUtensorMap tma_x = build_x_tmap<M_TILE>(x_fp8.data_ptr(), M);
    constexpr size_t kSmemBytes = sizeof(SmemStorageV2<M_TILE, SPLIT_K, NUM_STAGES>);
    static_assert(kSmemBytes <= 98304, "SMEM must stay <= 96 KiB for aux_stream co-residency");
    auto* fn = sm103_batched_wv_v2_kernel<M_TILE, SPLIT_K, NUM_STAGES, QUANTIZE_OUT>;
    static std::atomic<bool> attrs_configured[kMaxCachedDevices]{};
    configure_batched_wv_attrs_for_device<SPLIT_K>(attrs_configured, fn, kSmemBytes, dev);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(64 * SPLIT_K, 1, 1);
    cfg.blockDim = dim3(192, 1, 1);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
    if constexpr (SPLIT_K > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim = {static_cast<unsigned int>(SPLIT_K), 1, 1};
        ++num_attrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;

    const uint8_t* sf_ptr = wv_sf_f8.data_ptr<uint8_t>();
    const int32_t* x_sf_ptr = x_sf.data_ptr<int32_t>();
    int64_t xs0 = x_sf.stride(0), xs1 = x_sf.stride(1), xs2 = x_sf.stride(2);
    void* out_ptr = out.data_ptr();
    int32_t* out_sf_ptr = out_sf.has_value() ? out_sf->data_ptr<int32_t>() : nullptr;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg, fn,
        tma_w, tma_x, sf_ptr, x_sf_ptr, xs0, xs1, xs2, out_ptr, out_sf_ptr, M
    );
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
}

}  // namespace

void run_batched_wv(
    torch::Tensor x_fp8,
    torch::Tensor x_sf,
    torch::Tensor wv_weight,
    torch::Tensor wv_sf_f8,
    torch::Tensor out,
    c10::optional<torch::Tensor> out_sf,
    int64_t split_k,
    bool quantize_output
) {
    TORCH_CHECK(
        x_fp8.is_cuda() && x_sf.is_cuda() && wv_weight.is_cuda() && wv_sf_f8.is_cuda() && out.is_cuda(),
        "batched_wv operands must be CUDA tensors");
    const auto dev = x_fp8.device();
    TORCH_CHECK(
        x_sf.device() == dev && wv_weight.device() == dev && wv_sf_f8.device() == dev && out.device() == dev,
        "batched_wv operands must reside on the same CUDA device ", dev);
    if (out_sf.has_value()) {
        TORCH_CHECK(
            out_sf->is_cuda() && out_sf->device() == dev,
            "batched_wv out_sf must be a CUDA tensor on ", dev);
    }
    c10::cuda::CUDAGuard guard(dev);
    const int dev_index = static_cast<int>(dev.index());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
    const int M = static_cast<int>(x_fp8.size(0));
    TORCH_CHECK(M >= 1 && M <= 32, "M must be in [1, 32], got ", M);
    TORCH_CHECK(split_k == 1 || split_k == 2 || split_k == 4, "split_k must be 1, 2, or 4, got ", split_k);

    if (quantize_output) {
        TORCH_CHECK(out_sf.has_value(), "quantize_output=true requires out_sf");
        if (M <= 8) {
            if (split_k == 1)      launch_impl<8, 1, 5, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<8, 2, 5, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<8, 4, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        } else if (M <= 16) {
            if (split_k == 1)      launch_impl<16, 1, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<16, 2, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<16, 4, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        } else {
            if (split_k == 1)      launch_impl<32, 1, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<32, 2, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<32, 4, 4, true>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        }
    } else {
        if (M <= 8) {
            if (split_k == 1)      launch_impl<8, 1, 5, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<8, 2, 5, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<8, 4, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        } else if (M <= 16) {
            if (split_k == 1)      launch_impl<16, 1, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<16, 2, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<16, 4, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        } else {
            if (split_k == 1)      launch_impl<32, 1, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else if (split_k == 2) launch_impl<32, 2, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
            else                   launch_impl<32, 4, 4, false>(x_fp8, x_sf, wv_weight, wv_sf_f8, out, out_sf, M, dev_index, stream);
        }
    }
}

}  // namespace batched_wv

#ifndef FLARE_SWIZZLE_EMBEDDED
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_batched_wv", &batched_wv::run_batched_wv, "SM103 PDL Batched Wv");
}
#endif
