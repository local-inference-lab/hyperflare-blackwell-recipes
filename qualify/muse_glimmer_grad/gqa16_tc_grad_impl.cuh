// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness implementation comparing scalar FP8 split-KV GQA-16:1
// (VARIANT_CAND=0) against the zero-spill Tensor-Core mma.sync.m16n8k16 FP8
// split-KV GQA-16:1 kernel (VARIANT_CAND=1) with inline Q-norm and gate.

#include "grad_harness_util.cuh"
#include "muse_gqa16_tc_fp8_gate.cu"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

extern "C" __global__ __launch_bounds__(512, 2)
void muse_gqa16_scalar_fp8_splitkv_stage1(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int B, int HKV, int S, int num_splits, float sm_scale)
{
    const int b_kv = blockIdx.x;
    const int split = blockIdx.y;
    if (b_kv >= B * HKV || split >= num_splits) return;
    const int b = b_kv / HKV;
    const int hkv = b_kv - b * HKV;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * 16 + warp;

    const int q_off = (b * (HKV * 16) + hq) * 128 + lane * 4;
    const uint2 qr = *reinterpret_cast<const uint2*>(q_raw + q_off);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qr);
    float qv[4], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __bfloat162float(qb[i]);
        ss += qv[i] * qv[i];
    }
    const float q_inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + 1e-5f) * (3.87f * sm_scale);
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] *= q_inv;

    __shared__ __nv_fp8_e4m3 sm_k[64][128];
    __shared__ __nv_fp8_e4m3 sm_v[64][128];

    const int chunk = (S > 0 && num_splits > 0) ? ((S + num_splits - 1) / num_splits) : 0;
    const int t_start = split * chunk;
    const int t_end = (S > t_start) ? min(S, t_start + chunk) : t_start;

    float m_max = -1e30f, l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_fp8_e4m3* kb_base = k_cache + (static_cast<size_t>(b_kv) * S) * 128;
    const __nv_fp8_e4m3* vb_base = v_cache + (static_cast<size_t>(b_kv) * S) * 128;

    const int tok_load = threadIdx.x >> 3;
    const int col_load = (threadIdx.x & 7) << 4;

    for (int tb = t_start; tb < t_end; tb += 64) {
        const int valid = min(64, t_end - tb);
        if (tok_load < valid) {
            const size_t g_off = static_cast<size_t>(tb + tok_load) * 128 + col_load;
            *reinterpret_cast<uint4*>(&sm_k[tok_load][col_load]) =
                __ldcs(reinterpret_cast<const uint4*>(kb_base + g_off));
            *reinterpret_cast<uint4*>(&sm_v[tok_load][col_load]) =
                __ldcs(reinterpret_cast<const uint4*>(vb_base + g_off));
        }
        __syncthreads();
        for (int j = 0; j < valid; ++j) {
            const uint32_t kr = *reinterpret_cast<const uint32_t*>(&sm_k[j][lane * 4]);
            const uint32_t vr = *reinterpret_cast<const uint32_t*>(&sm_v[j][lane * 4]);
            const __nv_fp8_e4m3* kb = reinterpret_cast<const __nv_fp8_e4m3*>(&kr);
            const __nv_fp8_e4m3* vb = reinterpret_cast<const __nv_fp8_e4m3*>(&vr);
            const float dot = qv[0] * float(kb[0]) + qv[1] * float(kb[1]) +
                              qv[2] * float(kb[2]) + qv[3] * float(kb[3]);
            const float score = mg_warp_sum(dot);
            const float m_new = fmaxf(m_max, score);
            const float alpha = __expf(m_max - m_new);
            const float p = __expf(score - m_new);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * float(vb[i]);
            m_max = m_new;
        }
        __syncthreads();
    }

    const size_t p_idx = (static_cast<size_t>(b_kv) * num_splits + split) * 16 + warp;
    if (lane == 0) {
        part_m[p_idx] = m_max;
        part_l[p_idx] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        part_o[p_idx * 128 + lane * 4 + i] = acc[i];
    }
}

static int choose_splits(int B, int HKV, int S, int max_splits) {
#if VARIANT_CAND
    const int target_warps = (S >= 8192) ? 384 : 192;
    int splits = (target_warps + B * HKV - 1) / (B * HKV);
    splits = ((splits + 3) / 4) * 4;
    if (splits > max_splits) splits = max_splits;
    if (S / splits < 32) splits = std::max(4, ((S / 32) / 4) * 4);
    return std::max(4, splits);
#else
    const int target_ctas = (S >= 8192) ? 96 : 48;
    int splits = (target_ctas + B * HKV - 1) / (B * HKV);
    if (splits > max_splits) splits = max_splits;
    if (S / splits < 64) splits = std::max(1, S / 64);
    return std::max(1, splits);
#endif
}

static void launch_variant(
    const __nv_bfloat16* d_q, const __nv_fp8_e4m3* d_k, const __nv_fp8_e4m3* d_v,
    const __nv_bfloat16* d_g, float* d_po, float* d_pm, float* d_pl,
    __nv_bfloat16* d_out, int B, int HKV, int S, int splits, float sm_scale)
{
    const int HQ = HKV * 16;
#if VARIANT_CAND
    const dim3 grid1(B * HKV, (splits + 3) / 4);
    muse_gqa16_tc_fp8_splitkv_stage1<<<grid1, 128>>>(
        d_q, d_k, d_v, d_po, d_pm, d_pl, B, HKV, S, splits, sm_scale);
#else
    const dim3 grid1(B * HKV, splits);
    muse_gqa16_scalar_fp8_splitkv_stage1<<<grid1, 512>>>(
        d_q, d_k, d_v, d_po, d_pm, d_pl, B, HKV, S, splits, sm_scale);
#endif
    muse_gqa16_tc_reduce_gate<<<B * HQ, 32>>>(
        d_po, d_pm, d_pl, d_g, d_out, B, HKV, splits);
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int B = mg_get_dim(dims, "B", 1);
    const int S = mg_get_dim(dims, "S", 2048);
    constexpr int HKV = 2;
    constexpr int HQ = HKV * 16;
    constexpr int D = 128;
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(D));
    const int out_elems = B * HQ * D;
    const size_t y_bytes = (args.output_bytes > 0)
        ? args.output_bytes
        : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t out_bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);
    const int splits = choose_splits(B, HKV, S, 192);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_x(out_elems, 0.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_x.data(), sizeof(float), static_cast<size_t>(out_elems), fin);
        std::fclose(fin);
        if (got != static_cast<size_t>(out_elems)) return 2;
    } else {
        uint64_t rng = args.seed ? args.seed : 1ULL;
        for (int i = 0; i < out_elems; ++i) h_x[i] = mg_rand_f32(rng, 1.0f);
    }

    std::vector<__nv_bfloat16> h_q(out_elems), h_g(out_elems);
    for (int i = 0; i < out_elems; ++i) {
        h_q[i] = __float2bfloat16(h_x[i]);
        h_g[i] = __float2bfloat16(h_x[i] * 0.5f + 0.125f);
    }

    // Tile a 2048-token random FP8 KV pattern across S to keep host setup < 10 ms.
    const int kv_tile_s = std::min(S, 2048);
    const size_t kv_tile_n = static_cast<size_t>(kv_tile_s) * D;
    std::vector<__nv_fp8_e4m3> h_k_tile(kv_tile_n), h_v_tile(kv_tile_n);
    uint64_t krng = (args.seed ? args.seed : 1ULL) ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < kv_tile_n; ++i) {
        h_k_tile[i] = __nv_fp8_e4m3(mg_rand_f32(krng, 0.8f));
        h_v_tile[i] = __nv_fp8_e4m3(mg_rand_f32(krng, 0.8f));
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16 *d_q = nullptr, *d_g = nullptr;
    __nv_fp8_e4m3 *d_k = nullptr, *d_v = nullptr;
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    uint8_t* d_out_raw = nullptr;

    MG_CUDA_CHECK(cudaMalloc(&d_q, out_bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_g, out_bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(B) * HKV * S * D));
    MG_CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(B) * HKV * S * D));
    MG_CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(B) * HKV * splits * 16 * D * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_pm, static_cast<size_t>(B) * HKV * splits * 16 * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_pl, static_cast<size_t>(B) * HKV * splits * 16 * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + out_bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_out = reinterpret_cast<__nv_bfloat16*>(d_out_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), out_bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), out_bf16_bytes, cudaMemcpyHostToDevice));
    for (int bh = 0; bh < B * HKV; ++bh) {
        for (int pos = 0; pos < S; pos += kv_tile_s) {
            const int len = std::min(kv_tile_s, S - pos);
            const size_t off = (static_cast<size_t>(bh) * S + pos) * D;
            const size_t bytes = static_cast<size_t>(len) * D;
            MG_CUDA_CHECK(cudaMemcpy(d_k + off, h_k_tile.data(), bytes, cudaMemcpyHostToDevice));
            MG_CUDA_CHECK(cudaMemcpy(d_v + off, h_v_tile.data(), bytes, cudaMemcpyHostToDevice));
        }
    }
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw + args.canary_bytes + out_bf16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
    }

    uint32_t* d_flush = nullptr;
    size_t flush_elems = 0;
    if (args.l2_flush_mib > 0) {
        flush_elems = (static_cast<size_t>(args.l2_flush_mib) * 1024ULL * 1024ULL) / sizeof(uint32_t);
        MG_CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
        MG_CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));
    }

    for (int w = 0; w < args.warmup; ++w) {
        launch_variant(d_q, d_k, d_v, d_g, d_po, d_pm, d_pl, d_out, B, HKV, S, splits, sm_scale);
    }
    MG_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    MG_CUDA_CHECK(cudaEventCreate(&ev0));
    MG_CUDA_CHECK(cudaEventCreate(&ev1));
    const double t0 = mg_now_s();
    std::vector<double> samples_us;
    samples_us.reserve(args.iters);
    for (int it = 0; it < args.iters; ++it) {
        if (d_flush && flush_elems > 0) mg_l2_flush_kernel<<<256, 256>>>(d_flush, flush_elems);
        MG_CUDA_CHECK(cudaEventRecord(ev0));
        launch_variant(d_q, d_k, d_v, d_g, d_po, d_pm, d_pl, d_out, B, HKV, S, splits, sm_scale);
        MG_CUDA_CHECK(cudaEventRecord(ev1));
        MG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        MG_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    const double t1 = mg_now_s();

    std::vector<uint8_t> lead_chk(args.canary_bytes, 0u), trail_chk(args.canary_bytes, 0u);
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_out_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_out_raw + args.canary_bytes + out_bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<__nv_bfloat16> h_out_bf16(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, out_bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < out_elems; ++i) h_y[i] = __bfloat162float(h_out_bf16[i]);

    mg_emit_outputs(
        args, dims, "muse_gqa16_tc_fp8_splitkv_stage1", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_q);
    cudaFree(d_g);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_po);
    cudaFree(d_pm);
    cudaFree(d_pl);
    cudaFree(d_out_raw);
    return canary_ok ? 0 : 2;
}
