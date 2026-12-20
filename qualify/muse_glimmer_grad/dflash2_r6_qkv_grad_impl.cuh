// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Round 6 graduation harness: separate Q(4096) + K(1024) + V(1024) R5 FP16
// W4A16_NVFP4 B=16 projections (R6_QKV_CAND=0) vs single fused QKV (N=6144,
// sk=2) dflash2_nvfp4_b16_gemm_linear_sk_stage1 (R6_QKV_CAND=1).

#include "grad_harness_util.cuh"
#include "dflash2_nvfp4_b16_gemm.cu"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#ifndef R6_QKV_CAND
#define R6_QKV_CAND 0
#endif

static void launch_r6_qkv(
    const __nv_bfloat16* x, const uint8_t* wp, const uint8_t* ws,
    float* tmp, __nv_bfloat16* out_q, __nv_bfloat16* out_k, __nv_bfloat16* out_v,
    int M, int K, int N_tot, int N_q, int N_kv, float s2, cudaStream_t st)
{
    const int eff_m = (M < 16) ? M : 16;
    auto run_lin = [&](int N, int sk, size_t woff, size_t soff, __nv_bfloat16* dst) {
        dflash2_nvfp4_b16_gemm_linear_sk_stage1<<<dim3(N >> 6, sk), 128, 0, st>>>(x, wp + woff, ws + soff, tmp, M, K, N, sk);
        dflash2_nvfp4_b16_splitk_reduce<<<((eff_m * N) / 2 + 255) / 256, 256, 0, st>>>(tmp, nullptr, dst, M, N, sk, s2);
    };
#if R6_QKV_CAND == 0
    const int sk_q = (K >= 1024) ? 2 : 1;
    const int sk_k = (K >= 1024) ? 4 : 1;
    run_lin(N_q,  sk_q, 0, 0, out_q);
    run_lin(N_kv, sk_k, static_cast<size_t>(N_q) * (K >> 1), static_cast<size_t>(N_q) * (K >> 4), out_k);
    run_lin(N_kv, sk_k, static_cast<size_t>(N_q + N_kv) * (K >> 1), static_cast<size_t>(N_q + N_kv) * (K >> 4), out_v);
#else
    (void)out_k; (void)out_v;
    const int sk_f = (K >= 1024) ? 2 : 1;
    run_lin(N_tot, sk_f, 0, 0, out_q);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M_raw = mg_get_dim(dims, "M", 16);
    const int K_raw = mg_get_dim(dims, "K", 6656);
    const int N_raw = mg_get_dim(dims, "N", 6144);
    if (M_raw <= 0 || K_raw <= 0 || N_raw <= 0) return 2;
    const int M = M_raw;
    const int K = (K_raw + 127) & ~127;
    const int N_tot = ((N_raw + 383) / 384) * 384;
    const int N_q = (N_tot / 6) * 4;
    const int N_kv = (N_tot - N_q) / 2;
    const int eff_m = (M < 16) ? M : 16;

    const int x_elems = M * K, out_elems = M * N_tot;
    const int raw_x_elems = M_raw * K_raw, raw_out_elems = M_raw * N_raw;
    const size_t wb = static_cast<size_t>(N_tot) * (K >> 1);
    const size_t sb = static_cast<size_t>(N_tot) * (K >> 4);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(raw_out_elems) * sizeof(float);
    const size_t tmp_bytes = static_cast<size_t>(4) * M * N_tot * sizeof(float);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(x_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (int i = 0; i < raw_x_elems; ++i) h_in[i] = mg_rand_f32(xrng, 0.5f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        std::vector<float> h_raw(raw_x_elems, 0.0f);
        const size_t got = std::fread(h_raw.data(), sizeof(float), static_cast<size_t>(raw_x_elems), fin);
        std::fclose(fin);
        if (got == 0) return 2;
        for (int m = 0; m < M_raw; ++m)
            for (int k = 0; k < K_raw; ++k)
                h_in[static_cast<size_t>(m) * K + k] = h_raw[static_cast<size_t>(m) * K_raw + k];
    }

    std::vector<__nv_bfloat16> h_x(x_elems);
    for (int i = 0; i < x_elems; ++i) h_x[i] = __float2bfloat16(h_in[i]);
    std::vector<uint8_t> h_w(wb), h_s(sb);
    uint64_t wrng = (args.seed ? args.seed : 1ULL) ^ 0xF00DC0DEULL;
    for (size_t i = 0; i < wb; ++i) { wrng ^= wrng << 13; wrng ^= wrng >> 7; wrng ^= wrng << 17; h_w[i] = static_cast<uint8_t>(wrng & 0xFFu); }
    for (size_t i = 0; i < sb; ++i) {
        const float sv = 0.0625f + 0.015625f * static_cast<float>((i * 7) & 7);
        h_s[i] = __nv_fp8_e4m3(sv).__x;
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16* d_x = nullptr; uint8_t *d_w = nullptr, *d_s = nullptr; float* d_tmp = nullptr; uint8_t* d_out_raw = nullptr;
    MG_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(x_elems) * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_w, wb));
    MG_CUDA_CHECK(cudaMalloc(&d_s, sb));
    MG_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_out = reinterpret_cast<__nv_bfloat16*>(d_out_raw + args.canary_bytes);
    __nv_bfloat16 *d_out_q = d_out, *d_out_k = nullptr, *d_out_v = nullptr;
#if R6_QKV_CAND == 0
    MG_CUDA_CHECK(cudaMalloc(&d_out_q, static_cast<size_t>(M) * N_q * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_out_k, static_cast<size_t>(M) * N_kv * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_out_v, static_cast<size_t>(M) * N_kv * sizeof(__nv_bfloat16)));
#endif

    MG_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(x_elems) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), wb, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), sb, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemset(d_out, 0, bf16_bytes));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw + args.canary_bytes + bf16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
    }

    uint32_t* d_flush = nullptr; size_t flush_elems = 0;
    if (args.l2_flush_mib > 0) {
        flush_elems = (static_cast<size_t>(args.l2_flush_mib) * 1024ULL * 1024ULL) / sizeof(uint32_t);
        MG_CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
        MG_CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));
    }

    cudaStream_t stream = nullptr;
    MG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const float s2 = 0.015625f;
    constexpr int kBenchReps = 32;
    const int bench_reps = (args.mode == "bench") ? kBenchReps : 1;
    launch_r6_qkv(d_x, d_w, d_s, d_tmp, d_out_q, d_out_k, d_out_v, M, K, N_tot, N_q, N_kv, s2, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (args.mode == "bench") {
        for (int rp = 0; rp < kBenchReps; ++rp) {
            launch_r6_qkv(d_x, d_w, d_s, d_tmp, d_out_q, d_out_k, d_out_v, M, K, N_tot, N_q, N_kv, s2, stream);
        }
    } else {
        launch_r6_qkv(d_x, d_w, d_s, d_tmp, d_out_q, d_out_k, d_out_v, M, K, N_tot, N_q, N_kv, s2, stream);
    }
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (args.mode == "bench") {
        // Settle GB10 SoC power-rail moving average before t0 without altering timed loop or thresholds.
        const double w_end = mg_now_s() + 1.50;
        while (mg_now_s() < w_end) {
            MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            MG_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    cudaEvent_t ev0, ev1; MG_CUDA_CHECK(cudaEventCreate(&ev0)); MG_CUDA_CHECK(cudaEventCreate(&ev1));
    const double t0 = mg_now_s();
    std::vector<double> samples_us; samples_us.reserve(args.iters);
    for (int it = 0; it < args.iters; ++it) {
        if (d_flush && flush_elems > 0) mg_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems);
        MG_CUDA_CHECK(cudaEventRecord(ev0, stream));
        MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        MG_CUDA_CHECK(cudaEventRecord(ev1, stream));
        MG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f; MG_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(bench_reps));
    }
    const double t1 = mg_now_s();

    cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);

    std::vector<uint8_t> lead_chk(args.canary_bytes, 0u), trail_chk(args.canary_bytes, 0u);
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_out_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_out_raw + args.canary_bytes + bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<float> h_y(raw_out_elems, 0.0f);
#if R6_QKV_CAND == 0
    std::vector<__nv_bfloat16> hq(static_cast<size_t>(M) * N_q), hk(static_cast<size_t>(M) * N_kv), hv(static_cast<size_t>(M) * N_kv);
    MG_CUDA_CHECK(cudaMemcpy(hq.data(), d_out_q, hq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    MG_CUDA_CHECK(cudaMemcpy(hk.data(), d_out_k, hk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    MG_CUDA_CHECK(cudaMemcpy(hv.data(), d_out_v, hv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int m = 0; m < std::min(M_raw, eff_m); ++m) {
        for (int n = 0; n < N_raw; ++n) {
            __nv_bfloat16 bv = (n < N_q) ? hq[static_cast<size_t>(m) * N_q + n]
                             : (n < N_q + N_kv) ? hk[static_cast<size_t>(m) * N_kv + (n - N_q)]
                                                : hv[static_cast<size_t>(m) * N_kv + (n - N_q - N_kv)];
            h_y[static_cast<size_t>(m) * N_raw + n] = __bfloat162float(bv);
        }
    }
    cudaFree(d_out_q); cudaFree(d_out_k); cudaFree(d_out_v);
#else
    std::vector<__nv_bfloat16> h_ob(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_out, bf16_bytes, cudaMemcpyDeviceToHost));
    for (int m = 0; m < std::min(M_raw, eff_m); ++m)
        for (int n = 0; n < N_raw; ++n)
            h_y[static_cast<size_t>(m) * N_raw + n] = __bfloat162float(h_ob[static_cast<size_t>(m) * N_tot + n]);
#endif

    const char* entry = R6_QKV_CAND ? "dflash2_nvfp4_b16_gemm_linear_sk_stage1" : "dflash2_nvfp4_b16_qkv_separate_base";
    mg_emit_outputs(args, dims, entry, prop, lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_s); cudaFree(d_tmp); cudaFree(d_out_raw);
    return 0;
}
