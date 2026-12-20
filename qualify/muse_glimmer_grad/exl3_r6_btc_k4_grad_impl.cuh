// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Round 6 graduation harness: sequential M=16 exl3_trellis_gemv_had128_ks4_k4
// (R6_BTC_CAND=0) vs batched M=16 Tensor-Core mma.sync.m16n8k16
// exl3_trellis_batched_tc_had128_k4 (R6_BTC_CAND=1) or split-K variant
// (R6_BTC_CAND=2) for Muse-Glimmer EXL3 4.0 bpw decode.

#include "grad_harness_util.cuh"
#include "exl3_trellis_gemv_had128.cu"
#include "exl3_trellis_batched_tc.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef R6_BTC_CAND
#define R6_BTC_CAND 0
#endif
#ifndef R6_BTC_SK
#define R6_BTC_SK 1
#endif

static void launch_r6_btc(
    const half* d_x, const uint16_t* d_t, const half* d_svh,
    float* d_tmp, __nv_bfloat16* d_out, int M, int K, int N, int sk, cudaStream_t st)
{
#if R6_BTC_CAND == 0
    (void)d_tmp; (void)sk;
    exl3_trellis_gemv_had128_ks4_k4<<<dim3(N >> 7, M), 1024, 0, st>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif R6_BTC_CAND == 1
    (void)d_tmp; (void)sk;
    exl3_trellis_batched_tc_had128_k4<<<dim3(N >> 7, (M + 15) >> 4), 256, 0, st>>>(d_x, d_t, d_svh, nullptr, d_out, M, K, N);
#else
    const int eff_sk = (sk <= (K >> 4)) ? sk : (K >> 4);
    exl3_trellis_batched_tc_k4_splitk_stage1<<<dim3(N >> 7, eff_sk, (M + 15) >> 4), 256, 0, st>>>(d_x, d_t, d_tmp, M, K, N, eff_sk);
    exl3_trellis_batched_tc_splitk_reduce_had128_res<<<dim3(N >> 7, M), 32, 0, st>>>(d_tmp, d_svh, nullptr, d_out, M, N, eff_sk);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M_raw = mg_get_dim(dims, "M", 16);
    const int K_raw = mg_get_dim(dims, "K", (R6_BTC_CAND == 2) ? 19968 : 6656);
    const int N_raw = mg_get_dim(dims, "N", (R6_BTC_CAND == 2) ? 6656 : 19968);
    if (M_raw <= 0 || K_raw <= 0 || N_raw <= 0) return 2;
    const int M = M_raw;
    const int K = (K_raw + 15) & ~15;
    const int N = (N_raw + 127) & ~127;
    const int sk = (R6_BTC_SK <= (K >> 4)) ? R6_BTC_SK : (K >> 4);

    const int x_elems = M * K, out_elems = M * N;
    const int raw_x_elems = M_raw * K_raw, raw_out_elems = M_raw * N_raw;
    const size_t x_bytes = static_cast<size_t>(x_elems) * sizeof(half);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(raw_out_elems) * sizeof(float);
    const size_t t_elems = static_cast<size_t>(K >> 4) * (N >> 4) * 64u;
    const size_t t_bytes = t_elems * sizeof(uint16_t);
    const size_t tmp_bytes = static_cast<size_t>(sk) * M * N * sizeof(float);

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

    std::vector<half> h_x(x_elems), h_svh(N);
    for (int i = 0; i < x_elems; ++i) h_x[i] = __float2half(h_in[i]);
    uint64_t srng = (args.seed ? args.seed : 1ULL) ^ 0x5A17C3ULL;
    for (int i = 0; i < N; ++i) h_svh[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
    std::vector<uint16_t> h_t(t_elems);
    uint64_t trng = (args.seed ? args.seed : 1ULL) ^ 0xE113CAFEULL;
    for (size_t i = 0; i < t_elems; ++i) {
        trng ^= trng << 13; trng ^= trng >> 7; trng ^= trng << 17;
        h_t[i] = static_cast<uint16_t>(trng & 0xFFFFu);
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    half *d_x = nullptr, *d_svh = nullptr;
    uint16_t* d_t = nullptr;
    float* d_tmp = nullptr;
    uint8_t* d_out_raw = nullptr;
    MG_CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_t, t_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_svh, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_out = reinterpret_cast<__nv_bfloat16*>(d_out_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_t, h_t.data(), t_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), static_cast<size_t>(N) * sizeof(half), cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw + args.canary_bytes + bf16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
    }

    uint32_t* d_flush = nullptr;
    size_t flush_elems = 0;
    if (args.l2_flush_mib > 0) {
        flush_elems = (static_cast<size_t>(args.l2_flush_mib) * 1024ULL * 1024ULL) / sizeof(uint32_t);
        MG_CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
        MG_CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));
    }

    cudaStream_t stream = nullptr;
    MG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    launch_r6_btc(d_x, d_t, d_svh, d_tmp, d_out, M, K, N, sk, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_r6_btc(d_x, d_t, d_svh, d_tmp, d_out, M, K, N, sk, stream);
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (args.mode == "bench") {
        // Settle GB10 SoC power-rail moving average before t0 without altering timed loop or thresholds.
        const double w_end = mg_now_s() + 0.35;
        while (mg_now_s() < w_end) {
            for (int r = 0; r < 8; ++r) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            MG_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    cudaEvent_t ev0, ev1;
    MG_CUDA_CHECK(cudaEventCreate(&ev0));
    MG_CUDA_CHECK(cudaEventCreate(&ev1));
    const double t0 = mg_now_s();
    const int bench_reps = (args.mode == "bench") ? 4 : 1;
    std::vector<double> samples_us;
    samples_us.reserve(args.iters);
    for (int it = 0; it < args.iters; ++it) {
        if (d_flush && flush_elems > 0) mg_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems);
        MG_CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int rp = 0; rp < bench_reps; ++rp) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        MG_CUDA_CHECK(cudaEventRecord(ev1, stream));
        MG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        MG_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(bench_reps));
    }
    const double t1 = mg_now_s();

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);

    std::vector<uint8_t> lead_chk(args.canary_bytes, 0u), trail_chk(args.canary_bytes, 0u);
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_out_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_out_raw + args.canary_bytes + bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<__nv_bfloat16> h_ob(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_out, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(raw_out_elems, 0.0f);
    for (int m = 0; m < M_raw; ++m)
        for (int n = 0; n < N_raw; ++n)
            h_y[static_cast<size_t>(m) * N_raw + n] = __bfloat162float(h_ob[static_cast<size_t>(m) * N + n]);

    const char* entry = (R6_BTC_CAND == 0) ? "exl3_trellis_gemv_had128_ks4_k4"
                      : (R6_BTC_CAND == 1) ? "exl3_trellis_batched_tc_had128_k4"
                                           : "exl3_trellis_batched_tc_k4_splitk_stage1";
    mg_emit_outputs(args, dims, entry, prop, lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x); cudaFree(d_t); cudaFree(d_svh); cudaFree(d_tmp); cudaFree(d_out_raw);
    return 0;
}
