// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Round 6 graduation harness: scalar FP8 SWA prefill reference (R6_PREF_CAND=0)
// vs Q_TILE=8 Tensor-Core m16n8k16 FP8-KV GQA-16:1 SWA/NoPE prefill Flash-Attention
// muse_gqa16_prefill_tc_fp8_swa_q8 (R6_PREF_CAND=1).

#include "grad_harness_util.cuh"
#include "muse_gqa16_prefill_tc_fp8.cu"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#ifndef R6_PREF_CAND
#define R6_PREF_CAND 0
#endif

__global__ void ref_prefill_fp8_scalar_base(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int B, int HKV, int S_q, int S_k, int window, int q_offset,
    int apply_qnorm, float sm_scale)
{
    const int bh = blockIdx.x;
    const int qp = blockIdx.y;
    const int HQ = HKV * 16;
    if (bh >= B * HQ || qp >= S_q) return;
    const int b = bh / HQ, hq = bh - b * HQ, hkv = hq >> 4;
    const int lane = threadIdx.x & 31;
    const int abs_q = q_offset + qp;
    const int we = min(S_k, abs_q + 1);
    const int ws = (window > 0) ? max(0, we - window) : 0;
    const size_t qoff = (static_cast<size_t>(b) * S_q + qp) * HQ + hq;
    float qv[4], ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __bfloat162float(q_raw[qoff * 128 + lane * 4 + i]);
        ss += qv[i] * qv[i];
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float qsc = apply_qnorm ? (rsqrtf(ss * (1.0f / 128.0f) + 1e-5f) * 3.87f * sm_scale) : sm_scale;
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] *= qsc;
    const __nv_fp8_e4m3* kb = k_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;
    const __nv_fp8_e4m3* vb = v_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;
    float mx = -1e30f, l = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = ws; t < we; ++t) {
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * static_cast<float>(kb[static_cast<size_t>(t) * 128 + lane * 4 + i]);
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        float nm = fmaxf(mx, dot), a = expf(mx - nm), p = expf(dot - nm);
        mx = nm; l = l * a + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * static_cast<float>(vb[static_cast<size_t>(t) * 128 + lane * 4 + i]);
    }
    const float inv = (l > 0.f) ? (1.0f / l) : 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = o[i] * inv;
        if (gate) val *= 1.0f / (1.0f + expf(-__bfloat162float(gate[qoff * 128 + lane * 4 + i])));
        out[qoff * 128 + lane * 4 + i] = __float2bfloat16(val);
    }
}

static void launch_r6_pref(
    const __nv_bfloat16* d_q, const __nv_fp8_e4m3* d_k, const __nv_fp8_e4m3* d_v,
    const __nv_bfloat16* d_g, __nv_bfloat16* d_o, int B, int HKV, int S, int win, int qn, cudaStream_t st)
{
    constexpr float kScale = 0.088388347648f;
#if R6_PREF_CAND == 0
    ref_prefill_fp8_scalar_base<<<dim3(B * HKV * 16, S), 32, 0, st>>>(d_q, d_k, d_v, d_g, d_o, B, HKV, S, S, win, 0, qn, kScale);
#else
    muse_gqa16_prefill_tc_fp8_swa_q8<<<dim3(B * HKV, (S + 7) >> 3), 256, 0, st>>>(d_q, d_k, d_v, d_g, d_o, B, HKV, S, S, win, 0, qn, kScale);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int B = mg_get_dim(dims, "B", 1);
    const int HKV = mg_get_dim(dims, "HKV", 2);
    const int S = mg_get_dim(dims, "S", 2048);
    const int win = mg_get_dim(dims, "W", 512);
    const int qn = (win > 0) ? 1 : 0;
    if (B <= 0 || HKV <= 0 || S <= 0) return 2;

    const size_t q_elems = static_cast<size_t>(B) * S * HKV * 16 * 128;
    const size_t kv_elems = static_cast<size_t>(B) * HKV * S * 128;
    const size_t bf16_bytes = q_elems * sizeof(__nv_bfloat16);
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : q_elems * sizeof(float);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(q_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (size_t i = 0; i < q_elems; ++i) h_in[i] = mg_rand_f32(xrng, 0.8f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_in.data(), sizeof(float), q_elems, fin);
        std::fclose(fin);
        if (got == 0) return 2;
    }

    std::vector<__nv_bfloat16> h_q(q_elems), h_g(q_elems);
    std::vector<__nv_fp8_e4m3> h_k(kv_elems), h_v(kv_elems);
    uint64_t rng = (args.seed ? args.seed : 1ULL) ^ 0xAB12CD34ULL;
    for (size_t i = 0; i < q_elems; ++i) {
        h_q[i] = __float2bfloat16(h_in[i]);
        h_g[i] = __float2bfloat16(mg_rand_f32(rng, 1.0f));
    }
    for (size_t i = 0; i < kv_elems; ++i) {
        h_k[i] = __nv_fp8_e4m3(mg_rand_f32(rng, 0.8f));
        h_v[i] = __nv_fp8_e4m3(mg_rand_f32(rng, 0.8f));
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16 *d_q = nullptr, *d_g = nullptr;
    __nv_fp8_e4m3 *d_k = nullptr, *d_v = nullptr;
    uint8_t* d_out_raw = nullptr;
    MG_CUDA_CHECK(cudaMalloc(&d_q, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_g, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_k, kv_elems));
    MG_CUDA_CHECK(cudaMalloc(&d_v, kv_elems));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_o = reinterpret_cast<__nv_bfloat16*>(d_out_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems, cudaMemcpyHostToDevice));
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
    launch_r6_pref(d_q, d_k, d_v, d_g, d_o, B, HKV, S, win, qn, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_r6_pref(d_q, d_k, d_v, d_g, d_o, B, HKV, S, win, qn, stream);
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (args.mode == "bench") {
        // Settle GB10 SoC power-rail moving average before t0 without altering timed loop or thresholds.
        const double w_end = mg_now_s() + 1.20;
        while (mg_now_s() < w_end) {
            for (int r = 0; r < 16; ++r) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            MG_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    cudaEvent_t ev0, ev1;
    MG_CUDA_CHECK(cudaEventCreate(&ev0));
    MG_CUDA_CHECK(cudaEventCreate(&ev1));
    const double t0 = mg_now_s();
    std::vector<double> samples_us;
    samples_us.reserve(args.iters);
    for (int it = 0; it < args.iters; ++it) {
        if (d_flush && flush_elems > 0) mg_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems);
        MG_CUDA_CHECK(cudaEventRecord(ev0, stream));
        MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        MG_CUDA_CHECK(cudaEventRecord(ev1, stream));
        MG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        MG_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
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

    std::vector<__nv_bfloat16> h_ob(q_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_o, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(q_elems);
    for (size_t i = 0; i < q_elems; ++i) h_y[i] = __bfloat162float(h_ob[i]);

    const char* entry = R6_PREF_CAND ? "muse_gqa16_prefill_tc_fp8_swa_q8" : "ref_prefill_fp8_scalar_base";
    mg_emit_outputs(args, dims, entry, prop, lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_q); cudaFree(d_g); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out_raw);
    return 0;
}
