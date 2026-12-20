// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the 3-stage b12x.gemm.trellis_linear post-path
// (FP16 post_had128 -> FP16 svh scale -> BF16 cast, VARIANT_CAND=0) against
// the fused single-pass epilogue prototype (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "exl3_trellis_post_had128_epilogue.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

extern "C" __global__ void trellis_post_had_f16_base(
    const half* __restrict__ in, half* __restrict__ out, int M, int N)
{
    if (M <= 0 || N <= 0) return;
    const int bpr = (N + 127) >> 7;
    const int bid = blockIdx.x, m = bid / bpr, blk = bid - m * bpr;
    if (m >= M) return;
    const int lane = threadIdx.x & 31, blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * N;
    if (blk_start + 128 <= N && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(in + row_off + col);
        const half* rh = reinterpret_cast<const half*>(&raw);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(rh[i]);
        mg_ep_fwht128_warp(v);
        half oh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = __float2half(v[i]);
        *reinterpret_cast<uint2*>(out + row_off + col) = *reinterpret_cast<const uint2*>(oh);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < N) out[row_off + col] = in[row_off + col];
        }
    }
}

extern "C" __global__ void trellis_svh_mul_f16_base(
    half* __restrict__ buf, const half* __restrict__ svh, int M, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx < total) {
        const int col = idx % N;
        buf[idx] = __float2half(__half2float(buf[idx]) * __half2float(svh[col]));
    }
}

extern "C" __global__ void trellis_cast_f16_to_bf16_base(
    const half* __restrict__ in, __nv_bfloat16* __restrict__ out, int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] = __float2bfloat16(__half2float(in[idx]));
    }
}

static void launch_epilogue(
    const half* d_gemm, const half* d_svh, half* d_tmp_f16,
    __nv_bfloat16* d_out, int M, int N)
{
    const int bpr = (N + 127) >> 7;
    const int nblocks = M * bpr;
#if VARIANT_CAND
    const int w_cta = (nblocks < 192) ? 1 : 4;
    const int grid = (nblocks + w_cta - 1) / w_cta;
    exl3_trellis_post_had128_epilogue<<<grid, w_cta * 32>>>(
        d_gemm, d_svh, nullptr, d_out, M, N);
#else
    const int total = M * N;
    trellis_post_had_f16_base<<<nblocks, 32>>>(d_gemm, d_tmp_f16, M, N);
    trellis_svh_mul_f16_base<<<(total + 255) / 256, 256>>>(d_tmp_f16, d_svh, M, N);
    trellis_cast_f16_to_bf16_base<<<(total + 255) / 256, 256>>>(d_tmp_f16, d_out, total);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M = mg_get_dim(dims, "M", 1);
    const int N = mg_get_dim(dims, "N", 19968);
    const int out_elems = M * N;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t f16_bytes = static_cast<size_t>(out_elems) * sizeof(half);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_x(out_elems, 0.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        if (std::fread(h_x.data(), sizeof(float), static_cast<size_t>(out_elems), fin) != static_cast<size_t>(out_elems)) {
            std::fclose(fin);
            return 2;
        }
        std::fclose(fin);
    } else {
        uint64_t rng = args.seed ? args.seed : 1ULL;
        for (int i = 0; i < out_elems; ++i) h_x[i] = mg_rand_f32(rng, 1.0f);
    }

    std::vector<half> h_gemm(out_elems), h_svh(N);
    for (int i = 0; i < out_elems; ++i) h_gemm[i] = __float2half(h_x[i]);
    uint64_t srng = (args.seed ? args.seed : 1ULL) ^ 0xBEEFCAFEULL;
    for (int i = 0; i < N; ++i) h_svh[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    half *d_gemm = nullptr, *d_svh = nullptr, *d_tmp = nullptr;
    uint8_t* d_out_raw = nullptr;

    MG_CUDA_CHECK(cudaMalloc(&d_gemm, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_svh, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_tmp, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_out = reinterpret_cast<__nv_bfloat16*>(d_out_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_gemm, h_gemm.data(), f16_bytes, cudaMemcpyHostToDevice));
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

    for (int w = 0; w < args.warmup; ++w) {
        launch_epilogue(d_gemm, d_svh, d_tmp, d_out, M, N);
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
        launch_epilogue(d_gemm, d_svh, d_tmp, d_out, M, N);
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
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_out_raw + args.canary_bytes + bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<__nv_bfloat16> h_out_bf16(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < out_elems; ++i) h_y[i] = __bfloat162float(h_out_bf16[i]);

    mg_emit_outputs(
        args, dims, "exl3_trellis_post_had128_epilogue", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_gemm);
    cudaFree(d_svh);
    cudaFree(d_tmp);
    cudaFree(d_out_raw);
    return canary_ok ? 0 : 2;
}
