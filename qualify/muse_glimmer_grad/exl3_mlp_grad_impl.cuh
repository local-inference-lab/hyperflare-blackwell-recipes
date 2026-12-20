// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the unfused 4-kernel EXL3 MLP transition
// (VARIANT_CAND=0) against the bit-exact 5-stage megakernel (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "exl3_mlp_megakernel.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

extern "C" __global__ void exl3_post_had128_base(
    const half* __restrict__ in, const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out, int M, int N)
{
    if (M <= 0 || N <= 0) return;
    const int blocks_per_row = (N + 127) >> 7;
    const int bid = blockIdx.x;
    const int m = bid / blocks_per_row;
    const int blk = bid - m * blocks_per_row;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const int blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * N;
    if (blk_start + 128 <= N && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(in + row_off + col);
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + col);
        const half* rh = reinterpret_cast<const half*>(&raw);
        const half* sh = reinterpret_cast<const half*>(&sv);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(rh[i]);
        mg_mlp_fwht128_warp(v);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
        *reinterpret_cast<uint2*>(out + row_off + col) = *reinterpret_cast<const uint2*>(ob);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < N) {
                out[row_off + col] = __float2bfloat16(__half2float(in[row_off + col]) * __half2float(svh[col]));
            }
        }
    }
}

extern "C" __global__ void exl3_swiglu_base(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ inter, int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float gf = __bfloat162float(gate[idx]);
        const float uf = __bfloat162float(up[idx]);
        inter[idx] = __float2bfloat16(mg_mlp_silu(gf) * uf);
    }
}

extern "C" __global__ void exl3_pre_had128_base(
    const __nv_bfloat16* __restrict__ in, const half* __restrict__ suh,
    half* __restrict__ out, int M, int N)
{
    if (M <= 0 || N <= 0) return;
    const int blocks_per_row = (N + 127) >> 7;
    const int bid = blockIdx.x;
    const int m = bid / blocks_per_row;
    const int blk = bid - m * blocks_per_row;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const int blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * N;
    if (blk_start + 128 <= N && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(in + row_off + col);
        const uint2 su = *reinterpret_cast<const uint2*>(suh + col);
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&raw);
        const half* sh = reinterpret_cast<const half*>(&su);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(rb[i]) * __half2float(sh[i]);
        mg_mlp_fwht128_warp(v);
        half oh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = __float2half(v[i]);
        *reinterpret_cast<uint2*>(out + row_off + col) = *reinterpret_cast<const uint2*>(oh);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < N) {
                out[row_off + col] = __float2half(__bfloat162float(in[row_off + col]) * __half2float(suh[col]));
            }
        }
    }
}

static void launch_mlp(
    const half* d_gr, const half* d_ur, const half* d_sg, const half* d_su, const half* d_sd,
    __nv_bfloat16* d_g_bf, __nv_bfloat16* d_u_bf, __nv_bfloat16* d_inter,
    half* d_out, int M, int N)
{
    const int bpr = (N + 127) >> 7;
    const int nblocks = M * bpr;
#if VARIANT_CAND
    const int w_cta = (nblocks < 192) ? 1 : 4;
    const int grid = (nblocks + w_cta - 1) / w_cta;
    exl3_post_swiglu_pre_had128_megakernel<<<grid, w_cta * 32>>>(
        d_gr, d_ur, d_sg, d_su, d_sd, d_out, M, N);
#else
    const int total = M * N;
    exl3_post_had128_base<<<nblocks, 32>>>(d_gr, d_sg, d_g_bf, M, N);
    exl3_post_had128_base<<<nblocks, 32>>>(d_ur, d_su, d_u_bf, M, N);
    exl3_swiglu_base<<<(total + 255) / 256, 256>>>(d_g_bf, d_u_bf, d_inter, total);
    exl3_pre_had128_base<<<nblocks, 32>>>(d_inter, d_sd, d_out, M, N);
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

    std::vector<half> h_gr(out_elems), h_ur(out_elems), h_sg(N), h_su(N), h_sd(N);
    for (int i = 0; i < out_elems; ++i) {
        h_gr[i] = __float2half(h_x[i]);
        h_ur[i] = __float2half(h_x[(i * 7 + 3) % out_elems] * 0.75f);
    }
    uint64_t srng = (args.seed ? args.seed : 1ULL) ^ 0xA5A5A5A5ULL;
    for (int i = 0; i < N; ++i) {
        h_sg[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
        h_su[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
        h_sd[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    half *d_gr = nullptr, *d_ur = nullptr, *d_sg = nullptr, *d_su = nullptr, *d_sd = nullptr;
    __nv_bfloat16 *d_g_bf = nullptr, *d_u_bf = nullptr, *d_inter = nullptr;
    uint8_t* d_out_raw = nullptr;

    MG_CUDA_CHECK(cudaMalloc(&d_gr, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_ur, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_sg, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_su, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_sd, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_g_bf, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_u_bf, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_inter, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_out_raw, args.canary_bytes + f16_bytes + args.canary_bytes));
    half* d_out = reinterpret_cast<half*>(d_out_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_gr, h_gr.data(), f16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_ur, h_ur.data(), f16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), static_cast<size_t>(N) * sizeof(half), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), static_cast<size_t>(N) * sizeof(half), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_sd, h_sd.data(), static_cast<size_t>(N) * sizeof(half), cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_out_raw + args.canary_bytes + f16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
    }

    uint32_t* d_flush = nullptr;
    size_t flush_elems = 0;
    if (args.l2_flush_mib > 0) {
        flush_elems = (static_cast<size_t>(args.l2_flush_mib) * 1024ULL * 1024ULL) / sizeof(uint32_t);
        MG_CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
        MG_CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));
    }

    for (int w = 0; w < args.warmup; ++w) {
        launch_mlp(d_gr, d_ur, d_sg, d_su, d_sd, d_g_bf, d_u_bf, d_inter, d_out, M, N);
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
        launch_mlp(d_gr, d_ur, d_sg, d_su, d_sd, d_g_bf, d_u_bf, d_inter, d_out, M, N);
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
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_out_raw + args.canary_bytes + f16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<half> h_out_f16(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_out_f16.data(), d_out, f16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < out_elems; ++i) h_y[i] = __half2float(h_out_f16[i]);

    mg_emit_outputs(
        args, dims, "exl3_post_swiglu_pre_had128_megakernel", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_gr);
    cudaFree(d_ur);
    cudaFree(d_sg);
    cudaFree(d_su);
    cudaFree(d_sd);
    cudaFree(d_g_bf);
    cudaFree(d_u_bf);
    cudaFree(d_inter);
    cudaFree(d_out_raw);
    return canary_ok ? 0 : 2;
}
