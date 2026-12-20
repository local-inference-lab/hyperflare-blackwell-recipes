// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the 3-stage unfused EXL3 MUL1 decode GEMV +
// post_had128 + svh*BF16 DRAM path (VARIANT_CAND=0) against the fused
// single-pass exl3_trellis_gemv_had128 kernel (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "exl3_trellis_gemv_had128.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef EXL3_HALF_BITS_SEL
#define EXL3_HALF_BITS_SEL 8
#endif
#ifndef EXL3_USE_KS2
#define EXL3_USE_KS2 0
#endif
#ifndef EXL3_ENTRY_NAME
#if EXL3_USE_KS2 == 4 && EXL3_HALF_BITS_SEL == 8
#define EXL3_ENTRY_NAME "exl3_trellis_gemv_had128_ks4_k4"
#elif EXL3_USE_KS2 == 1 && EXL3_HALF_BITS_SEL == 8
#define EXL3_ENTRY_NAME "exl3_trellis_gemv_had128_ks2_k4"
#else
#define EXL3_ENTRY_NAME "exl3_trellis_gemv_had128_k4"
#endif
#endif

// Unfused stage 1: EXL3 MUL1 decode GEMV -> FP16 raw output in DRAM.
template <int HALF_BITS>
__device__ __forceinline__ void mg_exl3_gemv_raw_base_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ gemm_out,
    int M, int K, int N)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    constexpr int V4_WORDS = WIDTH_U32 / 4;
    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || (n_blk << 7) >= N || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 3;
    const int n_lo_off = 2 * (lane >> 3) + ((lane >> 2) & 1);
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    extern __shared__ half sm_x[];
    __shared__ uint32_t sm_t[8][WIDTH_U32];

    const half* x_row = x_rot + static_cast<size_t>(m) * K;
    const int k8 = K >> 3;
    if ((K & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0)) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        uint4* sv = reinterpret_cast<uint4*>(sm_x);
        for (int c = tid; c < k8; c += 256) sv[c] = xv[c];
    } else {
        for (int c = tid; c < K; c += 256) sm_x[c] = x_row[c];
    }
    __syncthreads();

    const int k0 = 2 * r;
    const int k1 = 2 * r + 1;
    const int k2 = 2 * r + 8;
    const int k3 = 2 * r + 9;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_tile_stride_u32 = static_cast<size_t>(n_tiles) * WIDTH_U32;
    float acc0 = 0.0f, acc1 = 0.0f, sum_x = 0.0f;
    uint32_t* sm_warp = sm_t[warp];

    for (int kt = 0; kt < k_tiles; ++kt) {
        const uint32_t* p = t_base + static_cast<size_t>(kt) * k_tile_stride_u32
                                   + static_cast<size_t>(n_tile) * WIDTH_U32;
        if (lane < V4_WORDS) {
            reinterpret_cast<uint4*>(sm_warp)[lane] = reinterpret_cast<const uint4*>(p)[lane];
        }
        __syncwarp();
        const half* xk = sm_x + (kt << 4);
        const float x0 = __half2float(xk[k0]);
        const float x1 = __half2float(xk[k1]);
        const float x2 = __half2float(xk[k2]);
        const float x3 = __half2float(xk[k3]);
        sum_x += (x0 + x1) + (x2 + x3);
        acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 0>(sm_warp, lane)) * x0;
        acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 1>(sm_warp, lane)) * x1;
        acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 2>(sm_warp, lane)) * x2;
        acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 3>(sm_warp, lane)) * x3;
        acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 4>(sm_warp, lane)) * x0;
        acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 5>(sm_warp, lane)) * x1;
        acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 6>(sm_warp, lane)) * x2;
        acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 7>(sm_warp, lane)) * x3;
        __syncwarp();
    }
    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasEff = -3.453125f;
    acc0 = acc0 * kInv + sum_x * kBiasEff;
    acc1 = acc1 * kInv + sum_x * kBiasEff;
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (r == 0) {
        const size_t base = static_cast<size_t>(m) * N + (n_blk << 7) + (warp << 4);
        gemm_out[base + n_lo_off] = __float2half(acc0);
        gemm_out[base + n_lo_off + 8] = __float2half(acc1);
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_gemv_raw_f16_base(
    const half* __restrict__ x_rot, const uint16_t* __restrict__ trellis,
    half* __restrict__ gemm_out, int M, int K, int N) {
    mg_exl3_gemv_raw_base_impl<EXL3_HALF_BITS_SEL>(x_rot, trellis, gemm_out, M, K, N);
}

// Unfused stage 2: post_had128 FP16 -> FP16 DRAM.
extern "C" __global__ void exl3_post_had128_f16_base(
    const half* __restrict__ in, half* __restrict__ out, int M, int N) {
    const int bpr = N >> 7;
    const int bid = blockIdx.x, m = bid / bpr, blk = bid - m * bpr;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const size_t off = static_cast<size_t>(m) * N + (blk << 7) + (lane << 2);
    const uint2 raw = *reinterpret_cast<const uint2*>(in + off);
    const half* rh = reinterpret_cast<const half*>(&raw);
    float v[4] = {__half2float(rh[0]), __half2float(rh[1]), __half2float(rh[2]), __half2float(rh[3])};
    mg_exl3_gemv_fwht128_warp(v);
    half oh[4] = {__float2half(v[0]), __float2half(v[1]), __float2half(v[2]), __float2half(v[3])};
    *reinterpret_cast<uint2*>(out + off) = *reinterpret_cast<const uint2*>(oh);
}

// Unfused stage 3: svh multiply + BF16 cast.
extern "C" __global__ void exl3_svh_cast_bf16_base(
    const half* __restrict__ in, const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out, int M, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx < total) {
        const int col = idx % N;
        out[idx] = __float2bfloat16(__half2float(in[idx]) * __half2float(svh[col]));
    }
}

extern "C" __global__ void exl3_gemv_unaligned_fallback(
    const half* __restrict__ x_rot, __nv_bfloat16* __restrict__ out, int M, int K, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        const int m = idx / N;
        out[idx] = __float2bfloat16(__half2float(x_rot[m * K + (idx % K)]));
    }
}

static void launch_exl3_gemv_had128(
    const half* d_x, const uint16_t* d_t, const half* d_svh,
    half* d_gemm_raw, half* d_had_f16, __nv_bfloat16* d_out,
    int M, int K, int N, cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || N <= 0) return;
    if ((K & 15) != 0 || (N & 127) != 0) {
        const int total = M * N;
        exl3_gemv_unaligned_fallback<<<(total + 255) / 256, 256, 0, stream>>>(d_x, d_out, M, K, N);
        return;
    }
    const dim3 grid(N >> 7, M);
    const size_t smem = static_cast<size_t>(K) * sizeof(half);
#if VARIANT_CAND
#if EXL3_USE_KS2 == 4 && EXL3_HALF_BITS_SEL == 8
    exl3_trellis_gemv_had128_ks4_k4<<<grid, 1024, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_USE_KS2 == 1
#if EXL3_HALF_BITS_SEL == 6
    exl3_trellis_gemv_had128_ks2_k3<<<grid, 512, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 7
    exl3_trellis_gemv_had128_ks2_k3p5<<<grid, 512, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 8
    exl3_trellis_gemv_had128_ks2_k4<<<grid, 512, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 10
    exl3_trellis_gemv_had128_ks2_k5<<<grid, 512, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 12
    exl3_trellis_gemv_had128_ks2_k6<<<grid, 512, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#endif
#else
#if EXL3_HALF_BITS_SEL == 6
    exl3_trellis_gemv_had128_k3<<<grid, 256, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 7
    exl3_trellis_gemv_had128_k3p5<<<grid, 256, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 8
    exl3_trellis_gemv_had128_k4<<<grid, 256, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 10
    exl3_trellis_gemv_had128_k5<<<grid, 256, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#elif EXL3_HALF_BITS_SEL == 12
    exl3_trellis_gemv_had128_k6<<<grid, 256, 0, stream>>>(d_x, d_t, d_svh, d_out, M, K, N);
#endif
#endif
#else
    const int total = M * N;
    exl3_gemv_raw_f16_base<<<grid, 256, smem, stream>>>(d_x, d_t, d_gemm_raw, M, K, N);
    exl3_post_had128_f16_base<<<M * (N >> 7), 32, 0, stream>>>(d_gemm_raw, d_had_f16, M, N);
    exl3_svh_cast_bf16_base<<<(total + 255) / 256, 256, 0, stream>>>(d_had_f16, d_svh, d_out, M, N);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M = mg_get_dim(dims, "M", 1);
    const int K = mg_get_dim(dims, "K", 6656);
    const int N = mg_get_dim(dims, "N", 4096);
    const int out_elems = M * N;
    const int x_elems = M * K;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(x_elems) * sizeof(half);
    const size_t f16_bytes = static_cast<size_t>(out_elems) * sizeof(half);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);
    const int k_tiles = (K > 0) ? ((K + 15) >> 4) : 1;
    const int n_tiles = (N > 0) ? ((N + 15) >> 4) : 1;
    const size_t t_elems = static_cast<size_t>(k_tiles) * n_tiles * (8 * EXL3_HALF_BITS_SEL);
    const size_t t_bytes = t_elems * sizeof(uint16_t);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(x_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (int i = 0; i < x_elems; ++i) h_in[i] = mg_rand_f32(xrng, 0.5f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_in.data(), sizeof(float), static_cast<size_t>(x_elems), fin);
        std::fclose(fin);
        if (got == 0) return 2;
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

    half *d_x = nullptr, *d_svh = nullptr, *d_gemm_raw = nullptr, *d_had_f16 = nullptr;
    uint16_t* d_t = nullptr;
    uint8_t* d_out_raw = nullptr;
    MG_CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_t, t_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_svh, static_cast<size_t>(N) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_gemm_raw, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_had_f16, f16_bytes));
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
    launch_exl3_gemv_had128(d_x, d_t, d_svh, d_gemm_raw, d_had_f16, d_out, M, K, N, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_exl3_gemv_had128(d_x, d_t, d_svh, d_gemm_raw, d_had_f16, d_out, M, K, N, stream);
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) {
        MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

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

    std::vector<__nv_bfloat16> h_ob(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_out, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < out_elems; ++i) h_y[i] = __bfloat162float(h_ob[i]);

    mg_emit_outputs(
        args, dims, EXL3_ENTRY_NAME, prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x); cudaFree(d_t); cudaFree(d_svh);
    cudaFree(d_gemm_raw); cudaFree(d_had_f16); cudaFree(d_out_raw);
    return 0;
}
