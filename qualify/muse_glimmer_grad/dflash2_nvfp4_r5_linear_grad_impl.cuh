// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared graduation harness comparing the v1 shared-memory K=16 W4A16_NVFP4
// B=16 linear baseline (NVFP4_LIN_CAND=0) against the zero-SMEM, zero-barrier,
// L2::256B NT=2 SPLIT-K winner dflash2_nvfp4_b16_gemm_linear_sk_stage1 +
// reduce (NVFP4_LIN_CAND=1).

#include "grad_harness_util.cuh"
#include "dflash2_nvfp4_b16_gemm.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#ifndef NVFP4_LIN_CAND
#define NVFP4_LIN_CAND 0
#endif

// Baseline v1: K=16 double-buffered sm_a, uncoalesced 8 B read per group.
__global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_b16_gemm_linear_v1_base(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int K, int N, float scale2)
{
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 63) != 0) return;
    const int cta_n = blockIdx.x << 6;
    if (cta_n >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_base = cta_n + (warp << 3);
    const int row_w = n_base + g;
    const int eff_m = (M < 16) ? M : 16;
    __shared__ half sm_a[2][16 * 16];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_grps = K >> 4, k_half = K >> 1;
    sm_a[0][tid] = ((tid >> 4) < eff_m)
        ? __float2half(__bfloat162float(x[static_cast<size_t>(tid >> 4) * K + (tid & 15)]))
        : __float2half(0.f);
    __syncthreads();
    int buf = 0;
    for (int kg = 0; kg < k_grps; ++kg) {
        const int k_off = kg << 4;
        if (kg + 1 < k_grps) {
            sm_a[buf ^ 1][tid] = ((tid >> 4) < eff_m)
                ? __float2half(__bfloat162float(x[static_cast<size_t>(tid >> 4) * K + k_off + 16 + (tid & 15)]))
                : __float2half(0.f);
        }
        const half* a0 = sm_a[buf] + g * 16 + (t << 1);
        const half* a1 = sm_a[buf] + (g + 8) * 16 + (t << 1);
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(a0), *reinterpret_cast<const uint32_t*>(a1),
            *reinterpret_cast<const uint32_t*>(a0 + 8), *reinterpret_cast<const uint32_t*>(a1 + 8),
        };
        uint2 w8;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                     : "=r"(w8.x), "=r"(w8.y)
                     : "l"(w_packed + static_cast<size_t>(row_w) * k_half + (k_off >> 1)));
        const uint32_t sc2 = mg5_e4m3_to_f16x2_splat(__ldg(w_scale + static_cast<size_t>(row_w) * k_grps + kg));
        const half2 sc_h2 = *reinterpret_cast<const half2*>(&sc2);
        const uint32_t b0r = mg5_e2m1x2_to_f16x2(static_cast<uint8_t>((w8.x >> (t * 8)) & 0xFFu));
        const uint32_t b1r = mg5_e2m1x2_to_f16x2(static_cast<uint8_t>((w8.y >> (t * 8)) & 0xFFu));
        const half2 b0s = __hmul2(*reinterpret_cast<const half2*>(&b0r), sc_h2);
        const half2 b1s = __hmul2(*reinterpret_cast<const half2*>(&b1r), sc_h2);
        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&b0s), *reinterpret_cast<const uint32_t*>(&b1s) };
        mg5_mma_m16n8k16_f16(acc, a, b, acc);
        __syncthreads();
        buf ^= 1;
    }
    const int col0 = n_base + (t << 1);
    if (g < eff_m) {
        const size_t o = static_cast<size_t>(g) * N + col0;
        float v0 = acc[0] * scale2, v1 = acc[1] * scale2;
        if (residual) { v0 += __bfloat162float(residual[o]); v1 += __bfloat162float(residual[o + 1]); }
        *reinterpret_cast<__nv_bfloat162*>(out + o) = __floats2bfloat162_rn(v0, v1);
    }
    if (g + 8 < eff_m) {
        const size_t o = static_cast<size_t>(g + 8) * N + col0;
        float v2 = acc[2] * scale2, v3 = acc[3] * scale2;
        if (residual) { v2 += __bfloat162float(residual[o]); v3 += __bfloat162float(residual[o + 1]); }
        *reinterpret_cast<__nv_bfloat162*>(out + o) = __floats2bfloat162_rn(v2, v3);
    }
}

static void launch_nvlin(
    const __nv_bfloat16* x, const uint8_t* wp, const uint8_t* ws,
    const __nv_bfloat16* res, float* tmp, __nv_bfloat16* out,
    int M, int K, int N, int sk, float s2, cudaStream_t st)
{
#if NVFP4_LIN_CAND == 0
    (void)tmp; (void)sk;
    dflash2_nvfp4_b16_gemm_linear_v1_base<<<N >> 6, 256, 0, st>>>(x, wp, ws, res, out, M, K, N, s2);
#else
    dflash2_nvfp4_b16_gemm_linear_sk_stage1<<<dim3(N >> 6, sk), 128, 0, st>>>(x, wp, ws, tmp, M, K, N, sk);
    const int eff_m = (M < 16) ? M : 16;
    dflash2_nvfp4_b16_splitk_reduce<<<((eff_m * N) / 2 + 255) / 256, 256, 0, st>>>(tmp, res, out, M, N, sk, s2);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M_raw = mg_get_dim(dims, "M", 16);
    const int K_raw = mg_get_dim(dims, "K", 19968);
    const int N_raw = mg_get_dim(dims, "N", 6656);
    if (M_raw <= 0 || K_raw <= 0 || N_raw <= 0) return 2;
    const int M = M_raw;
    const int K = (K_raw + 127) & ~127;
    const int N = (N_raw + 63) & ~63;
    const int sk = (K >= 1024) ? 8 : 2;

    const int eff_m = (M < 16) ? M : 16;
    const int x_elems = M * K, out_elems = M * N;
    const int raw_x_elems = M_raw * K_raw, raw_out_elems = M_raw * N_raw;
    const size_t wb = static_cast<size_t>(N) * (K >> 1);
    const size_t sb = static_cast<size_t>(N) * (K >> 4);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(raw_out_elems) * sizeof(float);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(x_elems, 0.f);
    uint64_t rng = args.seed ? args.seed : 1ULL;
    for (int i = 0; i < raw_x_elems; ++i) h_in[i] = mg_rand_f32(rng, 0.5f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        std::vector<float> h_raw(raw_x_elems, 0.f);
        const size_t got = std::fread(h_raw.data(), sizeof(float), static_cast<size_t>(raw_x_elems), fin);
        std::fclose(fin);
        if (got == 0) return 2;
        for (int m = 0; m < M_raw; ++m)
            for (int k = 0; k < K_raw; ++k)
                h_in[static_cast<size_t>(m) * K + k] = h_raw[static_cast<size_t>(m) * K_raw + k];
    }
    std::vector<__nv_bfloat16> hx(x_elems), hr(out_elems);
    for (int i = 0; i < x_elems; ++i) hx[i] = __float2bfloat16(h_in[i]);
    uint64_t rrng = rng ^ 0xA5A5A5ULL;
    for (int i = 0; i < out_elems; ++i) hr[i] = __float2bfloat16(mg_rand_f32(rrng, 0.25f));
    std::vector<uint8_t> hwp(wb), hws(sb);
    uint64_t wrng = rng ^ 0x12345678ULL;
    for (size_t i = 0; i < wb; ++i) { wrng ^= wrng << 13; wrng ^= wrng >> 7; wrng ^= wrng << 17; hwp[i] = static_cast<uint8_t>(wrng & 0xFFu); }
    for (size_t i = 0; i < sb; ++i) { wrng ^= wrng << 13; wrng ^= wrng >> 7; wrng ^= wrng << 17; hws[i] = static_cast<uint8_t>(0x28u + (wrng & 15u)); }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16 *dx = nullptr, *dr = nullptr;
    uint8_t *dwp = nullptr, *dws = nullptr, *dout_raw = nullptr;
    float* dtmp = nullptr;
    MG_CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(x_elems) * 2));
    MG_CUDA_CHECK(cudaMalloc(&dr, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&dwp, wb));
    MG_CUDA_CHECK(cudaMalloc(&dws, sb));
    MG_CUDA_CHECK(cudaMalloc(&dtmp, static_cast<size_t>(sk) * M * N * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&dout_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* dout = reinterpret_cast<__nv_bfloat16*>(dout_raw + args.canary_bytes);
    MG_CUDA_CHECK(cudaMemset(dout, 0, bf16_bytes));
    MG_CUDA_CHECK(cudaMemcpy(dx, hx.data(), static_cast<size_t>(x_elems) * 2, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(dr, hr.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(dwp, hwp.data(), wb, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(dws, hws.data(), sb, cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(dout_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(dout_raw + args.canary_bytes + bf16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
    }

    uint32_t* d_flush = nullptr; size_t flush_elems = 0;
    if (args.l2_flush_mib > 0) {
        flush_elems = (static_cast<size_t>(args.l2_flush_mib) * 1024ULL * 1024ULL) / sizeof(uint32_t);
        MG_CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
        MG_CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));
    }

    cudaStream_t st = nullptr;
    MG_CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    launch_nvlin(dx, dwp, dws, dr, dtmp, dout, M, K, N, sk, 0.25f, st);
    MG_CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_nvlin(dx, dwp, dws, dr, dtmp, dout, M, K, N, sk, 0.25f, st);
    MG_CUDA_CHECK(cudaStreamEndCapture(st, &g));
    MG_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int w = 0; w < args.warmup; ++w) MG_CUDA_CHECK(cudaGraphLaunch(ge, st));
    MG_CUDA_CHECK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1; MG_CUDA_CHECK(cudaEventCreate(&ev0)); MG_CUDA_CHECK(cudaEventCreate(&ev1));
    const double t0 = mg_now_s();
    std::vector<double> samples_us; samples_us.reserve(args.iters);
    for (int it = 0; it < args.iters; ++it) {
        if (d_flush && flush_elems > 0) mg_l2_flush_kernel<<<256, 256, 0, st>>>(d_flush, flush_elems);
        MG_CUDA_CHECK(cudaEventRecord(ev0, st));
        MG_CUDA_CHECK(cudaGraphLaunch(ge, st));
        MG_CUDA_CHECK(cudaEventRecord(ev1, st));
        MG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f; MG_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    const double t1 = mg_now_s();
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);

    std::vector<uint8_t> lead_chk(args.canary_bytes, 0u), trail_chk(args.canary_bytes, 0u);
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), dout_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), dout_raw + args.canary_bytes + bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);
    std::vector<__nv_bfloat16> ho(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(ho.data(), dout, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> hy(raw_out_elems, 0.f);
    for (int m = 0; m < eff_m; ++m)
        for (int n = 0; n < N_raw; ++n)
            hy[static_cast<size_t>(m) * N_raw + n] = __bfloat162float(ho[static_cast<size_t>(m) * N + n]);

    const char* entry = NVFP4_LIN_CAND ? "dflash2_nvfp4_b16_gemm_linear_sk_stage1" : "dflash2_nvfp4_b16_gemm_linear_v1_base";
    mg_emit_outputs(args, dims, entry, prop, lead_chk, trail_chk, hy, y_bytes, canary_ok, t0, t1, samples_us);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(dx); cudaFree(dr); cudaFree(dwp); cudaFree(dws); cudaFree(dtmp); cudaFree(dout_raw);
    return 0;
}
