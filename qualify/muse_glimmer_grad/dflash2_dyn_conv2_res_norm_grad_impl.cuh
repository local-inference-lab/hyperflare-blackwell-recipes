// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing 3-kernel unfused DFlash-2 dyn_conv2 + residual +
// Qwen3 RMSNorm (VARIANT_CAND=0) against dflash2_dyn_conv2_res_norm_fused (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "dflash2_dyn_conv2_res_norm.cu"

#include <cuda_bf16.h>

extern "C" __global__ void df2_dyn_conv2_base(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Delta,
    const __nv_bfloat16* __restrict__ Base,
    __nv_bfloat16* __restrict__ OutConv,
    int H)
{
    const int row = blockIdx.x;
    const int rb = row & 15;
    const int gstride = (H + 15) >> 4;
    const int ds = 4 * gstride;
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        const int g = col >> 4;
        const float del0 = __bfloat162float(Delta[static_cast<size_t>(row) * ds + 2 * gstride + g]);
        const float c0 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(Base[2 * H + col]) + del0));
        float t = __bfloat162float(__float2bfloat16_rn(c0 * __bfloat162float(X[static_cast<size_t>(row) * H + col])));
        if (rb > 0) {
            const float del1 = __bfloat162float(Delta[static_cast<size_t>(row) * ds + 3 * gstride + g]);
            const float c1 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(Base[3 * H + col]) + del1));
            const float p1 = __bfloat162float(__float2bfloat16_rn(c1 * __bfloat162float(X[static_cast<size_t>(row - 1) * H + col])));
            t = __bfloat162float(__float2bfloat16_rn(t + p1));
        }
        OutConv[static_cast<size_t>(row) * H + col] = __float2bfloat16_rn(t);
    }
}

extern "C" __global__ void df2_res_add_base(
    const __nv_bfloat16* __restrict__ Residual,
    const __nv_bfloat16* __restrict__ Conv,
    __nv_bfloat16* __restrict__ OutResidual,
    int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        OutResidual[idx] = __float2bfloat16_rn(__bfloat162float(Residual[idx]) + __bfloat162float(Conv[idx]));
    }
}

extern "C" __global__ void df2_qwen3_rmsnorm_base(
    const __nv_bfloat16* __restrict__ In,
    const __nv_bfloat16* __restrict__ Weight,
    __nv_bfloat16* __restrict__ Out,
    int H, float eps)
{
    if (H <= 0) return;
    const int row = blockIdx.x;
    const __nv_bfloat16* ri = In + static_cast<size_t>(row) * H;
    __nv_bfloat16* ro = Out + static_cast<size_t>(row) * H;
    float sq = 0.0f;
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        const float v = __bfloat162float(ri[col]);
        sq += v * v;
    }
    const float inv = rsqrtf(mg_df2_block_reduce_sum_256(sq) / static_cast<float>(H) + eps);
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        const float n = __bfloat162float(__float2bfloat16_rn(__bfloat162float(ri[col]) * inv));
        ro[col] = __float2bfloat16_rn(__bfloat162float(Weight[col]) * n);
    }
}

static void launch_dyn_conv2(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_d, const __nv_bfloat16* d_b,
    const __nv_bfloat16* d_r, const __nv_bfloat16* d_w,
    __nv_bfloat16* d_conv, __nv_bfloat16* d_ro, __nv_bfloat16* d_no,
    int rows, int H, float eps, cudaStream_t stream)
{
#if VARIANT_CAND
    const size_t smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    dflash2_dyn_conv2_res_norm_fused<<<rows, 256, smem, stream>>>(
        d_x, d_d, d_b, d_r, d_w, d_ro, d_no, H, eps);
#else
    const int total = rows * H;
    df2_dyn_conv2_base<<<rows, 256, 0, stream>>>(d_x, d_d, d_b, d_conv, H);
    df2_res_add_base<<<(total + 255) / 256, 256, 0, stream>>>(d_r, d_conv, d_ro, total);
    df2_qwen3_rmsnorm_base<<<rows, 256, 0, stream>>>(d_ro, d_w, d_no, H, eps);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int B = mg_get_dim(dims, "B", 1);
    const int H = mg_get_dim(dims, "H", 6656);
    const int rows = B * 16;
    const int out_elems = rows * H;
    const int gstride = (H + 15) >> 4;
    const int ds = 4 * gstride;
    const float eps = 1e-5f;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t bf16_bytes = static_cast<size_t>(out_elems) * sizeof(__nv_bfloat16);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(out_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (int i = 0; i < out_elems; ++i) h_in[i] = mg_rand_f32(xrng, 1.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_in.data(), sizeof(float), static_cast<size_t>(out_elems), fin);
        std::fclose(fin);
        if (got == 0) return 2;
    }

    std::vector<__nv_bfloat16> h_x(out_elems), h_r(out_elems), h_b(4 * H), h_w(H), h_d(static_cast<size_t>(rows) * ds);
    uint64_t rng = (args.seed ? args.seed : 1ULL) ^ 0xD1A542ULL;
    for (int i = 0; i < out_elems; ++i) {
        h_x[i] = __float2bfloat16_rn(h_in[i]);
        h_r[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.5f));
    }
    for (int i = 0; i < 4 * H; ++i) h_b[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.5f));
    for (int i = 0; i < H; ++i) h_w[i] = __float2bfloat16_rn(0.5f + 0.5f * mg_rand_f32(rng, 1.0f));
    for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.25f));

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16 *d_x, *d_d, *d_b, *d_r, *d_w, *d_conv, *d_ro;
    uint8_t* d_no_raw;
    MG_CUDA_CHECK(cudaMalloc(&d_x, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_d, h_d.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_r, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_conv, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_ro, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_no_raw, args.canary_bytes + bf16_bytes + args.canary_bytes));
    __nv_bfloat16* d_no = reinterpret_cast<__nv_bfloat16*>(d_no_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_d, h_d.data(), h_d.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_no_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_no_raw + args.canary_bytes + bf16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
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
    launch_dyn_conv2(d_x, d_d, d_b, d_r, d_w, d_conv, d_ro, d_no, rows, H, eps, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_dyn_conv2(d_x, d_d, d_b, d_r, d_w, d_conv, d_ro, d_no, rows, H, eps, stream);
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) MG_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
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
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_no_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_no_raw + args.canary_bytes + bf16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<__nv_bfloat16> h_no(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_no.data(), d_no, bf16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < out_elems; ++i) h_y[i] = __bfloat162float(h_no[i]);

    mg_emit_outputs(
        args, dims, "dflash2_dyn_conv2_res_norm_fused", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x); cudaFree(d_d); cudaFree(d_b); cudaFree(d_r);
    cudaFree(d_w); cudaFree(d_conv); cudaFree(d_ro); cudaFree(d_no_raw);
    return 0;
}
