// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the unfused 6-kernel EXL3 o_proj + 4-norm sandwich
// + dual pre_had128 transition (VARIANT_CAND=0) against the bit-exact 6-stage
// megakernel (VARIANT_CAND=1). Outputs [gate_in, up_in, residual] = 3 * M * H.

#include "grad_harness_util.cuh"
#include "exl3_oproj_sandwich_mlp.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

extern "C" __global__ void b_post_had(
    const half* __restrict__ in, const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out, int M, int H)
{
    if (M <= 0 || H <= 0) return;
    const int bpr = (H + 127) >> 7;
    const int bid = blockIdx.x, m = bid / bpr, blk = bid - m * bpr;
    if (m >= M) return;
    const int lane = threadIdx.x & 31, blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * H;
    if (blk_start + 128 <= H && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const uint2 r = *reinterpret_cast<const uint2*>(in + row_off + col);
        const uint2 s = *reinterpret_cast<const uint2*>(svh + col);
        const half *rh = reinterpret_cast<const half*>(&r), *sh = reinterpret_cast<const half*>(&s);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(rh[i]);
        mg_op_fwht128_warp(v);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
        *reinterpret_cast<uint2*>(out + row_off + col) = *reinterpret_cast<const uint2*>(ob);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < H) {
                out[row_off + col] = __float2bfloat16(__half2float(in[row_off + col]) * __half2float(svh[col]));
            }
        }
    }
}

extern "C" __global__ void b_rmsnorm(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y, int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M || H <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblks = (H + 127) >> 7;
    const size_t row_off = static_cast<size_t>(m) * H;
    __shared__ float sm[16];
    float ss = 0.0f;
    for (int blk = warp; blk < nblks; blk += 16) {
        const int blk_start = blk << 7;
        if (blk_start + 128 <= H && (row_off & 3) == 0) {
            const int col = blk_start + (lane << 2);
            const uint2 xr = *reinterpret_cast<const uint2*>(x + row_off + col);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = __bfloat162float(xb[i]);
                ss += v * v;
            }
        } else {
            for (int k = lane; k < 128; k += 32) {
                const int col = blk_start + k;
                if (col < H) {
                    const float v = __bfloat162float(x[row_off + col]);
                    ss += v * v;
                }
            }
        }
    }
    ss = mg_op_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int k = 8; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        y[row_off + c] = __float2bfloat16(
            __bfloat162float(x[row_off + c]) * inv * (1.0f + __bfloat162float(w[c])));
    }
}

extern "C" __global__ void b_res_add(
    __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ add, int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        res[idx] = __float2bfloat16(__bfloat162float(res[idx]) + __bfloat162float(add[idx]));
    }
}

extern "C" __global__ void b_pre_had(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ suh,
    half* __restrict__ out, int M, int H)
{
    if (M <= 0 || H <= 0) return;
    const int bpr = (H + 127) >> 7;
    const int bid = blockIdx.x, m = bid / bpr, blk = bid - m * bpr;
    if (m >= M) return;
    const int lane = threadIdx.x & 31, blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * H;
    if (blk_start + 128 <= H && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const uint2 r = *reinterpret_cast<const uint2*>(x + row_off + col);
        const uint2 s = *reinterpret_cast<const uint2*>(suh + col);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&r);
        const half* sh = reinterpret_cast<const half*>(&s);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(xb[i]) * __half2float(sh[i]);
        mg_op_fwht128_warp(v);
        half oh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = __float2half(v[i]);
        *reinterpret_cast<uint2*>(out + row_off + col) = *reinterpret_cast<const uint2*>(oh);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < H) {
                out[row_off + col] = __float2half(__bfloat162float(x[row_off + col]) * __half2float(suh[col]));
            }
        }
    }
}

static void launch_oproj(
    const half* d_oraw, const half* d_svho, const __nv_bfloat16* d_wp,
    __nv_bfloat16* d_res, const __nv_bfloat16* d_wf,
    const half* d_sg, const half* d_su,
    __nv_bfloat16* d_t1, __nv_bfloat16* d_t2, __nv_bfloat16* d_t3,
    half* d_gin, half* d_uin, int M, int H, cudaStream_t stream)
{
#if VARIANT_CAND
    exl3_oproj_sandwich_mlp_pre_had128_megakernel<<<M, 512, static_cast<size_t>(H) * sizeof(__nv_bfloat16), stream>>>(
        d_oraw, d_svho, d_wp, d_res, d_wf, d_sg, d_su, d_gin, d_uin, M, H);
#else
    const int nblks = M * ((H + 127) >> 7);
    const int total = M * H;
    b_post_had<<<nblks, 32, 0, stream>>>(d_oraw, d_svho, d_t1, M, H);
    b_rmsnorm<<<M, 512, 0, stream>>>(d_t1, d_wp, d_t2, M, H, 1e-8f);
    b_res_add<<<(total + 255) / 256, 256, 0, stream>>>(d_res, d_t2, total);
    b_rmsnorm<<<M, 512, 0, stream>>>(d_res, d_wf, d_t3, M, H, 1e-5f);
    b_pre_had<<<nblks, 32, 0, stream>>>(d_t3, d_sg, d_gin, M, H);
    b_pre_had<<<nblks, 32, 0, stream>>>(d_t3, d_su, d_uin, M, H);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int M = mg_get_dim(dims, "M", 16);
    const int H = mg_get_dim(dims, "H", 6656);
    const int mh = M * H;
    const int out_elems = mh;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t f16_bytes = static_cast<size_t>(mh) * sizeof(half);
    const size_t bf16_bytes = static_cast<size_t>(mh) * sizeof(__nv_bfloat16);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_x(mh, 0.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        if (std::fread(h_x.data(), sizeof(float), static_cast<size_t>(mh), fin) != static_cast<size_t>(mh)) {
            std::fclose(fin);
            return 2;
        }
        std::fclose(fin);
    } else {
        uint64_t rng = args.seed ? args.seed : 1ULL;
        for (int i = 0; i < mh; ++i) h_x[i] = mg_rand_f32(rng, 1.0f);
    }

    std::vector<half> h_oraw(mh), h_svho(H), h_sg(H), h_su(H);
    std::vector<__nv_bfloat16> h_res_init(mh), h_wp(H), h_wf(H);
    for (int i = 0; i < mh; ++i) {
        h_oraw[i] = __float2half(h_x[i]);
        h_res_init[i] = __float2bfloat16(h_x[(i * 5 + 1) % mh] * 0.5f);
    }
    uint64_t srng = (args.seed ? args.seed : 1ULL) ^ 0x5A5A1234ULL;
    for (int i = 0; i < H; ++i) {
        h_svho[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
        h_sg[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
        h_su[i] = __float2half(mg_rand_f32(srng, 1.0f) >= 0.0f ? 1.0f : -1.0f);
        h_wp[i] = __float2bfloat16(mg_rand_f32(srng, 0.1f));
        h_wf[i] = __float2bfloat16(mg_rand_f32(srng, 0.1f));
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    half *d_oraw = nullptr, *d_svho = nullptr, *d_sg = nullptr, *d_su = nullptr, *d_uin = nullptr;
    __nv_bfloat16 *d_wp = nullptr, *d_wf = nullptr, *d_res_init = nullptr, *d_res = nullptr;
    __nv_bfloat16 *d_t1 = nullptr, *d_t2 = nullptr, *d_t3 = nullptr;
    uint8_t* d_gin_raw = nullptr;

    MG_CUDA_CHECK(cudaMalloc(&d_oraw, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_svho, static_cast<size_t>(H) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_sg, static_cast<size_t>(H) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_su, static_cast<size_t>(H) * sizeof(half)));
    MG_CUDA_CHECK(cudaMalloc(&d_uin, f16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_wp, static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_wf, static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_res_init, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_res, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_t1, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_t2, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_t3, bf16_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_gin_raw, args.canary_bytes + f16_bytes + args.canary_bytes));
    half* d_gin = reinterpret_cast<half*>(d_gin_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_oraw, h_oraw.data(), f16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_svho, h_svho.data(), static_cast<size_t>(H) * sizeof(half), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), static_cast<size_t>(H) * sizeof(half), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), static_cast<size_t>(H) * sizeof(half), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_wf, h_wf.data(), static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_res_init, h_res_init.data(), bf16_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_res, d_res_init, bf16_bytes, cudaMemcpyDeviceToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_gin_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_gin_raw + args.canary_bytes + f16_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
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

    // Capture identical steady-state work into a CUDA graph for both baseline and candidate
    // to eliminate host-side inter-kernel launch jitter across the 6-kernel unfused baseline.
    MG_CUDA_CHECK(cudaMemcpyAsync(d_res, d_res_init, bf16_bytes, cudaMemcpyDeviceToDevice, stream));
    launch_oproj(d_oraw, d_svho, d_wp, d_res, d_wf, d_sg, d_su, d_t1, d_t2, d_t3, d_gin, d_uin, M, H, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_oproj(d_oraw, d_svho, d_wp, d_res, d_wf, d_sg, d_su, d_t1, d_t2, d_t3, d_gin, d_uin, M, H, stream);
    MG_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    MG_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < args.warmup; ++w) {
        MG_CUDA_CHECK(cudaMemcpyAsync(d_res, d_res_init, bf16_bytes, cudaMemcpyDeviceToDevice, stream));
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
        MG_CUDA_CHECK(cudaMemcpyAsync(d_res, d_res_init, bf16_bytes, cudaMemcpyDeviceToDevice, stream));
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
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_gin_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_gin_raw + args.canary_bytes + f16_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<half> h_gin(mh);
    MG_CUDA_CHECK(cudaMemcpy(h_gin.data(), d_gin, f16_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_y(out_elems);
    for (int i = 0; i < mh; ++i) h_y[i] = __half2float(h_gin[i]);

    mg_emit_outputs(
        args, dims, "exl3_oproj_sandwich_mlp_pre_had128_megakernel", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_oraw);
    cudaFree(d_svho);
    cudaFree(d_sg);
    cudaFree(d_su);
    cudaFree(d_uin);
    cudaFree(d_wp);
    cudaFree(d_wf);
    cudaFree(d_res_init);
    cudaFree(d_res);
    cudaFree(d_t1);
    cudaFree(d_t2);
    cudaFree(d_t3);
    cudaFree(d_gin_raw);
    return canary_ok ? 0 : 2;
}
