// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the unfused DFlash-2 LM-head softcap + top-16 scan
// (VARIANT_CAND=0) against streaming ld.global.cs.v4.u32 2-stage shortlist with
// deferred softcap (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "dflash2_head_shortlist_v4.cu"

#include <cuda_bf16.h>

extern "C" __global__ void df2_head_softcap_mat_base(
    const __nv_bfloat16* __restrict__ in_logits,
    float* __restrict__ out_softcap,
    int V, float ratio, float cap)
{
    const int r = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < V) {
        const size_t idx = static_cast<size_t>(r) * V + col;
        out_softcap[idx] = cap * tanhf(__bfloat162float(in_logits[idx]) * ratio);
    }
}

extern "C" __global__ void df2_head_topk16_scan_base(
    const float* __restrict__ softcap,
    float* __restrict__ out_v,
    int* __restrict__ out_i,
    int V)
{
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float sv[128];
    __shared__ int si[128];
    __shared__ float wv[4];
    __shared__ int wi[4];
    const float* row = softcap + static_cast<size_t>(r) * V;

    // Repeated 16-pass masked global argmax (emulates eager softcap + topk DRAM traffic).
    float last_v = 1e30f;
    int last_i = -1;
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int bi = 0;
        for (int c = tid; c < V; c += 128) {
            const float v = row[c];
            const bool taken = (v > last_v) || (v == last_v && c <= last_i);
            if (!taken && (v > bv || (v == bv && c < bi))) {
                bv = v;
                bi = c;
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 4) ? wv[lane] : -1e30f;
            int fi = (lane < 4) ? wi[lane] : 0;
            #pragma unroll
            for (int m = 2; m >= 1; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, fv, m);
                const int oi = __shfl_xor_sync(0xffffffffu, fi, m);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                sv[k] = fv;
                si[k] = fi;
            }
        }
        __syncthreads();
        last_v = sv[k];
        last_i = si[k];
        if (tid == 0) {
            out_v[r * 16 + k] = last_v;
            out_i[r * 16 + k] = last_i;
        }
    }
}

static void launch_head_shortlist(
    const __nv_bfloat16* d_logits, float* d_softcap,
    float* d_pv, int* d_pi, float* d_ov, int* d_oi,
    int B, int V, int S, float ratio, float cap, cudaStream_t stream)
{
#if VARIANT_CAND
    const dim3 g1(S, B);
    dflash2_head_shortlist_stage1_v4<<<g1, 256, 0, stream>>>(d_logits, d_pv, d_pi, V, S);
    dflash2_head_shortlist_stage2_v4<<<B, 128, 0, stream>>>(d_pv, d_pi, d_ov, d_oi, S * 16, ratio, cap);
#else
    const dim3 g0((V + 255) / 256, B);
    df2_head_softcap_mat_base<<<g0, 256, 0, stream>>>(d_logits, d_softcap, V, ratio, cap);
    df2_head_topk16_scan_base<<<B, 128, 0, stream>>>(d_softcap, d_ov, d_oi, V);
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int B = mg_get_dim(dims, "B", 1);
    const int V = mg_get_dim(dims, "V", 202048);
    const int S = 16;
    const float ratio = 1.0f / 20.0f;
    const float cap = 20.0f;
    const int out_elems = B * 16;
    const size_t in_elems = static_cast<size_t>(B) * V;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t ov_bytes = static_cast<size_t>(out_elems) * sizeof(float);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(in_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (size_t i = 0; i < in_elems; ++i) h_in[i] = mg_rand_f32(xrng, 10.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_in.data(), sizeof(float), in_elems, fin);
        std::fclose(fin);
        if (got == 0) return 2;
    }

    std::vector<__nv_bfloat16> h_logits(in_elems);
    for (size_t i = 0; i < in_elems; ++i) h_logits[i] = __float2bfloat16_rn(h_in[i]);

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16* d_logits;
    float *d_softcap, *d_pv;
    int *d_pi, *d_oi;
    uint8_t* d_ov_raw;
    MG_CUDA_CHECK(cudaMalloc(&d_logits, in_elems * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_softcap, in_elems * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(B) * S * 16 * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_pi, static_cast<size_t>(B) * S * 16 * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_oi, static_cast<size_t>(out_elems) * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_ov_raw, args.canary_bytes + ov_bytes + args.canary_bytes));
    float* d_ov = reinterpret_cast<float*>(d_ov_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), in_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_ov_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_ov_raw + args.canary_bytes + ov_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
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
    launch_head_shortlist(d_logits, d_softcap, d_pv, d_pi, d_ov, d_oi, B, V, S, ratio, cap, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_head_shortlist(d_logits, d_softcap, d_pv, d_pi, d_ov, d_oi, B, V, S, ratio, cap, stream);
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
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_ov_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_ov_raw + args.canary_bytes + ov_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<float> h_y(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_y.data(), d_ov, ov_bytes, cudaMemcpyDeviceToHost));

    mg_emit_outputs(
        args, dims, "dflash2_head_shortlist_v4", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_logits); cudaFree(d_softcap); cudaFree(d_pv);
    cudaFree(d_pi); cudaFree(d_oi); cudaFree(d_ov_raw);
    return 0;
}
