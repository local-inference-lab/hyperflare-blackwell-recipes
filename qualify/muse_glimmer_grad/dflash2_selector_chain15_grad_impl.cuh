// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared harness comparing the 45-launch (15 x 3) unfused DFlash-2 candidate
// selector chain (VARIANT_CAND=0) against persistent 1-launch
// dflash2_selector_chain15_megakernel (VARIANT_CAND=1).

#include "grad_harness_util.cuh"
#include "dflash2_selector_chain15.cu"

#include <cuda_bf16.h>

extern "C" __global__ void df2_sel_pred_base(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ feat,
    const int* __restrict__ cur_pred,
    float* __restrict__ coded,
    int b, int pos, int B)
{
    if (b >= B) return;
    const int pid = cur_pred[b];
    const int i = threadIdx.x;
    if (i < 256) {
        const float p = __bfloat162float(pred_cb[static_cast<size_t>(pid) * 256 + i]);
        const float f = __bfloat162float(feat[(static_cast<size_t>(b) * 15 + pos) * 256 + i]);
        coded[static_cast<size_t>(b) * 256 + i] = p * f;
    }
}

extern "C" __global__ void df2_sel_score_base(
    const __nv_bfloat16* __restrict__ succ_cb,
    const float* __restrict__ coded,
    const float* __restrict__ unary,
    const int* __restrict__ ids,
    float* __restrict__ out_scores,
    int b, int pos, int B)
{
    if (b >= B) return;
    const int k = blockIdx.x;
    const int lane = threadIdx.x;
    const int tok = ids[(static_cast<size_t>(b) * 15 + pos) * 16 + k];
    float acc = 0.0f;
    for (int i = lane; i < 256; i += 32) {
        acc += __bfloat162float(succ_cb[static_cast<size_t>(tok) * 256 + i]) *
               coded[static_cast<size_t>(b) * 256 + i];
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
        const float u = unary[(static_cast<size_t>(b) * 15 + pos) * 16 + k];
        out_scores[(static_cast<size_t>(b) * 15 + pos) * 16 + k] = 20.0f * tanhf((u + acc) / 20.0f);
    }
}

extern "C" __global__ void df2_sel_pick_base(
    const float* __restrict__ out_scores,
    const int* __restrict__ ids,
    int* __restrict__ cur_pred,
    int* __restrict__ out_toks,
    int b, int pos, int B)
{
    if (b >= B || threadIdx.x != 0) return;
    const size_t base = (static_cast<size_t>(b) * 15 + pos) * 16;
    float best = out_scores[base];
    int bk = 0;
    for (int k = 1; k < 16; ++k) {
        const float sc = out_scores[base + k];
        if (sc > best) { best = sc; bk = k; }
    }
    const int next_tok = ids[base + bk];
    cur_pred[b] = next_tok;
    out_toks[b * 15 + pos] = next_tok;
}

static void launch_selector(
    const __nv_bfloat16* d_pcb, const __nv_bfloat16* d_scb, const __nv_bfloat16* d_feat,
    const float* d_unary, const int* d_ids, const int* d_init,
    float* d_coded, int* d_cur, float* d_scores, int* d_toks,
    int B, cudaStream_t stream)
{
#if VARIANT_CAND
    dflash2_selector_chain15_megakernel<<<B, 512, 0, stream>>>(
        d_pcb, d_scb, d_feat, d_unary, d_ids, d_init, d_scores, d_toks, B);
#else
    cudaMemcpyAsync(d_cur, d_init, static_cast<size_t>(B) * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    for (int b = 0; b < B; ++b) {
        for (int pos = 0; pos < 15; ++pos) {
            df2_sel_pred_base<<<1, 256, 0, stream>>>(d_pcb, d_feat, d_cur, d_coded, b, pos, B);
            df2_sel_score_base<<<16, 32, 0, stream>>>(d_scb, d_coded, d_unary, d_ids, d_scores, b, pos, B);
            df2_sel_pick_base<<<1, 1, 0, stream>>>(d_scores, d_ids, d_cur, d_toks, b, pos, B);
        }
    }
#endif
}

int main(int argc, char** argv) {
    const MgGradArgs args = mg_parse_args(argc, argv);
    const auto dims = mg_parse_shape(args.shape, args.shape_json);
    const int B = mg_get_dim(dims, "B", 1);
    const int VOCAB = 4096;  // compact codebook table for synthetic qualification
    const int out_elems = B * 15 * 16;
    const size_t y_bytes = (args.output_bytes > 0) ? args.output_bytes : static_cast<size_t>(out_elems) * sizeof(float);
    const size_t score_bytes = static_cast<size_t>(out_elems) * sizeof(float);

    MG_CUDA_CHECK(cudaSetDevice(args.device_index));
    cudaDeviceProp prop{};
    MG_CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device_index));

    std::vector<float> h_in(out_elems, 0.0f);
    uint64_t xrng = args.seed ? args.seed : 1ULL;
    for (int i = 0; i < out_elems; ++i) h_in[i] = mg_rand_f32(xrng, 2.0f);
    if (!args.input_x_path.empty()) {
        FILE* fin = std::fopen(args.input_x_path.c_str(), "rb");
        if (!fin) return 2;
        const size_t got = std::fread(h_in.data(), sizeof(float), static_cast<size_t>(out_elems), fin);
        std::fclose(fin);
        if (got == 0) return 2;
    }

    uint64_t rng = (args.seed ? args.seed : 1ULL) ^ 0x5E1EC7ULL;
    std::vector<__nv_bfloat16> h_pcb(static_cast<size_t>(VOCAB) * 256);
    std::vector<__nv_bfloat16> h_scb(static_cast<size_t>(VOCAB) * 256);
    std::vector<__nv_bfloat16> h_feat(static_cast<size_t>(B) * 15 * 256);
    std::vector<int> h_ids(out_elems), h_init(B);
    for (size_t i = 0; i < h_pcb.size(); ++i) {
        h_pcb[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.2f));
        h_scb[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.2f));
    }
    for (size_t i = 0; i < h_feat.size(); ++i) h_feat[i] = __float2bfloat16_rn(mg_rand_f32(rng, 0.5f));
    for (int i = 0; i < out_elems; ++i) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        h_ids[i] = static_cast<int>(rng % static_cast<uint64_t>(VOCAB));
    }
    for (int b = 0; b < B; ++b) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        h_init[b] = static_cast<int>(rng % static_cast<uint64_t>(VOCAB));
    }

    std::vector<uint8_t> lead_init, trail_init;
    mg_load_canaries(args.output_file_path, args.canary_bytes, y_bytes, lead_init, trail_init);

    __nv_bfloat16 *d_pcb, *d_scb, *d_feat;
    float *d_unary, *d_coded;
    int *d_ids, *d_init, *d_cur, *d_toks;
    uint8_t* d_scores_raw;
    MG_CUDA_CHECK(cudaMalloc(&d_pcb, h_pcb.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_scb, h_scb.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_feat, h_feat.size() * sizeof(__nv_bfloat16)));
    MG_CUDA_CHECK(cudaMalloc(&d_unary, score_bytes));
    MG_CUDA_CHECK(cudaMalloc(&d_coded, static_cast<size_t>(B) * 256 * sizeof(float)));
    MG_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(out_elems) * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_init, static_cast<size_t>(B) * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_cur, static_cast<size_t>(B) * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_toks, static_cast<size_t>(B) * 15 * sizeof(int)));
    MG_CUDA_CHECK(cudaMalloc(&d_scores_raw, args.canary_bytes + score_bytes + args.canary_bytes));
    float* d_scores = reinterpret_cast<float*>(d_scores_raw + args.canary_bytes);

    MG_CUDA_CHECK(cudaMemcpy(d_pcb, h_pcb.data(), h_pcb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_scb, h_scb.data(), h_scb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_feat, h_feat.data(), h_feat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_unary, h_in.data(), score_bytes, cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), static_cast<size_t>(out_elems) * sizeof(int), cudaMemcpyHostToDevice));
    MG_CUDA_CHECK(cudaMemcpy(d_init, h_init.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice));
    if (args.canary_bytes > 0) {
        MG_CUDA_CHECK(cudaMemcpy(d_scores_raw, lead_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
        MG_CUDA_CHECK(cudaMemcpy(d_scores_raw + args.canary_bytes + score_bytes, trail_init.data(), args.canary_bytes, cudaMemcpyHostToDevice));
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
    launch_selector(d_pcb, d_scb, d_feat, d_unary, d_ids, d_init, d_coded, d_cur, d_scores, d_toks, B, stream);
    MG_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    MG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_selector(d_pcb, d_scb, d_feat, d_unary, d_ids, d_init, d_coded, d_cur, d_scores, d_toks, B, stream);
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
        MG_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_scores_raw, args.canary_bytes, cudaMemcpyDeviceToHost));
        MG_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_scores_raw + args.canary_bytes + score_bytes, args.canary_bytes, cudaMemcpyDeviceToHost));
    }
    const bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    std::vector<float> h_y(out_elems);
    MG_CUDA_CHECK(cudaMemcpy(h_y.data(), d_scores, score_bytes, cudaMemcpyDeviceToHost));

    mg_emit_outputs(
        args, dims, "dflash2_selector_chain15_megakernel", prop,
        lead_chk, trail_chk, h_y, y_bytes, canary_ok, t0, t1, samples_us);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_pcb); cudaFree(d_scb); cudaFree(d_feat); cudaFree(d_unary);
    cudaFree(d_coded); cudaFree(d_ids); cudaFree(d_init); cudaFree(d_cur);
    cudaFree(d_toks); cudaFree(d_scores_raw);
    return 0;
}
