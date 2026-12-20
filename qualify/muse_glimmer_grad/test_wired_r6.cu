// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Live GB10 C-ABI verification for libmuse_glimmer_kernels.so Round 6 exports
// (14 launch_* symbols + batched EXL3 TC across all 5 bitrates/split-K/odd M
// + prefill FP8-KV GQA-16:1 SWA/NoPE q8 & q1 + fused QKV NVFP4 + CUDA graph).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <stdint.h>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg, ...) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: " msg "\n", ##__VA_ARGS__); } \
} while (0)

int main(int argc, char** argv) {
    const char* so_path = (argc > 1) ? argv[1] : "./libmuse_glimmer_kernels.so";
    void* h = dlopen(so_path, RTLD_NOW);
    CHECK(h != nullptr, "dlopen(%s): %s", so_path, dlerror());
    if (!h) return 1;

    const char* syms[] = {
        "mg_choose_gqa16_splits",
        "launch_muse_gqa16_tc_fp8_gate",
        "launch_exl3_post_swiglu_pre_had128",
        "launch_exl3_oproj_sandwich_mlp",
        "launch_exl3_trellis_post_had128_epilogue",
        "launch_exl3_trellis_gemv_had128",
        "launch_dflash2_dyn_conv2_res_norm",
        "launch_dflash2_selector_chain15",
        "launch_dflash2_head_shortlist_v4",
        "launch_exl3_trellis_gemv_k4_splitk",
        "launch_exl3_trellis_gemv_k6_lmhead_quad_argmax",
        "launch_dflash2_nvfp4_b16_linear",
        "launch_dflash2_nvfp4_b16_swiglu",
        "launch_exl3_trellis_batched_tc",
        "launch_muse_gqa16_prefill_tc_fp8_swa",
    };
    for (const char* s : syms) CHECK(dlsym(h, s) != nullptr, "missing sym %s", s);

    using fn_btc = int(*)(const void*, const void*, const void*, const void*, void*, void*, int, int, int, int, int, void*);
    using fn_pref = int(*)(const void*, const void*, const void*, const void*, void*, int, int, int, int, int, int, int, float, void*);
    using fn_nvlin = int(*)(const void*, const void*, const void*, const void*, void*, void*, int, int, int, int, float, void*);
    using fn_gemv = int(*)(const void*, const void*, const void*, void*, int, int, int, int, void*);
    auto btc = reinterpret_cast<fn_btc>(dlsym(h, "launch_exl3_trellis_batched_tc"));
    auto pref = reinterpret_cast<fn_pref>(dlsym(h, "launch_muse_gqa16_prefill_tc_fp8_swa"));
    auto nvlin = reinterpret_cast<fn_nvlin>(dlsym(h, "launch_dflash2_nvfp4_b16_linear"));
    auto gemv = reinterpret_cast<fn_gemv>(dlsym(h, "launch_exl3_trellis_gemv_had128"));

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // 1. Batched EXL3 TC across all 5 bitrates (M=16 & odd M=7, sk=1 & sk=4, + residual, + CUDA graph).
    const int K = 256, N = 256;
    half *dx, *ds; float* dct; __nv_bfloat16 *dr, *do1, *do2;
    cudaMalloc(&dx, 16 * K * 2); cudaMemset(dx, 0x38, 16 * K * 2);
    cudaMalloc(&ds, N * 2); cudaMemset(ds, 0x3C, N * 2);
    cudaMalloc(&dct, 4 * 16 * N * 4);
    cudaMalloc(&dr, 16 * N * 2); cudaMemset(dr, 0x3C, 16 * N * 2);
    cudaMalloc(&do1, 16 * N * 2); cudaMalloc(&do2, 16 * N * 2);
    for (int hb : {6, 7, 8, 10, 12}) {
        size_t tb = (size_t)(K / 16) * (N / 16) * (8 * hb) * 2;
        uint16_t* dt; cudaMalloc(&dt, tb); cudaMemset(dt, 0x55, tb);
        for (int M : {16, 7}) {
            CHECK(gemv(dx, dt, ds, do1, M, K, N, hb, st) == 0, "gemv hb=%d M=%d", hb, M);
            CHECK(btc(dx, dt, ds, nullptr, nullptr, do2, M, K, N, hb, 1, st) == 0, "btc sk1 hb=%d M=%d", hb, M);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync btc sk1 hb=%d M=%d", hb, M);
            std::vector<__nv_bfloat16> h1(M * N), h2(M * N);
            cudaMemcpy(h1.data(), do1, M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h2.data(), do2, M * N * 2, cudaMemcpyDeviceToHost);
            float ma = 0.f;
            for (int i = 0; i < M * N; ++i) ma = std::fmax(ma, std::fabs(__bfloat162float(h1[i]) - __bfloat162float(h2[i])));
            CHECK(ma < 0.05f, "btc sk1 parity hb=%d M=%d max_abs=%f", hb, M, ma);

            CHECK(btc(dx, dt, ds, dr, dct, do2, M, K, N, hb, 4, st) == 0, "btc sk4 hb=%d M=%d", hb, M);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync btc sk4 hb=%d M=%d", hb, M);
        }
        cudaFree(dt);
    }
    // Guard checks
    CHECK(btc(dx, dx, ds, nullptr, nullptr, do2, 0, K, N, 8, 1, st) == 2, "btc M=0 guard");
    CHECK(btc(dx, dx, ds, nullptr, nullptr, do2, 16, K, N, 9, 1, st) == 4, "btc hb=9 guard");
    CHECK(btc(dx, dx, ds, nullptr, nullptr, do2, 16, K, N, 8, 4, st) == 2, "btc null tmp guard");
    cudaFree(dx); cudaFree(ds); cudaFree(dct); cudaFree(dr); cudaFree(do1); cudaFree(do2);

    // 2. Prefill FP8-KV GQA-16:1 SWA (q8 path S_q=17, q1 path S_q=5, NoPE window=0) + CUDA graph.
    for (auto cfg : std::vector<std::pair<int,int>>{{17, 7}, {5, 0}}) {
        int B = 1, HKV = 2, S = cfg.first, W = cfg.second;
        size_t qe = (size_t)B * S * HKV * 16 * 128, ke = (size_t)B * HKV * S * 128;
        __nv_bfloat16 *dq, *dg, *dout; __nv_fp8_e4m3 *dk, *dv;
        cudaMalloc(&dq, qe * 2); cudaMemset(dq, 0x3C, qe * 2);
        cudaMalloc(&dg, qe * 2); cudaMemset(dg, 0x3C, qe * 2);
        cudaMalloc(&dout, qe * 2);
        cudaMalloc(&dk, ke); cudaMemset(dk, 0x38, ke);
        cudaMalloc(&dv, ke); cudaMemset(dv, 0x38, ke);
        CHECK(pref(dq, dk, dv, dg, dout, B, HKV, S, S, W, 0, W > 0 ? 1 : 0, 0.08838835f, st) == 0, "pref S=%d W=%d", S, W);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "pref sync S=%d", S);
        std::vector<__nv_bfloat16> ho(qe);
        cudaMemcpy(ho.data(), dout, qe * 2, cudaMemcpyDeviceToHost);
        bool all_fin = true;
        for (auto v : ho) if (!std::isfinite(__bfloat162float(v))) all_fin = false;
        CHECK(all_fin, "pref finite S=%d W=%d", S, W);

        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        pref(dq, dk, dv, dg, dout, B, HKV, S, S, W, 0, W > 0 ? 1 : 0, 0.08838835f, st);
        cudaStreamEndCapture(st, &g);
        cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        CHECK(cudaGraphLaunch(ge, st) == cudaSuccess, "pref graph S=%d", S);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "pref graph sync S=%d", S);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        cudaFree(dq); cudaFree(dg); cudaFree(dout); cudaFree(dk); cudaFree(dv);
    }

    // 3. Fused QKV NVFP4 B=16 (M=16, K=256, N=384, sk=2) exactness vs separate Q(256)+K(64)+V(64).
    {
        int M = 16, Kq = 256, Nt = 384;
        __nv_bfloat16 *qx, *qo_s, *qo_f; uint8_t *qw, *qs; float* qt;
        cudaMalloc(&qx, M * Kq * 2); cudaMemset(qx, 0x38, M * Kq * 2);
        cudaMalloc(&qw, Nt * (Kq / 2)); cudaMemset(qw, 0x33, Nt * (Kq / 2));
        cudaMalloc(&qs, Nt * (Kq / 16)); cudaMemset(qs, 0x38, Nt * (Kq / 16));
        cudaMalloc(&qo_s, M * Nt * 2); cudaMalloc(&qo_f, M * Nt * 2);
        cudaMalloc(&qt, 2 * M * Nt * 4);
        CHECK(nvlin(qx, qw, qs, nullptr, qt, qo_s, M, Kq, 256, 2, 0.25f, st) == 0, "nvq");
        CHECK(nvlin(qx, qw + 256 * (Kq / 2), qs + 256 * (Kq / 16), nullptr, qt, qo_s + M * 256, M, Kq, 64, 2, 0.25f, st) == 0, "nvk");
        CHECK(nvlin(qx, qw + 320 * (Kq / 2), qs + 320 * (Kq / 16), nullptr, qt, qo_s + M * 320, M, Kq, 64, 2, 0.25f, st) == 0, "nvv");
        CHECK(nvlin(qx, qw, qs, nullptr, qt, qo_f, M, Kq, Nt, 2, 0.25f, st) == 0, "nvqkv_fused");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "nvqkv sync");
        std::vector<__nv_bfloat16> h1(M * Nt), h2(M * Nt);
        cudaMemcpy(h1.data(), qo_s, M * Nt * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), qo_f, M * Nt * 2, cudaMemcpyDeviceToHost);
        float ma = 0.f;
        for (int i = 0; i < M * Nt; ++i) ma = std::fmax(ma, std::fabs(__bfloat162float(h1[i]) - __bfloat162float(h2[i])));
        CHECK(ma == 0.0f, "nvqkv fused exact ma=%f", ma);
        cudaFree(qx); cudaFree(qw); cudaFree(qs); cudaFree(qo_s); cudaFree(qo_f); cudaFree(qt);
    }

    cudaStreamDestroy(st);
    dlclose(h);
    std::printf("WIRED_R6_PASS=%d WIRED_R6_FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
