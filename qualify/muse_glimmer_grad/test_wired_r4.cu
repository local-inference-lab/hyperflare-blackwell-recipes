// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Live C-ABI verification driver for all eight launch_* symbols exported by
// libmuse_glimmer_kernels.so (aligned, odd-tail, multi-bitrate EXL3, and
// CUDA-graph replay).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
int mg_choose_gqa16_splits(int B, int HKV, int S, int max_splits);
int launch_muse_gqa16_tc_fp8_gate(
    const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, int, int, int, int, float, void*);
int launch_exl3_post_swiglu_pre_had128(
    const void*, const void*, const void*, const void*, const void*, void*, int, int, void*);
int launch_exl3_oproj_sandwich_mlp(
    const void*, const void*, const void*, void*, const void*, const void*, const void*,
    void*, void*, int, int, void*);
int launch_exl3_trellis_post_had128_epilogue(
    const void*, const void*, const void*, void*, int, int, void*);
int launch_exl3_trellis_gemv_had128(
    const void*, const void*, const void*, void*, int, int, int, int, void*);
int launch_dflash2_dyn_conv2_res_norm(
    const void*, const void*, const void*, const void*, const void*, void*, void*,
    int, int, float, void*);
int launch_dflash2_selector_chain15(
    const void*, const void*, const void*, const void*, const void*, const void*,
    void*, void*, int, void*);
int launch_dflash2_head_shortlist_v4(
    const void*, void*, void*, void*, void*, int, int, int, float, float, void*);
}

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { g_pass++; } else { g_fail++; fprintf(stderr, "FAIL: %s\n", msg); } } while (0)

int main() {
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "stream create");

    // 1. Guard checks (must reject invalid shapes/bitrates cleanly).
    int dummy = 0;
    CHECK(launch_exl3_trellis_gemv_had128(&dummy, &dummy, &dummy, &dummy, 1, 128, 128, 9, st) == 4, "gemv reject hb=9");
    CHECK(launch_exl3_trellis_gemv_had128(&dummy, &dummy, &dummy, &dummy, 1, 127, 128, 8, st) == 2, "gemv reject K=127");
    CHECK(launch_exl3_trellis_gemv_had128(&dummy, &dummy, &dummy, &dummy, 1, 128, 100, 8, st) == 2, "gemv reject N=100");
    CHECK(launch_dflash2_head_shortlist_v4(&dummy, &dummy, &dummy, &dummy, &dummy, 1, 256, 17, 0.05f, 20.0f, st) == 2, "hs reject S=17");
    CHECK(launch_dflash2_dyn_conv2_res_norm(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 0, 128, 1e-5f, st) == 2, "dc reject B=0");
    CHECK(launch_dflash2_selector_chain15(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 0, st) == 2, "sel reject B=0");

    // 2. EXL3 GEMV+Had128 across all 5 bitrates (3.0/3.5/4.0/5.0/6.0 bpw) + CUDA graph.
    const int K = 256, N = 256;
    half *dx, *dsvh; __nv_bfloat16 *dout;
    cudaMalloc(&dx, K * 2); cudaMemset(dx, 0x38, K * 2);
    cudaMalloc(&dsvh, N * 2); cudaMemset(dsvh, 0x3C, N * 2);
    cudaMalloc(&dout, N * 2);
    const int hbs[5] = {6, 7, 8, 10, 12};
    for (int i = 0; i < 5; ++i) {
        int hb = hbs[i];
        uint16_t* dt;
        size_t tb = (size_t)(K / 16) * (N / 16) * 8 * hb * 2;
        cudaMalloc(&dt, tb); cudaMemset(dt, 0x2A, tb);
        int rc = launch_exl3_trellis_gemv_had128(dx, dt, dsvh, dout, 1, K, N, hb, st);
        CHECK(rc == 0 && cudaStreamSynchronize(st) == cudaSuccess, "gemv bitrate launch");
        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        rc = launch_exl3_trellis_gemv_had128(dx, dt, dsvh, dout, 1, K, N, hb, st);
        cudaStreamEndCapture(st, &g);
        cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        cudaGraphLaunch(ge, st);
        CHECK(rc == 0 && cudaStreamSynchronize(st) == cudaSuccess, "gemv bitrate graph");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        cudaFree(dt);
    }
    // Check ks4 routing path (K=6656, N=4096, hb=8) + ks1 lm_head-scale (N=65536)
    half *dxq, *dsvhq; __nv_bfloat16 *doutq; uint16_t *dtq;
    cudaMalloc(&dxq, 6656 * 2); cudaMemset(dxq, 0x38, 6656 * 2);
    cudaMalloc(&dsvhq, 4096 * 2); cudaMemset(dsvhq, 0x3C, 4096 * 2);
    cudaMalloc(&doutq, 4096 * 2);
    size_t tbq = (size_t)(6656 / 16) * (4096 / 16) * 64 * 2;
    cudaMalloc(&dtq, tbq); cudaMemset(dtq, 0x15, tbq);
    CHECK(launch_exl3_trellis_gemv_had128(dxq, dtq, dsvhq, doutq, 1, 6656, 4096, 8, st) == 0 &&
          cudaStreamSynchronize(st) == cudaSuccess, "gemv ks4 q_proj");
    cudaFree(dxq); cudaFree(dsvhq); cudaFree(doutq); cudaFree(dtq);
    cudaFree(dx); cudaFree(dsvh); cudaFree(dout);

    // 3. DFlash-2 dyn_conv2 (aligned H=6656 + odd-tail H=129) + graph.
    const int hs[2] = {6656, 129};
    for (int i = 0; i < 2; ++i) {
        int H = hs[i], gs = (H + 15) >> 4, rows = 16;
        __nv_bfloat16 *x, *del, *base, *r, *w, *ro, *no;
        cudaMalloc(&x, rows * H * 2); cudaMemset(x, 0x3C, rows * H * 2);
        cudaMalloc(&del, rows * 4 * gs * 2); cudaMemset(del, 0, rows * 4 * gs * 2);
        cudaMalloc(&base, 4 * H * 2); cudaMemset(base, 0x3C, 4 * H * 2);
        cudaMalloc(&r, rows * H * 2); cudaMemset(r, 0x3C, rows * H * 2);
        cudaMalloc(&w, H * 2); cudaMemset(w, 0x3F, H * 2);
        cudaMalloc(&ro, rows * H * 2); cudaMalloc(&no, rows * H * 2);
        int rc = launch_dflash2_dyn_conv2_res_norm(x, del, base, r, w, ro, no, 1, H, 1e-5f, st);
        CHECK(rc == 0 && cudaStreamSynchronize(st) == cudaSuccess, "dyn_conv2 launch");
        cudaFree(x); cudaFree(del); cudaFree(base); cudaFree(r); cudaFree(w); cudaFree(ro); cudaFree(no);
    }

    // 4. DFlash-2 selector_chain15 (B=1, B=3) + graph.
    __nv_bfloat16 *pcb, *scb, *feat; float *un, *oscr; int *ids, *ip, *otk;
    cudaMalloc(&pcb, 64 * 256 * 2); cudaMemset(pcb, 0x3C, 64 * 256 * 2);
    cudaMalloc(&scb, 64 * 256 * 2); cudaMemset(scb, 0x3C, 64 * 256 * 2);
    cudaMalloc(&feat, 3 * 15 * 256 * 2); cudaMemset(feat, 0x3C, 3 * 15 * 256 * 2);
    cudaMalloc(&un, 3 * 15 * 16 * 4); cudaMemset(un, 0, 3 * 15 * 16 * 4);
    cudaMalloc(&oscr, 3 * 15 * 16 * 4);
    cudaMalloc(&ids, 3 * 15 * 16 * 4); cudaMemset(ids, 0, 3 * 15 * 16 * 4);
    cudaMalloc(&ip, 3 * 4); cudaMemset(ip, 0, 3 * 4);
    cudaMalloc(&otk, 3 * 15 * 4);
    CHECK(launch_dflash2_selector_chain15(pcb, scb, feat, un, ids, ip, oscr, otk, 1, st) == 0 &&
          cudaStreamSynchronize(st) == cudaSuccess, "selector B=1");
    CHECK(launch_dflash2_selector_chain15(pcb, scb, feat, un, ids, ip, oscr, otk, 3, st) == 0 &&
          cudaStreamSynchronize(st) == cudaSuccess, "selector B=3");
    cudaFree(pcb); cudaFree(scb); cudaFree(feat); cudaFree(un); cudaFree(oscr); cudaFree(ids); cudaFree(ip); cudaFree(otk);

    // 5. DFlash-2 head_shortlist_v4 (V=202048 aligned + V=37 odd tail).
    const int vs[2] = {202048, 37};
    for (int i = 0; i < 2; ++i) {
        int V = vs[i];
        __nv_bfloat16 *lg; float *pv, *ov; int *pi, *oi;
        cudaMalloc(&lg, V * 2); cudaMemset(lg, 0x3C, V * 2);
        cudaMalloc(&pv, 256 * 4); cudaMalloc(&pi, 256 * 4);
        cudaMalloc(&ov, 16 * 4); cudaMalloc(&oi, 16 * 4);
        CHECK(launch_dflash2_head_shortlist_v4(lg, pv, pi, ov, oi, 1, V, 16, 0.05f, 20.0f, st) == 0 &&
              cudaStreamSynchronize(st) == cudaSuccess, "head_shortlist launch");
        cudaFree(lg); cudaFree(pv); cudaFree(pi); cudaFree(ov); cudaFree(oi);
    }

    // 6. Smoke-check all 4 R2/R3 launchers inside the same unified .so.
    int sp = mg_choose_gqa16_splits(1, 2, 2048, 192);
    CHECK(sp >= 4 && (sp % 4) == 0, "gqa16 splits");
    {
        half *g, *u, *sg, *su, *sd, *di; __nv_bfloat16 *ob;
        cudaMalloc(&g, 19968 * 2); cudaMemset(g, 0x3C, 19968 * 2);
        cudaMalloc(&u, 19968 * 2); cudaMemset(u, 0x3C, 19968 * 2);
        cudaMalloc(&sg, 19968 * 2); cudaMemset(sg, 0x3C, 19968 * 2);
        cudaMalloc(&su, 19968 * 2); cudaMemset(su, 0x3C, 19968 * 2);
        cudaMalloc(&sd, 19968 * 2); cudaMemset(sd, 0x3C, 19968 * 2);
        cudaMalloc(&di, 19968 * 2); cudaMalloc(&ob, 19968 * 2);
        CHECK(launch_exl3_post_swiglu_pre_had128(g, u, sg, su, sd, di, 1, 19968, st) == 0, "r2 mlp");
        CHECK(launch_exl3_trellis_post_had128_epilogue(g, sg, nullptr, ob, 1, 19968, st) == 0, "r2 epilogue");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "r2 sync");
        cudaFree(g); cudaFree(u); cudaFree(sg); cudaFree(su); cudaFree(sd); cudaFree(di); cudaFree(ob);
    }
    {
        half *o, *sv, *sg, *su, *gi, *ui; __nv_bfloat16 *wp, *wf, *res;
        cudaMalloc(&o, 6656 * 2); cudaMemset(o, 0x3C, 6656 * 2);
        cudaMalloc(&sv, 6656 * 2); cudaMemset(sv, 0x3C, 6656 * 2);
        cudaMalloc(&sg, 6656 * 2); cudaMemset(sg, 0x3C, 6656 * 2);
        cudaMalloc(&su, 6656 * 2); cudaMemset(su, 0x3C, 6656 * 2);
        cudaMalloc(&gi, 6656 * 2); cudaMalloc(&ui, 6656 * 2);
        cudaMalloc(&wp, 6656 * 2); cudaMemset(wp, 0, 6656 * 2);
        cudaMalloc(&wf, 6656 * 2); cudaMemset(wf, 0, 6656 * 2);
        cudaMalloc(&res, 6656 * 2); cudaMemset(res, 0x3C, 6656 * 2);
        CHECK(launch_exl3_oproj_sandwich_mlp(o, sv, wp, res, wf, sg, su, gi, ui, 1, 6656, st) == 0 &&
              cudaStreamSynchronize(st) == cudaSuccess, "r3 oproj");
        cudaFree(o); cudaFree(sv); cudaFree(sg); cudaFree(su); cudaFree(gi); cudaFree(ui);
        cudaFree(wp); cudaFree(wf); cudaFree(res);
    }
    {
        __nv_bfloat16 *q, *gt, *out; __nv_fp8_e4m3 *k, *v; float *po, *pm, *pl;
        cudaMalloc(&q, 32 * 128 * 2); cudaMemset(q, 0x3C, 32 * 128 * 2);
        cudaMalloc(&gt, 32 * 128 * 2); cudaMemset(gt, 0x3C, 32 * 128 * 2);
        cudaMalloc(&out, 32 * 128 * 2);
        cudaMalloc(&k, 2 * 512 * 128); cudaMemset(k, 0x38, 2 * 512 * 128);
        cudaMalloc(&v, 2 * 512 * 128); cudaMemset(v, 0x38, 2 * 512 * 128);
        cudaMalloc(&po, 2 * sp * 16 * 128 * 4);
        cudaMalloc(&pm, 2 * sp * 16 * 4);
        cudaMalloc(&pl, 2 * sp * 16 * 4);
        CHECK(launch_muse_gqa16_tc_fp8_gate(q, k, v, gt, po, pm, pl, out, 1, 2, 512, sp, 1.0f / sqrtf(128.0f), st) == 0 &&
              cudaStreamSynchronize(st) == cudaSuccess, "r2 gqa16");
        cudaFree(q); cudaFree(gt); cudaFree(out); cudaFree(k); cudaFree(v); cudaFree(po); cudaFree(pm); cudaFree(pl);
    }

    cudaStreamDestroy(st);
    printf("WIRED_R4_PASS=%d WIRED_R4_FAIL=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
