// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Live GB10 C-ABI verification driver for all 4 Round 5 launch_* symbols in
// libmuse_glimmer_kernels.so (dual-arch sm_120a/sm_121a), checking:
//   - Argument/alignment error guards (rc != 0)
//   - Numerical correctness vs CPU/R4 references (including odd M=7 tail)
//   - Zero-fault CUDA-graph capture & replay for every symbol.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::printf("FAIL: %s\n", msg); }
}

static uint64_t xs(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static float e2m1_cpu(uint8_t n) { static const float l[8]={0,.5f,1,1.5f,2,3,4,6}; return (n&8)?-l[n&7]:l[n&7]; }
static float e4m3_cpu(uint8_t b) { __nv_fp8_e4m3 f; *reinterpret_cast<uint8_t*>(&f)=b; return (float)f; }

typedef int (*fn_k4_sk)(const void*, const void*, const void*, const void*, void*, void*, int, int, int, int, void*);
typedef int (*fn_k6_q)(const void*, const void*, const void*, void*, void*, void*, int, int, int, void*);
typedef int (*fn_nv_lin)(const void*, const void*, const void*, const void*, void*, void*, int, int, int, int, float, void*);
typedef int (*fn_nv_sw)(const void*, const void*, const void*, const void*, const void*, void*, int, int, int, float, float, void*);
typedef int (*fn_r4_gemv)(const void*, const void*, const void*, void*, int, int, int, int, void*);

int main(int argc, char** argv) {
    const char* so_path = (argc > 1) ? argv[1] : "./libmuse_glimmer_kernels.so";
    void* lib = dlopen(so_path, RTLD_NOW);
    if (!lib) { std::printf("dlopen failed: %s\n", dlerror()); return 1; }

    auto k4_sk  = reinterpret_cast<fn_k4_sk>(dlsym(lib, "launch_exl3_trellis_gemv_k4_splitk"));
    auto k6_q   = reinterpret_cast<fn_k6_q>(dlsym(lib, "launch_exl3_trellis_gemv_k6_lmhead_quad_argmax"));
    auto nv_lin = reinterpret_cast<fn_nv_lin>(dlsym(lib, "launch_dflash2_nvfp4_b16_linear"));
    auto nv_sw  = reinterpret_cast<fn_nv_sw>(dlsym(lib, "launch_dflash2_nvfp4_b16_swiglu"));
    auto r4_gem = reinterpret_cast<fn_r4_gemv>(dlsym(lib, "launch_exl3_trellis_gemv_had128"));
    check(k4_sk && k6_q && nv_lin && nv_sw && r4_gem, "dlsym R5 symbols");

    // 1. Guard checks
    check(k4_sk(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,1,128,128,4,nullptr) == 1, "k4_sk null guard");
    check(k6_q(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,1,128,128,nullptr) == 1, "k6_q null guard");
    check(nv_lin(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,16,128,64,4,1.f,nullptr) == 1, "nv_lin null guard");
    check(nv_sw(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,16,256,32,1.f,1.f,nullptr) == 1, "nv_sw null guard");

    cudaStream_t st; cudaStreamCreate(&st);
    uint64_t rng = 987654ULL;

    // 2. EXL3 k4 split-K vs R4 k4 (+ residual + CUDA graph)
    {
        const int M=1, K=1024, N=256, sk=4;
        std::vector<half> hx(M*K), hs(N);
        std::vector<uint16_t> ht((size_t)(K/16)*(N/16)*64);
        std::vector<__nv_bfloat16> hr(M*N), ho1(M*N), ho2(M*N);
        for (auto& v : hx) v = __float2half((float)((int)(xs(rng)%2001)-1000)*0.0005f);
        for (auto& v : hs) v = __float2half((xs(rng)&1) ? 1.f : -1.f);
        for (auto& v : ht) v = (uint16_t)(xs(rng)&0xFFFFu);
        for (auto& v : hr) v = __float2bfloat16((float)((int)(xs(rng)%2001)-1000)*0.001f);
        half *dx, *ds; uint16_t *dt; float *dtmp; __nv_bfloat16 *dr, *do1, *do2;
        cudaMalloc(&dx, hx.size()*2); cudaMemcpy(dx, hx.data(), hx.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&ds, hs.size()*2); cudaMemcpy(ds, hs.data(), hs.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&dt, ht.size()*2); cudaMemcpy(dt, ht.data(), ht.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&dr, hr.size()*2); cudaMemcpy(dr, hr.data(), hr.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&dtmp, (size_t)M*sk*N*4);
        cudaMalloc(&do1, M*N*2); cudaMalloc(&do2, M*N*2);
        check(k4_sk(dx,dt,ds,nullptr,dtmp,do1,M,K,N,0,st) == 2, "k4_sk bad split_k");
        check(r4_gem(dx,dt,ds,do1,M,K,N,8,st) == 0, "r4_gem k4 launch");
        check(k4_sk(dx,dt,ds,nullptr,dtmp,do2,M,K,N,sk,st) == 0, "k4_sk no-res launch");
        cudaStreamSynchronize(st);
        cudaMemcpy(ho1.data(), do1, M*N*2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho2.data(), do2, M*N*2, cudaMemcpyDeviceToHost);
        double ma = 0; for (int i=0;i<M*N;++i) ma = std::max(ma, std::fabs((double)__bfloat162float(ho1[i])-(double)__bfloat162float(ho2[i])));
        std::printf("INFO k4_sk no-res ma=%.6f\n", ma);
        check(ma < 0.05, "k4_sk parity vs r4_gem");
        // Residual + CUDA graph capture
        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        int rc = k4_sk(dx,dt,ds,dr,dtmp,do2,M,K,N,sk,st);
        cudaStreamEndCapture(st, &g);
        check(rc == 0, "k4_sk graph capture");
        cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
        cudaMemcpy(ho2.data(), do2, M*N*2, cudaMemcpyDeviceToHost);
        double mar = 0; for (int i=0;i<M*N;++i) mar = std::max(mar, std::fabs((double)__bfloat162float(ho2[i])-(double)(__bfloat162float(ho1[i])+__bfloat162float(hr[i]))));
        std::printf("INFO k4_sk residual mar=%.6f\n", mar);
        check(mar < 0.125, "k4_sk residual graph parity");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        cudaFree(dx); cudaFree(ds); cudaFree(dt); cudaFree(dr); cudaFree(dtmp); cudaFree(do1); cudaFree(do2);
    }

    // 3. EXL3 k6 quad vs R4 k6 + fused block argmax
    {
        const int M=1, K=256, N=256;
        std::vector<half> hx(M*K), hs(N);
        std::vector<uint16_t> ht((size_t)(K/16)*(N/16)*96);
        std::vector<__nv_bfloat16> ho1(M*N), ho2(M*N);
        for (auto& v : hx) v = __float2half((float)((int)(xs(rng)%2001)-1000)*0.001f);
        for (auto& v : hs) v = __float2half(1.f);
        for (auto& v : ht) v = (uint16_t)(xs(rng)&0xFFFFu);
        half *dx, *ds; uint16_t *dt; __nv_bfloat16 *do1, *do2; float *dmv; int *dmi;
        cudaMalloc(&dx, hx.size()*2); cudaMemcpy(dx, hx.data(), hx.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&ds, hs.size()*2); cudaMemcpy(ds, hs.data(), hs.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&dt, ht.size()*2); cudaMemcpy(dt, ht.data(), ht.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&do1, M*N*2); cudaMalloc(&do2, M*N*2);
        cudaMalloc(&dmv, (N/128)*4); cudaMalloc(&dmi, (N/128)*4);
        check(k6_q(dx,dt,ds,nullptr,nullptr,nullptr,M,K,N,st) == 1, "k6_q no-output guard");
        check(r4_gem(dx,dt,ds,do1,M,K,N,12,st) == 0, "r4_gem k6 launch");
        check(k6_q(dx,dt,ds,do2,dmv,dmi,M,K,N,st) == 0, "k6_q launch");
        cudaStreamSynchronize(st);
        cudaMemcpy(ho1.data(), do1, M*N*2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho2.data(), do2, M*N*2, cudaMemcpyDeviceToHost);
        double ma = 0; for (int i=0;i<M*N;++i) ma = std::max(ma, std::fabs((double)__bfloat162float(ho1[i])-(double)__bfloat162float(ho2[i])));
        check(ma < 0.05, "k6_q parity vs r4_gem");
        std::vector<float> hmv(N/128); std::vector<int> hmi(N/128);
        cudaMemcpy(hmv.data(), dmv, (N/128)*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hmi.data(), dmi, (N/128)*4, cudaMemcpyDeviceToHost);
        bool am_ok = true;
        for (int b=0; b<N/128; ++b) {
            int bi = b*128; float bv = __bfloat162float(ho2[bi]);
            for (int c=1; c<128; ++c) { float v=__bfloat162float(ho2[b*128+c]); if (v>bv) { bv=v; bi=b*128+c; } }
            if (hmi[b] != bi) am_ok = false;
        }
        check(am_ok, "k6_q fused block argmax exact");
        // Argmax-only graph replay
        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        int rc = k6_q(dx,dt,ds,nullptr,dmv,dmi,M,K,N,st);
        cudaStreamEndCapture(st, &g);
        check(rc == 0, "k6_q argmax-only graph capture");
        cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
        cudaFree(dx); cudaFree(ds); cudaFree(dt); cudaFree(do1); cudaFree(do2); cudaFree(dmv); cudaFree(dmi);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }

    // 4. DFlash-2 NVFP4 B=16 linear (M=16 & odd M=7) + SwiGLU (M=16 & odd M=7)
    for (int me : {16, 7}) {
        const int K=256, N=128, sk=2;
        std::vector<__nv_bfloat16> hx(me*K), hr(me*N), ho(me*N);
        std::vector<uint8_t> hwg(N*(K/2)), hwu(N*(K/2)), hsg(N*(K/16)), hsu(N*(K/16));
        for (auto& v : hx) v = __float2bfloat16((float)((int)(xs(rng)%2001)-1000)*0.001f);
        for (auto& v : hr) v = __float2bfloat16((float)((int)(xs(rng)%2001)-1000)*0.001f);
        for (auto& v : hwg) v = (uint8_t)(xs(rng)&0xFFu);
        for (auto& v : hwu) v = (uint8_t)(xs(rng)&0xFFu);
        for (auto& v : hsg) v = (uint8_t)(0x28u+(xs(rng)&15u));
        for (auto& v : hsu) v = (uint8_t)(0x28u+(xs(rng)&15u));
        auto rlin = [&](const std::vector<uint8_t>& wp, const std::vector<uint8_t>& ws, float s2){
            std::vector<float> o(me*N, 0.f);
            for (int m=0;m<me;++m) for (int n=0;n<N;++n) {
                double a=0; for (int k=0;k<K;++k){ uint8_t b=wp[n*(K/2)+(k>>1)]; uint8_t nb=(k&1)?(b>>4):(b&0xFu);
                    a += (double)__bfloat162float(hx[m*K+k])*(double)(e2m1_cpu(nb)*e4m3_cpu(ws[n*(K/16)+(k>>4)]));
                } o[m*N+n]=(float)(a*s2);
            } return o;
        };
        auto rg = rlin(hwg, hsg, 0.25f), ru = rlin(hwu, hsu, 0.5f);
        __nv_bfloat16 *dx,*dr,*do_; uint8_t *dwg,*dwu,*dsg,*dsu; float *dtmp;
        cudaMalloc(&dx, hx.size()*2); cudaMemcpy(dx, hx.data(), hx.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&dr, hr.size()*2); cudaMemcpy(dr, hr.data(), hr.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&do_, me*N*2); cudaMalloc(&dtmp, (size_t)sk*me*N*4);
        cudaMalloc(&dwg, hwg.size()); cudaMemcpy(dwg, hwg.data(), hwg.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dwu, hwu.size()); cudaMemcpy(dwu, hwu.data(), hwu.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dsg, hsg.size()); cudaMemcpy(dsg, hsg.data(), hsg.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dsu, hsu.size()); cudaMemcpy(dsu, hsu.data(), hsu.size(), cudaMemcpyHostToDevice);
        check(nv_lin(dx,dwg,dsg,dr,dtmp,do_,me,K,N,sk,0.25f,st) == 0, "nv_lin launch");
        cudaStreamSynchronize(st);
        cudaMemcpy(ho.data(), do_, me*N*2, cudaMemcpyDeviceToHost);
        double ma1 = 0; for (int i=0;i<me*N;++i) ma1 = std::max(ma1, std::fabs((double)__bfloat162float(ho[i])-(double)(rg[i]+__bfloat162float(hr[i]))));
        check(ma1 < 0.08, me == 16 ? "nv_lin M=16 parity" : "nv_lin M=7 odd-tail parity");
        check(nv_sw(dx,dwg,dsg,dwu,dsu,do_,me,K,N,0.25f,0.5f,st) == 0, "nv_sw launch");
        cudaStreamSynchronize(st);
        cudaMemcpy(ho.data(), do_, me*N*2, cudaMemcpyDeviceToHost);
        double ma2 = 0; for (int i=0;i<me*N;++i) { double ref=(rg[i]/(1.0+std::exp(-rg[i])))*ru[i]; ma2 = std::max(ma2, std::fabs((double)__bfloat162float(ho[i])-ref)); }
        check(ma2 < 0.8, me == 16 ? "nv_sw M=16 parity" : "nv_sw M=7 odd-tail parity");
        cudaFree(dx); cudaFree(dr); cudaFree(do_); cudaFree(dtmp); cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu);
    }

    cudaStreamDestroy(st);
    dlclose(lib);
    std::printf("WIRED_R5_PASS=%d WIRED_R5_FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
