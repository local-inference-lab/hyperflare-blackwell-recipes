// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Unified C-ABI launch library exposing zero-spill sm_120a/sm_121a Muse-Glimmer
// & DFlash-2 CUDA kernels for ctypes binding and CUDA-graph capture.
// Build:
//   nvcc -O3 --shared -Xcompiler -fPIC \
//     -gencode=arch=compute_120a,code=sm_120a \
//     -gencode=arch=compute_121a,code=sm_121a \
//     muse_glimmer_ops.cu -o libmuse_glimmer_kernels.so

#include "muse_gqa16_tc_fp8_gate.cu"
#include "exl3_mlp_megakernel.cu"
#include "exl3_oproj_sandwich_mlp.cu"
#include "exl3_trellis_post_had128_epilogue.cu"
#include "exl3_trellis_gemv_had128.cu"
#include "dflash2_dyn_conv2_res_norm.cu"
#include "dflash2_selector_chain15.cu"
#include "dflash2_head_shortlist_v4.cu"
#include "exl3_trellis_r5_roofline.cu"
#include "dflash2_nvfp4_b16_gemm.cu"
#include "exl3_trellis_batched_tc.cu"
#include "muse_gqa16_prefill_tc_fp8.cu"
#include "exl3_down_sandwich_qkvg.cu"
#include "exl3_sigmoid_gate_pre_had128.cu"
#include "muse_head_norm_rope.cu"
#include "exl3_kv_pair_sm120.cu"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" int mg_choose_gqa16_splits(int B, int HKV, int S, int max_splits) {
    if (B <= 0 || HKV <= 0 || S <= 0 || max_splits <= 0) return 0;
    const int target_warps = (S >= 8192) ? 384 : 192;
    int splits = (target_warps + B * HKV - 1) / (B * HKV);
    splits = ((splits + 3) / 4) * 4;
    if (splits > max_splits) splits = (max_splits / 4) * 4;
    if (splits < 4) splits = 4;
    if (S / splits < 32) {
        splits = ((S / 32) / 4) * 4;
        if (splits < 4) splits = 4;
    }
    return splits;
}

extern "C" int launch_muse_gqa16_tc_fp8_gate(
    const void* q_raw,
    const void* k_cache,
    const void* v_cache,
    const void* gate,
    void* part_o,
    void* part_m,
    void* part_l,
    void* out,
    int B, int HKV, int S, int num_splits, float sm_scale, void* stream)
{
    if (!q_raw || !k_cache || !v_cache || !gate || !part_o || !part_m || !part_l || !out) return 1;
    if (B <= 0 || HKV <= 0 || S <= 0 || num_splits <= 0) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid1(B * HKV, (num_splits + 3) / 4);
    muse_gqa16_tc_fp8_splitkv_stage1<<<grid1, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_raw),
        reinterpret_cast<const __nv_fp8_e4m3*>(k_cache),
        reinterpret_cast<const __nv_fp8_e4m3*>(v_cache),
        reinterpret_cast<float*>(part_o),
        reinterpret_cast<float*>(part_m),
        reinterpret_cast<float*>(part_l),
        B, HKV, S, num_splits, sm_scale);
    muse_gqa16_tc_reduce_gate<<<B * HKV * 16, 32, 0, st>>>(
        reinterpret_cast<const float*>(part_o),
        reinterpret_cast<const float*>(part_m),
        reinterpret_cast<const float*>(part_l),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<__nv_bfloat16*>(out),
        B, HKV, num_splits);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_post_swiglu_pre_had128(
    const void* gate_raw,
    const void* up_raw,
    const void* svh_gate,
    const void* svh_up,
    const void* suh_down,
    void* down_in,
    int M, int N, void* stream)
{
    if (!gate_raw || !up_raw || !svh_gate || !svh_up || !suh_down || !down_in) return 1;
    if (M <= 0 || N <= 0) return 2;
    const int nblocks = M * ((N + 127) >> 7);
    const int w_cta = (nblocks < 192) ? 1 : 4;
    const int grid = (nblocks + w_cta - 1) / w_cta;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    exl3_post_swiglu_pre_had128_megakernel<<<grid, w_cta * 32, 0, st>>>(
        reinterpret_cast<const half*>(gate_raw),
        reinterpret_cast<const half*>(up_raw),
        reinterpret_cast<const half*>(svh_gate),
        reinterpret_cast<const half*>(svh_up),
        reinterpret_cast<const half*>(suh_down),
        reinterpret_cast<half*>(down_in),
        M, N);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_oproj_sandwich_mlp(
    const void* o_raw,
    const void* svh_o,
    const void* w_post_attn,
    void* residual,
    const void* w_pre_ffn,
    const void* suh_gate,
    const void* suh_up,
    void* gate_in,
    void* up_in,
    int M, int H, void* stream)
{
    if (!o_raw || !svh_o || !w_post_attn || !residual || !w_pre_ffn ||
        !suh_gate || !suh_up || !gate_in || !up_in) return 1;
    if (M <= 0 || H <= 0) return 2;
    const size_t smem_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    if (smem_bytes > 48u * 1024u) return 4;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    exl3_oproj_sandwich_mlp_pre_had128_megakernel<<<M, 512, smem_bytes, st>>>(
        reinterpret_cast<const half*>(o_raw),
        reinterpret_cast<const half*>(svh_o),
        reinterpret_cast<const __nv_bfloat16*>(w_post_attn),
        reinterpret_cast<__nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(w_pre_ffn),
        reinterpret_cast<const half*>(suh_gate),
        reinterpret_cast<const half*>(suh_up),
        reinterpret_cast<half*>(gate_in),
        reinterpret_cast<half*>(up_in),
        M, H);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_trellis_post_had128_epilogue(
    const void* gemm_out,
    const void* svh,
    const void* residual,
    void* out_bf16,
    int M, int N, void* stream)
{
    if (!gemm_out || !svh || !out_bf16) return 1;
    if (M <= 0 || N <= 0) return 2;
    const int nblocks = M * ((N + 127) >> 7);
    const int w_cta = (nblocks < 192) ? 1 : 4;
    const int grid = (nblocks + w_cta - 1) / w_cta;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    exl3_trellis_post_had128_epilogue<<<grid, w_cta * 32, 0, st>>>(
        reinterpret_cast<const half*>(gemm_out),
        reinterpret_cast<const half*>(svh),
        reinterpret_cast<const __nv_bfloat16*>(residual),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, N);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_trellis_gemv_had128(
    const void* x_rot,
    const void* trellis,
    const void* svh,
    void* out_bf16,
    int M, int K, int N, int half_bits, void* stream)
{
    if (!x_rot || !trellis || !svh || !out_bf16) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    const dim3 grid(N >> 7, M);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_rot);
    const uint16_t* t = reinterpret_cast<const uint16_t*>(trellis);
    const half* s = reinterpret_cast<const half*>(svh);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    const bool use_ks2 = (N <= 16384);
    switch (half_bits) {
        case 6:
            if (use_ks2) exl3_trellis_gemv_had128_ks2_k3<<<grid, 512, 0, st>>>(x, t, s, o, M, K, N);
            else         exl3_trellis_gemv_had128_k3<<<grid, 256, 0, st>>>(x, t, s, o, M, K, N);
            break;
        case 7:
            if (use_ks2) exl3_trellis_gemv_had128_ks2_k3p5<<<grid, 512, 0, st>>>(x, t, s, o, M, K, N);
            else         exl3_trellis_gemv_had128_k3p5<<<grid, 256, 0, st>>>(x, t, s, o, M, K, N);
            break;
        case 8:
            if (K >= 6656 && N <= 65536) exl3_trellis_gemv_had128_ks4_k4<<<grid, 1024, 0, st>>>(x, t, s, o, M, K, N);
            else if (use_ks2)            exl3_trellis_gemv_had128_ks2_k4<<<grid, 512, 0, st>>>(x, t, s, o, M, K, N);
            else                         exl3_trellis_gemv_had128_k4<<<grid, 256, 0, st>>>(x, t, s, o, M, K, N);
            break;
        case 10:
            if (use_ks2) exl3_trellis_gemv_had128_ks2_k5<<<grid, 512, 0, st>>>(x, t, s, o, M, K, N);
            else         exl3_trellis_gemv_had128_k5<<<grid, 256, 0, st>>>(x, t, s, o, M, K, N);
            break;
        case 12:
            if (use_ks2) exl3_trellis_gemv_had128_ks2_k6<<<grid, 512, 0, st>>>(x, t, s, o, M, K, N);
            else         exl3_trellis_gemv_had128_k6<<<grid, 256, 0, st>>>(x, t, s, o, M, K, N);
            break;
        default:
            return 4;
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_dflash2_dyn_conv2_res_norm(
    const void* X,
    const void* Delta,
    const void* Base,
    const void* Residual,
    const void* Weight,
    void* OutResidual,
    void* OutNorm,
    int B, int H, float eps, void* stream)
{
    if (!X || !Delta || !Base || !Residual || !Weight || !OutResidual || !OutNorm) return 1;
    if (B <= 0 || H <= 0) return 2;
    const size_t smem_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    if (smem_bytes > 48u * 1024u) return 4;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    dflash2_dyn_conv2_res_norm_fused<<<B * 16, 256, smem_bytes, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(Delta),
        reinterpret_cast<const __nv_bfloat16*>(Base),
        reinterpret_cast<const __nv_bfloat16*>(Residual),
        reinterpret_cast<const __nv_bfloat16*>(Weight),
        reinterpret_cast<__nv_bfloat16*>(OutResidual),
        reinterpret_cast<__nv_bfloat16*>(OutNorm),
        H, eps);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_dflash2_selector_chain15(
    const void* pred_cb,
    const void* succ_cb,
    const void* feat,
    const void* unary,
    const void* ids,
    const void* init_pred,
    void* out_scores,
    void* out_toks,
    int B, void* stream)
{
    if (!pred_cb || !succ_cb || !feat || !unary || !ids || !init_pred || !out_scores || !out_toks) return 1;
    if (B <= 0) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    dflash2_selector_chain15_megakernel<<<B, 512, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        reinterpret_cast<const __nv_bfloat16*>(feat),
        reinterpret_cast<const float*>(unary),
        reinterpret_cast<const int*>(ids),
        reinterpret_cast<const int*>(init_pred),
        reinterpret_cast<float*>(out_scores),
        reinterpret_cast<int*>(out_toks),
        B);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_dflash2_head_shortlist_v4(
    const void* logits,
    void* part_v,
    void* part_i,
    void* out_v,
    void* out_i,
    int B, int V, int S, float ratio, float cap, void* stream)
{
    if (!logits || !part_v || !part_i || !out_v || !out_i) return 1;
    if (B <= 0 || V <= 0 || S <= 0 || S > 16) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 g1(S, B);
    dflash2_head_shortlist_stage1_v4<<<g1, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits),
        reinterpret_cast<float*>(part_v),
        reinterpret_cast<int*>(part_i),
        V, S);
    dflash2_head_shortlist_stage2_v4<<<B, 128, 0, st>>>(
        reinterpret_cast<const float*>(part_v),
        reinterpret_cast<const int*>(part_i),
        reinterpret_cast<float*>(out_v),
        reinterpret_cast<int*>(out_i),
        S * 16, ratio, cap);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_trellis_gemv_k4_splitk(
    const void* x_rot,
    const void* trellis,
    const void* svh,
    const void* residual,
    void* c_tmp,
    void* out_bf16,
    int M, int K, int N, int split_k, void* stream)
{
    if (!x_rot || !trellis || !svh || !c_tmp || !out_bf16) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || split_k <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    const int k_tiles = K >> 4;
    if (split_k > k_tiles) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_blks = N >> 7;
    exl3_trellis_gemv_k4_splitk_stage1_w8<<<dim3(n_blks, split_k, M), 256, 0, st>>>(
        reinterpret_cast<const half*>(x_rot),
        reinterpret_cast<const uint16_t*>(trellis),
        reinterpret_cast<float*>(c_tmp),
        M, K, N, split_k);
    exl3_trellis_gemv_k4_splitk_reduce_had128_res<<<dim3(n_blks, M), 32, 0, st>>>(
        reinterpret_cast<const float*>(c_tmp),
        reinterpret_cast<const half*>(svh),
        reinterpret_cast<const __nv_bfloat16*>(residual),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, N, split_k);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_trellis_gemv_k6_lmhead_quad_argmax(
    const void* x_rot,
    const void* trellis,
    const void* svh,
    void* out_bf16,
    void* blk_max_v,
    void* blk_max_i,
    int M, int K, int N, void* stream)
{
    if (!x_rot || !trellis || !svh) return 1;
    if (!out_bf16 && !(blk_max_v && blk_max_i)) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_blks = N >> 7;
    const int grid_x = (n_blks + 1) >> 1;
    exl3_trellis_gemv_k6_lmhead_quad_argmax<<<dim3(grid_x, M), 128, 0, st>>>(
        reinterpret_cast<const half*>(x_rot),
        reinterpret_cast<const uint16_t*>(trellis),
        reinterpret_cast<const half*>(svh),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        reinterpret_cast<float*>(blk_max_v),
        reinterpret_cast<int*>(blk_max_i),
        M, K, N);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_dflash2_nvfp4_b16_linear(
    const void* x,
    const void* w_packed,
    const void* w_scale,
    const void* residual,
    void* c_tmp,
    void* out,
    int M, int K, int N, int split_k, float scale2, void* stream)
{
    if (!x || !w_packed || !w_scale || !c_tmp || !out) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || split_k <= 0 || (K & 127) != 0 || (N & 63) != 0) return 2;
    if (split_k > (K >> 7)) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int eff_m = (M < 16) ? M : 16;
    dflash2_nvfp4_b16_gemm_linear_sk_stage1<<<dim3(N >> 6, split_k), 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const uint8_t*>(w_scale),
        reinterpret_cast<float*>(c_tmp),
        M, K, N, split_k);
    const int reduce_blocks = ((eff_m * N) / 2 + 255) / 256;
    dflash2_nvfp4_b16_splitk_reduce<<<reduce_blocks, 256, 0, st>>>(
        reinterpret_cast<const float*>(c_tmp),
        reinterpret_cast<const __nv_bfloat16*>(residual),
        reinterpret_cast<__nv_bfloat16*>(out),
        M, N, split_k, scale2);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_dflash2_nvfp4_b16_swiglu(
    const void* x,
    const void* gate_packed,
    const void* gate_scale,
    const void* up_packed,
    const void* up_scale,
    void* out,
    int M, int K, int N, float gate_scale2, float up_scale2, void* stream)
{
    if (!x || !gate_packed || !gate_scale || !up_packed || !up_scale || !out) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 31) != 0) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    dflash2_nvfp4_b16_gemm_swiglu_k256<<<N >> 5, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const uint8_t*>(gate_packed),
        reinterpret_cast<const uint8_t*>(gate_scale),
        reinterpret_cast<const uint8_t*>(up_packed),
        reinterpret_cast<const uint8_t*>(up_scale),
        reinterpret_cast<__nv_bfloat16*>(out),
        M, K, N, gate_scale2, up_scale2);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_trellis_batched_tc(
    const void* x_rot,
    const void* trellis,
    const void* svh,
    const void* residual,
    void* c_tmp,
    void* out_bf16,
    int M, int K, int N, int half_bits, int split_k, void* stream)
{
    if (!x_rot || !trellis || !svh || !out_bf16) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || split_k <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    if (split_k > 1 && (!c_tmp || split_k > (K >> 4))) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_rot);
    const uint16_t* t = reinterpret_cast<const uint16_t*>(trellis);
    const half* s = reinterpret_cast<const half*>(svh);
    const __nv_bfloat16* res = reinterpret_cast<const __nv_bfloat16*>(residual);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    if (split_k == 1) {
        const dim3 grid(N >> 7, (M + 15) >> 4);
        switch (half_bits) {
            case 6:  exl3_trellis_batched_tc_had128_k3<<<grid, 256, 0, st>>>(x, t, s, res, o, M, K, N); break;
            case 7:  exl3_trellis_batched_tc_had128_k3p5<<<grid, 256, 0, st>>>(x, t, s, res, o, M, K, N); break;
            case 8:  exl3_trellis_batched_tc_had128_k4<<<grid, 256, 0, st>>>(x, t, s, res, o, M, K, N); break;
            case 10: exl3_trellis_batched_tc_had128_k5<<<grid, 256, 0, st>>>(x, t, s, res, o, M, K, N); break;
            case 12: exl3_trellis_batched_tc_had128_k6<<<grid, 256, 0, st>>>(x, t, s, res, o, M, K, N); break;
            default: return 4;
        }
    } else {
        float* tmp = reinterpret_cast<float*>(c_tmp);
        const dim3 g1(N >> 7, split_k, (M + 15) >> 4);
        switch (half_bits) {
            case 6:  exl3_trellis_batched_tc_k3_splitk_stage1<<<g1, 256, 0, st>>>(x, t, tmp, M, K, N, split_k); break;
            case 7:  exl3_trellis_batched_tc_k3p5_splitk_stage1<<<g1, 256, 0, st>>>(x, t, tmp, M, K, N, split_k); break;
            case 8:  exl3_trellis_batched_tc_k4_splitk_stage1<<<g1, 256, 0, st>>>(x, t, tmp, M, K, N, split_k); break;
            case 10: exl3_trellis_batched_tc_k5_splitk_stage1<<<g1, 256, 0, st>>>(x, t, tmp, M, K, N, split_k); break;
            case 12: exl3_trellis_batched_tc_k6_splitk_stage1<<<g1, 256, 0, st>>>(x, t, tmp, M, K, N, split_k); break;
            default: return 4;
        }
        exl3_trellis_batched_tc_splitk_reduce_had128_res<<<dim3(N >> 7, M), 32, 0, st>>>(
            tmp, s, res, o, M, N, split_k);
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_muse_gqa16_prefill_tc_fp8_swa(
    const void* q_raw,
    const void* k_cache,
    const void* v_cache,
    const void* gate,
    void* out,
    int B, int HKV, int S_q, int S_k, int window, int q_offset,
    int apply_qnorm, float sm_scale, void* stream)
{
    if (!q_raw || !k_cache || !v_cache || !out) return 1;
    if (B <= 0 || HKV <= 0 || S_q <= 0 || S_k <= 0) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(q_raw);
    const __nv_fp8_e4m3* k = reinterpret_cast<const __nv_fp8_e4m3*>(k_cache);
    const __nv_fp8_e4m3* v = reinterpret_cast<const __nv_fp8_e4m3*>(v_cache);
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(gate);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
    if (S_q >= 8) {
        muse_gqa16_prefill_tc_fp8_swa_q8<<<dim3(B * HKV, (S_q + 7) >> 3), 256, 0, st>>>(
            q, k, v, g, o, B, HKV, S_q, S_k, window, q_offset, apply_qnorm, sm_scale);
    } else {
        muse_gqa16_prefill_tc_fp8_swa<<<dim3(B * HKV, S_q), 128, 0, st>>>(
            q, k, v, g, o, B, HKV, S_q, S_k, window, q_offset, apply_qnorm, sm_scale);
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_down_sandwich_qkvg(
    const void* down_raw,
    const void* svh_down,
    const void* w_post_ffn,
    void* residual,
    const void* w_next_in,
    const void* suh_q,
    const void* suh_k,
    const void* suh_v,
    const void* suh_g,
    void* q_in,
    void* k_in,
    void* v_in,
    void* g_in,
    int M, int H,
    float eps_post, float eps_pre,
    void* stream)
{
    if (!residual) return 1;
    if (down_raw && (!svh_down || !w_post_ffn)) return 1;
    if (q_in && (!w_next_in || !suh_q || !suh_k || !suh_v || !suh_g || !k_in || !v_in || !g_in)) return 1;
    if (!down_raw && !q_in) return 1;
    if (M <= 0 || H <= 0) return 2;
    const size_t smem_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    if (smem_bytes > 48 * 1024) return 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    exl3_down_sandwich_qkvg_pre_had128_megakernel<<<M, 512, smem_bytes, st>>>(
        reinterpret_cast<const half*>(down_raw),
        reinterpret_cast<const half*>(svh_down),
        reinterpret_cast<const __nv_bfloat16*>(w_post_ffn),
        reinterpret_cast<__nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(w_next_in),
        reinterpret_cast<const half*>(suh_q),
        reinterpret_cast<const half*>(suh_k),
        reinterpret_cast<const half*>(suh_v),
        reinterpret_cast<const half*>(suh_g),
        reinterpret_cast<half*>(q_in),
        reinterpret_cast<half*>(k_in),
        reinterpret_cast<half*>(v_in),
        reinterpret_cast<half*>(g_in),
        M, H, eps_post, eps_pre);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_exl3_sigmoid_gate_pre_had128(
    const void* attended,
    const void* gate,
    const void* suh_o,
    void* o_in,
    int M, int D,
    void* stream)
{
    if (!attended || !gate || !suh_o || !o_in) return 1;
    if (M <= 0 || D <= 0) return 2;
    const int nblks = (D + 127) >> 7;
    const int total_warps = M * nblks;
    const int grid = (total_warps + 3) >> 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    exl3_sigmoid_gate_pre_had128<<<grid, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(attended),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const half*>(suh_o),
        reinterpret_cast<half*>(o_in),
        M, D);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}
