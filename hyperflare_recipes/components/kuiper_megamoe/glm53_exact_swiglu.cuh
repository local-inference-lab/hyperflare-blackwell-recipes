// SPDX-FileCopyrightText: Copyright (c) 2026 chronarion
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: MIT
//
// GLM-5.3 (GlmMoeDsaForCausalLM) SwiGLU activation and ModelOpt NVFP4
// quantization primitives for the SM103/SM100 MegaMoE kernel (sm100_glm53_nvfp4_mega.cuh)
// and router/quantizer kernel (glm53_route_mega.cu).
//
// Numerics contract (exact parity with FlashInfer trtllm_fp4_block_scale_moe / ModelOpt NVFP4):
//   * Input activation X (BF16) quantized per 16-element group using layer-shared calibrated
//     global scale a1_gscale = 1.0f / max_e(input_scale[e]):
//       bmax   = max_{j in 0..15} |x_j|
//       s_byte = e4m3_rn_sat(min(bmax * a1_gscale * (1/6), 448.0f))
//       s_val  = float(s_byte)
//       inv    = (s_val > 0) ? (a1_gscale / s_val) : 0.0f
//       q_j    = e2m1_rn_sat(x_j * inv)
//       => x_j ~= q_j * s_val / a1_gscale
//
//   * GEMM 1 (X @ W13^T) raw tcgen05 NVFP4 block-scaled accumulator S1 = sum (q_x*s_x)*(q_w*s_w):
//     In FlashInfer TrtllmNvfp4Experts (w3_w1 layout: up in [0, I), gate in [I, 2I)):
//       output1_gate_scale[e] = w13_gscale[e] / a1_gscale
//       output1_scale[e]      = a2_gscale[e] * (w13_gscale[e] / a1_gscale)
//       g_real   = S1_gate * output1_gate_scale[e]
//       u_scaled = S1_up   * output1_scale[e]            (= u_real * a2_gscale[e])
//       act_scaled = silu(g_real) * u_scaled             (= silu(g_real) * u_real * a2_gscale[e])
//     (Optional KUIPER_MEGA_BF16_ACT_ROUND rounds silu(g)*u to BF16 before multiplying by a2_gscale.)
//     Because a2_gscale[e] is a calibrated static per-expert scale (NOT dynamic per-row amax),
//     each 16-channel block is quantized to NVFP4 IMMEDIATELY inside the GEMM 1 epilogue:
//       bmax2   = max_{c in 0..15} |act_scaled_c|
//       s2_byte = e4m3_rn_sat(min(bmax2 * (1/6), 448.0f))
//       s2_val  = float(s2_byte)
//       inv2    = (s2_val > 0) ? (1.0f / s2_val) : 0.0f
//       q2_c    = e2m1_rn_sat(act_scaled_c * inv2)
//       => act_real_c ~= (q2_c * s2_val) / a2_gscale[e]
//
//   * GEMM 2 (Act @ W2^T) raw accumulator S2:
//       output2_scale[e] = w2_gscale[e] / a2_gscale[e]
//       down_bf16 = bf16(S2 * output2_scale[e])
//
//   * Combine (FP32 accumulation in slot order, single BF16 rounding):
//       acc = sum_{slot in HBM/Grace} gamma[tok, slot] * float(down_bf16[tok, slot])
//           + rtx_partial_fp32[tok] + float(shared_out_bf16[tok])
//       y[tok] = bf16(acc)
//
// NOTE: Unlike Inkling 2 (exact.cuh), routing weight gamma is NOT applied inside SwiGLU; it is
// applied in FP32 during the final combine, matching FlashInfer trtllm_fp4_block_scale_moe and
// the FP32 routing/SwiGLU accumulation convention.

#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace kuiper_mega {
namespace swiglu {

constexpr float kE4M3Max = 448.0f;
constexpr float kE2M1Max = 6.0f;

// IEEE-754 fl(1/6) exact bit pattern
__device__ __forceinline__ float c_rcp6() {
    return __uint_as_float(0x3E2AAAABu);
}

// ---- Standard GLM-5.3 SwiGLU (silu(g) * u) ------------------------------------------------------------------
// Exact FP32 sigmoid + silu without Inkling softcaps or gamma premultiplication.
__device__ __forceinline__ float sigmoid_f32(float x) {
    // Stable standard FP32 sigmoid matching FlashInfer / PyTorch F.silu
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float silu_f32(float g) {
    return __fmul_rn(g, sigmoid_f32(g));
}

// Computes act_scaled = silu(g_real) * u_scaled directly in FP32, where:
//   g_real   = s1_gate * output1_gate_scale[e]
//   u_scaled = s1_up   * output1_scale[e]        (= u_real * a2_gscale[e])
// When KUIPER_MEGA_BF16_ACT_ROUND is defined and a2_gscale is supplied, performs:
//   act_real = float(bf16(silu(g_real) * u_real)), then act_real * a2_gscale.
__device__ __forceinline__ float swiglu_scaled(float g_real, float u_scaled) {
    return __fmul_rn(silu_f32(g_real), u_scaled);
}

__device__ __forceinline__ float swiglu_bf16_round(float g_real, float u_real) {
    const float p = __fmul_rn(silu_f32(g_real), u_real);
    return __bfloat162float(__float2bfloat16_rn(p));
}

// ---- Ergo non-gated ReLU^2 reference helper (for shared kernel parameterization & docs) ---------------------
__device__ __forceinline__ float relu2_bf16_round(float u_real) {
    const float r = fmaxf(u_real, 0.0f);
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(r, r)));
}

// ---- FP8 E4M3 & FP4 E2M1 hardware conversion intrinsics (SM100/SM103) ---------------------------------------
__device__ __forceinline__ uint32_t e4m3_byte(float v) {
    return static_cast<uint32_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_value(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(h));
}

// Pack two FP32 values (lo -> low nibble [3:0], hi -> high nibble [7:4]) into one E2M1x2 byte.
__device__ __forceinline__ uint32_t e2m1_pair(float lo, float hi) {
    uint32_t r;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(r)
        : "f"(lo), "f"(hi));
    return r;
}

// ModelOpt NVFP4 16-element block scale from block amax and global scale (a_gscale = 1.0f for pre-scaled acts):
//   s_byte = e4m3_rn_sat(min(bmax * a_gscale * fl(1/6), 448.0f))
//   inv    = (s_val > 0.0f) ? (a_gscale / s_val) : 0.0f
struct BlockQuant {
    uint32_t scale_byte;
    float inv_scale;
};

__device__ __forceinline__ BlockQuant modelopt_nvfp4_block_scale(float bmax, float a_gscale) {
    const float raw = fminf(__fmul_rn(__fmul_rn(bmax, a_gscale), c_rcp6()), kE4M3Max);
    const uint32_t sb = e4m3_byte(raw);
    const float sv = e4m3_value(sb);
    const float inv = (sv > 0.0f) ? __fdiv_rn(a_gscale, sv) : 0.0f;
    return {sb, inv};
}

// Exact reciprocal matching FlashInfer cvt_warp_fp16_to_fp4 (quantization_utils.cuh:509-517) so
// decode input quantization in glm53_route_mega.cu is bit-exact with prefill flashinfer.fp4_quantize.
__device__ __forceinline__ float rcp_approx_ftz(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Quantize a full 16-element vector x[0..15] into 8 packed E2M1x2 bytes (w0, w1) + 1 E4M3 scale byte.
// Used by glm53_route_mega.cu when quantizing input activation rows with layer-shared a1_gscale.
__device__ __forceinline__ void quantize_block_modelopt(
    const float (&x)[16],
    float a_gscale,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& scale_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        bmax = fmaxf(bmax, fabsf(x[j]));
    }
    const float rcp_a = rcp_approx_ftz(a_gscale);
    const float raw = fminf(__fmul_rn(a_gscale, __fmul_rn(bmax, rcp_approx_ftz(kE2M1Max))), kE4M3Max);
    const uint32_t sb = e4m3_byte(raw);
    const float sv = e4m3_value(sb);
    const float inv = (sb != 0u) ? rcp_approx_ftz(__fmul_rn(sv, rcp_a)) : 0.0f;
    uint32_t p[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        p[k] = e2m1_pair(__fmul_rn(x[2 * k], inv), __fmul_rn(x[2 * k + 1], inv));
    }
    w0 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24);
    w1 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24);
    scale_byte = sb;
}

}  // namespace swiglu
}  // namespace kuiper_mega
