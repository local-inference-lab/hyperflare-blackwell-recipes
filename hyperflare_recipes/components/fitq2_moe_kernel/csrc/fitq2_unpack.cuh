// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fitq2_types.cuh"

namespace fitq2 {

// Shift two MSB-first 32-bit words left by `shift` bits (0 <= shift < 32), taking top 32 bits.
FITQ2_HD uint32_t funnel_left_32(uint32_t hi, uint32_t lo, int shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, static_cast<uint32_t>(shift));
#else
    if (shift == 0) {
        return hi;
    }
    return (hi << shift) | (lo >> (32 - shift));
#endif
}

// Extract `count` (1 <= count <= 32) MSB-first bits starting at linear `bit_pos` from `w[0..wc-1]`.
// Returns the bits right-aligned in the low `count` bits of the result.
FITQ2_HD uint32_t extract_linear_bits_msb(
    const uint32_t* w,
    int wc,
    int bit_pos,
    int count
) {
    const int wi = bit_pos >> 5;
    const int sh = bit_pos & 31;
    const uint32_t w0 = w[wi];
    const uint32_t w1 = (sh != 0 && (wi + 1) < wc) ? w[wi + 1] : 0u;
    const uint32_t aligned = funnel_left_32(w0, w1, sh);
    return (count == 32) ? aligned : (aligned >> (32 - count));
}

// Extract the L-bit (L in {24, 32}) MSB-first circular ring state for step `t` in a ring
// of `n_steps` steps (`B = n_steps * kS_c` total coarse bits, `wc = ceil(B / 32)`).
template <int L, int KsC>
FITQ2_HD uint32_t extract_ring_state(
    const uint32_t* w_c,
    int n_steps,
    int wc,
    int t
) {
    const int B = n_steps * KsC;
    const int end_bit = (t + 1) * KsC;
    int start_bit = end_bit - L;
    if (start_bit < 0) {
        start_bit += B;
    }
    if (start_bit + L <= B) {
        return extract_linear_bits_msb(w_c, wc, start_bit, L);
    }
    const int n_hi = B - start_bit;
    const int n_lo = L - n_hi;
    const uint32_t hi = extract_linear_bits_msb(w_c, wc, start_bit, n_hi);
    const uint32_t lo = extract_linear_bits_msb(w_c, wc, 0, n_lo);
    return (hi << n_lo) | lo;
}

// Extract the 4-byte packed planar fine word for step `t` (V = 4 codes, FORMAT.md section 3).
template <int FBits>
FITQ2_HD uint32_t extract_planar_fine(const uint32_t* w_f, int t) {
    if constexpr (FBits == 0) {
        return 0u;
    } else if constexpr (FBits == 1) {
        return (w_f[t >> 3] >> (t & 7)) & 0x01010101u;
    } else if constexpr (FBits == 2) {
        return (w_f[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else if constexpr (FBits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        const int base = 3 * g;
        if (s == 0) return w_f[base + 0] & 0x07070707u;
        if (s == 1) return (w_f[base + 0] >> 3) & 0x07070707u;
        if (s == 2) return w_f[base + 1] & 0x07070707u;
        if (s == 3) return (w_f[base + 1] >> 3) & 0x07070707u;
        if (s == 4) return w_f[base + 2] & 0x07070707u;
        if (s == 5) return (w_f[base + 2] >> 3) & 0x07070707u;
        if (s == 6) {
            return ((w_f[base + 0] >> 6) & 0x03030303u) | ((w_f[base + 1] >> 4) & 0x04040404u);
        }
        return ((w_f[base + 1] >> 7) & 0x01010101u) | ((w_f[base + 2] >> 5) & 0x06060606u);
    } else {
        static_assert(FBits == 4, "FITQ 2.0 supports f_bits in {0, 1, 2, 3, 4}");
        return (w_f[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    }
}

// Compute 4-byte packed coarse word `cw` for quad `q` in 0 .. (V/4 - 1).
template <int ModeId>
FITQ2_HD uint32_t hash_to_coarse_u8x4(uint32_t A, uint32_t Bw, int q) {
    if constexpr (ModeId == MODE_Q2) {
        const uint32_t X = (q == 0) ? A : Bw;
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (ModeId == MODE_Q3) {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
    } else if constexpr (ModeId == MODE_Q4) {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
    } else if constexpr (ModeId == MODE_U4_V8) {
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (ModeId == MODE_V16_TERN) {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * q)) & 0x03030303u;
    } else {
        static_assert(ModeId == MODE_V16_LIN, "Unsupported FITQ 2.0 mode id");
        return (A >> (2 * q)) & 0x03030303u;
    }
}

// Decode a single step `t` into `V/4` packed `uint32_t` words (4 unsigned uint8 values each).
// Works for both full 256-value tiles and short packedrow rings.
template <int CodeId>
FITQ2_HD void decode_step_u8x4(
    const uint32_t* ring_words,
    int n_steps,
    int wc,
    int t,
    uint32_t* out_u8x4
) {
    using T = Fitq2CodeTraits<CodeId>;
    if constexpr (CodeId == CODE_PLAIN8) {
        out_u8x4[0] = ring_words[t];
    } else {
        const uint32_t st = extract_ring_state<T::kL, T::kKsC>(ring_words, n_steps, wc, t);
        const int ph = t & 3;
        const uint32_t A = st * fitq2_k0(ph);
        const uint32_t Bw = st * fitq2_k1(ph);
        constexpr int kQuads = T::kV / 4;
        if constexpr (T::kFBits == 0) {
            FITQ2_UNROLL
            for (int q = 0; q < kQuads; ++q) {
                out_u8x4[q] = hash_to_coarse_u8x4<T::kModeId>(A, Bw, q);
            }
        } else {
            static_assert(kQuads == 1, "Vernier fine combination only applies to V=4 codes");
            const uint32_t cw = hash_to_coarse_u8x4<T::kModeId>(A, Bw, 0);
            const uint32_t fw = extract_planar_fine<T::kFBits>(ring_words + wc, t);
            // Max lane value across all 15 codes is 240 <= 255, so packed uint32 multiply-add
            // has zero carry between adjacent byte lanes.
            out_u8x4[0] = static_cast<uint32_t>(T::kSc) * cw + static_cast<uint32_t>(T::kDelta) * fw;
        }
    }
}

// Fast-path single-step V=4 combiner with compile-time phase (0..3).
template <int CodeId, int Phase, bool SignedXor80>
FITQ2_HD uint32_t decode_state_v4(uint32_t st, uint32_t fw) {
    using T = Fitq2CodeTraits<CodeId>;
    const uint32_t A = st * fitq2_k0(Phase);
    uint32_t Bw = 0u;
    if constexpr (T::kModeId == MODE_Q3 || T::kModeId == MODE_Q4) {
        Bw = st * fitq2_k1(Phase);
    }
    uint32_t v = hash_to_coarse_u8x4<T::kModeId>(A, Bw, 0);
    if constexpr (T::kFBits > 0) {
        v = static_cast<uint32_t>(T::kSc) * v + static_cast<uint32_t>(T::kDelta) * fw;
    }
    if constexpr (SignedXor80 && T::kNeedsXor80) {
        v ^= 0x80808080u;
    }
    return v;
}

// Decode one 16-element row `row` (0..15) of a 16x16 tile into 4 packed uint32 words.
// If `SignedXor80` is true, applies `^ 0x80808080u` for codes whose max(q) > 127 (fq5, fq5p5, fq6, plain8)
// so every output byte is a valid signed int8 for __dp4a / mma.s8.
template <int CodeId, bool SignedXor80 = true>
FITQ2_HD void decode_tile_row_x4(
    const uint32_t* tile_words,
    int row,
    uint32_t out_x4[4]
) {
    using T = Fitq2CodeTraits<CodeId>;
    if constexpr (CodeId == CODE_PLAIN8) {
        FITQ2_UNROLL
        for (int i = 0; i < 4; ++i) {
            uint32_t v = tile_words[4 * row + i];
            if constexpr (SignedXor80) {
                v ^= 0x80808080u;
            }
            out_x4[i] = v;
        }
    } else if constexpr (T::kV == 4 && T::kL == 32 && T::kKsC == 8) {
        // Branchless fast path for fq2, fq3 (40%), fq4, fq5, fq6: 2 coarse word loads + 3 funnel shifts.
        const uint32_t w_prev = tile_words[(row + 15) & 15];
        const uint32_t w_curr = tile_words[row];
        const uint32_t st0 = funnel_left_32(w_prev, w_curr, 8);
        const uint32_t st1 = funnel_left_32(w_prev, w_curr, 16);
        const uint32_t st2 = funnel_left_32(w_prev, w_curr, 24);
        const uint32_t st3 = w_curr;
        uint32_t fw0 = 0u, fw1 = 0u, fw2 = 0u, fw3 = 0u;
        if constexpr (T::kFBits == 1) {
            const uint32_t wf = tile_words[16 + (row >> 1)] >> ((row & 1) << 2);
            fw0 = wf & 0x01010101u;
            fw1 = (wf >> 1) & 0x01010101u;
            fw2 = (wf >> 2) & 0x01010101u;
            fw3 = (wf >> 3) & 0x01010101u;
        } else if constexpr (T::kFBits == 2) {
            const uint32_t wf = tile_words[16 + row];
            fw0 = wf & 0x03030303u;
            fw1 = (wf >> 2) & 0x03030303u;
            fw2 = (wf >> 4) & 0x03030303u;
            fw3 = (wf >> 6) & 0x03030303u;
        } else if constexpr (T::kFBits == 3) {
            const uint32_t* wf = tile_words + 16 + 3 * (row >> 1);
            const uint32_t f0 = wf[0];
            const uint32_t f1 = wf[1];
            const uint32_t f2 = wf[2];
            if ((row & 1) == 0) {
                fw0 = f0 & 0x07070707u;
                fw1 = (f0 >> 3) & 0x07070707u;
                fw2 = f1 & 0x07070707u;
                fw3 = (f1 >> 3) & 0x07070707u;
            } else {
                fw0 = f2 & 0x07070707u;
                fw1 = (f2 >> 3) & 0x07070707u;
                fw2 = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
                fw3 = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
            }
        } else if constexpr (T::kFBits == 4) {
            const uint32_t f0 = tile_words[16 + 2 * row];
            const uint32_t f1 = tile_words[16 + 2 * row + 1];
            fw0 = f0 & 0x0F0F0F0Fu;
            fw1 = (f0 >> 4) & 0x0F0F0F0Fu;
            fw2 = f1 & 0x0F0F0F0Fu;
            fw3 = (f1 >> 4) & 0x0F0F0F0Fu;
        }
        out_x4[0] = decode_state_v4<CodeId, 0, SignedXor80>(st0, fw0);
        out_x4[1] = decode_state_v4<CodeId, 1, SignedXor80>(st1, fw1);
        out_x4[2] = decode_state_v4<CodeId, 2, SignedXor80>(st2, fw2);
        out_x4[3] = decode_state_v4<CodeId, 3, SignedXor80>(st3, fw3);
    } else if constexpr (T::kV == 4 && T::kL == 24 && T::kKsC == 6) {
        // Branchless fast path for fq3p5 (29%) and fq5p5: 3 coarse word loads -> 42-bit aligned window.
        const int b0 = (row == 0) ? 366 : (24 * row - 18);
        const int wi = b0 >> 5;
        const int sh = b0 & 31;
        const int wi1 = (wi == 11) ? 0 : (wi + 1);
        const int wi2 = (wi >= 10) ? (wi - 10) : (wi + 2);
        const uint32_t w0 = tile_words[wi];
        const uint32_t w1 = tile_words[wi1];
        const uint32_t w2 = tile_words[wi2];
        const uint32_t v0 = funnel_left_32(w0, w1, sh);
        const uint32_t v1 = funnel_left_32(w1, w2, sh);
        const uint32_t st0 = v0 >> 8;
        const uint32_t st1 = (v0 >> 2) & 0x00FFFFFFu;
        const uint32_t st2 = funnel_left_32(v0, v1, 12) >> 8;
        const uint32_t st3 = funnel_left_32(v0, v1, 18) >> 8;
        uint32_t fw0 = 0u, fw1 = 0u, fw2 = 0u, fw3 = 0u;
        if constexpr (T::kFBits == 2) {
            const uint32_t wf = tile_words[12 + row];
            fw0 = wf & 0x03030303u;
            fw1 = (wf >> 2) & 0x03030303u;
            fw2 = (wf >> 4) & 0x03030303u;
            fw3 = (wf >> 6) & 0x03030303u;
        } else if constexpr (T::kFBits == 4) {
            const uint32_t f0 = tile_words[12 + 2 * row];
            const uint32_t f1 = tile_words[12 + 2 * row + 1];
            fw0 = f0 & 0x0F0F0F0Fu;
            fw1 = (f0 >> 4) & 0x0F0F0F0Fu;
            fw2 = f1 & 0x0F0F0F0Fu;
            fw3 = (f1 >> 4) & 0x0F0F0F0Fu;
        }
        out_x4[0] = decode_state_v4<CodeId, 0, SignedXor80>(st0, fw0);
        out_x4[1] = decode_state_v4<CodeId, 1, SignedXor80>(st1, fw1);
        out_x4[2] = decode_state_v4<CodeId, 2, SignedXor80>(st2, fw2);
        out_x4[3] = decode_state_v4<CodeId, 3, SignedXor80>(st3, fw3);
    } else if constexpr (T::kV == 4 && T::kL == 32 && T::kKsC == 10) {
        // Branchless fast path for fq2p5 (16%) and fq4p5: 3 coarse word loads -> 62-bit aligned window.
        const int b0 = (row == 0) ? 618 : (40 * row - 22);
        const int wi = b0 >> 5;
        const int sh = b0 & 31;
        const int wi1 = (wi == 19) ? 0 : (wi + 1);
        const int wi2 = (wi >= 18) ? (wi - 18) : (wi + 2);
        const uint32_t w0 = tile_words[wi];
        const uint32_t w1 = tile_words[wi1];
        const uint32_t w2 = tile_words[wi2];
        const uint32_t v0 = funnel_left_32(w0, w1, sh);
        const uint32_t v1 = funnel_left_32(w1, w2, sh);
        const uint32_t st0 = v0;
        const uint32_t st1 = funnel_left_32(v0, v1, 10);
        const uint32_t st2 = funnel_left_32(v0, v1, 20);
        const uint32_t st3 = funnel_left_32(v0, v1, 30);
        uint32_t fw0 = 0u, fw1 = 0u, fw2 = 0u, fw3 = 0u;
        if constexpr (T::kFBits == 2) {
            const uint32_t wf = tile_words[20 + row];
            fw0 = wf & 0x03030303u;
            fw1 = (wf >> 2) & 0x03030303u;
            fw2 = (wf >> 4) & 0x03030303u;
            fw3 = (wf >> 6) & 0x03030303u;
        }
        out_x4[0] = decode_state_v4<CodeId, 0, SignedXor80>(st0, fw0);
        out_x4[1] = decode_state_v4<CodeId, 1, SignedXor80>(st1, fw1);
        out_x4[2] = decode_state_v4<CodeId, 2, SignedXor80>(st2, fw2);
        out_x4[3] = decode_state_v4<CodeId, 3, SignedXor80>(st3, fw3);
    } else if constexpr (T::kV == 4) {
        const int t0 = 4 * row;
        FITQ2_UNROLL
        for (int i = 0; i < 4; ++i) {
            uint32_t v = 0u;
            decode_step_u8x4<CodeId>(tile_words, T::kNSteps, T::kWc, t0 + i, &v);
            if constexpr (SignedXor80 && T::kNeedsXor80) {
                v ^= 0x80808080u;
            }
            out_x4[i] = v;
        }
    } else if constexpr (T::kV == 8) {
        const int t0 = 2 * row;
        uint32_t tmp0[2];
        uint32_t tmp1[2];
        decode_step_u8x4<CodeId>(tile_words, T::kNSteps, T::kWc, t0 + 0, tmp0);
        decode_step_u8x4<CodeId>(tile_words, T::kNSteps, T::kWc, t0 + 1, tmp1);
        out_x4[0] = tmp0[0];
        out_x4[1] = tmp0[1];
        out_x4[2] = tmp1[0];
        out_x4[3] = tmp1[1];
    } else {
        static_assert(T::kV == 16, "Unsupported V");
        decode_step_u8x4<CodeId>(tile_words, T::kNSteps, T::kWc, row, out_x4);
    }
}

// Runtime-dispatched full 16x16 tile decoder (writes 256 unsigned uint8 values, row-major).
FITQ2_HD void decode_ring_u8_dispatch(
    uint8_t code_id,
    const uint32_t* ring_words,
    int ring_vals,
    uint8_t* out_q
) {
    auto run_code = [&]<int C>() {
        using T = Fitq2CodeTraits<C>;
        if constexpr (C == CODE_PLAIN8) {
            const int n_words = ring_vals / 4;
            for (int i = 0; i < n_words; ++i) {
                const uint32_t w = ring_words[i];
                out_q[4 * i + 0] = static_cast<uint8_t>(w & 0xFFu);
                out_q[4 * i + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
                out_q[4 * i + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
                out_q[4 * i + 3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
            }
        } else {
            const int n_steps = ring_vals / T::kV;
            const int wc = (n_steps * T::kKsC + 31) / 32;
            constexpr int kQuads = T::kV / 4;
            for (int t = 0; t < n_steps; ++t) {
                uint32_t quads[kQuads];
                decode_step_u8x4<C>(ring_words, n_steps, wc, t, quads);
                for (int q = 0; q < kQuads; ++q) {
                    const uint32_t w = quads[q];
                    const int base = t * T::kV + 4 * q;
                    out_q[base + 0] = static_cast<uint8_t>(w & 0xFFu);
                    out_q[base + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
                    out_q[base + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
                    out_q[base + 3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
                }
            }
        }
    };

    switch (code_id) {
        case CODE_FQ0P5:  run_code.template operator()<CODE_FQ0P5>();  break;
        case CODE_FQ0P75: run_code.template operator()<CODE_FQ0P75>(); break;
        case CODE_FQ1:    run_code.template operator()<CODE_FQ1>();    break;
        case CODE_FQ1P25: run_code.template operator()<CODE_FQ1P25>(); break;
        case CODE_FQ1P5:  run_code.template operator()<CODE_FQ1P5>();  break;
        case CODE_FQ1P75: run_code.template operator()<CODE_FQ1P75>(); break;
        case CODE_FQ2:    run_code.template operator()<CODE_FQ2>();    break;
        case CODE_FQ2P5:  run_code.template operator()<CODE_FQ2P5>();  break;
        case CODE_FQ3:    run_code.template operator()<CODE_FQ3>();    break;
        case CODE_FQ3P5:  run_code.template operator()<CODE_FQ3P5>();  break;
        case CODE_FQ4:    run_code.template operator()<CODE_FQ4>();    break;
        case CODE_FQ4P5:  run_code.template operator()<CODE_FQ4P5>();  break;
        case CODE_FQ5:    run_code.template operator()<CODE_FQ5>();    break;
        case CODE_FQ5P5:  run_code.template operator()<CODE_FQ5P5>();  break;
        case CODE_FQ6:    run_code.template operator()<CODE_FQ6>();    break;
        case CODE_PLAIN8: run_code.template operator()<CODE_PLAIN8>(); break;
        default: break;
    }
}

// LSB-first sign lookup: bit 1 means multiply by -1.0f (FORMAT.md section 1.3).
FITQ2_HD float sign_bit_mult(const uint32_t* sign_words, int idx) {
    const uint32_t bit = (sign_words[idx >> 5] >> (idx & 31)) & 1u;
    return bit ? -1.0f : 1.0f;
}

#if defined(__CUDACC__)
// Overflow-free SiLU in FP32.
FITQ2_DEV float silu_f32(float g) {
    if (g >= 0.0f) {
        return g / (1.0f + expf(-g));
    }
    const float eg = expf(g);
    return (g * eg) / (1.0f + eg);
}
// Signed int8 x int8 4-way dot product accumulate.
FITQ2_DEV int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t out;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

// Asynchronous 16-byte global -> shared copies (SM80+ / SM121a).
FITQ2_DEV void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

FITQ2_DEV void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

FITQ2_DEV void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
FITQ2_DEV void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Exact 7-stage normalized Sylvester FWHT-128 in shared memory (128 threads, 1 element/thread).
// Uses 5 warp-shuffle stages + 2 cross-warp SMEM stages, normalized by 1/sqrt(128).
FITQ2_DEV float fwht128_block(float v, float smem[128], int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        v = (lane & stride) ? (other - v) : (v + other);
    }
    smem[tid] = v;
    __syncthreads();
    {
        const float other = smem[tid ^ 32];
        v = (warp & 1) ? (other - v) : (v + other);
    }
    __syncthreads();
    smem[tid] = v;
    __syncthreads();
    {
        const float other = smem[tid ^ 64];
        v = (warp & 2) ? (other - v) : (v + other);
    }
    __syncthreads();
    constexpr float kInvSqrt128 = 0.08838834764831844f;  // 1.0 / sqrt(128.0)
    return v * kInvSqrt128;
}

// Block-128 normative FITQ 2.0 A8 quantization (128 threads, 1 element/thread).
// Writes a_i8[0..127], returns (scale, sum_a) via thread 0 (or broadcast to all threads).
FITQ2_DEV void quantize_a8_block128_cta(
    float x_val,
    int tid,
    float smem_red[4],
    int8_t* out_i8,
    float& out_scale,
    float& out_sum_a
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 1. Block amax (FP32)
    float wmax = fabsf(x_val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
    }
    if (lane == 0) {
        smem_red[warp] = wmax;
    }
    __syncthreads();
    float amax = fmaxf(fmaxf(smem_red[0], smem_red[1]), fmaxf(smem_red[2], smem_red[3]));
    // Barrier after the amax read so no warp overwrites smem_red[warp] with wsum while
    // other warps are still reading the amax partials.
    __syncthreads();
    if (amax < 1e-8f) {
        amax = 1e-8f;
    }
    const float s_inv = 127.0f / amax;
    out_scale = amax / 127.0f;

    // 2. Round ties-to-even (__float2int_rn) and clamp to [-127, 127]
    int qi = __float2int_rn(x_val * s_inv);
    if (qi < -127) qi = -127;
    if (qi > 127) qi = 127;
    out_i8[tid] = static_cast<int8_t>(qi);

    // 3. Block sum_a (exact int32 reduction -> float)
    int wsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    }
    if (lane == 0) {
        smem_red[warp] = static_cast<float>(wsum);
    }
    __syncthreads();
    out_sum_a = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
    // Barrier after the sum read so looped callers cannot race on the next iteration's
    // smem_red writes (and so smem_red can safely alias other epilogue scratch).
    __syncthreads();
}
#endif

}  // namespace fitq2
