// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define FITQ2_HD __host__ __device__ __forceinline__
#define FITQ2_DEV __device__ __forceinline__
#define FITQ2_UNROLL _Pragma("unroll")
#else
#define FITQ2_HD inline
#define FITQ2_DEV inline
#define FITQ2_UNROLL
#endif

namespace fitq2 {

enum Fitq2CodeId : uint8_t {
    CODE_FQ0P5 = 0,
    CODE_FQ0P75 = 1,
    CODE_FQ1 = 2,
    CODE_FQ1P25 = 3,
    CODE_FQ1P5 = 4,
    CODE_FQ1P75 = 5,
    CODE_FQ2 = 6,
    CODE_FQ2P5 = 7,
    CODE_FQ3 = 8,
    CODE_FQ3P5 = 9,
    CODE_FQ4 = 10,
    CODE_FQ4P5 = 11,
    CODE_FQ5 = 12,
    CODE_FQ5P5 = 13,
    CODE_FQ6 = 14,
    CODE_PLAIN8 = 15,
    CODE_COUNT = 16,
};

constexpr uint8_t FLAG_SIGNED_XOR80 = 1u << 0;
constexpr uint8_t FLAG_HAS_OUT_SIGNS = 1u << 1;
constexpr uint8_t FLAG_HAS_IN_SIGNS = 1u << 2;

// 32-byte aligned per-(expert, matrix) descriptor matching HYPERFLARE_FITQ2_SPEC.md section 3.
struct alignas(32) Fitq2MatrixDesc {
    uint64_t stream_offset_u32;  // Offset into layer's flat uint32 stream slab
    uint32_t s_row_offset;       // Offset into layer's flat float32 s_row slab
    uint32_t out_signs_offset;   // Offset into layer's flat uint32 signs slab
    uint32_t in_signs_offset;    // Offset into layer's flat uint32 signs slab (0 for shared gate_up)
    float unit;                  // Stored FP32 unit from fitq_manifest.json (1.0f for plain8)
    float centre_eff;            // centre, or (centre - 128.0f) when FLAG_SIGNED_XOR80 is set
    uint8_t code_id;             // 0..14 (fq0p5..fq6), 15 (plain8)
    uint8_t rot_in_log2;         // 0 (none), 4..10 (16..1024)
    uint8_t rot_out_log2;        // 0 (none), 7 (128)
    uint8_t flags;               // FLAG_SIGNED_XOR80 | FLAG_HAS_OUT_SIGNS | FLAG_HAS_IN_SIGNS
};

static_assert(sizeof(Fitq2MatrixDesc) == 32, "Fitq2MatrixDesc must be exactly 32 bytes");
static_assert(alignof(Fitq2MatrixDesc) == 32, "Fitq2MatrixDesc must be 32-byte aligned");

// Frozen FITQ 2.0 32-bit hash multipliers (FORMAT.md section 2).
constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

FITQ2_HD constexpr uint32_t fitq2_k0(int ph) {
    return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u;
}
FITQ2_HD constexpr uint32_t fitq2_k1(int ph) {
    return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u;
}

// Mode IDs matching check_spec_20.py.
constexpr int MODE_Q2 = 1;
constexpr int MODE_Q3 = 2;
constexpr int MODE_Q4 = 3;
constexpr int MODE_U4_V8 = 16;
constexpr int MODE_V16_TERN = 17;
constexpr int MODE_V16_LIN = 19;
constexpr int MODE_PLAIN8 = 255;

template <int CodeId>
struct Fitq2CodeTraits;

#define FITQ2_DEFINE_TRAITS(ID, MODE, VV, LL, KSC, FB, SC, DEL, WW, WC, WF, XOR80, CTR) \
    template <>                                                                          \
    struct Fitq2CodeTraits<ID> {                                                         \
        static constexpr int kCodeId = ID;                                               \
        static constexpr int kModeId = MODE;                                             \
        static constexpr int kV = VV;                                                    \
        static constexpr int kL = LL;                                                    \
        static constexpr int kKsC = KSC;                                                 \
        static constexpr int kFBits = FB;                                                \
        static constexpr int kSc = SC;                                                   \
        static constexpr int kDelta = DEL;                                               \
        static constexpr int kW = WW;                                                    \
        static constexpr int kWc = WC;                                                   \
        static constexpr int kWf = WF;                                                   \
        static constexpr int kNSteps = (VV > 0) ? (256 / VV) : 0;                        \
        static constexpr bool kNeedsXor80 = XOR80;                                       \
        static constexpr float kCentre = CTR;                                            \
    };

// Exact normative table from FORMAT.md section 2.
FITQ2_DEFINE_TRAITS(CODE_FQ0P5,  MODE_V16_LIN,  16, 32,  8, 0, 1, 0,  4,  4,  0, false,   1.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ0P75, MODE_V16_TERN, 16, 32, 12, 0, 1, 0,  6,  6,  0, false,   1.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ1,    MODE_U4_V8,     8, 32,  8, 0, 1, 0,  8,  8,  0, false,   7.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ1P25, MODE_Q2,        8, 32, 10, 0, 1, 0, 10, 10,  0, false,  15.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ1P5,  MODE_Q2,        8, 32, 12, 0, 1, 0, 12, 12,  0, false,  15.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ1P75, MODE_Q2,        4, 32,  7, 0, 1, 0, 14, 14,  0, false,  15.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ2,    MODE_Q3,        4, 32,  8, 0, 1, 0, 16, 16,  0, false,  22.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ2P5,  MODE_Q3,        4, 32, 10, 0, 1, 0, 20, 20,  0, false,  22.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ3,    MODE_Q2,        4, 32,  8, 1, 1, 8, 24, 16,  8, false,  19.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ3P5,  MODE_Q2,        4, 24,  6, 2, 1, 4, 28, 12, 16, false,  21.0f)
FITQ2_DEFINE_TRAITS(CODE_FQ4,    MODE_Q3,        4, 32,  8, 2, 1, 4, 32, 16, 16, false,  28.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ4P5,  MODE_Q3,        4, 32, 10, 2, 1, 4, 36, 20, 16, false,  28.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ5,    MODE_Q3,        4, 32,  8, 3, 4, 7, 40, 16, 24, true,  114.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ5P5,  MODE_Q3,        4, 24,  6, 4, 3, 4, 44, 12, 32, true,   97.5f)
FITQ2_DEFINE_TRAITS(CODE_FQ6,    MODE_Q4,        4, 32,  8, 4, 3, 4, 48, 16, 32, true,  120.0f)
FITQ2_DEFINE_TRAITS(CODE_PLAIN8, MODE_PLAIN8,    4,  0,  0, 0, 1, 0, 64, 64,  0, true,  128.0f)

#undef FITQ2_DEFINE_TRAITS

FITQ2_HD int code_tile_words(uint8_t code_id) {
    static constexpr int kTable[CODE_COUNT] = {
        4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64
    };
    return (code_id < CODE_COUNT) ? kTable[code_id] : 0;
}

FITQ2_HD size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Bucket tile heights: decode groups up to 8 tokens/expert; prefill uses Tensor Core BM=128.
constexpr int DECODE_BM = 8;
constexpr int PREFILL_BM = 128;

FITQ2_HD int decode_split_k(int num_tokens, int hidden_size) {
    const int n_blocks = hidden_size / 128;
    int sk = (num_tokens <= 1) ? 4 : (num_tokens == 2 ? 2 : 1);
    if (sk > n_blocks) {
        sk = n_blocks;
    }
    return (sk < 1) ? 1 : sk;
}

// Caller-owned scratch layout shared by decode and prefill paths (zero steady-state GPU allocs).
struct Fitq2ScratchLayout {
    size_t act_i8_off;
    size_t act_scale_off;
    size_t act_block_cterm_off;
    size_t act_cterm_off;
    size_t act_f32_off;
    size_t mid_i8_off;
    size_t mid_scale_off;
    size_t mid_sum_off;
    size_t mid_f32_off;
    size_t decode_gu_partials_off;
    size_t prefill_counts_off;
    size_t prefill_offsets_off;
    size_t prefill_tile_expert_off;
    size_t prefill_tile_rows_off;
    size_t prefill_tile_slot_start_off;
    size_t prefill_sorted_slots_off;
    size_t prefill_sorted_tokens_off;
    size_t prefill_sorted_weights_off;
    size_t prefill_total_tiles_off;
    size_t prefill_slot_out_off;
    size_t total_bytes;
    int max_prefill_tiles;
    int decode_sk;
};

FITQ2_HD Fitq2ScratchLayout compute_scratch_layout(
    int num_tokens,
    int hidden_size,
    int local_intermediate_size,
    int num_experts,
    int top_k,
    bool include_prefill,
    bool include_a16
) {
    Fitq2ScratchLayout L{};
    const size_t m = static_cast<size_t>(num_tokens);
    const size_t h = static_cast<size_t>(hidden_size);
    const size_t il = static_cast<size_t>(local_intermediate_size);
    const size_t e = static_cast<size_t>(num_experts);
    const size_t slots = m * static_cast<size_t>(top_k);
    const size_t h_blocks = h / 128u;
    const size_t il_blocks = il / 128u;

    size_t off = 0;
    L.act_i8_off = off;
    off = align_up_256(off + m * h * sizeof(int8_t));

    L.act_scale_off = off;
    off = align_up_256(off + m * h_blocks * sizeof(float));

    L.act_block_cterm_off = off;
    off = align_up_256(off + m * h_blocks * sizeof(float));

    L.act_cterm_off = off;
    off = align_up_256(off + m * sizeof(float));

    L.act_f32_off = off;
    if (include_a16) {
        off = align_up_256(off + m * h * sizeof(float));
    }

    L.mid_i8_off = off;
    off = align_up_256(off + slots * il * sizeof(int8_t));

    L.mid_scale_off = off;
    off = align_up_256(off + slots * il_blocks * sizeof(float));

    L.mid_sum_off = off;
    off = align_up_256(off + slots * il_blocks * sizeof(float));

    L.mid_f32_off = off;
    if (include_a16) {
        off = align_up_256(off + slots * il * sizeof(float));
    }

    const int sk = (!include_prefill && !include_a16) ? decode_split_k(num_tokens, hidden_size) : 1;
    L.decode_sk = sk;
    L.decode_gu_partials_off = off;
    if (!include_prefill && !include_a16 && sk > 1) {
        off = align_up_256(off + slots * static_cast<size_t>(sk) * (2u * il) * sizeof(float));
    }

    const size_t bm = static_cast<size_t>(include_prefill ? PREFILL_BM : DECODE_BM);
    const size_t tile_bound = (slots + bm - 1u) / bm + e;
    const size_t mt = (slots < tile_bound) ? slots : tile_bound;
    L.max_prefill_tiles = static_cast<int>(mt);

    // Expert-grouping bucket metadata + BF16 slot_out shared by grouped decode and prefill.
    L.prefill_counts_off = off;
    off = align_up_256(off + e * sizeof(int32_t));

    L.prefill_offsets_off = off;
    off = align_up_256(off + (e + 1u) * sizeof(int32_t));

    L.prefill_tile_expert_off = off;
    off = align_up_256(off + mt * sizeof(int32_t));

    L.prefill_tile_rows_off = off;
    off = align_up_256(off + mt * sizeof(int32_t));

    L.prefill_tile_slot_start_off = off;
    off = align_up_256(off + mt * sizeof(int32_t));

    L.prefill_sorted_slots_off = off;
    off = align_up_256(off + slots * sizeof(int32_t));

    L.prefill_sorted_tokens_off = off;
    off = align_up_256(off + slots * sizeof(int32_t));

    L.prefill_sorted_weights_off = off;
    off = align_up_256(off + slots * sizeof(float));

    L.prefill_total_tiles_off = off;
    off = align_up_256(off + sizeof(int32_t));

    // Slot-major BF16 output buffer [M * top_k, H] (reused as FP32 gu_out [M * top_k, 2 * I_local] in prefill).
    L.prefill_slot_out_off = off;
    const size_t slot_out_bf16_bytes = slots * h * sizeof(uint16_t);
    const size_t prefill_gu_f32_bytes = include_prefill ? (slots * (2u * il) * sizeof(float)) : 0u;
    off = align_up_256(off + (slot_out_bf16_bytes > prefill_gu_f32_bytes ? slot_out_bf16_bytes : prefill_gu_f32_bytes));

    L.total_bytes = off;
    return L;
}

}  // namespace fitq2
