// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "fitq2_types.cuh"

namespace fitq2 {

void launch_fitq2_fwht_act(
    const void* x_bf16,
    const uint32_t* sign_words,
    int M,
    int K,
    int rot_in_log2,
    bool emit_a16,
    int8_t* a_i8,
    float* a_scale,
    float* a_cterm,
    float* x_rot_f32,
    float* scratch_block_cterm,
    cudaStream_t stream
);

void launch_fitq2_unpack_tile_test(
    const uint32_t* words,
    uint8_t code_id,
    uint8_t* out_u8,
    cudaStream_t stream
);

void launch_fitq2_bucket_routes(
    const int32_t* topk_ids,
    const float* topk_weights,
    uint8_t* scratch_base,
    const Fitq2ScratchLayout& layout,
    int M,
    int num_experts,
    int top_k,
    int bm,
    cudaStream_t stream
);

void launch_fitq2_reduce_slots_bf16(
    const int32_t* topk_ids,
    const void* slot_out_bf16,
    int M,
    int H,
    int num_experts,
    int top_k,
    void* output_bf16,
    cudaStream_t stream
);

void launch_fitq2_decode(
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* stream_slab,
    const float* s_row_slab,
    const uint32_t* signs_slab,
    const Fitq2MatrixDesc* descs,
    const int8_t* act_i8,
    const float* act_scale,
    const float* act_cterm,
    const float* act_f32,
    uint8_t* scratch_base,
    const Fitq2ScratchLayout& layout,
    void* output_bf16,
    int M,
    int H,
    int I_local,
    int num_experts,
    int top_k,
    float swiglu_limit,
    float routed_scaling_factor,
    bool use_a16,
    cudaStream_t stream
);

void launch_fitq2_prefill(
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* stream_slab,
    const float* s_row_slab,
    const uint32_t* signs_slab,
    const Fitq2MatrixDesc* descs,
    const int8_t* act_i8,
    const float* act_scale,
    const float* act_cterm,
    uint8_t* scratch_base,
    const Fitq2ScratchLayout& layout,
    void* output_bf16,
    int M,
    int H,
    int I_local,
    int num_experts,
    int top_k,
    float swiglu_limit,
    float routed_scaling_factor,
    cudaStream_t stream
);

}  // namespace fitq2
