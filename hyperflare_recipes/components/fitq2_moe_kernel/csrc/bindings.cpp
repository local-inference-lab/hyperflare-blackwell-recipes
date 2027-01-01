// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <torch/library.h>

#include "fitq2_types.cuh"
#include "kernels_decl.cuh"

namespace fitq2 {

void fitq2_moe_forward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& stream_slab,
    const torch::Tensor& s_row_slab,
    const torch::Tensor& signs_slab,
    const torch::Tensor& gate_up_in_signs,
    const torch::Tensor& descs,
    torch::Tensor& scratch,
    torch::Tensor& output,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t num_experts,
    int64_t gate_up_rot_in_log2,
    double swiglu_limit,
    double routed_scaling_factor,
    bool use_a16_decode,
    int64_t prefill_threshold
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "x must be contiguous CUDA BF16 [M, H]");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == hidden_size,
                "x shape must be [M, hidden_size]");
    const int M = static_cast<int>(x.size(0));
    if (M == 0) {
        return;
    }
    TORCH_CHECK(hidden_size > 0 && local_intermediate_size > 0 && num_experts > 0,
                "hidden_size, local_intermediate_size, and num_experts must be positive");
    TORCH_CHECK(hidden_size % 128 == 0 && local_intermediate_size % 128 == 0,
                "hidden_size and local_intermediate_size must be multiples of 128");
    TORCH_CHECK(gate_up_rot_in_log2 >= 0 && gate_up_rot_in_log2 <= 10,
                "gate_up_rot_in_log2 must be in [0, 10]");
    if (gate_up_rot_in_log2 > 0) {
        const int64_t rot_size = int64_t{1} << gate_up_rot_in_log2;
        const int64_t blk_size = (rot_size > 128) ? rot_size : 128;
        TORCH_CHECK(hidden_size % blk_size == 0,
                    "hidden_size must be divisible by max(128, 1 << gate_up_rot_in_log2)");
    }
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == x.device() && topk_ids.is_contiguous() && topk_ids.scalar_type() == torch::kInt32,
                "topk_ids must be contiguous CUDA int32 [M, top_k]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == x.device() && topk_weights.is_contiguous() && topk_weights.scalar_type() == torch::kFloat32,
                "topk_weights must be contiguous CUDA float32 [M, top_k]");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M && topk_weights.sizes() == topk_ids.sizes(),
                "topk_ids and topk_weights must have shape [M, top_k]");
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(top_k > 0, "top_k must be positive");

    TORCH_CHECK(output.is_cuda() && output.device() == x.device() && output.is_contiguous() && output.scalar_type() == torch::kBFloat16,
                "output must be contiguous CUDA BF16 [M, H]");
    TORCH_CHECK(output.sizes() == x.sizes(), "output shape must match x");
    TORCH_CHECK(stream_slab.is_cuda() && stream_slab.device() == x.device() && stream_slab.is_contiguous() && stream_slab.element_size() == 4,
                "stream_slab must be contiguous CUDA 32-bit slab");
    TORCH_CHECK(s_row_slab.is_cuda() && s_row_slab.device() == x.device() && s_row_slab.is_contiguous() && s_row_slab.scalar_type() == torch::kFloat32,
                "s_row_slab must be contiguous CUDA float32 slab");
    TORCH_CHECK(signs_slab.is_cuda() && signs_slab.device() == x.device() && signs_slab.is_contiguous() && signs_slab.element_size() == 4,
                "signs_slab must be contiguous CUDA 32-bit slab");
    TORCH_CHECK(descs.is_cuda() && descs.device() == x.device() && descs.is_contiguous() && descs.nbytes() >= num_experts * 2 * sizeof(Fitq2MatrixDesc),
                "descs must be contiguous CUDA buffer holding 2*num_experts Fitq2MatrixDesc entries");
    TORCH_CHECK(scratch.is_cuda() && scratch.device() == x.device() && scratch.is_contiguous() && scratch.scalar_type() == torch::kUInt8,
                "scratch must be contiguous CUDA uint8 buffer");

    const bool run_prefill = (M > static_cast<int>(prefill_threshold));
    const bool run_a16 = (!run_prefill) && use_a16_decode;

    const Fitq2ScratchLayout layout = compute_scratch_layout(
        M,
        static_cast<int>(hidden_size),
        static_cast<int>(local_intermediate_size),
        static_cast<int>(num_experts),
        top_k,
        run_prefill,
        run_a16
    );
    TORCH_CHECK(static_cast<size_t>(scratch.numel()) >= layout.total_bytes,
                "scratch buffer too small: need ", layout.total_bytes, " bytes, got ", scratch.numel());

    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    uint8_t* scratch_base = scratch.data_ptr<uint8_t>();
    int8_t* act_i8 = reinterpret_cast<int8_t*>(scratch_base + layout.act_i8_off);
    float* act_scale = reinterpret_cast<float*>(scratch_base + layout.act_scale_off);
    float* act_block_cterm = reinterpret_cast<float*>(scratch_base + layout.act_block_cterm_off);
    float* act_cterm = reinterpret_cast<float*>(scratch_base + layout.act_cterm_off);
    float* act_f32 = run_a16 ? reinterpret_cast<float*>(scratch_base + layout.act_f32_off) : nullptr;

    const uint32_t* stream_ptr = reinterpret_cast<const uint32_t*>(stream_slab.data_ptr());
    const float* s_row_ptr = s_row_slab.data_ptr<float>();
    const uint32_t* signs_ptr = reinterpret_cast<const uint32_t*>(signs_slab.data_ptr());
    const Fitq2MatrixDesc* desc_ptr = reinterpret_cast<const Fitq2MatrixDesc*>(descs.data_ptr());

    const uint32_t* shared_in_signs = nullptr;
    if (gate_up_rot_in_log2 > 0 && gate_up_in_signs.numel() > 0) {
        TORCH_CHECK(gate_up_in_signs.is_cuda() && gate_up_in_signs.device() == x.device()
                        && gate_up_in_signs.is_contiguous() && gate_up_in_signs.element_size() == 4,
                    "gate_up_in_signs must be contiguous CUDA 32-bit tensor on the same device as x");
        TORCH_CHECK(static_cast<int64_t>(gate_up_in_signs.numel()) == hidden_size / 32,
                    "gate_up_in_signs length must equal hidden_size/32");
        shared_in_signs = reinterpret_cast<const uint32_t*>(gate_up_in_signs.data_ptr());
    }

    // Stage 0: Layer-shared input sign + FWHT + block-128 A8 (or A16) prep.
    launch_fitq2_fwht_act(
        x.data_ptr(),
        shared_in_signs,
        M,
        static_cast<int>(hidden_size),
        static_cast<int>(gate_up_rot_in_log2),
        run_a16,
        act_i8,
        act_scale,
        act_cterm,
        act_f32,
        act_block_cterm,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (run_prefill) {
        launch_fitq2_prefill(
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            stream_ptr,
            s_row_ptr,
            signs_ptr,
            desc_ptr,
            act_i8,
            act_scale,
            act_cterm,
            scratch_base,
            layout,
            output.data_ptr(),
            M,
            static_cast<int>(hidden_size),
            static_cast<int>(local_intermediate_size),
            static_cast<int>(num_experts),
            top_k,
            static_cast<float>(swiglu_limit),
            static_cast<float>(routed_scaling_factor),
            stream
        );
    } else {
        launch_fitq2_decode(
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            stream_ptr,
            s_row_ptr,
            signs_ptr,
            desc_ptr,
            act_i8,
            act_scale,
            act_cterm,
            act_f32,
            scratch_base,
            layout,
            output.data_ptr(),
            M,
            static_cast<int>(hidden_size),
            static_cast<int>(local_intermediate_size),
            static_cast<int>(num_experts),
            top_k,
            static_cast<float>(swiglu_limit),
            static_cast<float>(routed_scaling_factor),
            run_a16,
            stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_unpack_tile_cuda(
    const torch::Tensor& stream_words,
    int64_t code_id,
    torch::Tensor& out_u8
) {
    TORCH_CHECK(stream_words.is_cuda() && stream_words.is_contiguous() && stream_words.element_size() == 4,
                "stream_words must be contiguous CUDA 32-bit tensor");
    TORCH_CHECK(out_u8.is_cuda() && out_u8.is_contiguous() && out_u8.scalar_type() == torch::kUInt8 && out_u8.numel() == 256,
                "out_u8 must be contiguous CUDA uint8[256]");
    TORCH_CHECK(out_u8.device() == stream_words.device(), "out_u8 must be on the same device as stream_words");
    TORCH_CHECK(code_id >= 0 && code_id < CODE_COUNT, "invalid code_id");
    TORCH_CHECK(stream_words.numel() >= code_tile_words(static_cast<uint8_t>(code_id)),
                "stream_words is too short for code_id ", code_id);

    c10::cuda::CUDAGuard guard(stream_words.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_fitq2_unpack_tile_test(
        reinterpret_cast<const uint32_t*>(stream_words.data_ptr()),
        static_cast<uint8_t>(code_id),
        out_u8.data_ptr<uint8_t>(),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_fwht_a8_cuda(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& sign_words,
    int64_t rot_in_log2,
    torch::Tensor& a_i8,
    torch::Tensor& a_scale,
    torch::Tensor& a_cterm,
    torch::Tensor& block_cterm_scratch
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2,
                "x must be contiguous CUDA BF16 [M, K]");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    TORCH_CHECK(K > 0 && K % 128 == 0, "K must be a positive multiple of 128");
    TORCH_CHECK(rot_in_log2 >= 0 && rot_in_log2 <= 10, "rot_in_log2 must be in [0, 10]");
    if (rot_in_log2 > 0) {
        const int64_t rot_size = int64_t{1} << rot_in_log2;
        TORCH_CHECK(static_cast<int64_t>(K) % rot_size == 0,
                    "K must be divisible by 1 << rot_in_log2");
    }
    const int64_t n_b128 = static_cast<int64_t>(K) / 128;

    TORCH_CHECK(a_i8.is_cuda() && a_i8.device() == x.device() && a_i8.is_contiguous()
                    && a_i8.scalar_type() == torch::kInt8
                    && a_i8.numel() == static_cast<int64_t>(M) * K,
                "a_i8 must be contiguous CUDA int8 [M, K] on the same device as x");
    TORCH_CHECK(a_scale.is_cuda() && a_scale.device() == x.device() && a_scale.is_contiguous()
                    && a_scale.scalar_type() == torch::kFloat32
                    && a_scale.numel() == static_cast<int64_t>(M) * n_b128,
                "a_scale must be contiguous CUDA float32 [M, K / 128] on the same device as x");
    TORCH_CHECK(a_cterm.is_cuda() && a_cterm.device() == x.device() && a_cterm.is_contiguous()
                    && a_cterm.scalar_type() == torch::kFloat32
                    && a_cterm.numel() == static_cast<int64_t>(M),
                "a_cterm must be contiguous CUDA float32 [M] on the same device as x");
    TORCH_CHECK(block_cterm_scratch.is_cuda() && block_cterm_scratch.device() == x.device()
                    && block_cterm_scratch.is_contiguous()
                    && block_cterm_scratch.scalar_type() == torch::kFloat32
                    && block_cterm_scratch.numel() >= static_cast<int64_t>(M) * n_b128,
                "block_cterm_scratch must be contiguous CUDA float32 with at least M * (K / 128) elements on the same device as x");

    const uint32_t* sign_ptr = nullptr;
    if (sign_words.has_value() && sign_words->defined()) {
        TORCH_CHECK(sign_words->is_cuda() && sign_words->device() == x.device(),
                    "sign_words must be a CUDA tensor on the same device as x");
        if (sign_words->numel() > 0) {
            TORCH_CHECK(sign_words->is_contiguous() && sign_words->element_size() == 4,
                        "sign_words must be contiguous CUDA 32-bit tensor");
            TORCH_CHECK(sign_words->numel() >= static_cast<int64_t>(K) / 32,
                        "sign_words must hold at least K / 32 32-bit words");
            sign_ptr = reinterpret_cast<const uint32_t*>(sign_words->data_ptr());
        }
    }

    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_fitq2_fwht_act(
        x.data_ptr(),
        sign_ptr,
        M,
        K,
        static_cast<int>(rot_in_log2),
        false,
        a_i8.data_ptr<int8_t>(),
        a_scale.data_ptr<float>(),
        a_cterm.data_ptr<float>(),
        nullptr,
        block_cterm_scratch.data_ptr<float>(),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t fitq2_required_scratch_bytes(
    int64_t num_tokens,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t num_experts,
    int64_t top_k,
    bool include_prefill,
    bool include_a16
) {
    return static_cast<int64_t>(compute_scratch_layout(
        static_cast<int>(num_tokens),
        static_cast<int>(hidden_size),
        static_cast<int>(local_intermediate_size),
        static_cast<int>(num_experts),
        static_cast<int>(top_k),
        include_prefill,
        include_a16
    ).total_bytes);
}

}  // namespace fitq2

TORCH_LIBRARY_FRAGMENT(flare, m) {
    m.def(
        "fitq2_moe_forward("
        "Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor stream_slab, Tensor s_row_slab, Tensor signs_slab, Tensor gate_up_in_signs, Tensor descs, "
        "Tensor(a!) scratch, Tensor(b!) output, "
        "int hidden_size, int local_intermediate_size, int num_experts, "
        "int gate_up_rot_in_log2, "
        "float swiglu_limit, float routed_scaling_factor, "
        "bool use_a16_decode, int prefill_threshold) -> ()"
    );
    m.def("fitq2_unpack_tile(Tensor stream_words, int code_id, Tensor(a!) out_u8) -> ()");
    m.def(
        "fitq2_fwht_a8("
        "Tensor x, Tensor? sign_words, int rot_in_log2, "
        "Tensor(a!) a_i8, Tensor(b!) a_scale, Tensor(c!) a_cterm, Tensor(d!) block_cterm_scratch) -> ()"
    );
}

TORCH_LIBRARY_IMPL(flare, CUDA, m) {
    m.impl("fitq2_moe_forward", &fitq2::fitq2_moe_forward_cuda);
    m.impl("fitq2_unpack_tile", &fitq2::fitq2_unpack_tile_cuda);
    m.impl("fitq2_fwht_a8", &fitq2::fitq2_fwht_a8_cuda);
}

namespace fitq2 {
void fitq2_moe_forward_meta(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    torch::Tensor&, torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t, double, double, bool, int64_t
) {}
void fitq2_unpack_tile_meta(const torch::Tensor&, int64_t, torch::Tensor&) {}
void fitq2_fwht_a8_meta(
    const torch::Tensor&, const c10::optional<torch::Tensor>&, int64_t,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&
) {}
}  // namespace fitq2

TORCH_LIBRARY_IMPL(flare, Meta, m) {
    m.impl("fitq2_moe_forward", &fitq2::fitq2_moe_forward_meta);
    m.impl("fitq2_unpack_tile", &fitq2::fitq2_unpack_tile_meta);
    m.impl("fitq2_fwht_a8", &fitq2::fitq2_fwht_a8_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fitq2_moe_forward", &fitq2::fitq2_moe_forward_cuda);
    m.def("fitq2_unpack_tile", &fitq2::fitq2_unpack_tile_cuda);
    m.def("fitq2_fwht_a8", &fitq2::fitq2_fwht_a8_cuda);
    m.def("required_scratch_bytes", &fitq2::fitq2_required_scratch_bytes);
}
