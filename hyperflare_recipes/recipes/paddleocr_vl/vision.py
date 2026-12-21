# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT CUDA-graphed 27-layer PaddleOCR-VL NaViT ViT + mlp_AR projector (1152 -> 4608 -> 1024).

Supports GPU-accelerated antialiased bicubic + normalize + 2x2 patchify + 2D RoPE AND
multi-image varlen batching (`1..=32` images in ONE CUDA graph):
  - `cute_paddle_vision_gpu_bicubic_patchify`: raw RGB8 -> [P, 588] BF16 + 2D RoPE + per-patch [r,c,gh,gw]
  - `cute_paddle_vision_pos_add_batched_1152`: GPU 27x27 bilinear (align_corners=False) per-patch pos_embed add
  - `cute_paddle_vision_res_layernorm_1152` (_mxfp8): fused residual + prev bias + LN(1152, 1e-6)
  - `cute_paddle_vision_qkv_rope_split_72`: 0-SMEM 16H x D=72 bias + 2D RoPE -> `PreparedVarlenAttention`
  - `cute_paddle_vision_gelu_tanh_bf16_4304` / `_mxfp8_4352`: fused bias + gelu_pytorch_tanh
  - `cute_paddle_post_vit_double_ln_1152`: fused L26 residual -> post_ln(1e-6) -> mlp_AR.pre_norm(1e-5)
  - Lossless BF16 `mlp_AR` spatial 2x2 merger (`reshape(cap//4, 4608) -> linear_1 -> exact GELU -> linear_2`)
  - `PreparedBatchedFeaturePublication`: scatter all K images to arena + write K completion records
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.components.sampling import _completion_fields, _write_completion
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.persistent import persistent_copy

from .config import (
    FEATURES_PER_REQUEST,
    HIDDEN,
    MAX_VISION_BATCH,
    VISION_HEADS,
    VISION_HEAD_DIM,
    VISION_HEAD_DIM_PAD,
    VISION_HIDDEN,
    VISION_MERGER_DIM,
    VISION_RAW_RGB_BYTES,
)
from .cute_kernels import (
    _get_vision_fp8_fmha,
    cute_paddle_post_vit_double_ln_1152,
    cute_paddle_post_vit_double_ln_1152_mxfp8,
    cute_paddle_vision_gelu_exact_mxfp8_4608,
    cute_paddle_vision_gelu_tanh_bf16_4304,
    cute_paddle_vision_gelu_tanh_mxfp8_4352,
    cute_paddle_vision_gpu_bicubic_patchify,
    cute_paddle_vision_inject_packed,
    cute_paddle_vision_pos_add_batched_1152,
    cute_paddle_vision_qkv_rope_split_72,
    cute_paddle_vision_qkv_rope_split_72_fp8_pad128,
    cute_paddle_vision_res_layernorm_1152,
    cute_paddle_vision_res_layernorm_1152_mxfp8,
    validate_fp8_vision_attn_support,
)

_VISION_SM120_FP8_SCALE_LOG2 = math.log2(math.e) / math.sqrt(float(VISION_HEAD_DIM))


@torch.library.custom_op("flare_paddle::vision_fmha_fp8_128", mutates_args=("out",))
def _op_vision_fmha_fp8_128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> None:
    from cutlass import Float32, Int32

    kernel = _get_vision_fp8_fmha(q.device)
    kernel(
        q,
        k,
        v,
        out,
        None,
        Float32(_VISION_SM120_FP8_SCALE_LOG2),
        Float32(1.0),
        None,
        None,
        cu_seqlens,
        None,
        cu_seqlens,
        Int32(max_seqlen),
        True,
        None,
    )


@_op_vision_fmha_fp8_128.register_fake
def _fake_vision_fmha_fp8_128(q, k, v, out, cu_seqlens, max_seqlen) -> None:
    pass


def _linear(source, weight, output, *, session, name, workspace, bias=None, encoded=None):
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, bias=bias, session=session, name=name).functional(
            session=session
        )
    return QuantizedProjection(
        source,
        weight,
        output,
        bias=bias,
        session=session,
        name=name,
        workspace=workspace,
        activation_mode="auto",
        encoded=encoded,
    ).functional(session=session)


@dataclass(frozen=True)
class VisionInputs:
    """GPU-preprocessed multi-image batched upload buffers for PaddleOCR-VL (`1..=MAX_VISION_BATCH`)."""

    vision_raw_rgb: torch.Tensor
    vision_img_meta: torch.Tensor
    vision_req_gens: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_images: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        max_batch: int = MAX_VISION_BATCH,
        raw_rgb_bytes: int = VISION_RAW_RGB_BYTES,
    ) -> VisionInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((raw_rgb_bytes,), torch.uint8),
            zeros((max_batch, 10), torch.int32),
            zeros((max_batch,), torch.int64),
            zeros((max_batch + 1,), torch.int32),
            zeros((1,), torch.int32),
            zeros((1,), torch.int32),
            zeros((1,), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class PaddlePrefillVisionInputs(PrefillVisionInputs):
    """Prefill vision buffers supporting both batch=1 (scalar) and packed multi-request prefill (per-row)."""

    vision_feature_slots: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, slots: int, device: torch.device) -> PaddlePrefillVisionInputs:
        return cls(
            vision_token_indices=torch.full((tokens,), -1, dtype=torch.int32, device=device),
            vision_feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_feature_slots=torch.full((slots,), -1, dtype=torch.int32, device=device),
        )

    def single_buffers(self) -> tuple[str, ...]:
        return ("vision_token_indices", "vision_feature_slot")

    def packed_buffers(self) -> tuple[str, ...]:
        return ("vision_token_indices", "vision_feature_slots")


class PaddleVisionState(VisionState):
    """VisionState extended with packed multi-request prefill validation and vectorized GPU injection."""

    def __init__(self, inputs, prefill: PaddlePrefillVisionInputs, requests, *, image_token=None, features, hidden, image_slots=None):
        super().__init__(
            inputs,
            prefill,
            requests,
            image_token=image_token,
            features=features,
            hidden=hidden,
            image_slots=image_slots,
        )
        self.feature_slots = prefill.vision_feature_slots

    def validate_prefill_packed(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        b = self.inputs
        rows = int(lengths.numel())
        n_tok = int(tokens.numel())
        device = tokens.device
        row_ids = torch.arange(rows, device=device)
        submitted = row_ids < b.live_rows[0]
        src_lens = torch.where(submitted, lengths.long().clamp_min(0), 0)
        src_ends = src_lens.cumsum(0)
        src_starts = src_ends - src_lens

        slots = b.row_slot_ids[:rows].long().clamp(0, self.requests.capacity - 1)
        gens = b.row_generations[:rows]
        fslots = self.feature_slots[:rows]
        counts = self.count[slots]
        gen_ok = self.generation[slots] == gens
        fslot_ok = (fslots >= 0) & (fslots < self.arena.shape[0])

        tok_pos = torch.arange(n_tok, device=device)
        owner = torch.searchsorted(src_ends, tok_pos, right=True).clamp(0, rows - 1)
        live_tok = tok_pos < src_ends[-1]

        index = self.prefill.vision_token_indices[:n_tok]
        visual = index >= 0
        tok_ok = (index == -1) | (
            visual
            & (index < counts[owner])
            & (index < self.arena.shape[1])
            & gen_ok[owner]
            & fslot_ok[owner]
        )
        if self.image_token is not None:
            tok_ok &= ~visual | (tokens == self.image_token)
        tok_bad = live_tok & ~tok_ok
        bad_prefix = torch.cat(
            (torch.zeros(1, dtype=torch.int32, device=device), tok_bad.to(torch.int32).cumsum(0))
        )
        s_clamped = src_starts.clamp(0, n_tok)
        e_clamped = src_ends.clamp(0, n_tok)
        return ~(bad_prefix[e_clamped] > bad_prefix[s_clamped])

    def inject_packed(self, metadata, embedding: torch.Tensor) -> None:
        b = self.inputs
        rows = int(metadata.starts.numel())
        n_tok = int(embedding.shape[0])
        device = embedding.device
        offsets = torch.arange(n_tok, device=device)
        live = offsets < metadata.live_counts[0]
        request = metadata.requests
        starts = metadata.query_start_loc[:-1]
        within = offsets - starts[request]
        row_ids = torch.arange(rows, device=device)
        src_lens = torch.where(row_ids < b.live_rows[0], b.query_lengths[:rows].long().clamp_min(0), 0)
        src_starts = src_lens.cumsum(0) - src_lens
        src_offsets = (src_starts[request] + within).clamp(0, n_tok - 1)
        token_indices = torch.where(live, self.prefill.vision_token_indices[src_offsets], -1)
        token_slots = torch.where(live, self.feature_slots[request], -1)
        cute_paddle_vision_inject_packed(embedding, self.arena, token_indices, token_slots)


@dataclass(frozen=True)
class VisionScratch:
    patches_588: torch.Tensor
    residual: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    mlp_mid: torch.Tensor
    mlp_out: torch.Tensor
    merged: torch.Tensor
    merger_mid: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, inter_dim: int, device: torch.device) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("PaddleOCR-VL vision patch capacity must be positive and divisible by 4")

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            patches_588=zeros(patches, 588),
            residual=zeros(patches, VISION_HIDDEN),
            normalized=zeros(patches, VISION_HIDDEN),
            qkv=zeros(patches, 3 * VISION_HIDDEN),
            query=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            key=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            value=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            attended=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            projected=zeros(patches, VISION_HIDDEN),
            mlp_mid=zeros(patches, inter_dim),
            mlp_out=zeros(patches, VISION_HIDDEN),
            merged=zeros(patches // 4, VISION_MERGER_DIM),
            merger_mid=zeros(patches // 4, VISION_MERGER_DIM),
            output=zeros(patches // 4, HIDDEN),
        )

    def rows(self, patches: int) -> VisionScratch:
        return VisionScratch(
            patches_588=self.patches_588[:patches],
            residual=self.residual[:patches],
            normalized=self.normalized[:patches],
            qkv=self.qkv[:patches],
            query=self.query[:patches],
            key=self.key[:patches],
            value=self.value[:patches],
            attended=self.attended[:patches],
            projected=self.projected[:patches],
            mlp_mid=self.mlp_mid[:patches],
            mlp_out=self.mlp_out[:patches],
            merged=self.merged[: patches // 4],
            merger_mid=self.merger_mid[: patches // 4],
            output=self.output[: patches // 4],
        )


class PreparedVision:
    """Captured 27-layer PaddleOCR-VL NaViT ViT + mlp_AR projector (batched GPU bicubic + varlen attn)."""

    def __init__(
        self,
        weights,
        scratch: VisionScratch,
        inputs: VisionInputs,
        *,
        session,
        workspace,
        name: str,
        image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        fp8_vision_attn: bool = False,
    ):
        self.weights = weights
        self.inputs = inputs
        self.capacity = int(scratch.residual.shape[0])
        self.max_batch = int(inputs.vision_img_meta.shape[0])
        self._eps = float(weights.config.get("layer_norm_eps", 1e-6))
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        device = scratch.residual.device

        # 2D RoPE inverse frequencies for spatial_dim = head_dim // 2 = 36 -> 18 freqs/axis (theta = 10000).
        inv = 1.0 / (
            10000.0
            ** (
                torch.arange(0, VISION_HEAD_DIM // 2, 2, dtype=torch.float32, device=device)
                / (VISION_HEAD_DIM // 2)
            )
        )
        self.inv_freq = persistent_copy(inv)

        self.img_meta = torch.zeros((self.max_batch, 10), dtype=torch.int32, device=device)
        self.cu = torch.zeros((self.max_batch + 1,), dtype=torch.int32, device=device)
        self.num_images = torch.zeros((1,), dtype=torch.int32, device=device)
        self.num_patches = torch.zeros((1,), dtype=torch.int32, device=device)
        self.num_features = torch.zeros((1,), dtype=torch.int32, device=device)

        s = scratch
        self.patch_proj = _linear(
            s.patches_588,
            weights.patch_weight,
            s.residual,
            bias=weights.patch_bias,
            session=session,
            name=f"{name}.patch_proj",
            workspace=workspace,
        )

        self._fused_mxfp8 = len(weights.layers) > 0 and isinstance(weights.layers[0].qkv_w, MXFP8LinearWeight)
        self._fp8_vision_attn = bool(fp8_vision_attn)
        if self._fp8_vision_attn:
            if not self._fused_mxfp8:
                raise ValueError("PaddleOCR-VL FP8 vision attention requires MXFP8 vision weights")
            validate_fp8_vision_attn_support(device)
        self._mxfp8_merger = isinstance(weights.merger_fc1_w, MXFP8LinearWeight)
        enc_1152 = enc_4352 = enc_4608 = None
        if self._fused_mxfp8:
            self._e1152_v, self._e1152_sr, self._e1152_sm = mxfp8.dense_rows_storage_shapes(
                self.capacity, VISION_HIDDEN
            )
            enc_1152 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e1152_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e1152_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e1152_sm, dtype=torch.uint8, device=device),
            )
            self._e4352_v, self._e4352_sr, self._e4352_sm = mxfp8.dense_rows_storage_shapes(
                self.capacity, weights.inter_dim
            )
            enc_4352 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e4352_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e4352_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e4352_sm, dtype=torch.uint8, device=device),
            )
        else:
            self._e1152_v = self._e1152_sr = self._e1152_sm = None
            self._e4352_v = self._e4352_sr = self._e4352_sm = None

        if self._mxfp8_merger:
            self._e4608_v, self._e4608_sr, self._e4608_sm = mxfp8.dense_rows_storage_shapes(
                self.capacity // 4, VISION_MERGER_DIM
            )
            enc_4608 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e4608_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e4608_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e4608_sm, dtype=torch.uint8, device=device),
            )
        else:
            self._e4608_v = self._e4608_sr = self._e4608_sm = None

        if self._fp8_vision_attn:
            # Resolve the cached SM120 FP8 ragged FMHA active-slice D=72 kernel before graph capture.
            _get_vision_fp8_fmha(device)
            self.attn = None
        else:
            # Native SM120 BF16 D=72 multi-image PreparedVarlenAttention (33-entry cu_seqlens)
            self.attn = PreparedVarlenAttention(
                s.query,
                s.key,
                s.value,
                self.cu,
                s.attended,
                max_seqlen=min(self.capacity, 10240),
                session=session,
                workspace=workspace,
                name=f"{name}.attn",
            ).functional(session=session)

        self.blocks = []
        for i, blk in enumerate(weights.layers):
            p = f"{name}.b{i}"
            qkv = _linear(
                s.normalized,
                blk.qkv_w,
                s.qkv,
                bias=None if self._fused_mxfp8 else blk.qkv_b,
                session=session,
                name=f"{p}.qkv",
                workspace=workspace,
                encoded=enc_1152,
            )
            # ViT out_proj is BF16; fuse blk.out_b in the cuBLAS epilogue.
            out_is_bf16 = isinstance(blk.out_w, torch.Tensor)
            proj = _linear(
                s.attended.flatten(1),
                blk.out_w,
                s.projected,
                bias=blk.out_b if out_is_bf16 else (None if self._fused_mxfp8 else blk.out_b),
                session=session,
                name=f"{p}.proj",
                workspace=workspace,
            )
            fc1 = _linear(
                s.normalized,
                blk.fc1_w,
                s.mlp_mid,
                bias=None if self._fused_mxfp8 else blk.fc1_b,
                session=session,
                name=f"{p}.fc1",
                workspace=workspace,
                encoded=enc_1152,
            )
            fc2 = _linear(
                s.mlp_mid,
                blk.fc2_w,
                s.mlp_out,
                bias=None if self._fused_mxfp8 else blk.fc2_b,
                session=session,
                name=f"{p}.fc2",
                workspace=workspace,
                encoded=enc_4352,
            )
            self.blocks.append((blk, qkv, proj, fc1, fc2, out_is_bf16))

        self.merger_fc1 = _linear(
            s.merged,
            weights.merger_fc1_w,
            s.merger_mid,
            bias=None if self._mxfp8_merger else weights.merger_fc1_b,
            session=session,
            name=f"{name}.merger.fc1",
            workspace=workspace,
            encoded=enc_4608,
        )
        self.merger_fc2 = _linear(
            s.merger_mid,
            weights.merger_fc2_w,
            s.output,
            bias=None if self._mxfp8_merger else weights.merger_fc2_b,
            session=session,
            name=f"{name}.merger.fc2",
            workspace=workspace,
            encoded=enc_4608,
        )

    def __call__(self, raw_rgb: torch.Tensor) -> torch.Tensor:
        cap = self.capacity
        dev = raw_rgb.device
        w = self.weights

        patches_588 = torch.empty((cap, 588), dtype=torch.bfloat16, device=dev)
        cos = torch.empty((cap, VISION_HEAD_DIM // 2), dtype=torch.float32, device=dev)
        sin = torch.empty((cap, VISION_HEAD_DIM // 2), dtype=torch.float32, device=dev)
        patch_rc_hw = torch.empty((cap, 4), dtype=torch.int32, device=dev)
        cute_paddle_vision_gpu_bicubic_patchify(
            raw_rgb,
            self.img_meta,
            self.cu,
            self.num_images,
            self.num_patches,
            self.inv_freq,
            patches_588,
            cos,
            sin,
            patch_rc_hw,
            mean=self.image_mean,
            std=self.image_std,
        )

        residual = self.patch_proj(patches_588)
        cute_paddle_vision_pos_add_batched_1152(residual, w.pos_embed, patch_rc_hw, self.num_patches)

        fc2_out = None
        prev_fc2_b = None
        if self._fused_mxfp8:
            if self._fp8_vision_attn:
                q_fp8 = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM_PAD), dtype=torch.float8_e4m3fn, device=dev)
                k_fp8 = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM_PAD), dtype=torch.float8_e4m3fn, device=dev)
                v_fp8 = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM_PAD), dtype=torch.float8_e4m3fn, device=dev)
                att_72_3d = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                max_s = min(cap, 10240)
            else:
                q_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                k_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                v_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)

            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj, out_is_bf16) in enumerate(self.blocks):
                q_a1 = torch.empty(self._e1152_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_a1 = torch.empty(self._e1152_sr, dtype=torch.uint8, device=dev)
                sm_a1 = torch.empty(self._e1152_sm, dtype=torch.uint8, device=dev)
                cute_paddle_vision_res_layernorm_1152_mxfp8(
                    residual,
                    None if i == 0 else fc2_out,
                    blk.norm1_w,
                    blk.norm1_b,
                    q_a1,
                    sr_a1,
                    sm_a1,
                    upd_bias=None if i == 0 else prev_fc2_b,
                    eps=self._eps,
                )
                qkv = qkv_proj(residual, encoded_bases=(q_a1, sr_a1, sm_a1))
                if self._fp8_vision_attn:
                    cute_paddle_vision_qkv_rope_split_72_fp8_pad128(
                        qkv, cos, sin, q_fp8, k_fp8, v_fp8, qkv_bias=blk.qkv_b
                    )
                    _op_vision_fmha_fp8_128(q_fp8, k_fp8, v_fp8, att_72_3d, self.cu, max_s)
                    projected = out_proj(att_72_3d.flatten(1))
                else:
                    cute_paddle_vision_qkv_rope_split_72(qkv, cos, sin, q_buf, k_buf, v_buf, qkv_bias=blk.qkv_b)
                    attended = self.attn(q_buf, k_buf, v_buf, self.cu)
                    projected = out_proj(attended.flatten(1))

                q_a2 = torch.empty(self._e1152_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_a2 = torch.empty(self._e1152_sr, dtype=torch.uint8, device=dev)
                sm_a2 = torch.empty(self._e1152_sm, dtype=torch.uint8, device=dev)
                cute_paddle_vision_res_layernorm_1152_mxfp8(
                    residual,
                    projected,
                    blk.norm2_w,
                    blk.norm2_b,
                    q_a2,
                    sr_a2,
                    sm_a2,
                    upd_bias=None if out_is_bf16 else blk.out_b,
                    eps=self._eps,
                )
                fc1_out = fc1_proj(residual, encoded_bases=(q_a2, sr_a2, sm_a2))

                q_m = torch.empty(self._e4352_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_m = torch.empty(self._e4352_sr, dtype=torch.uint8, device=dev)
                sm_m = torch.empty(self._e4352_sm, dtype=torch.uint8, device=dev)
                cute_paddle_vision_gelu_tanh_mxfp8_4352(fc1_out, q_m, sr_m, sm_m, bias=blk.fc1_b)
                fc2_out = fc2_proj(fc1_out, encoded_bases=(q_m, sr_m, sm_m))
                prev_fc2_b = blk.fc2_b
        else:
            q_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            norm_buf = torch.empty((cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj, _out_bf16) in enumerate(self.blocks):
                cute_paddle_vision_res_layernorm_1152(
                    residual,
                    None if i == 0 else fc2_out,
                    blk.norm1_w,
                    blk.norm1_b,
                    norm_buf,
                    eps=self._eps,
                )
                qkv = qkv_proj(norm_buf)
                cute_paddle_vision_qkv_rope_split_72(qkv, cos, sin, q_buf, k_buf, v_buf)
                attended = self.attn(q_buf, k_buf, v_buf, self.cu)
                projected = out_proj(attended.flatten(1))
                cute_paddle_vision_res_layernorm_1152(
                    residual,
                    projected,
                    blk.norm2_w,
                    blk.norm2_b,
                    norm_buf,
                    eps=self._eps,
                )
                fc1_out = fc1_proj(norm_buf)
                cute_paddle_vision_gelu_tanh_bf16_4304(fc1_out)
                fc2_out = fc2_proj(fc1_out)

        if self._mxfp8_merger:
            q_m1 = torch.empty(self._e4608_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_m1 = torch.empty(self._e4608_sr, dtype=torch.uint8, device=dev)
            sm_m1 = torch.empty(self._e4608_sm, dtype=torch.uint8, device=dev)
            cute_paddle_post_vit_double_ln_1152_mxfp8(
                residual,
                fc2_out,
                w.post_ln_w,
                w.post_ln_b,
                w.merger_pre_ln_w,
                w.merger_pre_ln_b,
                q_m1,
                sr_m1,
                sm_m1,
                fc2_bias=prev_fc2_b if self._fused_mxfp8 else None,
            )
            dummy_merged = residual.view(cap // 4, VISION_MERGER_DIM)
            mid_raw = self.merger_fc1(dummy_merged, encoded_bases=(q_m1, sr_m1, sm_m1))
            q_m2 = torch.empty(self._e4608_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_m2 = torch.empty(self._e4608_sr, dtype=torch.uint8, device=dev)
            sm_m2 = torch.empty(self._e4608_sm, dtype=torch.uint8, device=dev)
            cute_paddle_vision_gelu_exact_mxfp8_4608(mid_raw, q_m2, sr_m2, sm_m2, bias=w.merger_fc1_b)
            out = self.merger_fc2(mid_raw, encoded_bases=(q_m2, sr_m2, sm_m2))
            if w.merger_fc2_b is not None:
                out = out + w.merger_fc2_b
        else:
            ln_out = torch.empty((cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
            cute_paddle_post_vit_double_ln_1152(
                residual,
                fc2_out,
                w.post_ln_w,
                w.post_ln_b,
                w.merger_pre_ln_w,
                w.merger_pre_ln_b,
                ln_out,
                fc2_bias=prev_fc2_b if self._fused_mxfp8 else None,
            )
            merged = ln_out.reshape(cap // 4, VISION_MERGER_DIM)
            mid = F.gelu(self.merger_fc1(merged))
            out = self.merger_fc2(mid)
        return out

    def scratch_tensors(self):
        return (self.img_meta, self.cu, self.num_images, self.num_patches, self.num_features)


@triton.jit
def _publish_batched(
    Output,
    Arena,
    ImgMeta,
    CuSeqlens,
    NumImages,
    NumFeatures,
    RowErrors,
    MAX_BATCH: tl.constexpr,
    FEATURES: tl.constexpr,
    HIDDEN_DIM: tl.constexpr,
):
    f = tl.program_id(0)
    if f >= tl.load(NumFeatures):
        return
    n_imgs = tl.load(NumImages)
    img_idx = tl.full((), 0, tl.int32)
    for k in range(MAX_BATCH):
        feat_end_k = tl.load(CuSeqlens + k + 1) // 4
        img_idx += tl.where((k < n_imgs) & (f >= feat_end_k), 1, 0)
    if (img_idx >= n_imgs) | (tl.load(RowErrors + img_idx, mask=img_idx < MAX_BATCH, other=1) != 0):
        return
    m_base = img_idx * 10
    feat_off = tl.load(ImgMeta + m_base + 6)
    arena_slot = tl.load(ImgMeta + m_base + 7)
    dst_off = tl.load(ImgMeta + m_base + 8)
    dst_f = dst_off + (f - feat_off)
    cols = tl.arange(0, HIDDEN_DIM)
    vals = tl.load(Output + f.to(tl.int64) * HIDDEN_DIM + cols)
    vf = vals.to(tl.float32)
    bad = (vf != vf) | (tl.abs(vf) == float("inf"))
    if tl.sum(bad.to(tl.int32), axis=0) > 0:
        tl.atomic_or(RowErrors + img_idx, 64)
        return
    target = (arena_slot.to(tl.int64) * FEATURES + dst_f.to(tl.int64)) * HIDDEN_DIM + cols
    tl.store(Arena + target, vals)


@triton.jit
def _finish_batched(
    ImgMeta,
    ReqGens,
    NumImages,
    RowErrors,
    FeatureEpoch,
    FeatureCount,
    Generation,
    Consumed,
    Generated,
    Status,
    StateError,
    Records,
    Frame,
    Sequence,
    MAX_BATCH: tl.constexpr,
    CS: tl.constexpr,
    RECORD_FIELDS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    slot = tl.program_id(0)
    n_imgs = tl.load(NumImages)
    n_imgs = tl.minimum(tl.maximum(n_imgs, 0), MAX_BATCH)
    active = tl.full((), False, tl.int1)
    epoch = tl.full((), 0, tl.int64)
    new_count = tl.full((), 0, tl.int32)
    row_err = tl.full((), 0, tl.int32)
    for k in range(MAX_BATCH):
        m_base = k * 10
        req_slot_k = tl.load(ImgMeta + m_base + 9)
        hit = (k < n_imgs) & (req_slot_k == slot)
        active = active | hit
        epoch = tl.where(hit, tl.load(ReqGens + k), epoch)
        gh_k = tl.load(ImgMeta + m_base + 3)
        gw_k = tl.load(ImgMeta + m_base + 4)
        dst_off_k = tl.load(ImgMeta + m_base + 8)
        new_count = tl.where(hit, dst_off_k + (gh_k * gw_k) // 4, new_count)
        row_err = tl.where(hit, tl.load(RowErrors + k), row_err)
    current = active & (epoch == tl.load(Generation + slot))
    status, code = tl.full((), 0, tl.int32), tl.full((), 0, tl.int32)
    if active:
        if (row_err == 0) & current:
            tl.store(FeatureEpoch + slot, epoch)
            tl.store(FeatureCount + slot, new_count)
            status = 1
        else:
            effective_err = tl.where(row_err != 0, row_err, 2)
            status, code = 3, 128 + effective_err
            if current & (tl.load(Status + slot) == 1):
                tl.store(Status + slot, status)
                tl.store(StateError + slot, code)
    consumed = tl.load(Consumed + slot * CS, current, other=0)
    generated = tl.load(Generated + slot, current, other=0)
    _write_completion(
        Records,
        Frame,
        Sequence,
        slot,
        epoch,
        consumed,
        generated,
        -1,
        status,
        code,
        active,
        RECORD_FIELDS,
        SLOTS,
    )


class PreparedBatchedFeaturePublication:
    """Publish 1..=MAX_VISION_BATCH images' features to independent arena slots and write all completion records."""

    def __init__(self, state, inputs: VisionInputs, completion, frame, sequence):
        records = completion.records
        self.state, self.inputs = state, inputs
        self.records, self.frame, self.sequence = records, frame, sequence
        self.record_fields = _completion_fields(records, records.device, state.requests.capacity)
        self.max_batch = int(inputs.vision_img_meta.shape[0])

    def __call__(self, output, img_meta, cu_seqlens, num_images, num_features, row_errors):
        s, i = self.state, self.inputs
        r = s.requests
        torch.library.wrap_triton(_publish_batched)[(int(output.shape[0]),)](
            output,
            s.arena,
            img_meta,
            cu_seqlens,
            num_images,
            num_features,
            row_errors,
            MAX_BATCH=self.max_batch,
            FEATURES=int(s.arena.shape[1]),
            HIDDEN_DIM=int(s.arena.shape[2]),
            num_warps=8,
        )
        torch.library.wrap_triton(_finish_batched)[(r.capacity,)](
            i.vision_img_meta,
            i.vision_req_gens,
            i.vision_num_images,
            row_errors,
            s.generation,
            s.count,
            r.generation,
            r.consumed_tokens,
            r.generated_tokens,
            r.status,
            r.error_code,
            self.records,
            self.frame,
            self.sequence,
            MAX_BATCH=self.max_batch,
            CS=r.consumed_tokens.stride(0),
            RECORD_FIELDS=self.record_fields,
            SLOTS=r.capacity,
            num_warps=1,
        )


class PreparedVisionGeneration:
    """Validate batched raw RGB8 uploads, run GPU bicubic + NaViT + mlp_AR, and publish each image with per-row isolation."""

    def __init__(self, encoder: PreparedVision, state, completion, frame, sequence):
        self.encoder = encoder
        self.state = state
        device = completion.records.device
        # Per-image error bitmask: 1=batch structural error, 2=non-current request,
        # 4=invalid destination arena/offset, 64=non-finite output (set atomically in _publish_batched).
        self.errors = torch.zeros(encoder.max_batch, dtype=torch.int32, device=device)
        self.publish = PreparedBatchedFeaturePublication(state, encoder.inputs, completion, frame, sequence)

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        max_b = e.max_batch
        raw_cap = int(i.vision_raw_rgb.numel())
        device = i.vision_num_images.device

        n_imgs = i.vision_num_images
        n_patches = i.vision_num_patches
        n_feats = i.vision_num_features
        meta = i.vision_img_meta
        gens = i.vision_req_gens
        cu = i.vision_cu_seqlens

        idx = torch.arange(max_b, device=device)
        active = idx < n_imgs[0]

        rgb_off = meta[:, 0]
        src_h = meta[:, 1]
        src_w = meta[:, 2]
        grid_h = meta[:, 3]
        grid_w = meta[:, 4]
        patch_off = meta[:, 5]
        feat_off = meta[:, 6]
        image_slot = meta[:, 7]
        dst_off = meta[:, 8]
        req_slot = meta[:, 9]

        patches_i = grid_h.long() * grid_w.long()
        feats_i = patches_i // 4

        # Batch-level structural geometry bounds required to run patchify and varlen attention safely.
        geom_i = (
            (src_h > 0)
            & (src_w > 0)
            & (grid_h > 0)
            & (grid_w > 0)
            & ((grid_h % 2) == 0)
            & ((grid_w % 2) == 0)
            & (rgb_off >= 0)
            & (rgb_off.long() + src_h.long() * src_w.long() * 3 <= raw_cap)
            & (patch_off >= 0)
            & (patch_off.long() + patches_i <= capacity)
            & (feat_off.long() * 4 == patch_off.long())
            & (cu[:max_b] == patch_off)
            & (cu[1 : max_b + 1] == patch_off + patches_i.to(torch.int32))
        )
        # Enforce cu[n_imgs] == ... == cu[max_b] == n_patches[0] for all inactive trailing entries.
        inactive_cu_ok = (cu[:max_b] == n_patches[0]) & (cu[1 : max_b + 1] == n_patches[0])
        geom_ok = torch.where(active, geom_i, inactive_cu_ok).all()

        # Verify active request slots are distinct so each slot writes at most one completion record.
        both_active = active[:, None] & active[None, :]
        same_req = (req_slot[:, None] == req_slot[None, :]) & (idx[:, None] != idx[None, :])
        distinct_reqs = ~(both_active & same_req).any()

        batch_valid = (
            (n_imgs[0] > 0)
            & (n_imgs[0] <= max_b)
            & (n_patches[0] > 0)
            & (n_patches[0] <= capacity)
            & (n_patches[0] == n_feats[0] * 4)
            & (cu[0] == 0)
            & (cu[max_b] == n_patches[0])
            & geom_ok
            & distinct_reqs
        )

        # Per-image request liveness and arena destination checks isolated per row so a cancelled
        # or invalid sibling never fails unrelated healthy requests in the same batch.
        safe_req = req_slot.long().clamp(0, r.capacity - 1)
        current = (
            (req_slot >= 0)
            & (req_slot < r.capacity)
            & (gens > 0)
            & (gens == r.generation[safe_req])
            & (r.status[safe_req] == 1)
        )
        same_epoch = s.generation[safe_req] == gens
        live_row = active & current
        dup_live_arena = (
            live_row[:, None]
            & live_row[None, :]
            & (image_slot[:, None] == image_slot[None, :])
            & (idx[:, None] != idx[None, :])
        ).any(dim=1)
        dest_ok = (
            (image_slot >= 0)
            & (image_slot < s.arena.shape[0])
            & (dst_off >= 0)
            & (dst_off.long() + feats_i <= FEATURES_PER_REQUEST)
            & (dst_off == torch.where(same_epoch, s.count[safe_req], 0))
            & ~dup_live_arena
        )

        zeros_err = torch.zeros((max_b,), dtype=torch.int32, device=device)
        row_err = torch.where(~batch_valid, torch.ones_like(zeros_err), zeros_err)
        row_err = row_err | torch.where(batch_valid & active & ~current, torch.full_like(zeros_err, 2), 0)
        row_err = row_err | torch.where(batch_valid & active & current & ~dest_ok, torch.full_like(zeros_err, 4), 0)
        self.errors.copy_(row_err)

        e.img_meta.copy_(torch.where(batch_valid & active[:, None], meta, 0))
        e.cu.copy_(torch.where(batch_valid, cu, 0))
        e.num_images.copy_(torch.where(batch_valid, n_imgs, 0))
        e.num_patches.copy_(torch.where(batch_valid, n_patches, 0))
        e.num_features.copy_(torch.where(batch_valid, n_feats, 0))

        output = e(i.vision_raw_rgb)
        self.publish(output, e.img_meta, e.cu, e.num_images, e.num_features, self.errors)
        return output, self.errors
