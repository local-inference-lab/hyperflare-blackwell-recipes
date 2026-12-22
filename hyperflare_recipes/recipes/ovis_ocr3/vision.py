# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT CUDA-graphed 12-layer OvisOCR3 / Qwen3.5 ViT (patch=16, merge=2, 768->1024).

Uses native SM120 CuTe-DSL fused kernels for:
  - 4-corner bilinear `pos_embed` interpolation + 2D axial RoPE precompute (`D=64`)
  - Fused residual add + LayerNorm(768, 1e-6) (+ direct MXFP8 quantize with 0 BF16 intermediate!)
  - Zero-SMEM 2D RoPE QKV split -> BF16 `PreparedVarlenAttention` OR SM120 FP8 TMA FMHA (`D=64`)
  - Fused `gelu_pytorch_tanh(3072)` + direct MXFP8 quantize for block MLP `fc2`
  - Lossless BF16 2x2 Spatial PatchMerger (`LayerNorm(768) -> fc1(3072) -> exact GELU -> fc2(1024)`)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy

from .config import (
    FEATURES_PER_REQUEST,
    HIDDEN,
    PATCH_CAPACITIES,
    VISION_HEADS,
    VISION_HEAD_DIM,
    VISION_HIDDEN,
    VISION_INTERMEDIATE,
    VISION_MERGER_DIM,
    VISION_PATCH_FEATURES,
    VISION_POS_EMBEDS,
)
from .cute_kernels import (
    cute_vision_gelu_tanh_mxfp8,
    cute_vision_pos_and_rope2d,
    cute_vision_qkv_rope_split,
    cute_vision_qkv_rope_split_fp8,
    cute_vision_res_layernorm,
    cute_vision_res_layernorm_mxfp8,
    cute_vision_sm120_fp8_attn,
)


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
    """Helios `QWEN_IMAGE_PREPARATION` upload buffers for OvisOCR3 (up to 32,768 patches)."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device, patches: int = PATCH_CAPACITIES[-1]) -> VisionInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((patches, VISION_PATCH_FEATURES), torch.float32),
            zeros((patches, 4), torch.int64),
            zeros((patches, 4), torch.float32),
            zeros((patches, 2), torch.int64),
            zeros((2,), torch.int32),
            zeros((1,), torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros((1,), torch.int64),
            zeros((1,), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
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
    def allocate(cls, patches: int, device: torch.device) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("OvisOCR3 vision patch capacity must be positive and divisible by 4")

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            patches=zeros(patches, VISION_PATCH_FEATURES),
            residual=zeros(patches, VISION_HIDDEN),
            normalized=zeros(patches, VISION_HIDDEN),
            qkv=zeros(patches, 3 * VISION_HIDDEN),
            query=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            key=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            value=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            attended=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            projected=zeros(patches, VISION_HIDDEN),
            mlp_mid=zeros(patches, VISION_INTERMEDIATE),
            mlp_out=zeros(patches, VISION_HIDDEN),
            merged=zeros(patches // 4, VISION_MERGER_DIM),
            merger_mid=zeros(patches // 4, VISION_MERGER_DIM),
            output=zeros(patches // 4, HIDDEN),
        )

    def rows(self, patches: int) -> VisionScratch:
        return VisionScratch(
            patches=self.patches[:patches],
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
    """Captured 12-layer OvisOCR3 ViT (BF16 or MXFP8 blocks, fused bilinear pos + 2D RoPE + varlen)."""

    def __init__(
        self,
        weights,
        scratch: VisionScratch,
        inputs: VisionInputs,
        *,
        session,
        workspace,
        name: str,
        use_fp8_attn: bool = False,
    ):
        self.weights = weights
        self.inputs = inputs
        self.capacity = int(scratch.residual.shape[0])
        self._use_fp8_attn = bool(use_fp8_attn)
        self._eps = 1e-6
        device = scratch.residual.device

        # 2D RoPE inverse frequencies for head_dim // 2 = 32 -> 16 frequencies per spatial axis (theta = 10000).
        inv = 1.0 / (10000.0 ** (torch.arange(0, VISION_HEAD_DIM // 2, 2, dtype=torch.float32, device=device) / (VISION_HEAD_DIM // 2)))
        self.inv_freq = persistent_copy(inv)

        self.interp_idx = torch.zeros((self.capacity, 4), dtype=torch.int64, device=device)
        self.interp_w = torch.zeros((self.capacity, 4), dtype=torch.float32, device=device)
        self.positions = torch.zeros((self.capacity, 2), dtype=torch.int64, device=device)
        self.cu = torch.zeros((2,), dtype=torch.int32, device=device)
        self.num_patches = torch.zeros((1,), dtype=torch.int32, device=device)
        self.num_features = torch.zeros((1,), dtype=torch.int32, device=device)

        s = scratch
        self.patch_proj = _linear(
            s.patches,
            weights.patch_weight,
            s.residual,
            bias=weights.patch_bias,
            session=session,
            name=f"{name}.patch_proj",
            workspace=workspace,
        )

        self._fused_mxfp8 = len(weights.blocks) > 0 and isinstance(weights.blocks[0].qkv_weight, MXFP8LinearWeight)
        enc_768 = enc_3072 = None
        if self._fused_mxfp8:
            self._e768_v, self._e768_sr, self._e768_sm = mxfp8.dense_rows_storage_shapes(self.capacity, VISION_HIDDEN)
            enc_768 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e768_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e768_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e768_sm, dtype=torch.uint8, device=device),
            )
            self._e3072_v, self._e3072_sr, self._e3072_sm = mxfp8.dense_rows_storage_shapes(
                self.capacity, VISION_INTERMEDIATE
            )
            enc_3072 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e3072_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e3072_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e3072_sm, dtype=torch.uint8, device=device),
            )
        else:
            self._e768_v = self._e768_sr = self._e768_sm = None
            self._e3072_v = self._e3072_sr = self._e3072_sm = None

        # Share one PreparedVarlenAttention plan across all 12 blocks (identical geometry!).
        shared_attn = None
        if not self._use_fp8_attn:
            shared_attn = PreparedVarlenAttention(
                s.query,
                s.key,
                s.value,
                self.cu,
                s.attended,
                max_seqlen=self.capacity,
                session=session,
                workspace=workspace,
                name=f"{name}.attn",
            ).functional(session=session)
        self.attn = shared_attn

        self.blocks = []
        for i, blk in enumerate(weights.blocks):
            p = f"{name}.b{i}"
            qkv = _linear(
                s.normalized,
                blk.qkv_weight,
                s.qkv,
                bias=None if enc_768 is not None else blk.qkv_bias,
                session=session,
                name=f"{p}.qkv",
                workspace=workspace,
                encoded=enc_768,
            )
            proj = _linear(
                s.attended.flatten(1),
                blk.proj_weight,
                s.projected,
                bias=blk.proj_bias,
                session=session,
                name=f"{p}.proj",
                workspace=workspace,
            )
            fc1 = _linear(
                s.normalized,
                blk.fc1_weight,
                s.mlp_mid,
                bias=None if enc_768 is not None else blk.fc1_bias,
                session=session,
                name=f"{p}.fc1",
                workspace=workspace,
                encoded=enc_768,
            )
            fc2 = _linear(
                s.mlp_mid,
                blk.fc2_weight,
                s.mlp_out,
                bias=None if enc_3072 is not None else blk.fc2_bias,
                session=session,
                name=f"{p}.fc2",
                workspace=workspace,
                encoded=enc_3072,
            )
            self.blocks.append((blk, qkv, proj, fc1, fc2))

        self.merger_fc1 = _linear(
            s.merged,
            weights.merger_fc1_weight,
            s.merger_mid,
            bias=weights.merger_fc1_bias,
            session=session,
            name=f"{name}.merger.fc1",
            workspace=workspace,
        )
        self.merger_fc2 = _linear(
            s.merger_mid,
            weights.merger_fc2_weight,
            s.output,
            bias=weights.merger_fc2_bias,
            session=session,
            name=f"{name}.merger.fc2",
            workspace=workspace,
        )

    def __call__(self, pixels_1536: torch.Tensor) -> torch.Tensor:
        cap = self.capacity
        dev = pixels_1536.device
        w = self.weights

        residual = self.patch_proj(pixels_1536.to(torch.bfloat16))
        cos = torch.empty((cap, VISION_HEAD_DIM // 2), dtype=torch.float32, device=dev)
        sin = torch.empty((cap, VISION_HEAD_DIM // 2), dtype=torch.float32, device=dev)
        cute_vision_pos_and_rope2d(
            residual, w.pos_embed, self.interp_idx, self.interp_w, self.positions, self.inv_freq, cos, sin
        )

        if self._use_fp8_attn:
            q_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
            k_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
            v_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
        else:
            q_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)

        fc2_out = None
        if self._fused_mxfp8:
            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj) in enumerate(self.blocks):
                q_a1 = torch.empty(self._e768_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_a1 = torch.empty(self._e768_sr, dtype=torch.uint8, device=dev)
                sm_a1 = torch.empty(self._e768_sm, dtype=torch.uint8, device=dev)
                cute_vision_res_layernorm_mxfp8(
                    residual, None if i == 0 else fc2_out, blk.norm1_weight, blk.norm1_bias,
                    q_a1, sr_a1, sm_a1, eps=self._eps,
                )
                qkv = qkv_proj(residual, encoded_bases=(q_a1, sr_a1, sm_a1)) + blk.qkv_bias
                if self._use_fp8_attn:
                    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    cute_vision_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attended, cap)
                else:
                    cute_vision_qkv_rope_split(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = self.attn(q_buf, k_buf, v_buf, self.cu)
                projected = out_proj(attended.flatten(1))

                q_a2 = torch.empty(self._e768_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_a2 = torch.empty(self._e768_sr, dtype=torch.uint8, device=dev)
                sm_a2 = torch.empty(self._e768_sm, dtype=torch.uint8, device=dev)
                cute_vision_res_layernorm_mxfp8(
                    residual, projected, blk.norm2_weight, blk.norm2_bias,
                    q_a2, sr_a2, sm_a2, eps=self._eps,
                )
                fc1_out = fc1_proj(residual, encoded_bases=(q_a2, sr_a2, sm_a2)) + blk.fc1_bias

                q_m = torch.empty(self._e3072_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_m = torch.empty(self._e3072_sr, dtype=torch.uint8, device=dev)
                sm_m = torch.empty(self._e3072_sm, dtype=torch.uint8, device=dev)
                cute_vision_gelu_tanh_mxfp8(fc1_out, q_m, sr_m, sm_m)
                fc2_out = fc2_proj(fc1_out, encoded_bases=(q_m, sr_m, sm_m)) + blk.fc2_bias
        else:
            norm_buf = torch.empty((cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj) in enumerate(self.blocks):
                cute_vision_res_layernorm(
                    residual, None if i == 0 else fc2_out, blk.norm1_weight, blk.norm1_bias, norm_buf, eps=self._eps
                )
                qkv = qkv_proj(norm_buf)
                if self._use_fp8_attn:
                    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = torch.empty((cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    cute_vision_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attended, cap)
                else:
                    cute_vision_qkv_rope_split(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = self.attn(q_buf, k_buf, v_buf, self.cu)
                projected = out_proj(attended.flatten(1))
                cute_vision_res_layernorm(
                    residual, projected, blk.norm2_weight, blk.norm2_bias, norm_buf, eps=self._eps
                )
                fc1_out = fc1_proj(norm_buf)
                fc2_out = fc2_proj(F.gelu(fc1_out, approximate="tanh"))

        # Fuse final block-11 residual add + merger.norm (LayerNorm 768, 1e-6) -> 2x2 Spatial PatchMerger.
        merger_ln = torch.empty((cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_vision_res_layernorm(
            residual, fc2_out, w.merger_norm_weight, w.merger_norm_bias, merger_ln, eps=self._eps
        )
        merged = merger_ln.reshape(cap // 4, VISION_MERGER_DIM)
        # Qwen3_5VisionPatchMerger uses exact nn.GELU() (NOT tanh approximation!).
        mid = F.gelu(self.merger_fc1(merged))
        out = self.merger_fc2(mid)
        output_rows = torch.arange(cap // 4, device=dev)
        out.masked_fill_((output_rows >= self.num_features)[:, None], 0)
        return out

    def scratch_tensors(self):
        return (self.interp_idx, self.interp_w, self.positions, self.cu, self.num_patches, self.num_features)


class PreparedVisionGeneration:
    """Validate/sanitize Qwen3.5 image patch uploads, run PreparedVision, and publish features."""

    def __init__(self, encoder: PreparedVision, state, completion, frame, sequence):
        self.encoder = encoder
        self.state = state
        device = completion.records.device
        self.errors = torch.zeros(1, dtype=torch.int32, device=device)
        self.publish = PreparedFeaturePublication(state, encoder.inputs, completion, frame, sequence)

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        max_patches = int(i.vision_pixel_values.shape[0])
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= FEATURES_PER_REQUEST)
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        patch_live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~patch_live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~patch_live[:, None] | ((indices >= 0) & (indices < VISION_POS_EMBEDS))).all()
        valid &= (~patch_live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~patch_live[:, None] | ((positions >= 0) & (positions < max_patches))).all()

        self.errors.copy_((~valid).to(torch.int32))
        clean_pixels = torch.where(valid & patch_live[:, None], pixels, 0.0)
        e.interp_idx.copy_(torch.where(valid & patch_live[:, None], indices, 0))
        e.interp_w.copy_(torch.where(valid & patch_live[:, None], weights, 0.0))
        e.positions.copy_(torch.where(valid & patch_live[:, None], positions, 0))
        e.cu.copy_(torch.where(valid, i.vision_cu_seqlens, 0))
        e.num_patches.copy_(torch.where(valid, count, 0))
        e.num_features.copy_(torch.where(valid, features, 0))

        output = e(clean_pixels)
        feature_live = torch.arange(capacity // 4, device=count.device) < e.num_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        self.errors.copy_(self.errors | (~finite).to(torch.int32) * 64)
        self.publish(output, e.num_features, self.errors)
        return output, self.errors
