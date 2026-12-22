# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT CUDA-graphed 42-layer DotsVisionTransformer with PatchMerge (14x14, merge=2) inputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from .config import FEATURES_PER_REQUEST, PATCH_CAPACITIES
from .cute_kernels import (
    cute_post_trunk_rmsnorm_layernorm,
    cute_residual_rmsnorm_mxfp8,
    cute_vision_patch_and_rope2d,
    cute_vision_qkv_rope_split,
    cute_vision_qkv_rope_split_fp8,
    cute_vision_sm120_fp8_attn,
    supports_sm12x_fused_mxfp8,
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
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device, patches: int = PATCH_CAPACITIES[-1]) -> VisionInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((patches, 1176), torch.float32),
            zeros((patches, 2), torch.int64),
            zeros((2,)),
            zeros((1,)),
            zeros((1,)),
            zeros((1,)) - 1,
            zeros((1,), torch.int64),
            zeros((1,)),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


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
    mlp: MLPScratch
    merged: torch.Tensor
    merger_mid: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("vision patch capacity must be positive and divisible by 4")

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            patches_588=zeros(patches, 588),
            residual=zeros(patches, 1536),
            normalized=zeros(patches, 1536),
            qkv=zeros(patches, 4608),
            query=zeros(patches, 12, 128),
            key=zeros(patches, 12, 128),
            value=zeros(patches, 12, 128),
            attended=zeros(patches, 12, 128),
            projected=zeros(patches, 1536),
            mlp=MLPScratch.allocate(patches, 1536, 4224, device),
            merged=zeros(patches // 4, 6144),
            merger_mid=zeros(patches // 4, 6144),
            output=zeros(patches // 4, 1536),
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
            mlp=self.mlp.rows(patches),
            merged=self.merged[: patches // 4],
            merger_mid=self.merger_mid[: patches // 4],
            output=self.output[: patches // 4],
        )


class PreparedVision:
    """Captured 42-layer DotsVisionTransformer (BF16 or MXFP8 blocks, fused 2D RoPE + varlen)."""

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
        self.capacity = scratch.residual.shape[0]
        self._use_fp8_attn = bool(use_fp8_attn)
        device = scratch.residual.device
        eps = float(weights.config["rms_norm_eps"])

        # Persistent 2D RoPE inverse frequencies for head_dim // 2 = 64 -> 32 freqs per spatial axis.
        inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
        self.inv_freq = persistent_copy(inv)

        self.positions = torch.zeros((self.capacity, 2), dtype=torch.int64, device=device)
        self.cu = torch.zeros((2,), dtype=torch.int32, device=device)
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
        self.patch_norm = PreparedRMSNorm(
            s.residual,
            weights.patch_norm,
            s.normalized,
            eps=eps,
            session=session,
            name=f"{name}.patch_norm",
        ).functional()

        self._eps = eps
        self._fused_mxfp8 = (
            len(weights.layers) > 0
            and isinstance(weights.layers[0].qkv, MXFP8LinearWeight)
            and supports_sm12x_fused_mxfp8(device)
        )
        enc_template = None
        if self._fused_mxfp8:
            self._enc_v_sh, self._enc_sr_sh, self._enc_sm_sh = mxfp8.dense_rows_storage_shapes(self.capacity, 1536)
            enc_template = mxfp8.dense_rows_from_bases(
                torch.zeros(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._enc_sr_sh, dtype=torch.uint8, device=device),
                torch.zeros(self._enc_sm_sh, dtype=torch.uint8, device=device),
            )
        else:
            self._enc_v_sh = self._enc_sr_sh = self._enc_sm_sh = None

        self.blocks = []
        n_layers = len(weights.layers)
        for i, lw in enumerate(weights.layers):
            p = f"{name}.b{i}"
            if self._fused_mxfp8:
                norm1 = lw.norm1
                norm2 = lw.norm2
            else:
                # First block reads from patch_norm output; subsequent blocks fuse residual add + norm1.
                if i == 0:
                    norm1 = PreparedRMSNorm(
                        s.residual, lw.norm1, s.normalized, eps=eps, session=session, name=f"{p}.norm1"
                    ).functional()
                else:
                    norm1 = PreparedRMSNorm(
                        s.residual,
                        lw.norm1,
                        s.normalized,
                        residual=s.mlp.output,
                        eps=eps,
                        session=session,
                        name=f"{p}.norm1",
                    ).functional()
                norm2 = PreparedRMSNorm(
                    s.residual,
                    lw.norm2,
                    s.normalized,
                    residual=s.projected,
                    eps=eps,
                    session=session,
                    name=f"{p}.norm2",
                ).functional()
            qkv = _linear(
                s.normalized,
                lw.qkv,
                s.qkv,
                session=session,
                name=f"{p}.qkv",
                workspace=workspace,
                encoded=enc_template,
            )
            if self._use_fp8_attn:
                attn = None
            else:
                attn = PreparedVarlenAttention(
                    s.query,
                    s.key,
                    s.value,
                    self.cu,
                    s.attended,
                    max_seqlen=self.capacity,
                    session=session,
                    workspace=workspace,
                    name=f"{p}.attn",
                ).functional(session=session)
            proj = _linear(
                s.attended.flatten(1), lw.proj, s.projected, session=session, name=f"{p}.proj", workspace=workspace
            )
            mlp = PreparedMLP(
                s.normalized,
                lw.mlp,
                s.mlp.gate_up,
                s.mlp.intermediate,
                s.mlp.output,
                session=session,
                name=f"{p}.mlp",
                workspace=workspace,
                activation_mode="auto",
                encoded=enc_template,
            ).functional(session=session)
            self.blocks.append((norm1, qkv, attn, proj, norm2, mlp))

        self.merger_fc0 = _linear(
            s.merged,
            weights.merger_fc0_weight,
            s.merger_mid,
            bias=weights.merger_fc0_bias,
            session=session,
            name=f"{name}.merger.0",
            workspace=workspace,
        )
        self.merger_fc2 = _linear(
            s.merger_mid,
            weights.merger_fc2_weight,
            s.output,
            bias=weights.merger_fc2_bias,
            session=session,
            name=f"{name}.merger.2",
            workspace=workspace,
        )
        self._n_layers = n_layers

    def __call__(self, pixels_1176: torch.Tensor) -> torch.Tensor:
        cap = self.capacity
        dev = pixels_1176.device
        # Native SM120 CuTe-DSL: extract frame-0 [cap, 588] BF16 + precompute 2D RoPE cos/sin [cap, 64] FP32.
        patches_588 = torch.empty((cap, 588), dtype=torch.bfloat16, device=dev)
        cos = torch.empty((cap, 64), dtype=torch.float32, device=dev)
        sin = torch.empty((cap, 64), dtype=torch.float32, device=dev)
        cute_vision_patch_and_rope2d(pixels_1176, self.positions, self.inv_freq, patches_588, cos, sin)
        residual = self.patch_norm(self.patch_proj(patches_588))

        if self._use_fp8_attn:
            q_buf = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=dev)
            k_buf = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=dev)
            v_buf = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=dev)
            # Zero once before the 42-layer loop: ragged FP8 FMHA writes only live rows [0, count)
            # and leaves padded tail rows [count, cap) zero across all layers.
            attended_fp8 = torch.zeros((cap, 12, 128), dtype=torch.bfloat16, device=dev)
        else:
            q_buf = torch.empty((cap, 12, 128), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((cap, 12, 128), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((cap, 12, 128), dtype=torch.bfloat16, device=dev)
            attended_fp8 = None

        mlp_out = None
        if self._fused_mxfp8:
            for i, (norm1_w, qkv_proj, attn, out_proj, norm2_w, mlp) in enumerate(self.blocks):
                q_act = torch.empty(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=dev)
                sr_act = torch.empty(self._enc_sr_sh, dtype=torch.uint8, device=dev)
                sm_act = torch.empty(self._enc_sm_sh, dtype=torch.uint8, device=dev)
                cute_residual_rmsnorm_mxfp8(
                    residual, None if i == 0 else mlp_out, norm1_w, q_act, sr_act, sm_act, eps=self._eps
                )
                qkv = qkv_proj(residual, encoded_bases=(q_act, sr_act, sm_act))
                if self._use_fp8_attn:
                    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_buf, k_buf, v_buf)
                    cute_vision_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attended_fp8, cap)
                    attended = attended_fp8
                else:
                    cute_vision_qkv_rope_split(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = attn(q_buf, k_buf, v_buf, self.cu)
                projected = out_proj(attended.flatten(1))

                q_act2 = torch.empty(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=dev)
                sr_act2 = torch.empty(self._enc_sr_sh, dtype=torch.uint8, device=dev)
                sm_act2 = torch.empty(self._enc_sm_sh, dtype=torch.uint8, device=dev)
                cute_residual_rmsnorm_mxfp8(residual, projected, norm2_w, q_act2, sr_act2, sm_act2, eps=self._eps)
                mlp_out = mlp(residual, encoded_bases=(q_act2, sr_act2, sm_act2))
        else:
            for i, (norm1, qkv_proj, attn, out_proj, norm2, mlp) in enumerate(self.blocks):
                normalized = norm1(residual) if i == 0 else norm1(residual, mlp_out)
                qkv = qkv_proj(normalized)
                if self._use_fp8_attn:
                    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_buf, k_buf, v_buf)
                    cute_vision_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attended_fp8, cap)
                    attended = attended_fp8
                else:
                    cute_vision_qkv_rope_split(qkv, cos, sin, q_buf, k_buf, v_buf)
                    attended = attn(q_buf, k_buf, v_buf, self.cu)
                projected = out_proj(attended.flatten(1))
                normalized = norm2(residual, projected)
                mlp_out = mlp(normalized)

        # Native SM120 CuTe-DSL: fuse block-41 residual add + RMSNorm(1e-5) + merger LayerNorm(1e-6) in 1 pass.
        w = self.weights
        ln = torch.empty((cap, 1536), dtype=torch.bfloat16, device=dev)
        cute_post_trunk_rmsnorm_layernorm(residual, mlp_out, w.post_trunk_norm, w.merger_ln_weight, w.merger_ln_bias, ln)
        merged = ln.reshape(cap // 4, 6144)
        mid = F.gelu(self.merger_fc0(merged))
        return self.merger_fc2(mid)

    def scratch_tensors(self):
        return (self.positions, self.cu, self.num_patches, self.num_features)


class PreparedVisionGeneration:
    """Validate/sanitize PatchMerge uploads, run PreparedVision, and publish features."""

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
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features, offset = i.vision_num_patches, i.vision_num_features, i.vision_feature_offset
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count == features * 4)
        valid &= (offset >= 0) & (offset.long() + features.long() <= FEATURES_PER_REQUEST)
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        patch_live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~patch_live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~patch_live[:, None] | ((positions >= 0) & (positions < capacity))).all()

        self.errors.copy_((~valid).to(torch.int32))
        clean_pixels = torch.where(valid & patch_live[:, None], pixels, 0.0)
        e.positions.copy_(torch.where(valid & patch_live[:, None], positions, 0))
        e.cu.copy_(torch.where(valid, i.vision_cu_seqlens, 0))
        e.num_patches.copy_(torch.where(valid, count, 0))
        e.num_features.copy_(torch.where(valid, features, 0))

        output = e(clean_pixels)
        feature_live = torch.arange(capacity // 4, device=count.device) < e.num_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        self.errors.copy_(self.errors | (~finite).to(torch.int32) * 64)
        self.publish(output, e.num_features, self.errors)
