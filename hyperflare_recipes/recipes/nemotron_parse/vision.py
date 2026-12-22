# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT CUDA-graphed 27-layer C-RADIOv4-SO400M + Neck ViT for Nemotron-3.5-Parse.

Supports two precision modes:
  - Lossless BF16 ViT: ``b12x`` ``PreparedVarlenAttention`` (``head_dim = 72``, 16 heads) +
    fused ``cute_res_layernorm(1152, 1e-6)`` + exact ``F.gelu(approximate="none")`` (``4304``).
  - MXFP8 + SM120 FP8-TMA ViT (``--online-mxfp8-scope all-head-fp8kv-fp8vit``):
    fused ``cute_res_layernorm_mxfp8(1152, 1e-6)`` + zero-padded ``72 -> 128`` SM120 FP8 FMHA
    (``compile_sm120_fmha_fp8_ragged_kernel``) + fused ``cute_gelu_exact_mxfp8(4304, 4352)``.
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
    VISION_CLS_TOKENS,
    VISION_HEADS,
    VISION_HEAD_DIM,
    VISION_HIDDEN,
    VISION_INTERMEDIATE,
    VISION_INTERMEDIATE_PAD,
    VISION_LN_EPS,
    VISION_NECK_CONV2_IN,
    VISION_PATCH_FEATURES,
    VISION_SUMMARY_DIM,
)
from .cute_kernels import (
    cute_gelu_exact_mxfp8,
    cute_radio_neck_finalize,
    cute_radio_pos_and_cls,
    cute_radio_qkv_split,
    cute_radio_qkv_split_fp8_pad128,
    cute_radio_sm120_fp8_attn,
    cute_res_layernorm,
    cute_res_layernorm_mxfp8,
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


def _seq_capacity(patches: int) -> int:
    """128-aligned ViT sequence capacity holding `patches + 10` (CLS) tokens cleanly for MXFP8."""
    return ((patches + VISION_CLS_TOKENS + 127) // 128) * 128


@dataclass(frozen=True)
class VisionInputs:
    """Helios `NEMOTRON_PARSE_IMAGE_PREPARATION` upload buffers (up to 13,312 patches)."""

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
            vision_pixel_values=zeros((patches, VISION_PATCH_FEATURES), torch.float32),
            vision_position_ids=zeros((2, 2), torch.int64),
            vision_cu_seqlens=zeros((2,), torch.int32),
            vision_num_patches=zeros((1,), torch.int32),
            vision_num_features=zeros((1,), torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros((1,), torch.int64),
            vision_feature_offset=zeros((1,), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    patch_emb: torch.Tensor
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
    conv1_out: torch.Tensor
    ln1_out: torch.Tensor
    conv2_out: torch.Tensor
    ln2_out: torch.Tensor
    sum_in: torch.Tensor
    sum_out: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device, *, mxfp8_vision: bool = False) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("NemotronParse vision patch capacity must be positive and divisible by 4")
        seq_cap = _seq_capacity(patches)
        inter = VISION_INTERMEDIATE_PAD if mxfp8_vision else VISION_INTERMEDIATE

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            patches=zeros(patches, VISION_PATCH_FEATURES),
            patch_emb=zeros(patches, VISION_HIDDEN),
            residual=zeros(seq_cap, VISION_HIDDEN),
            normalized=zeros(seq_cap, VISION_HIDDEN),
            qkv=zeros(seq_cap, 3 * VISION_HIDDEN),
            query=zeros(seq_cap, VISION_HEADS, VISION_HEAD_DIM),
            key=zeros(seq_cap, VISION_HEADS, VISION_HEAD_DIM),
            value=zeros(seq_cap, VISION_HEADS, VISION_HEAD_DIM),
            attended=zeros(seq_cap, VISION_HEADS, VISION_HEAD_DIM),
            projected=zeros(seq_cap, VISION_HIDDEN),
            mlp_mid=zeros(seq_cap, inter),
            mlp_out=zeros(seq_cap, VISION_HIDDEN),
            conv1_out=zeros(patches, HIDDEN),
            ln1_out=zeros(patches, HIDDEN),
            conv2_out=zeros(patches // 4, HIDDEN),
            ln2_out=zeros(patches // 4, HIDDEN),
            sum_in=zeros(1, VISION_SUMMARY_DIM),
            sum_out=zeros(1, HIDDEN),
            output=zeros(patches // 4 + 1, HIDDEN),
        )

    def rows(self, patches: int) -> VisionScratch:
        seq_cap = _seq_capacity(patches)
        return VisionScratch(
            patches=self.patches[:patches],
            patch_emb=self.patch_emb[:patches],
            residual=self.residual[:seq_cap],
            normalized=self.normalized[:seq_cap],
            qkv=self.qkv[:seq_cap],
            query=self.query[:seq_cap],
            key=self.key[:seq_cap],
            value=self.value[:seq_cap],
            attended=self.attended[:seq_cap],
            projected=self.projected[:seq_cap],
            mlp_mid=self.mlp_mid[:seq_cap],
            mlp_out=self.mlp_out[:seq_cap],
            conv1_out=self.conv1_out[:patches],
            ln1_out=self.ln1_out[:patches],
            conv2_out=self.conv2_out[: patches // 4],
            ln2_out=self.ln2_out[: patches // 4],
            sum_in=self.sum_in,
            sum_out=self.sum_out,
            output=self.output[: patches // 4 + 1],
        )


class PreparedVision:
    """Captured 27-layer C-RADIOv4-SO400M + 4x Horizontal Neck ViT (BF16 or MXFP8+FP8-TMA)."""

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
        self.capacity = int(scratch.patches.shape[0])
        self.seq_cap = int(scratch.residual.shape[0])
        self._use_fp8_attn = bool(use_fp8_attn)
        self._eps = VISION_LN_EPS
        device = scratch.residual.device

        # Sanitized device-side metadata copies filled by PreparedVisionGeneration
        self.pos_meta = torch.zeros((2, 2), dtype=torch.int64, device=device)
        self.cu = torch.zeros((2,), dtype=torch.int32, device=device)
        self.num_patches = torch.zeros((1,), dtype=torch.int32, device=device)
        self.num_features = torch.zeros((1,), dtype=torch.int32, device=device)

        s = scratch
        self.patch_proj = _linear(
            s.patches,
            weights.embedder_weight,
            s.patch_emb,
            bias=None,
            session=session,
            name=f"{name}.embedder",
            workspace=workspace,
        )

        self._fused_mxfp8 = len(weights.blocks) > 0 and isinstance(weights.blocks[0].qkv_weight, MXFP8LinearWeight)
        enc_1152 = enc_4352 = None
        if self._fused_mxfp8:
            self._e1152_v, self._e1152_sr, self._e1152_sm = mxfp8.dense_rows_storage_shapes(self.seq_cap, VISION_HIDDEN)
            enc_1152 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e1152_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e1152_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e1152_sm, dtype=torch.uint8, device=device),
            )
            self._e4352_v, self._e4352_sr, self._e4352_sm = mxfp8.dense_rows_storage_shapes(
                self.seq_cap, VISION_INTERMEDIATE_PAD
            )
            enc_4352 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e4352_v, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(self._e4352_sr, dtype=torch.uint8, device=device),
                torch.zeros(self._e4352_sm, dtype=torch.uint8, device=device),
            )
        else:
            self._e1152_v = self._e1152_sr = self._e1152_sm = None
            self._e4352_v = self._e4352_sr = self._e4352_sm = None

        self.attn = (
            None
            if self._use_fp8_attn
            else PreparedVarlenAttention(
                s.query,
                s.key,
                s.value,
                self.cu,
                s.attended,
                max_seqlen=self.seq_cap,
                session=session,
                workspace=workspace,
                name=f"{name}.attn",
            ).functional(session=session)
        )

        blocks = []
        for i, blk in enumerate(weights.blocks):
            if self._fused_mxfp8:
                # When `encoded` is supplied to QuantizedProjection, bias must be None and added by caller
                # (fc1 bias is fused inside cute_gelu_exact_mxfp8).
                qkv_proj = _linear(
                    s.normalized, blk.qkv_weight, s.qkv, bias=None,
                    session=session, name=f"{name}.b{i}.qkv", workspace=workspace, encoded=enc_1152,
                )
                out_proj = _linear(
                    s.attended.flatten(1), blk.proj_weight, s.projected, bias=blk.proj_bias,
                    session=session, name=f"{name}.b{i}.proj", workspace=workspace,
                )
                fc1_proj = _linear(
                    s.normalized, blk.fc1_weight, s.mlp_mid, bias=None,
                    session=session, name=f"{name}.b{i}.fc1", workspace=workspace, encoded=enc_1152,
                )
                fc2_proj = _linear(
                    s.mlp_mid, blk.fc2_weight, s.mlp_out, bias=None,
                    session=session, name=f"{name}.b{i}.fc2", workspace=workspace, encoded=enc_4352,
                )
            else:
                qkv_proj = _linear(
                    s.normalized, blk.qkv_weight, s.qkv, bias=blk.qkv_bias,
                    session=session, name=f"{name}.b{i}.qkv", workspace=workspace,
                )
                out_proj = _linear(
                    s.attended.flatten(1), blk.proj_weight, s.projected, bias=blk.proj_bias,
                    session=session, name=f"{name}.b{i}.proj", workspace=workspace,
                )
                fc1_proj = _linear(
                    s.normalized, blk.fc1_weight, s.mlp_mid, bias=blk.fc1_bias,
                    session=session, name=f"{name}.b{i}.fc1", workspace=workspace,
                )
                fc2_proj = _linear(
                    s.mlp_mid, blk.fc2_weight, s.mlp_out, bias=blk.fc2_bias,
                    session=session, name=f"{name}.b{i}.fc2", workspace=workspace,
                )
            blocks.append((blk, qkv_proj, out_proj, fc1_proj, fc2_proj))
        self.blocks = tuple(blocks)

        # Neck linear projections (always lossless BF16)
        self.conv1_proj = _linear(
            s.residual[VISION_CLS_TOKENS : VISION_CLS_TOKENS + self.capacity],
            weights.conv1_weight,
            s.conv1_out,
            bias=weights.conv1_bias,
            session=session,
            name=f"{name}.neck.conv1",
            workspace=workspace,
        )
        self.conv2_proj = _linear(
            s.ln1_out.reshape(self.capacity // 4, VISION_NECK_CONV2_IN),
            weights.conv2_weight,
            s.conv2_out,
            bias=None,
            session=session,
            name=f"{name}.neck.conv2",
            workspace=workspace,
        )
        self.sum_proj = _linear(
            s.sum_in,
            weights.sum_proj_weight,
            s.sum_out,
            bias=weights.sum_proj_bias,
            session=session,
            name=f"{name}.neck.sum_proj",
            workspace=workspace,
        )

    def __call__(self, clean_pixels: torch.Tensor) -> torch.Tensor:
        w = self.weights
        cap = self.capacity
        seq_cap = self.seq_cap
        dev = clean_pixels.device

        # 1. Patch embedder [cap, 768] -> [cap, 1152] + content-normalized 2D pos_embed + 10 CLS prepend
        patch_emb = self.patch_proj(clean_pixels.to(torch.bfloat16))
        residual = torch.empty((seq_cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_radio_pos_and_cls(
            patch_emb, w.pos_embed_t, w.cls_token, self.pos_meta.reshape(-1), self.num_patches, residual
        )

        # 2. 27 C-RADIOv4-SO400M ViT blocks
        if self._use_fp8_attn:
            q_buf = torch.empty((seq_cap, VISION_HEADS, 128), dtype=torch.float8_e4m3fn, device=dev)
            k_buf = torch.empty((seq_cap, VISION_HEADS, 128), dtype=torch.float8_e4m3fn, device=dev)
            v_buf = torch.empty((seq_cap, VISION_HEADS, 128), dtype=torch.float8_e4m3fn, device=dev)
            attn_pad = torch.empty((seq_cap, VISION_HEADS, 128), dtype=torch.bfloat16, device=dev)
            attended = torch.empty((seq_cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
        else:
            q_buf = torch.empty((seq_cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((seq_cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((seq_cap, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            attn_pad = attended = None

        fc2_out = None
        if self._fused_mxfp8:
            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj) in enumerate(self.blocks):
                q_1 = torch.empty(self._e1152_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_1 = torch.empty(self._e1152_sr, dtype=torch.uint8, device=dev)
                sm_1 = torch.empty(self._e1152_sm, dtype=torch.uint8, device=dev)
                cute_res_layernorm_mxfp8(
                    residual, None if i == 0 else fc2_out, blk.norm1_weight, blk.norm1_bias,
                    q_1, sr_1, sm_1, eps=self._eps,
                )
                qkv = qkv_proj(residual, encoded_bases=(q_1, sr_1, sm_1)) + blk.qkv_bias
                if self._use_fp8_attn:
                    cute_radio_qkv_split_fp8_pad128(qkv, q_buf, k_buf, v_buf)
                    cute_radio_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attn_pad, attended, seq_cap)
                    projected = out_proj(attended)
                else:
                    cute_radio_qkv_split(qkv, q_buf, k_buf, v_buf)
                    att = self.attn(q_buf, k_buf, v_buf, self.cu)
                    projected = out_proj(att.flatten(1))

                q_2 = torch.empty(self._e1152_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_2 = torch.empty(self._e1152_sr, dtype=torch.uint8, device=dev)
                sm_2 = torch.empty(self._e1152_sm, dtype=torch.uint8, device=dev)
                cute_res_layernorm_mxfp8(
                    residual, projected, blk.norm2_weight, blk.norm2_bias,
                    q_2, sr_2, sm_2, eps=self._eps,
                )
                fc1_out = fc1_proj(residual, encoded_bases=(q_2, sr_2, sm_2))
                q_m = torch.empty(self._e4352_v, dtype=torch.float8_e4m3fn, device=dev)
                sr_m = torch.empty(self._e4352_sr, dtype=torch.uint8, device=dev)
                sm_m = torch.empty(self._e4352_sm, dtype=torch.uint8, device=dev)
                cute_gelu_exact_mxfp8(fc1_out, blk.fc1_bias, q_m, sr_m, sm_m, real_dim=VISION_INTERMEDIATE)
                fc2_out = fc2_proj(fc1_out, encoded_bases=(q_m, sr_m, sm_m)) + blk.fc2_bias
        else:
            norm_buf = torch.empty((seq_cap, VISION_HIDDEN), dtype=torch.bfloat16, device=dev)
            for i, (blk, qkv_proj, out_proj, fc1_proj, fc2_proj) in enumerate(self.blocks):
                cute_res_layernorm(
                    residual, None if i == 0 else fc2_out, blk.norm1_weight, blk.norm1_bias,
                    norm_buf, eps=self._eps,
                )
                qkv = qkv_proj(norm_buf)
                if self._use_fp8_attn:
                    cute_radio_qkv_split_fp8_pad128(qkv, q_buf, k_buf, v_buf)
                    cute_radio_sm120_fp8_attn(q_buf, k_buf, v_buf, self.cu, attn_pad, attended, seq_cap)
                    projected = out_proj(attended)
                else:
                    cute_radio_qkv_split(qkv, q_buf, k_buf, v_buf)
                    att = self.attn(q_buf, k_buf, v_buf, self.cu)
                    projected = out_proj(att.flatten(1))

                cute_res_layernorm(
                    residual, projected, blk.norm2_weight, blk.norm2_bias,
                    norm_buf, eps=self._eps,
                )
                fc1_out = fc1_proj(norm_buf)
                fc2_out = fc2_proj(F.gelu(fc1_out, approximate="none"))

        # Final block-26 residual add
        residual = residual + fc2_out

        # 3. RADIO Neck:
        #   - spatial features [10 : 10 + cap] -> conv1(1152->1024) -> LN1(1e-6) -> 4x horiz conv2(4096->1024) -> LN2(1e-6)
        #   - summary tokens [0 : 2] flattened [1, 2304] -> sum_proj(2304->1024) -> LN3(1e-6)
        #   - finalize: out[0..nf-2] = feats, out[nf-1] = summary, out[nf..] = 0
        spatial = residual[VISION_CLS_TOKENS : VISION_CLS_TOKENS + cap].contiguous()
        c1 = self.conv1_proj(spatial)
        ln1_out = torch.empty((cap, HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_res_layernorm(c1, None, w.ln1_weight, w.ln1_bias, ln1_out, eps=self._eps)

        c2 = self.conv2_proj(ln1_out.reshape(cap // 4, VISION_NECK_CONV2_IN))
        ln2_out = torch.empty((cap // 4, HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_res_layernorm(c2, None, w.ln2_weight, w.ln2_bias, ln2_out, eps=self._eps)

        sum_in = residual[:2].reshape(1, VISION_SUMMARY_DIM).contiguous()
        s_raw = self.sum_proj(sum_in)
        sum_out = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_res_layernorm(s_raw, None, w.ln3_weight, w.ln3_bias, sum_out, eps=self._eps)

        out = torch.empty((cap // 4 + 1, HIDDEN), dtype=torch.bfloat16, device=dev)
        cute_radio_neck_finalize(ln2_out, sum_out, self.num_features, out)
        return out

    def scratch_tensors(self):
        return (self.pos_meta, self.cu, self.num_patches, self.num_features)


class PreparedVisionGeneration:
    """Validate/sanitize NemotronParse NaViT image uploads, run PreparedVision, and publish features."""

    def __init__(self, encoder: PreparedVision, state, completion, frame, sequence):
        self.encoder = encoder
        self.state = state
        device = completion.records.device
        self.errors = torch.zeros(1, dtype=torch.int32, device=device)
        self.safe_meta = persistent_copy(torch.tensor([[16, 64], [16, 64]], dtype=torch.int64, device=device))
        self.publish = PreparedFeaturePublication(state, encoder.inputs, completion, frame, sequence)

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count = i.vision_num_patches
        features = i.vision_num_features
        offset = i.vision_feature_offset

        h_pad = i.vision_position_ids[0, 0]
        w_pad = i.vision_position_ids[0, 1]
        ch = i.vision_position_ids[1, 0]
        cw = i.vision_position_ids[1, 1]

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= (features == count // 4 + 1)
        valid &= (h_pad > 0) & (h_pad <= 2048) & (h_pad % 16 == 0)
        valid &= (w_pad > 0) & (w_pad <= 1664) & (w_pad % 64 == 0)
        valid &= (ch > 0) & (ch <= h_pad) & (cw > 0) & (cw <= w_pad)
        valid &= ((h_pad // 16) * (w_pad // 16) == count.long())
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= FEATURES_PER_REQUEST)
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count + VISION_CLS_TOKENS)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        patch_live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        valid &= (~patch_live[:, None] | torch.isfinite(pixels)).all()

        self.errors.copy_((~valid).to(torch.int32))
        clean_pixels = torch.where(valid & patch_live[:, None], pixels, 0.0)
        e.pos_meta.copy_(torch.where(valid, i.vision_position_ids, self.safe_meta))
        e.cu.copy_(torch.where(valid, i.vision_cu_seqlens, 0))
        e.num_patches.copy_(torch.where(valid, count, 0))
        e.num_features.copy_(torch.where(valid, features, 0))

        output = e(clean_pixels)
        feature_live = torch.arange(capacity // 4 + 1, device=count.device) < e.num_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        self.errors.copy_(self.errors | (~finite).to(torch.int32) * 64)
        self.publish(output, e.num_features, self.errors)
        return output, self.errors
