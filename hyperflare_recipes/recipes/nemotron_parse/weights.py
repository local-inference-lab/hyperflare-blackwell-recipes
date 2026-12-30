# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DirectWeightLoader weight loading for Nemotron-3.5-Parse (BF16 and MXFP8 W8A8).

Zero-copy stacked persistent layouts power the 10-layer persistent SM120 decode megakernel
in both MXFP8 and BF16 modes while handing direct views to batched and prefill layers.
Embeddings, norms, biases, RADIO patch_embed, FP32 pos_embed, RADIO neck projections, and
the 1-step MTP extra_proj/extra_heads stay in BF16/FP32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    HIDDEN,
    INTERMEDIATE,
    KV_DIM,
    NUM_LAYERS,
    Q_DIM,
    QKV_DIM,
    VISION_CLS_TOKENS,
    VISION_DEPTH,
    VISION_HIDDEN,
    VISION_INTERMEDIATE,
    VISION_INTERMEDIATE_PAD,
    VISION_NECK_CONV2_IN,
    VISION_PATCH_FEATURES,
    VISION_POS_GRID,
    VISION_SUMMARY_DIM,
    VOCABULARY,
    NemotronParseConfig,
)
from .cute_decode_megakernel import StackedNemotron10LWeights


def expected_checkpoint_shapes(*, vision: bool = True, mtp: bool = True) -> dict[str, tuple[int, ...]]:
    """Return the exact expected safetensors key -> shape map for Nemotron-3.5-Parse (510 keys)."""
    expected: dict[str, tuple[int, ...]] = {
        "decoder.embed_tokens.weight": (VOCABULARY, HIDDEN),
        "decoder.layernorm_embedding.weight": (HIDDEN,),
        "decoder.layernorm_embedding.bias": (HIDDEN,),
        "decoder.layer_norm.weight": (HIDDEN,),
        "decoder.layer_norm.bias": (HIDDEN,),
    }
    if mtp:
        expected["decoder.extra_proj.0.weight"] = (HIDDEN, HIDDEN)
        expected["decoder.extra_proj.0.bias"] = (HIDDEN,)
        expected["decoder.extra_heads.0.weight"] = (HIDDEN, HIDDEN)
        expected["decoder.extra_heads.0.bias"] = (HIDDEN,)

    for i in range(NUM_LAYERS):
        p = f"decoder.layers.{i}"
        expected[f"{p}.self_attn_layer_norm.weight"] = (HIDDEN,)
        expected[f"{p}.self_attn_layer_norm.bias"] = (HIDDEN,)
        expected[f"{p}.self_attn.q_proj.weight"] = (Q_DIM, HIDDEN)
        expected[f"{p}.self_attn.q_proj.bias"] = (Q_DIM,)
        expected[f"{p}.self_attn.k_proj.weight"] = (KV_DIM, HIDDEN)
        expected[f"{p}.self_attn.k_proj.bias"] = (KV_DIM,)
        expected[f"{p}.self_attn.v_proj.weight"] = (KV_DIM, HIDDEN)
        expected[f"{p}.self_attn.v_proj.bias"] = (KV_DIM,)
        expected[f"{p}.self_attn.out_proj.weight"] = (HIDDEN, Q_DIM)
        expected[f"{p}.self_attn.out_proj.bias"] = (HIDDEN,)
        expected[f"{p}.final_layer_norm.weight"] = (HIDDEN,)
        expected[f"{p}.final_layer_norm.bias"] = (HIDDEN,)
        expected[f"{p}.fc1.weight"] = (INTERMEDIATE, HIDDEN)
        expected[f"{p}.fc1.bias"] = (INTERMEDIATE,)
        expected[f"{p}.fc2.weight"] = (HIDDEN, INTERMEDIATE)
        expected[f"{p}.fc2.bias"] = (HIDDEN,)

    if vision:
        rp = "encoder.model_encoder.radio_model"
        expected[f"{rp}.input_conditioner.norm_mean"] = (3, 1, 1)
        expected[f"{rp}.input_conditioner.norm_std"] = (3, 1, 1)
        expected[f"{rp}.summary_idxs"] = (2,)
        expected[f"{rp}.model.patch_generator.cls_token.token"] = (VISION_CLS_TOKENS, VISION_HIDDEN)
        expected[f"{rp}.model.patch_generator.embedder.weight"] = (VISION_HIDDEN, VISION_PATCH_FEATURES)
        expected[f"{rp}.model.patch_generator.pos_embed"] = (1, VISION_POS_GRID * VISION_POS_GRID, VISION_HIDDEN)
        for b in range(VISION_DEPTH):
            bp = f"{rp}.model.blocks.{b}"
            expected[f"{bp}.norm1.weight"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm1.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.attn.qkv.weight"] = (3 * VISION_HIDDEN, VISION_HIDDEN)
            expected[f"{bp}.attn.qkv.bias"] = (3 * VISION_HIDDEN,)
            expected[f"{bp}.attn.proj.weight"] = (VISION_HIDDEN, VISION_HIDDEN)
            expected[f"{bp}.attn.proj.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm2.weight"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm2.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.mlp.fc1.weight"] = (VISION_INTERMEDIATE, VISION_HIDDEN)
            expected[f"{bp}.mlp.fc1.bias"] = (VISION_INTERMEDIATE,)
            expected[f"{bp}.mlp.fc2.weight"] = (VISION_HIDDEN, VISION_INTERMEDIATE)
            expected[f"{bp}.mlp.fc2.bias"] = (VISION_HIDDEN,)
        expected["encoder.conv1.weight"] = (HIDDEN, VISION_HIDDEN, 1)
        expected["encoder.conv1.bias"] = (HIDDEN,)
        expected["encoder.layer_norm1.weight"] = (HIDDEN,)
        expected["encoder.layer_norm1.bias"] = (HIDDEN,)
        expected["encoder.conv2.weight"] = (HIDDEN, HIDDEN, 1, 4)
        expected["encoder.layer_norm2.weight"] = (HIDDEN,)
        expected["encoder.layer_norm2.bias"] = (HIDDEN,)
        expected["encoder.sum_proj.weight"] = (HIDDEN, VISION_SUMMARY_DIM)
        expected["encoder.sum_proj.bias"] = (HIDDEN,)
        expected["encoder.layer_norm3.weight"] = (HIDDEN,)
        expected["encoder.layer_norm3.bias"] = (HIDDEN,)
    return expected


def verify_checkpoint_manifest(manifest, *, vision: bool = True, mtp: bool = True) -> dict[str, int]:
    """Validate all 510 safetensors keys and shapes before GPU allocation."""
    expected = expected_checkpoint_shapes(vision=vision, mtp=mtp)
    present = {name: tuple(info.shape) for name, info in manifest.tensors.items()}
    missing = sorted(k for k in expected if k not in present)
    mismatched = sorted(
        f"{k}: got {present[k]}, expected {expected[k]}"
        for k in expected
        if k in present and present[k] != expected[k]
    )
    unexpected = sorted(
        k
        for k in present
        if k not in expected
        and (vision or not k.startswith("encoder."))
        and (mtp or not k.startswith(("decoder.extra_proj.", "decoder.extra_heads.")))
    )
    if missing or mismatched or unexpected:
        parts = []
        if missing:
            parts.append(f"missing ({len(missing)}): {missing[:5]}")
        if mismatched:
            parts.append(f"shape mismatch ({len(mismatched)}): {mismatched[:5]}")
        if unexpected:
            parts.append(f"unexpected ({len(unexpected)}): {unexpected[:5]}")
        raise ValueError("Nemotron-3.5-Parse checkpoint verification failed: " + "; ".join(parts))
    return {"checked": len(expected), "total_in_manifest": len(present)}


@weight_container((
    "self_attn_ln_w",
    "self_attn_ln_b",
    "qkv_proj",
    "qkv_bias",
    "out_proj",
    "out_bias",
    "final_ln_w",
    "final_ln_b",
    "fc1",
    "fc1_bias",
    "fc2",
    "fc2_bias",
))
@dataclass(frozen=True)
class DecoderLayerWeights:
    layer_idx: int
    self_attn_ln_w: torch.Tensor
    self_attn_ln_b: torch.Tensor
    qkv_proj: torch.Tensor | MXFP8LinearWeight
    qkv_bias: torch.Tensor
    out_proj: torch.Tensor | MXFP8LinearWeight
    out_bias: torch.Tensor
    final_ln_w: torch.Tensor
    final_ln_b: torch.Tensor
    fc1: torch.Tensor | MXFP8LinearWeight
    fc1_bias: torch.Tensor
    fc2: torch.Tensor | MXFP8LinearWeight
    fc2_bias: torch.Tensor


@weight_container(("extra_proj_w", "extra_proj_b", "extra_head_w", "extra_head_b"))
@dataclass(frozen=True)
class MTPHeadWeights:
    """Lossless BF16 1-step MTP head (`extra_proj[0]` and `extra_heads[0]`)."""

    extra_proj_w: torch.Tensor
    extra_proj_b: torch.Tensor
    extra_head_w: torch.Tensor
    extra_head_b: torch.Tensor


@weight_container((
    "norm1_weight",
    "norm1_bias",
    "qkv_weight",
    "qkv_bias",
    "proj_weight",
    "proj_bias",
    "norm2_weight",
    "norm2_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
))
@dataclass(frozen=True)
class VisionBlockWeights:
    norm1_weight: torch.Tensor
    norm1_bias: torch.Tensor
    qkv_weight: torch.Tensor | MXFP8LinearWeight
    qkv_bias: torch.Tensor
    proj_weight: torch.Tensor | MXFP8LinearWeight
    proj_bias: torch.Tensor
    norm2_weight: torch.Tensor
    norm2_bias: torch.Tensor
    fc1_weight: torch.Tensor | MXFP8LinearWeight
    fc1_bias: torch.Tensor
    fc2_weight: torch.Tensor | MXFP8LinearWeight
    fc2_bias: torch.Tensor


@weight_container((
    "cls_token",
    "embedder_weight",
    "pos_embed_t",
    "blocks",
    "conv1_weight",
    "conv1_bias",
    "ln1_weight",
    "ln1_bias",
    "conv2_weight",
    "ln2_weight",
    "ln2_bias",
    "sum_proj_weight",
    "sum_proj_bias",
    "ln3_weight",
    "ln3_bias",
))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    cls_token: torch.Tensor          # [10, 1152] BF16
    embedder_weight: torch.Tensor    # [1152, 768] BF16
    pos_embed_t: torch.Tensor        # [128, 1152, 128] FP32 (transposed for separable 1D matmuls)
    blocks: tuple[VisionBlockWeights, ...]
    conv1_weight: torch.Tensor       # [1024, 1152] BF16
    conv1_bias: torch.Tensor         # [1024] BF16
    ln1_weight: torch.Tensor         # [1024] BF16
    ln1_bias: torch.Tensor           # [1024] BF16
    conv2_weight: torch.Tensor       # [1024, 4096] BF16 (folded [1024, 1024, 1, 4])
    ln2_weight: torch.Tensor         # [1024] BF16
    ln2_bias: torch.Tensor           # [1024] BF16
    sum_proj_weight: torch.Tensor    # [1024, 2304] BF16
    sum_proj_bias: torch.Tensor      # [1024] BF16
    ln3_weight: torch.Tensor         # [1024] BF16
    ln3_bias: torch.Tensor           # [1024] BF16


@weight_container((
    "embedding",
    "ln_emb_w",
    "ln_emb_b",
    "layers",
    "norm",
    "norm_bias",
    "head",
    "draft",
    "vision",
))
@dataclass(frozen=True)
class ModelWeights:
    config: NemotronParseConfig
    shard: TensorParallelShard
    embedding: torch.Tensor          # [72512, 1024] BF16
    ln_emb_w: torch.Tensor           # [1024] BF16
    ln_emb_b: torch.Tensor           # [1024] BF16
    layers: tuple[DecoderLayerWeights, ...]
    norm: torch.Tensor               # final layer_norm.weight [1024] BF16
    norm_bias: torch.Tensor          # final layer_norm.bias [1024] BF16
    head: torch.Tensor | MXFP8LinearWeight
    draft: MTPHeadWeights | None
    vision: VisionWeights | None
    allocated_bytes: int
    stacked_llm: StackedNemotron10LWeights | None = None

    @classmethod
    def load(
        cls,
        manifest,
        config: NemotronParseConfig,
        device: torch.device,
        *,
        vision: bool = True,
        mtp: bool = True,
        progress=None,
    ) -> ModelWeights:
        effective_mtp = bool(mtp and config.has_mtp)
        verify_checkpoint_manifest(manifest, vision=vision, mtp=effective_mtp)
        shard = TensorParallelShard(0, 1)
        before = torch.cuda.memory_allocated(device)

        def to_bf16(t: torch.Tensor, *, temporary: bool = False) -> torch.Tensor:
            if temporary:
                return t.to(torch.bfloat16).contiguous()
            out = persistent_empty(tuple(t.shape), dtype=torch.bfloat16, device=device)
            out.copy_(t.to(torch.bfloat16))
            return out

        def maybe_quantize_vit(mat_bf16: torch.Tensor, quantize: bool) -> torch.Tensor | MXFP8LinearWeight:
            if not quantize:
                out = persistent_empty(tuple(mat_bf16.shape), dtype=torch.bfloat16, device=device)
                out.copy_(mat_bf16)
                del mat_bf16
                return out
            q = quantize_bf16_linear_as_mxfp8(mat_bf16)
            del mat_bf16
            return q

        with DirectWeightLoader(
            manifest,
            device,
            prefixes=("decoder.",),
            progress=progress,
            progress_label="Load Nemotron-3.5-Parse decoder weights",
        ) as loader:
            top_keys = [
                "decoder.embed_tokens.weight",
                "decoder.layernorm_embedding.weight",
                "decoder.layernorm_embedding.bias",
                "decoder.layer_norm.weight",
                "decoder.layer_norm.bias",
            ]
            if effective_mtp:
                top_keys.extend(
                    (
                        "decoder.extra_proj.0.weight",
                        "decoder.extra_proj.0.bias",
                        "decoder.extra_heads.0.weight",
                        "decoder.extra_heads.0.bias",
                    )
                )
            top_raw = loader.load_tensors(tuple(top_keys), temporary=True)
            embedding = to_bf16(top_raw[0])
            ln_emb_w = to_bf16(top_raw[1])
            ln_emb_b = to_bf16(top_raw[2])
            final_ln_w = to_bf16(top_raw[3])
            final_ln_b = to_bf16(top_raw[4])

            if config.mxfp8_head:
                head = quantize_bf16_linear_as_mxfp8(embedding)
            else:
                # True weight tying (0 extra VRAM for 72,512 x 1,024 = 148.5 MB)
                head = embedding

            draft = None
            if effective_mtp:
                draft = MTPHeadWeights(
                    extra_proj_w=to_bf16(top_raw[5]),
                    extra_proj_b=to_bf16(top_raw[6]),
                    extra_head_w=to_bf16(top_raw[7]),
                    extra_head_b=to_bf16(top_raw[8]),
                )
            del top_raw

            ln1_w_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            ln1_b_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            ln2_w_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            ln2_b_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            b_qkv_all = persistent_empty((NUM_LAYERS, QKV_DIM), dtype=torch.bfloat16, device=device)
            b_o_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            b_fc1_all = persistent_empty((NUM_LAYERS, INTERMEDIATE), dtype=torch.bfloat16, device=device)
            b_fc2_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)

            if config.online_mxfp8:
                def alloc_stacked_mxfp8(count: int, m: int, k: int):
                    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
                    return (
                        persistent_empty((count, *v_sh), dtype=torch.float8_e4m3fn, device=device),
                        persistent_empty((count, *sr_sh), dtype=torch.uint8, device=device),
                        persistent_empty((count, *sm_sh), dtype=torch.uint8, device=device),
                    )

                w_qkv_all, sr_qkv_all, sm_qkv_all = alloc_stacked_mxfp8(NUM_LAYERS, QKV_DIM, HIDDEN)
                w_o_all, sr_o_all, sm_o_all = alloc_stacked_mxfp8(NUM_LAYERS, HIDDEN, Q_DIM)
                w_fc1_all, sr_fc1_all, sm_fc1_all = alloc_stacked_mxfp8(NUM_LAYERS, INTERMEDIATE, HIDDEN)
                w_fc2_all, sr_fc2_all, sm_fc2_all = alloc_stacked_mxfp8(NUM_LAYERS, HIDDEN, INTERMEDIATE)

                def store_proj(mat: torch.Tensor, w_all, sr_all, sm_all, idx: int) -> MXFP8LinearWeight:
                    rows, cols = mat.shape
                    q = quantize_mxfp8_rows_torch(mat, retain_scale_rows=True)
                    w_all[idx].copy_(q.values)
                    sr_all[idx].copy_(q.scale_rows)
                    sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
                    del q
                    view = mxfp8.dense_rows_from_bases(w_all[idx], sr_all[idx], sm_all[idx])
                    return MXFP8LinearWeight(view, cols, cols, rows)
            else:
                w_qkv_all = persistent_empty((NUM_LAYERS, QKV_DIM, HIDDEN), dtype=torch.bfloat16, device=device)
                w_o_all = persistent_empty((NUM_LAYERS, HIDDEN, Q_DIM), dtype=torch.bfloat16, device=device)
                w_fc1_all = persistent_empty((NUM_LAYERS, INTERMEDIATE, HIDDEN), dtype=torch.bfloat16, device=device)
                w_fc2_all = persistent_empty((NUM_LAYERS, HIDDEN, INTERMEDIATE), dtype=torch.bfloat16, device=device)
                sr_qkv_all = sm_qkv_all = sr_o_all = sm_o_all = None
                sr_fc1_all = sm_fc1_all = sr_fc2_all = sm_fc2_all = None

                def store_proj(mat: torch.Tensor, w_all, sr_all, sm_all, idx: int) -> torch.Tensor:
                    del sr_all, sm_all
                    w_all[idx].copy_(mat)
                    return w_all[idx]

            dec_layers: list[DecoderLayerWeights] = []
            for i in range(NUM_LAYERS):
                p = f"decoder.layers.{i}"
                (
                    ln1_w_r,
                    ln1_b_r,
                    ln2_w_r,
                    ln2_b_r,
                    qw_r,
                    kw_r,
                    vw_r,
                    qb_r,
                    kb_r,
                    vb_r,
                    ow_r,
                    ob_r,
                    f1w_r,
                    f1b_r,
                    f2w_r,
                    f2b_r,
                ) = loader.load_tensors(
                    (
                        f"{p}.self_attn_layer_norm.weight",
                        f"{p}.self_attn_layer_norm.bias",
                        f"{p}.final_layer_norm.weight",
                        f"{p}.final_layer_norm.bias",
                        f"{p}.self_attn.q_proj.weight",
                        f"{p}.self_attn.k_proj.weight",
                        f"{p}.self_attn.v_proj.weight",
                        f"{p}.self_attn.q_proj.bias",
                        f"{p}.self_attn.k_proj.bias",
                        f"{p}.self_attn.v_proj.bias",
                        f"{p}.self_attn.out_proj.weight",
                        f"{p}.self_attn.out_proj.bias",
                        f"{p}.fc1.weight",
                        f"{p}.fc1.bias",
                        f"{p}.fc2.weight",
                        f"{p}.fc2.bias",
                    ),
                    temporary=True,
                )
                ln1_w_all[i].copy_(ln1_w_r.to(torch.bfloat16))
                ln1_b_all[i].copy_(ln1_b_r.to(torch.bfloat16))
                ln2_w_all[i].copy_(ln2_w_r.to(torch.bfloat16))
                ln2_b_all[i].copy_(ln2_b_r.to(torch.bfloat16))

                qkv_cat = torch.cat(
                    (
                        to_bf16(qw_r, temporary=True),
                        to_bf16(kw_r, temporary=True),
                        to_bf16(vw_r, temporary=True),
                    ),
                    dim=0,
                )
                qkv_w = store_proj(qkv_cat, w_qkv_all, sr_qkv_all, sm_qkv_all, i)
                del qkv_cat

                b_qkv_all[i].copy_(
                    torch.cat(
                        (
                            qb_r.to(torch.bfloat16),
                            kb_r.to(torch.bfloat16),
                            vb_r.to(torch.bfloat16),
                        ),
                        dim=0,
                    )
                )

                o_proj = store_proj(to_bf16(ow_r, temporary=True), w_o_all, sr_o_all, sm_o_all, i)
                b_o_all[i].copy_(ob_r.to(torch.bfloat16))

                fc1 = store_proj(to_bf16(f1w_r, temporary=True), w_fc1_all, sr_fc1_all, sm_fc1_all, i)
                b_fc1_all[i].copy_(f1b_r.to(torch.bfloat16))

                fc2 = store_proj(to_bf16(f2w_r, temporary=True), w_fc2_all, sr_fc2_all, sm_fc2_all, i)
                b_fc2_all[i].copy_(f2b_r.to(torch.bfloat16))
                del (
                    ln1_w_r,
                    ln1_b_r,
                    ln2_w_r,
                    ln2_b_r,
                    qw_r,
                    kw_r,
                    vw_r,
                    qb_r,
                    kb_r,
                    vb_r,
                    ow_r,
                    ob_r,
                    f1w_r,
                    f1b_r,
                    f2w_r,
                    f2b_r,
                )

                dec_layers.append(
                    DecoderLayerWeights(
                        layer_idx=i,
                        self_attn_ln_w=ln1_w_all[i],
                        self_attn_ln_b=ln1_b_all[i],
                        qkv_proj=qkv_w,
                        qkv_bias=b_qkv_all[i],
                        out_proj=o_proj,
                        out_bias=b_o_all[i],
                        final_ln_w=ln2_w_all[i],
                        final_ln_b=ln2_b_all[i],
                        fc1=fc1,
                        fc1_bias=b_fc1_all[i],
                        fc2=fc2,
                        fc2_bias=b_fc2_all[i],
                    )
                )

            stacked_llm = StackedNemotron10LWeights(
                is_mxfp8=bool(config.online_mxfp8),
                ln_emb_w=ln_emb_w,
                ln_emb_b=ln_emb_b,
                final_ln_w=final_ln_w,
                final_ln_b=final_ln_b,
                ln1_w_all=ln1_w_all,
                ln1_b_all=ln1_b_all,
                ln2_w_all=ln2_w_all,
                ln2_b_all=ln2_b_all,
                w_qkv_all=w_qkv_all.view(torch.uint8) if config.online_mxfp8 else w_qkv_all,
                s_qkv_all=sm_qkv_all,
                b_qkv_all=b_qkv_all,
                w_o_all=w_o_all.view(torch.uint8) if config.online_mxfp8 else w_o_all,
                s_o_all=sm_o_all,
                b_o_all=b_o_all,
                w_fc1_all=w_fc1_all.view(torch.uint8) if config.online_mxfp8 else w_fc1_all,
                s_fc1_all=sm_fc1_all,
                b_fc1_all=b_fc1_all,
                w_fc2_all=w_fc2_all.view(torch.uint8) if config.online_mxfp8 else w_fc2_all,
                s_fc2_all=sm_fc2_all,
                b_fc2_all=b_fc2_all,
            )

        vision_weights = None
        if vision:
            rp = "encoder.model_encoder.radio_model"
            with DirectWeightLoader(
                manifest,
                device,
                prefixes=("encoder.",),
                progress=progress,
                progress_label="Load Nemotron-3.5-Parse RADIO vision weights",
            ) as loader:
                cls_raw, emb_raw, pos_raw = loader.load_tensors(
                    (
                        f"{rp}.model.patch_generator.cls_token.token",
                        f"{rp}.model.patch_generator.embedder.weight",
                        f"{rp}.model.patch_generator.pos_embed",
                    ),
                    temporary=True,
                )
                cls_token = to_bf16(cls_raw)
                embedder_w = to_bf16(emb_raw)
                pos_f32 = pos_raw.float()
                del cls_raw, emb_raw, pos_raw
                pos_t = persistent_empty(
                    (VISION_POS_GRID, VISION_HIDDEN, VISION_POS_GRID), dtype=torch.float32, device=device
                )
                pos_t.copy_(pos_f32.view(VISION_POS_GRID, VISION_POS_GRID, VISION_HIDDEN).permute(0, 2, 1))
                del pos_f32

                v_blocks: list[VisionBlockWeights] = []
                for b in range(VISION_DEPTH):
                    bp = f"{rp}.model.blocks.{b}"
                    (
                        n1_w_r,
                        n1_b_r,
                        qkv_w_r,
                        qkv_b_r,
                        proj_w_r,
                        proj_b_r,
                        n2_w_r,
                        n2_b_r,
                        fc1_w_r,
                        fc1_b_r,
                        fc2_w_r,
                        fc2_b_r,
                    ) = loader.load_tensors(
                        (
                            f"{bp}.norm1.weight",
                            f"{bp}.norm1.bias",
                            f"{bp}.attn.qkv.weight",
                            f"{bp}.attn.qkv.bias",
                            f"{bp}.attn.proj.weight",
                            f"{bp}.attn.proj.bias",
                            f"{bp}.norm2.weight",
                            f"{bp}.norm2.bias",
                            f"{bp}.mlp.fc1.weight",
                            f"{bp}.mlp.fc1.bias",
                            f"{bp}.mlp.fc2.weight",
                            f"{bp}.mlp.fc2.bias",
                        ),
                        temporary=True,
                    )
                    n1_w = to_bf16(n1_w_r)
                    n1_b = to_bf16(n1_b_r)
                    qkv_w = maybe_quantize_vit(to_bf16(qkv_w_r, temporary=True), config.mxfp8_vision)
                    qkv_b = to_bf16(qkv_b_r)
                    proj_w = maybe_quantize_vit(to_bf16(proj_w_r, temporary=True), config.mxfp8_vision)
                    proj_b = to_bf16(proj_b_r)
                    n2_w = to_bf16(n2_w_r)
                    n2_b = to_bf16(n2_b_r)

                    fc1_raw = to_bf16(fc1_w_r, temporary=True)
                    fc1_b_raw = to_bf16(fc1_b_r, temporary=True)
                    fc2_raw = to_bf16(fc2_w_r, temporary=True)
                    if config.mxfp8_vision:
                        # Zero-pad 4304 -> 4352 (34*128) for 32-aligned MXFP8; mathematically lossless.
                        fc1_pad = torch.zeros(
                            (VISION_INTERMEDIATE_PAD, VISION_HIDDEN), dtype=torch.bfloat16, device=device
                        )
                        fc1_pad[:VISION_INTERMEDIATE].copy_(fc1_raw)
                        del fc1_raw
                        fc1_w = maybe_quantize_vit(fc1_pad, True)

                        fc1_b = persistent_empty((VISION_INTERMEDIATE_PAD,), dtype=torch.bfloat16, device=device)
                        fc1_b[:VISION_INTERMEDIATE].copy_(fc1_b_raw)
                        fc1_b[VISION_INTERMEDIATE:].zero_()
                        del fc1_b_raw

                        fc2_pad = torch.zeros(
                            (VISION_HIDDEN, VISION_INTERMEDIATE_PAD), dtype=torch.bfloat16, device=device
                        )
                        fc2_pad[:, :VISION_INTERMEDIATE].copy_(fc2_raw)
                        del fc2_raw
                        fc2_w = maybe_quantize_vit(fc2_pad, True)
                    else:
                        fc1_w = maybe_quantize_vit(fc1_raw, False)
                        fc1_b = persistent_empty((VISION_INTERMEDIATE,), dtype=torch.bfloat16, device=device)
                        fc1_b.copy_(fc1_b_raw)
                        del fc1_b_raw
                        fc2_w = maybe_quantize_vit(fc2_raw, False)
                    fc2_b = to_bf16(fc2_b_r)
                    del (
                        n1_w_r,
                        n1_b_r,
                        qkv_w_r,
                        qkv_b_r,
                        proj_w_r,
                        proj_b_r,
                        n2_w_r,
                        n2_b_r,
                        fc1_w_r,
                        fc1_b_r,
                        fc2_w_r,
                        fc2_b_r,
                    )

                    v_blocks.append(
                        VisionBlockWeights(
                            norm1_weight=n1_w,
                            norm1_bias=n1_b,
                            qkv_weight=qkv_w,
                            qkv_bias=qkv_b,
                            proj_weight=proj_w,
                            proj_bias=proj_b,
                            norm2_weight=n2_w,
                            norm2_bias=n2_b,
                            fc1_weight=fc1_w,
                            fc1_bias=fc1_b,
                            fc2_weight=fc2_w,
                            fc2_bias=fc2_b,
                        )
                    )

                # Neck projections (~15 MB total) always lossless BF16
                (
                    c1_w_r,
                    c1_b_r,
                    ln1_w_r,
                    ln1_b_r,
                    c2_w_r,
                    ln2_w_r,
                    ln2_b_r,
                    sum_w_r,
                    sum_b_r,
                    ln3_w_r,
                    ln3_b_r,
                ) = loader.load_tensors(
                    (
                        "encoder.conv1.weight",
                        "encoder.conv1.bias",
                        "encoder.layer_norm1.weight",
                        "encoder.layer_norm1.bias",
                        "encoder.conv2.weight",
                        "encoder.layer_norm2.weight",
                        "encoder.layer_norm2.bias",
                        "encoder.sum_proj.weight",
                        "encoder.sum_proj.bias",
                        "encoder.layer_norm3.weight",
                        "encoder.layer_norm3.bias",
                    ),
                    temporary=True,
                )
                c1_raw = to_bf16(c1_w_r, temporary=True).squeeze(-1).contiguous()
                conv1_w = persistent_empty((HIDDEN, VISION_HIDDEN), dtype=torch.bfloat16, device=device)
                conv1_w.copy_(c1_raw)
                del c1_raw
                conv1_b = to_bf16(c1_b_r)
                ln1_w = to_bf16(ln1_w_r)
                ln1_b = to_bf16(ln1_b_r)

                # Fold conv2 [1024, 1024, 1, 4] -> [1024, 4096] (bit-exact linear over 4 horizontal tokens!)
                c2_raw = (
                    to_bf16(c2_w_r, temporary=True)
                    .squeeze(2)
                    .permute(0, 2, 1)
                    .reshape(HIDDEN, VISION_NECK_CONV2_IN)
                    .contiguous()
                )
                conv2_w = persistent_empty((HIDDEN, VISION_NECK_CONV2_IN), dtype=torch.bfloat16, device=device)
                conv2_w.copy_(c2_raw)
                del c2_raw
                ln2_w = to_bf16(ln2_w_r)
                ln2_b = to_bf16(ln2_b_r)

                sum_w = to_bf16(sum_w_r)
                sum_b = to_bf16(sum_b_r)
                ln3_w = to_bf16(ln3_w_r)
                ln3_b = to_bf16(ln3_b_r)
                del (
                    c1_w_r,
                    c1_b_r,
                    ln1_w_r,
                    ln1_b_r,
                    c2_w_r,
                    ln2_w_r,
                    ln2_b_r,
                    sum_w_r,
                    sum_b_r,
                    ln3_w_r,
                    ln3_b_r,
                )

                vision_weights = VisionWeights(
                    config=config.vision,
                    cls_token=cls_token,
                    embedder_weight=embedder_w,
                    pos_embed_t=pos_t,
                    blocks=tuple(v_blocks),
                    conv1_weight=conv1_w,
                    conv1_bias=conv1_b,
                    ln1_weight=ln1_w,
                    ln1_bias=ln1_b,
                    conv2_weight=conv2_w,
                    ln2_weight=ln2_w,
                    ln2_bias=ln2_b,
                    sum_proj_weight=sum_w,
                    sum_proj_bias=sum_b,
                    ln3_weight=ln3_w,
                    ln3_bias=ln3_b,
                )

        allocated = max(0, torch.cuda.memory_allocated(device) - before)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            ln_emb_w=ln_emb_w,
            ln_emb_b=ln_emb_b,
            layers=tuple(dec_layers),
            norm=final_ln_w,
            norm_bias=final_ln_b,
            head=head,
            draft=draft,
            vision=vision_weights,
            allocated_bytes=allocated,
            stacked_llm=stacked_llm,
        )
