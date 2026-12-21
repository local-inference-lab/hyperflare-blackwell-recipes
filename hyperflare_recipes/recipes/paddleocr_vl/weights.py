# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DirectWeightLoader weight loading for PaddleOCR-VL (zero-copy stacked BF16 and MXFP8)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    HIDDEN,
    INTER,
    NUM_LAYERS,
    Q_OUT,
    QKV_OUT,
    VISION_INTER,
    VISION_INTER_PAD,
    VISION_LAYERS,
)


@dataclass(frozen=True)
class StackedLLMWeights:
    """Zero-copy stacked [18, ...] persistent BF16 weights for the SM120 18-layer decode megakernel.

    Each `DecoderLayerWeights[i]` holds zero-copy views into these tensors.
    """

    norm1_all: torch.Tensor
    norm2_all: torch.Tensor
    w_qkv_all: torch.Tensor
    w_o_all: torch.Tensor
    w_gu_all: torch.Tensor
    w_down_all: torch.Tensor


@weight_container(("qkv", "output", "mlp", "input_norm", "post_attention_norm"))
@dataclass(frozen=True)
class DecoderLayerWeights:
    input_norm: torch.Tensor
    qkv: object
    output: object
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container((
    "norm1_w", "norm1_b", "qkv_w", "qkv_b", "out_w", "out_b",
    "norm2_w", "norm2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
))
@dataclass(frozen=True)
class VisionLayerWeights:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    qkv_w: object
    qkv_b: torch.Tensor
    out_w: object
    out_b: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    fc1_w: object
    fc1_b: torch.Tensor
    fc2_w: object
    fc2_b: torch.Tensor


@weight_container((
    "patch_weight",
    "patch_bias",
    "pos_embed",
    "layers",
    "post_ln_w",
    "post_ln_b",
    "merger_pre_ln_w",
    "merger_pre_ln_b",
    "merger_fc1_w",
    "merger_fc1_b",
    "merger_fc2_w",
    "merger_fc2_b",
))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    patch_weight: torch.Tensor  # [1152, 588] BF16
    patch_bias: torch.Tensor    # [1152] BF16
    pos_embed: torch.Tensor     # [729, 1152] BF16 (27x27)
    layers: tuple[VisionLayerWeights, ...]
    post_ln_w: torch.Tensor
    post_ln_b: torch.Tensor
    merger_pre_ln_w: torch.Tensor
    merger_pre_ln_b: torch.Tensor
    merger_fc1_w: object
    merger_fc1_b: torch.Tensor
    merger_fc2_w: object
    merger_fc2_b: torch.Tensor
    inter_dim: int


@weight_container(("embedding", "layers", "norm", "head", "vision", "draft", "draft_head"))
@dataclass(frozen=True)
class ModelWeights:
    config: object
    shard: TensorParallelShard
    embedding: torch.Tensor
    layers: tuple[DecoderLayerWeights, ...]
    norm: torch.Tensor
    head: object
    vision: VisionWeights | None
    allocated_bytes: int
    stacked_llm: StackedLLMWeights | None = None
    draft: object = None
    draft_head: object = None

    @classmethod
    def load(
        cls,
        manifest,
        config,
        device: torch.device,
        *,
        vision: bool = True,
        draft_snapshot=None,
        draft_online_mxfp8: bool = True,
        draft_head_quantization: str | None = "nvfp4",
        progress=None,
    ) -> ModelWeights:
        before = torch.cuda.memory_allocated(device)
        shard = TensorParallelShard(0, 1)

        def maybe_quantize(tensor: torch.Tensor, quantize: bool):
            if not quantize:
                return tensor
            q = quantize_bf16_linear_as_mxfp8(tensor)
            del tensor
            return q

        with DirectWeightLoader(
            manifest,
            device,
            prefixes=("model.", "lm_head."),
            progress=progress,
            progress_label="Load PaddleOCR-VL LLM weights",
        ) as loader:
            embedding = loader.load_tensor("model.embed_tokens.weight")
            norm = loader.load_tensor("model.norm.weight")
            head_raw = loader.load_tensor("lm_head.weight", temporary=config.mxfp8_head)
            draft_head = None
            if draft_snapshot is not None and draft_head_quantization in ("nvfp4", "mxfp8") and head_raw.dtype == torch.bfloat16:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                draft_head = (nvfp4_draft_head if draft_head_quantization == "nvfp4" else mxfp8_draft_head)(head_raw)
            head = maybe_quantize(head_raw, config.mxfp8_head)

            llm_layers = []
            nl = NUM_LAYERS
            norm1_all = persistent_empty((nl, HIDDEN), dtype=torch.bfloat16, device=device)
            norm2_all = persistent_empty((nl, HIDDEN), dtype=torch.bfloat16, device=device)

            if config.online_mxfp8:
                def alloc_stacked_mxfp8(m: int, k: int):
                    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
                    return (
                        persistent_empty((nl, *v_sh), dtype=torch.float8_e4m3fn, device=device),
                        persistent_empty((nl, *sr_sh), dtype=torch.uint8, device=device),
                        persistent_empty((nl, *sm_sh), dtype=torch.uint8, device=device),
                    )

                w_qkv_all, sr_qkv_all, sm_qkv_all = alloc_stacked_mxfp8(QKV_OUT, HIDDEN)
                w_o_all, sr_o_all, sm_o_all = alloc_stacked_mxfp8(HIDDEN, Q_OUT)
                w_gu_all, sr_gu_all, sm_gu_all = alloc_stacked_mxfp8(2 * INTER, HIDDEN)
                w_down_all, sr_down_all, sm_down_all = alloc_stacked_mxfp8(HIDDEN, INTER)

                def store_mxfp8_slice(mat: torch.Tensor, w_all, sr_all, sm_all, idx: int) -> MXFP8LinearWeight:
                    rows, cols = mat.shape
                    q = quantize_mxfp8_rows_torch(mat, retain_scale_rows=True)
                    w_all[idx].copy_(q.values)
                    sr_all[idx].copy_(q.scale_rows)
                    sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
                    del q
                    view = mxfp8.dense_rows_from_bases(w_all[idx], sr_all[idx], sm_all[idx])
                    return MXFP8LinearWeight(view, cols, cols, rows)

                for i in range(nl):
                    p = f"model.layers.{i}"
                    n1 = loader.load_tensor(f"{p}.input_layernorm.weight", temporary=True)
                    norm1_all[i].copy_(n1)
                    del n1
                    n2 = loader.load_tensor(f"{p}.post_attention_layernorm.weight", temporary=True)
                    norm2_all[i].copy_(n2)
                    del n2

                    q_w = loader.load_tensor(f"{p}.self_attn.q_proj.weight", temporary=True)
                    k_w = loader.load_tensor(f"{p}.self_attn.k_proj.weight", temporary=True)
                    v_w = loader.load_tensor(f"{p}.self_attn.v_proj.weight", temporary=True)
                    qkv_w = store_mxfp8_slice(torch.cat((q_w, k_w, v_w), dim=0), w_qkv_all, sr_qkv_all, sm_qkv_all, i)
                    del q_w, k_w, v_w

                    o_raw = loader.load_tensor(f"{p}.self_attn.o_proj.weight", temporary=True)
                    o_w = store_mxfp8_slice(o_raw, w_o_all, sr_o_all, sm_o_all, i)
                    del o_raw

                    g_w = loader.load_tensor(f"{p}.mlp.gate_proj.weight", temporary=True)
                    u_w = loader.load_tensor(f"{p}.mlp.up_proj.weight", temporary=True)
                    gu_w = store_mxfp8_slice(torch.cat((g_w, u_w), dim=0), w_gu_all, sr_gu_all, sm_gu_all, i)
                    del g_w, u_w

                    d_raw = loader.load_tensor(f"{p}.mlp.down_proj.weight", temporary=True)
                    d_w = store_mxfp8_slice(d_raw, w_down_all, sr_down_all, sm_down_all, i)
                    del d_raw

                    llm_layers.append(
                        DecoderLayerWeights(
                            input_norm=norm1_all[i],
                            qkv=qkv_w,
                            output=o_w,
                            post_attention_norm=norm2_all[i],
                            mlp=MLPWeights(gu_w, d_w),
                        )
                    )

                stacked_llm = None
            else:
                # BF16 zero-copy stacked [18, ...] persistent weights.
                w_qkv_all = persistent_empty((nl, QKV_OUT, HIDDEN), dtype=torch.bfloat16, device=device)
                w_o_all = persistent_empty((nl, HIDDEN, Q_OUT), dtype=torch.bfloat16, device=device)
                w_gu_all = persistent_empty((nl, 2 * INTER, HIDDEN), dtype=torch.bfloat16, device=device)
                w_down_all = persistent_empty((nl, HIDDEN, INTER), dtype=torch.bfloat16, device=device)

                for i in range(nl):
                    p = f"model.layers.{i}"
                    n1 = loader.load_tensor(f"{p}.input_layernorm.weight", temporary=True)
                    norm1_all[i].copy_(n1)
                    del n1
                    n2 = loader.load_tensor(f"{p}.post_attention_layernorm.weight", temporary=True)
                    norm2_all[i].copy_(n2)
                    del n2

                    q_w = loader.load_tensor(f"{p}.self_attn.q_proj.weight", temporary=True)
                    k_w = loader.load_tensor(f"{p}.self_attn.k_proj.weight", temporary=True)
                    v_w = loader.load_tensor(f"{p}.self_attn.v_proj.weight", temporary=True)
                    w_qkv_all[i].copy_(torch.cat((q_w, k_w, v_w), dim=0))
                    del q_w, k_w, v_w

                    o_raw = loader.load_tensor(f"{p}.self_attn.o_proj.weight", temporary=True)
                    w_o_all[i].copy_(o_raw)
                    del o_raw

                    g_w = loader.load_tensor(f"{p}.mlp.gate_proj.weight", temporary=True)
                    u_w = loader.load_tensor(f"{p}.mlp.up_proj.weight", temporary=True)
                    w_gu_all[i].copy_(torch.cat((g_w, u_w), dim=0))
                    del g_w, u_w

                    d_raw = loader.load_tensor(f"{p}.mlp.down_proj.weight", temporary=True)
                    w_down_all[i].copy_(d_raw)
                    del d_raw

                    llm_layers.append(
                        DecoderLayerWeights(
                            input_norm=norm1_all[i],
                            qkv=w_qkv_all[i],
                            output=w_o_all[i],
                            post_attention_norm=norm2_all[i],
                            mlp=MLPWeights(w_gu_all[i], w_down_all[i]),
                        )
                    )

                stacked_llm = StackedLLMWeights(
                    norm1_all=norm1_all,
                    norm2_all=norm2_all,
                    w_qkv_all=w_qkv_all,
                    w_o_all=w_o_all,
                    w_gu_all=w_gu_all,
                    w_down_all=w_down_all,
                )

        vision_weights = None
        if vision:
            with DirectWeightLoader(
                manifest,
                device,
                prefixes=("visual.vision_model.embeddings.", "visual.vision_model.encoder.", "visual.vision_model.post_layernorm.", "mlp_AR."),
                progress=progress,
                progress_label="Load PaddleOCR-VL NaViT + mlp_AR weights",
            ) as loader:
                patch_w = persistent_copy(
                    loader.load_tensor("visual.vision_model.embeddings.patch_embedding.weight", temporary=True)
                    .flatten(1)
                    .contiguous()
                )
                patch_b = loader.load_tensor("visual.vision_model.embeddings.patch_embedding.bias")
                pos_embed = loader.load_tensor("visual.vision_model.embeddings.position_embedding.weight")

                use_mxfp8_v = bool(config.mxfp8_vision)
                inter_dim = VISION_INTER_PAD if use_mxfp8_v else VISION_INTER

                v_layers = []
                for i in range(VISION_LAYERS):
                    p = f"visual.vision_model.encoder.layers.{i}"
                    n1_w = loader.load_tensor(f"{p}.layer_norm1.weight")
                    n1_b = loader.load_tensor(f"{p}.layer_norm1.bias")
                    n2_w = loader.load_tensor(f"{p}.layer_norm2.weight")
                    n2_b = loader.load_tensor(f"{p}.layer_norm2.bias")

                    q_w = loader.load_tensor(f"{p}.self_attn.q_proj.weight", temporary=True)
                    k_w = loader.load_tensor(f"{p}.self_attn.k_proj.weight", temporary=True)
                    v_w = loader.load_tensor(f"{p}.self_attn.v_proj.weight", temporary=True)
                    qkv_cat = torch.cat((q_w, k_w, v_w), dim=0)
                    del q_w, k_w, v_w
                    qkv_w = quantize_bf16_linear_as_mxfp8(qkv_cat) if use_mxfp8_v else persistent_copy(qkv_cat)
                    del qkv_cat

                    q_b = loader.load_tensor(f"{p}.self_attn.q_proj.bias", temporary=True)
                    k_b = loader.load_tensor(f"{p}.self_attn.k_proj.bias", temporary=True)
                    v_b = loader.load_tensor(f"{p}.self_attn.v_proj.bias", temporary=True)
                    qkv_b = persistent_cat([q_b, k_b, v_b])
                    del q_b, k_b, v_b

                    # Keep ViT out_proj (1152->1152) in BF16 so cuBLAS runs directly on the
                    # BF16 attention output without an extra MXFP8 activation quantization pass.
                    out_w = loader.load_tensor(f"{p}.self_attn.out_proj.weight")
                    out_b = loader.load_tensor(f"{p}.self_attn.out_proj.bias")

                    fc1_raw = loader.load_tensor(f"{p}.mlp.fc1.weight", temporary=use_mxfp8_v)
                    fc1_b_raw = loader.load_tensor(f"{p}.mlp.fc1.bias", temporary=use_mxfp8_v)
                    fc2_raw = loader.load_tensor(f"{p}.mlp.fc2.weight", temporary=use_mxfp8_v)
                    fc2_b = loader.load_tensor(f"{p}.mlp.fc2.bias")

                    if use_mxfp8_v:
                        # Zero-pad 4304 -> 4352 (128-aligned) for exact MXFP8 TMA GEMM.
                        fc1_pad = torch.zeros((inter_dim, fc1_raw.shape[1]), dtype=torch.bfloat16, device=device)
                        fc1_pad[:VISION_INTER].copy_(fc1_raw)
                        del fc1_raw
                        fc1_w = quantize_bf16_linear_as_mxfp8(fc1_pad)
                        del fc1_pad

                        fc1_b_pad = torch.zeros((inter_dim,), dtype=torch.bfloat16, device=device)
                        fc1_b_pad[:VISION_INTER].copy_(fc1_b_raw)
                        del fc1_b_raw
                        fc1_b = persistent_copy(fc1_b_pad)
                        del fc1_b_pad

                        fc2_pad = torch.zeros((fc2_raw.shape[0], inter_dim), dtype=torch.bfloat16, device=device)
                        fc2_pad[:, :VISION_INTER].copy_(fc2_raw)
                        del fc2_raw
                        fc2_w = quantize_bf16_linear_as_mxfp8(fc2_pad)
                        del fc2_pad
                    else:
                        fc1_w = fc1_raw
                        fc1_b = fc1_b_raw
                        fc2_w = fc2_raw

                    v_layers.append(
                        VisionLayerWeights(
                            norm1_w=n1_w,
                            norm1_b=n1_b,
                            qkv_w=qkv_w,
                            qkv_b=qkv_b,
                            out_w=out_w,
                            out_b=out_b,
                            norm2_w=n2_w,
                            norm2_b=n2_b,
                            fc1_w=fc1_w,
                            fc1_b=fc1_b,
                            fc2_w=fc2_w,
                            fc2_b=fc2_b,
                        )
                    )

                post_ln_w = loader.load_tensor("visual.vision_model.post_layernorm.weight")
                post_ln_b = loader.load_tensor("visual.vision_model.post_layernorm.bias")
                m_pre_w = loader.load_tensor("mlp_AR.pre_norm.weight")
                m_pre_b = loader.load_tensor("mlp_AR.pre_norm.bias")
                m_fc1_raw = loader.load_tensor("mlp_AR.linear_1.weight", temporary=use_mxfp8_v)
                m_fc1_w = maybe_quantize(m_fc1_raw, use_mxfp8_v)
                m_fc1_b = loader.load_tensor("mlp_AR.linear_1.bias")
                m_fc2_raw = loader.load_tensor("mlp_AR.linear_2.weight", temporary=use_mxfp8_v)
                m_fc2_w = maybe_quantize(m_fc2_raw, use_mxfp8_v)
                m_fc2_b = loader.load_tensor("mlp_AR.linear_2.bias")

                vision_weights = VisionWeights(
                    config=config.vision,
                    patch_weight=patch_w,
                    patch_bias=patch_b,
                    pos_embed=pos_embed,
                    layers=tuple(v_layers),
                    post_ln_w=post_ln_w,
                    post_ln_b=post_ln_b,
                    merger_pre_ln_w=m_pre_w,
                    merger_pre_ln_b=m_pre_b,
                    merger_fc1_w=m_fc1_w,
                    merger_fc1_b=m_fc1_b,
                    merger_fc2_w=m_fc2_w,
                    merger_fc2_b=m_fc2_b,
                    inter_dim=inter_dim,
                )

        draft = None
        if draft_snapshot is not None:
            from hyperflare_recipes.components.dflash2_weights import DraftWeights

            draft = DraftWeights.load(
                draft_snapshot,
                config.draft,
                device,
                shard,
                progress=progress,
                online_mxfp8=draft_online_mxfp8,
            )

        allocated = max(0, torch.cuda.memory_allocated(device) - before)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            layers=tuple(llm_layers),
            norm=norm,
            head=head,
            vision=vision_weights,
            allocated_bytes=allocated,
            stacked_llm=stacked_llm,
            draft=draft,
            draft_head=draft_head,
        )
