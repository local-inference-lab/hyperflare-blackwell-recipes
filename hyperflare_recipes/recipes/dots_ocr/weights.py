# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DirectWeightLoader weight loading for Dots.OCR (BF16 and on-the-fly MXFP8 W8A8)."""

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
from ignition.preparation.persistent import persistent_cat, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


def _load_mixed(
    loader: DirectWeightLoader,
    requests: tuple[tuple[str, bool], ...],
) -> tuple[torch.Tensor, ...]:
    """Queue persistent and temporary tensors together and commit in one session flush."""
    loader._require_open()
    tensors = tuple(loader._queue_tensor(name, temporary=temporary) for name, temporary in requests)
    loader._session.flush()
    return tensors


@dataclass(frozen=True)
class StackedMXFP8LLMWeights:
    """Stacked `[28, ...]` persistent LLM weights consumed by the SM120 28L decode megakernel.

    `ModelWeights.load` quantizes temporary checkpoint tensors once into these persistent stacked
    buffers, and each `DecoderLayerWeights[i]` shares zero-copy slices without duplicating storage.
    """

    norm1_all: torch.Tensor
    norm2_all: torch.Tensor
    w_qkv_all: torch.Tensor
    s_qkv_all: torch.Tensor
    b_qkv_all: torch.Tensor
    w_o_all: torch.Tensor
    s_o_all: torch.Tensor
    w_gu_all: torch.Tensor
    s_gu_all: torch.Tensor
    w_down_all: torch.Tensor
    s_down_all: torch.Tensor


@weight_container(("qkv", "output", "mlp", "input_norm", "post_attention_norm", "qkv_bias"))
@dataclass(frozen=True)
class DecoderLayerWeights:
    input_norm: torch.Tensor
    qkv: object
    qkv_bias: torch.Tensor
    output: object
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(("norm1", "qkv", "proj", "norm2", "mlp"))
@dataclass(frozen=True)
class VisionLayerWeights:
    norm1: torch.Tensor
    qkv: object
    proj: object
    norm2: torch.Tensor
    mlp: MLPWeights


@weight_container((
    "patch_weight",
    "patch_bias",
    "patch_norm",
    "layers",
    "post_trunk_norm",
    "merger_ln_weight",
    "merger_ln_bias",
    "merger_fc0_weight",
    "merger_fc0_bias",
    "merger_fc2_weight",
    "merger_fc2_bias",
))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    patch_weight: torch.Tensor
    patch_bias: torch.Tensor
    patch_norm: torch.Tensor
    layers: tuple[VisionLayerWeights, ...]
    post_trunk_norm: torch.Tensor
    merger_ln_weight: torch.Tensor
    merger_ln_bias: torch.Tensor
    merger_fc0_weight: object
    merger_fc0_bias: torch.Tensor
    merger_fc2_weight: object
    merger_fc2_bias: torch.Tensor


@weight_container(("embedding", "layers", "norm", "head", "vision"))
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
    stacked_mxfp8: StackedMXFP8LLMWeights | None = None
    draft: object = None

    @classmethod
    def load(cls, manifest, config, device: torch.device, *, vision: bool = True, progress=None) -> ModelWeights:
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
            progress_label="Load Dots.OCR LLM weights",
        ) as loader:
            embedding, norm, head_raw = _load_mixed(
                loader,
                (
                    ("model.embed_tokens.weight", False),
                    ("model.norm.weight", False),
                    ("lm_head.weight", config.mxfp8_head),
                ),
            )
            head = maybe_quantize(head_raw, config.mxfp8_head)
            del head_raw

            llm_layers = []
            stacked_mxfp8 = None
            if config.online_mxfp8:
                nl = config.layers
                h_dim, i_dim = config.hidden, config.intermediate
                qkv_out = (config.num_heads + 2 * config.num_kv_heads) * config.head_dim

                def alloc_stacked_mxfp8(m: int, k: int):
                    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
                    return (
                        persistent_empty((nl, *v_sh), dtype=torch.float8_e4m3fn, device=device),
                        persistent_empty((nl, *sr_sh), dtype=torch.uint8, device=device),
                        persistent_empty((nl, *sm_sh), dtype=torch.uint8, device=device),
                    )

                norm1_all = persistent_empty((nl, h_dim), dtype=torch.bfloat16, device=device)
                norm2_all = persistent_empty((nl, h_dim), dtype=torch.bfloat16, device=device)
                b_qkv_all = persistent_empty((nl, qkv_out), dtype=torch.bfloat16, device=device)
                w_qkv_all, sr_qkv_all, sm_qkv_all = alloc_stacked_mxfp8(qkv_out, h_dim)
                w_o_all, sr_o_all, sm_o_all = alloc_stacked_mxfp8(h_dim, h_dim)
                w_gu_all, sr_gu_all, sm_gu_all = alloc_stacked_mxfp8(2 * i_dim, h_dim)
                w_down_all, sr_down_all, sm_down_all = alloc_stacked_mxfp8(h_dim, i_dim)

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
                    n1, n2, q_w, k_w, v_w, q_b, k_b, v_b, o_raw, g_w, u_w, d_raw = loader.load_tensors(
                        (
                            f"{p}.input_layernorm.weight",
                            f"{p}.post_attention_layernorm.weight",
                            f"{p}.self_attn.q_proj.weight",
                            f"{p}.self_attn.k_proj.weight",
                            f"{p}.self_attn.v_proj.weight",
                            f"{p}.self_attn.q_proj.bias",
                            f"{p}.self_attn.k_proj.bias",
                            f"{p}.self_attn.v_proj.bias",
                            f"{p}.self_attn.o_proj.weight",
                            f"{p}.mlp.gate_proj.weight",
                            f"{p}.mlp.up_proj.weight",
                            f"{p}.mlp.down_proj.weight",
                        ),
                        temporary=True,
                    )
                    norm1_all[i].copy_(n1)
                    norm2_all[i].copy_(n2)
                    del n1, n2

                    qkv_w = store_mxfp8_slice(torch.cat((q_w, k_w, v_w), dim=0), w_qkv_all, sr_qkv_all, sm_qkv_all, i)
                    del q_w, k_w, v_w

                    b_qkv_all[i].copy_(torch.cat((q_b, k_b, v_b), dim=0))
                    del q_b, k_b, v_b

                    o_w = store_mxfp8_slice(o_raw, w_o_all, sr_o_all, sm_o_all, i)
                    del o_raw

                    gu_w = store_mxfp8_slice(torch.cat((g_w, u_w), dim=0), w_gu_all, sr_gu_all, sm_gu_all, i)
                    del g_w, u_w

                    d_w = store_mxfp8_slice(d_raw, w_down_all, sr_down_all, sm_down_all, i)
                    del d_raw

                    llm_layers.append(
                        DecoderLayerWeights(
                            input_norm=norm1_all[i],
                            qkv=qkv_w,
                            qkv_bias=b_qkv_all[i],
                            output=o_w,
                            post_attention_norm=norm2_all[i],
                            mlp=MLPWeights(gu_w, d_w),
                        )
                    )

                w_qkv_u8 = w_qkv_all.view(torch.uint8)
                w_o_u8 = w_o_all.view(torch.uint8)
                w_gu_u8 = w_gu_all.view(torch.uint8)
                w_down_u8 = w_down_all.view(torch.uint8)
                for tensor in (
                    norm1_all,
                    norm2_all,
                    b_qkv_all,
                    w_qkv_all,
                    sr_qkv_all,
                    sm_qkv_all,
                    w_qkv_u8,
                    w_o_all,
                    sr_o_all,
                    sm_o_all,
                    w_o_u8,
                    w_gu_all,
                    sr_gu_all,
                    sm_gu_all,
                    w_gu_u8,
                    w_down_all,
                    sr_down_all,
                    sm_down_all,
                    w_down_u8,
                ):
                    record_numeric_tensor(tensor)

                stacked_mxfp8 = StackedMXFP8LLMWeights(
                    norm1_all=norm1_all,
                    norm2_all=norm2_all,
                    w_qkv_all=w_qkv_u8,
                    s_qkv_all=sm_qkv_all,
                    b_qkv_all=b_qkv_all,
                    w_o_all=w_o_u8,
                    s_o_all=sm_o_all,
                    w_gu_all=w_gu_u8,
                    s_gu_all=sm_gu_all,
                    w_down_all=w_down_u8,
                    s_down_all=sm_down_all,
                )
            else:
                for i in range(config.layers):
                    p = f"model.layers.{i}"
                    input_norm, post_norm, q_w, k_w, v_w, q_b, k_b, v_b, o_w, g_w, u_w, d_w = _load_mixed(
                        loader,
                        (
                            (f"{p}.input_layernorm.weight", False),
                            (f"{p}.post_attention_layernorm.weight", False),
                            (f"{p}.self_attn.q_proj.weight", True),
                            (f"{p}.self_attn.k_proj.weight", True),
                            (f"{p}.self_attn.v_proj.weight", True),
                            (f"{p}.self_attn.q_proj.bias", True),
                            (f"{p}.self_attn.k_proj.bias", True),
                            (f"{p}.self_attn.v_proj.bias", True),
                            (f"{p}.self_attn.o_proj.weight", False),
                            (f"{p}.mlp.gate_proj.weight", True),
                            (f"{p}.mlp.up_proj.weight", True),
                            (f"{p}.mlp.down_proj.weight", False),
                        ),
                    )
                    qkv_w = persistent_cat([q_w, k_w, v_w])
                    del q_w, k_w, v_w

                    qkv_bias = persistent_cat([q_b, k_b, v_b])
                    del q_b, k_b, v_b

                    gu_w = persistent_cat([g_w, u_w])
                    del g_w, u_w

                    llm_layers.append(
                        DecoderLayerWeights(
                            input_norm=input_norm,
                            qkv=qkv_w,
                            qkv_bias=qkv_bias,
                            output=o_w,
                            post_attention_norm=post_norm,
                            mlp=MLPWeights(gu_w, d_w),
                        )
                    )

        vision_weights = None
        if vision:
            with DirectWeightLoader(
                manifest,
                device,
                prefixes=("vision_tower.",),
                progress=progress,
                progress_label="Load Dots.OCR vision weights",
            ) as loader:
                # Keep small patch_embed & merger projections in BF16 (only 96 MB total)
                # to preserve exact spatial boundary fidelity.
                patch_raw, patch_b, patch_n, post_trunk, ln_w, ln_b, m0_w, m0_b, m2_w, m2_b = loader.load_tensors(
                    (
                        "vision_tower.patch_embed.patchifier.proj.weight",
                        "vision_tower.patch_embed.patchifier.proj.bias",
                        "vision_tower.patch_embed.patchifier.norm.weight",
                        "vision_tower.post_trunk_norm.weight",
                        "vision_tower.merger.ln_q.weight",
                        "vision_tower.merger.ln_q.bias",
                        "vision_tower.merger.mlp.0.weight",
                        "vision_tower.merger.mlp.0.bias",
                        "vision_tower.merger.mlp.2.weight",
                        "vision_tower.merger.mlp.2.bias",
                    )
                )
                patch_w = patch_raw.flatten(1)

                v_layers = []
                n_v = int(config.vision["num_hidden_layers"])
                for i in range(n_v):
                    p = f"vision_tower.blocks.{i}"
                    norm1, norm2, qkv_raw, proj_raw, fc1, fc3, fc2_raw = _load_mixed(
                        loader,
                        (
                            (f"{p}.norm1.weight", False),
                            (f"{p}.norm2.weight", False),
                            (f"{p}.attn.qkv.weight", config.mxfp8_vision),
                            (f"{p}.attn.proj.weight", config.mxfp8_vision),
                            (f"{p}.mlp.fc1.weight", True),
                            (f"{p}.mlp.fc3.weight", True),
                            (f"{p}.mlp.fc2.weight", config.mxfp8_vision),
                        ),
                    )
                    qkv_w = maybe_quantize(qkv_raw, config.mxfp8_vision)
                    del qkv_raw
                    proj_w = maybe_quantize(proj_raw, config.mxfp8_vision)
                    del proj_raw

                    if config.mxfp8_vision:
                        fc13 = quantize_bf16_linear_as_mxfp8(torch.cat((fc1, fc3), dim=0))
                    else:
                        fc13 = persistent_cat([fc1, fc3])
                    del fc1, fc3

                    fc2 = maybe_quantize(fc2_raw, config.mxfp8_vision)
                    del fc2_raw

                    v_layers.append(
                        VisionLayerWeights(
                            norm1=norm1,
                            qkv=qkv_w,
                            proj=proj_w,
                            norm2=norm2,
                            mlp=MLPWeights(fc13, fc2),
                        )
                    )

                vision_weights = VisionWeights(
                    config=config.vision,
                    patch_weight=patch_w,
                    patch_bias=patch_b,
                    patch_norm=patch_n,
                    layers=tuple(v_layers),
                    post_trunk_norm=post_trunk,
                    merger_ln_weight=ln_w,
                    merger_ln_bias=ln_b,
                    merger_fc0_weight=m0_w,
                    merger_fc0_bias=m0_b,
                    merger_fc2_weight=m2_w,
                    merger_fc2_bias=m2_b,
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
            stacked_mxfp8=stacked_mxfp8,
        )
