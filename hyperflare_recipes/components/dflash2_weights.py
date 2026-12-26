# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 projections, grouped convolutions, and candidate selector."""

from __future__ import annotations


from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container


if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


@weight_container(('qkv', 'output', 'query_norm', 'key_norm', 'input_norm', 'post_attention_norm', 'mlp', 'attention_conv', 'mlp_conv'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: Weight | torch.Tensor
    output: Weight | torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    attention_conv: dict
    mlp_conv: dict


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'layers', 'selector'))
@dataclass(frozen=True)
class DraftWeights:
    projection: Weight | torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: Weight | torch.Tensor
    norm: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]
    selector: dict

    @classmethod
    def load(cls, snapshot, config, device, shard, *, progress=None, online_mxfp8=False):
        config.validate_shard(shard)
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_metadata(manifest, config)
        c, a = config.text, config.attention
        q_start, q_end, local_q, kv_start, kv_end, local_kv = a.local_partition(shard)
        q_range = q_start * a.key_dim, q_end * a.key_dim
        kv_range = kv_start * a.key_dim, kv_end * a.key_dim
        q_padded = local_q * a.key_dim
        kv_padded = local_kv * a.key_dim
        fc_start, fc_end = shard.padded_partition(c["hidden_size"], alignment=64)
        fc_padded = fc_end - fc_start
        fc_range = fc_start, min(fc_end, c["hidden_size"])
        inter_start, inter_end = shard.padded_partition(c["intermediate_size"], alignment=128)
        inter_padded = inter_end - inter_start
        inter_range = inter_start, min(inter_end, c["intermediate_size"])
        layers, context_parts = [], []

        def pack(weight):
            return quantize_bf16_linear_as_mxfp8(weight) if online_mxfp8 else weight

        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix(prefix, rows=None, columns=None, *, padded_rows=None, padded_cols=None, temporary=None):
                temp = online_mxfp8 if temporary is None else temporary
                meta = manifest.tensors[prefix + ".weight"]
                total_r, total_c = int(meta.shape[0]), int(meta.shape[1])
                r0, r1 = (0, total_r) if rows is None else (max(0, min(rows[0], total_r)), max(0, min(rows[1], total_r)))
                c0, c1 = (0, total_c) if columns is None else (max(0, min(columns[0], total_c)), max(0, min(columns[1], total_c)))
                real_r, real_c = max(0, r1 - r0), max(0, c1 - c0)
                out_r = real_r if padded_rows is None else padded_rows
                out_c = real_c if padded_cols is None else padded_cols
                if real_r == out_r and real_c == out_c:
                    return loader.load_tensor(
                        prefix + ".weight",
                        extent=(slice(r0, r1), slice(c0, c1)),
                        temporary=temp,
                    )
                alloc = torch.zeros if temp else persistent_zeros
                out = alloc((out_r, out_c), dtype=torch.bfloat16, device=device)
                if real_r > 0 and real_c > 0:
                    part = loader.load_tensor(
                        prefix + ".weight",
                        extent=(slice(r0, r1), slice(c0, c1)),
                        temporary=True,
                    )
                    out[:real_r, :real_c].copy_(part)
                    del part
                return out

            projection = pack(matrix("fc", rows=fc_range, padded_rows=fc_padded))
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for i in range(config.layers):
                p = f"layers.{i}"
                concatenate = torch.cat if online_mxfp8 else persistent_cat
                qkv = concatenate([
                    matrix(p + ".self_attn.q_proj", rows=q_range, padded_rows=q_padded, temporary=True),
                    matrix(p + ".self_attn.k_proj", rows=kv_range, padded_rows=kv_padded, temporary=True),
                    matrix(p + ".self_attn.v_proj", rows=kv_range, padded_rows=kv_padded, temporary=True),
                ])
                context_kv = qkv[q_padded:]
                context_parts.append(context_kv.clone() if online_mxfp8 else context_kv)
                del context_kv
                qkv = pack(qkv)
                output = pack(matrix(p + ".self_attn.o_proj", columns=q_range, padded_cols=q_padded))
                qn, kn, inn, post = loader.load_tensors(tuple(p + n + ".weight" for n in
                    (".self_attn.q_norm", ".self_attn.k_norm", ".input_layernorm", ".post_attention_layernorm")))
                mlp = MLPWeights(
                    pack(concatenate([
                        matrix(p + ".mlp." + n + "_proj", rows=inter_range, padded_rows=inter_padded, temporary=True)
                        for n in ("gate", "up")
                    ])),
                    pack(matrix(p + ".mlp.down_proj", columns=inter_range, padded_cols=inter_padded)),
                )
                def conv(name):
                    base, projection = loader.load_tensors((p + "." + name + ".base_kernel",
                                                           p + "." + name + ".kernel_projection.weight"))
                    return dict(base=base, projection=projection)
                layers.append(DraftLayerWeights(qkv, output, qn, kn, inn, post, mlp,
                                                conv("attention_conv"), conv("mlp_conv")))
            values = loader.load_tensors(("candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"))
        context = pack((torch.cat if online_mxfp8 else persistent_cat)(context_parts))
        return cls(projection, hidden_norm, context, norm, tuple(layers),
                   dict(zip(("projection", "predecessor", "successor"), values, strict=True)))


def validate_metadata(manifest, config):
    c = config.text
    h, i = c["hidden_size"], c["intermediate_size"]
    q, kv, head = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"], c["head_dim"]
    d = c["dflash_config"]
    expected = {"fc.weight": (h, h * len(config.target_layers)), "hidden_norm.weight": (h,), "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (d["selector_rank"], h),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"])}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in {"self_attn.q_proj": (q, h), "self_attn.k_proj": (kv, h),
                "self_attn.v_proj": (kv, h), "self_attn.o_proj": (h, q), "self_attn.q_norm": (head,),
                "self_attn.k_norm": (head,), "input_layernorm": (h,), "post_attention_layernorm": (h,),
                "mlp.gate_proj": (i, h), "mlp.up_proj": (i, h), "mlp.down_proj": (h, i)}.items():
            expected[p + name + ".weight"] = shape
        for name in ("attention_conv", "mlp_conv"):
            expected[p + name + ".base_kernel"] = (2, d["conv_kernel_size"], h)
            expected[p + name + ".kernel_projection.weight"] = (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h)
    if set(manifest.tensors) != set(expected):
        raise ValueError("DFlash2 checkpoint tensor names disagree with its architecture")
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != "BF16":
            raise ValueError(f"{name}: DFlash2 requires BF16 storage with shape {shape}")
