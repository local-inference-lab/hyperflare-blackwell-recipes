# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 projections, grouped convolutions, and candidate selector."""

from __future__ import annotations


from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container


if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


def _is_modelopt_mxfp8(text):
    quant = text.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "modelopt":
        return False
    inner = quant.get("quantization") if isinstance(quant.get("quantization"), dict) else quant
    return (inner.get("quant_algo") == "MXFP8"
            and inner.get("kv_cache_quant_algo") is None
            and quant.get("kv_cache_quant_algo") is None)


class _DraftWeightLoader(DirectWeightLoader):
    """DirectWeightLoader supporting uniform ModelOpt MXFP8 draft checkpoints."""

    def __init__(self, manifest, device, *, mxfp8_prefixes=(), progress=None, progress_label="Load draft weights"):
        super().__init__(manifest, device, progress=progress, progress_label=progress_label)
        self._mxfp8_prefixes = frozenset(mxfp8_prefixes)

    @cached_property
    def quantization(self):
        if self._mxfp8_prefixes:
            return {prefix: {"quant_algo": "MXFP8", "group_size": 32} for prefix in self._mxfp8_prefixes}
        return super().quantization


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
        linear_prefixes = validate_metadata(manifest, config)
        mxfp8 = _is_modelopt_mxfp8(config.text)
        c, a = config.text, config.attention
        if hasattr(a, "local_partition"):
            q_start, q_end, local_q, kv_start, kv_end, local_kv = a.local_partition(shard)
        else:
            q_start, q_end = shard.partition(a.heads)
            local_q = q_end - q_start
            kv_start, kv_end = shard.replicated_partition(a.kv_heads)
            local_kv = kv_end - kv_start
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

        w = shard.world_size
        attn_exact = a.heads % w == 0 and (
            (a.kv_heads >= w and a.kv_heads % w == 0)
            or (a.kv_heads < w and w % a.kv_heads == 0)
        )
        globally_padded = (
            not attn_exact
            or fc_padded * w != c["hidden_size"]
            or inter_padded * w != c["intermediate_size"]
        )
        if mxfp8 and globally_padded:
            raise ValueError("padded non-divisible draft sharding is not supported for ModelOpt MXFP8 checkpoints")
        concatenate = torch.cat if online_mxfp8 else persistent_cat
        loader_cls = _DraftWeightLoader if mxfp8 else DirectWeightLoader
        loader_kwargs = {"mxfp8_prefixes": linear_prefixes} if mxfp8 else {}
        kv_prefixes = []

        with loader_cls(manifest, device, progress=progress, progress_label="Load draft weights",
                        **loader_kwargs) as loader:
            def matrix(prefix, rows=None, columns=None, *, padded_rows=None, padded_cols=None, temporary=None):
                temp = online_mxfp8 if temporary is None else temporary
                needs_row_pad = padded_rows is not None and (
                    rows is None or rows[1] - rows[0] != padded_rows
                )
                needs_col_pad = padded_cols is not None and (
                    columns is None or columns[1] - columns[0] != padded_cols
                )
                if not needs_row_pad and not needs_col_pad:
                    return loader.load_tensor(
                        prefix + ".weight",
                        extent=(slice(*(rows or (None, None))), slice(*(columns or (None, None)))),
                        temporary=temp,
                    )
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

            def load_linear(prefix, *, rows=None, columns=None, padded_rows=None, padded_cols=None, allow_online=True):
                if mxfp8:
                    return loader.load_linear(prefix, rows=rows, columns=columns)
                if not allow_online:
                    return loader.load_tensor(prefix + ".weight")
                return pack(matrix(prefix, rows=rows, columns=columns, padded_rows=padded_rows, padded_cols=padded_cols))

            def load_group(prefixes, row_ranges, padded_rows_seq=None):
                if mxfp8:
                    return loader.load_linear_group(prefixes, row_ranges=row_ranges)
                padded_seq = (None,) * len(prefixes) if padded_rows_seq is None else padded_rows_seq
                return concatenate([
                    matrix(prefix, rows=row_range, padded_rows=padded, temporary=True)
                    for prefix, row_range, padded in zip(prefixes, row_ranges, padded_seq, strict=True)
                ])

            projection = load_linear("fc", rows=fc_range, padded_rows=fc_padded)
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for i in range(config.layers):
                p = f"layers.{i}"
                qkv = load_group(
                    (f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"),
                    (q_range, kv_range, kv_range),
                    (q_padded, kv_padded, kv_padded),
                )
                if mxfp8:
                    # Packed MXFP8 qkv weights use swizzled block-scaled layouts that cannot be
                    # row-sliced directly; collect k_proj/v_proj prefixes to build context_kv via
                    # load_linear_group below.
                    kv_prefixes.extend((f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"))
                else:
                    context_kv = qkv[q_padded:]
                    context_parts.append(context_kv.clone() if online_mxfp8 else context_kv)
                    del context_kv
                    qkv = pack(qkv)
                output = load_linear(f"{p}.self_attn.o_proj", columns=q_range, padded_cols=q_padded)
                qn, kn, inn, post = loader.load_tensors(tuple(p + n + ".weight" for n in
                    (".self_attn.q_norm", ".self_attn.k_norm", ".input_layernorm", ".post_attention_layernorm")))
                gate_up = load_group(
                    (f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"),
                    (inter_range, inter_range),
                    (inter_padded, inter_padded),
                )
                if not mxfp8:
                    gate_up = pack(gate_up)
                mlp = MLPWeights(
                    gate_up,
                    load_linear(f"{p}.mlp.down_proj", columns=inter_range, padded_cols=inter_padded),
                )
                def conv(name):
                    return dict(
                        base=loader.load_tensor(f"{p}.{name}.base_kernel"),
                        projection=load_linear(f"{p}.{name}.kernel_projection", allow_online=False),
                    )
                layers.append(DraftLayerWeights(qkv, output, qn, kn, inn, post, mlp,
                                                conv("attention_conv"), conv("mlp_conv")))
            if mxfp8:
                context = loader.load_linear_group(tuple(kv_prefixes), row_ranges=(kv_range,) * len(kv_prefixes))
            selector_proj = load_linear("candidate_selector.hidden_projection", allow_online=False)
            predecessor, successor = loader.load_tensors(
                ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"))
        if not mxfp8:
            context = pack(concatenate(context_parts))
        return cls(projection, hidden_norm, context, norm, tuple(layers),
                   dict(projection=selector_proj, predecessor=predecessor, successor=successor))


def validate_metadata(manifest, config):
    c = config.text
    h, i = c["hidden_size"], c["intermediate_size"]
    q, kv, head = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"], c["head_dim"]
    d = c["dflash_config"]
    expected = {"fc.weight": (h, h * len(config.target_layers)), "hidden_norm.weight": (h,), "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (d["selector_rank"], h),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"])}
    linear_prefixes = {"fc", "candidate_selector.hidden_projection"}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in {"self_attn.q_proj": (q, h), "self_attn.k_proj": (kv, h),
                "self_attn.v_proj": (kv, h), "self_attn.o_proj": (h, q), "self_attn.q_norm": (head,),
                "self_attn.k_norm": (head,), "input_layernorm": (h,), "post_attention_layernorm": (h,),
                "mlp.gate_proj": (i, h), "mlp.up_proj": (i, h), "mlp.down_proj": (h, i)}.items():
            expected[p + name + ".weight"] = shape
            if name.endswith("_proj"):
                linear_prefixes.add(p + name)
        for name in ("attention_conv", "mlp_conv"):
            expected[p + name + ".base_kernel"] = (2, d["conv_kernel_size"], h)
            expected[p + name + ".kernel_projection.weight"] = (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h)
            linear_prefixes.add(p + name + ".kernel_projection")
    mxfp8 = _is_modelopt_mxfp8(c)
    expected_scales = {}
    if mxfp8:
        for prefix in linear_prefixes:
            rows, cols = expected[prefix + ".weight"]
            if cols % 32:
                raise ValueError(f"{prefix}: MXFP8 weight columns must be divisible by 32, got {cols}")
            expected_scales[prefix + ".weight_scale"] = (rows, cols // 32)
    if set(manifest.tensors) != set(expected) | set(expected_scales):
        raise ValueError("DFlash2 checkpoint tensor names disagree with its architecture")
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        prefix = name.removesuffix(".weight")
        want_dtype = "F8_E4M3" if (mxfp8 and name.endswith(".weight") and prefix in linear_prefixes) else "BF16"
        if tensor.shape != shape or tensor.dtype != want_dtype:
            raise ValueError(f"{name}: DFlash2 requires {want_dtype} storage with shape {shape}")
    for name, shape in expected_scales.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype not in ("U8", "F8_E8M0"):
            raise ValueError(f"{name}: DFlash2 MXFP8 requires U8/F8_E8M0 scales with shape {shape}")
    return linear_prefixes
