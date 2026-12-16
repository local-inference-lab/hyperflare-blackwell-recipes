# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LiLiCorr checkpoint projections with separate NVFP4 gate and up weights."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

DRAFT_BODY_QUANTIZATIONS = (None, "mxfp8", "nvfp4")

_LITETREE_HEAD_KEYS = (
    "M.weight",
    "T",
    "Wh.weight",
    "Wm.weight",
    "Wu.weight",
    "Wv.weight",
    "alpha",
    "bn",
    "eq",
    "g",
    "gh",
    "log_a",
    "mk_in.weight",
    "mlp.0.bias",
    "mlp.0.weight",
    "mlp.2.bias",
    "mlp.2.weight",
    "q.weight",
    "w.weight",
)


def _load_litetree_head(snapshot: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Load the FP32 LiteTree head parameters from tree_head/model.safetensors."""
    from safetensors import safe_open

    head_path = Path(snapshot) / "tree_head" / "model.safetensors"
    if not head_path.is_file():
        raise FileNotFoundError(f"LiteTree drafter requires {head_path}")
    weights = {}
    with safe_open(str(head_path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        missing = set(_LITETREE_HEAD_KEYS) - keys
        if missing:
            raise ValueError(f"LiteTree tree_head missing parameters: {sorted(missing)}")
        for key in _LITETREE_HEAD_KEYS:
            tensor = handle.get_tensor(key)
            if tensor.dtype != torch.float32:
                raise ValueError(f"LiteTree tree_head.{key} must be float32, got {tensor.dtype}")
            copied = persistent_copy(tensor.to(device=device, dtype=torch.float32).contiguous())
            record_numeric_tensor(copied)
            weights[key] = copied
    return weights


class DraftWeightLoader(DirectWeightLoader):
    @cached_property
    def quantization(self):
        config = json.loads((self.manifest.metadata_path / "config.json").read_text())
        q = config.get("quantization_config")
        if q is None:
            return {}
        if (q.get("quant_method") == "modelopt" and q.get("quant_algo") == "MIXED_PRECISION"
                and isinstance(q.get("quantized_layers"), dict)):
            return q["quantized_layers"]
        if (q.get("quant_method") != "modelopt_fp4" or q.get("quant_algo") != "W4A16_NVFP4"
                or q.get("group_size") != 16 or q.get("kv_cache_quant_algo") is not None):
            raise ValueError("LiLiCorr requires W4A16 NVFP4 with 16-value scales or modelopt MIXED_PRECISION")
        excluded = q["exclude_modules"]
        if q.get("ignore", excluded) != excluded:
            raise ValueError("LiLiCorr quantization exclusion declarations disagree")
        return {name.removesuffix(".weight"): dict(quant_algo=q["quant_algo"], group_size=q["group_size"])
                for name in self.manifest.tensors if name.endswith(".weight")
                and not any(fnmatchcase(name.removesuffix(".weight"), pattern) for pattern in excluded)}

    def projection(self, prefix, *, rows=None, columns=None, temporary=False):
        if prefix in self.quantization:
            return self.load_linear(prefix, rows=rows, columns=columns, temporary=temporary)
        extent = None
        if rows is not None or columns is not None:
            extent = (slice(*rows) if rows is not None else slice(None),
                      slice(*columns) if columns is not None else slice(None))
        return self.tensor(prefix + ".weight", extent=extent, temporary=temporary)

    def tensor(self, name, *, extent=None, temporary=False):
        value = self.load_tensor(name, extent=extent, temporary=temporary)
        if value.dtype != torch.bfloat16:
            raise ValueError(f"LiLiCorr requires BF16 unquantized parameters: {name}")
        return value

    def biased(self, prefix, *, temporary=False):
        return self.projection(prefix, temporary=temporary), self.tensor(prefix + ".bias", temporary=temporary)

    def lattice(self, config):
        prefix, c = "lilicorr.", config.text["dflash_config"]
        weights = {name: self.tensor(prefix + name) for name in
                   ("slot_embedding", "rank_embedding", "relative_slot_bias", "same_slot_bias")}
        for name in ("token_proj", "pass_hidden_proj", "context_proj", "anchor_out_head"):
            weights[name] = self.biased(prefix + name)
        weights["feature_norm"] = self.tensor(prefix + "feature_norm.weight"), self.tensor(prefix + "feature_norm.bias")
        for name in ("output_norm", "anchor_norm"):
            weights[name] = self.tensor(prefix + name + ".weight")
        weights["feature_mlp"] = tuple(self.biased(prefix + "feature_mlp." + name) for name in ("up_proj", "down_proj"))
        factor = self.projection(prefix + "factor_input_proj", temporary=True)
        bias = self.tensor(prefix + "factor_input_proj.bias")
        hidden = c["lilicorr_hidden_size"]
        if factor.shape != (hidden, 3 * hidden):
            raise ValueError("LiLiCorr factor input must project candidate, anchor, and their product")
        parts = factor.split(hidden, dim=1)
        weights["factor"] = (
            persistent_cat((parts[0], parts[2]), dim=1),
            persistent_copy(parts[1].contiguous()),
        ), bias
        edges = [self.biased(prefix + name, temporary=True) for name in ("out_head", "in_head")]
        weights["edges"] = tuple(persistent_cat([edge[i] for edge in edges], dim=0) for i in (0, 1))
        layers = []
        for index in range(c["lilicorr_num_layers"]):
            p = f"{prefix}layers.{index}."
            layers.append(dict(attn_norm=self.tensor(p + "attn_norm.weight"),
                qkv=(self.tensor(p + "attn.in_proj_weight"),
                     self.tensor(p + "attn.in_proj_bias")),
                output=self.biased(p + "attn.out_proj"), mlp_norm=self.tensor(p + "mlp_norm.weight"),
                mlp=tuple(self.biased(p + "mlp." + name) for name in ("up_proj", "down_proj"))))
        weights["layers"] = tuple(layers)
        return weights


@weight_container(('projection', 'hidden_norm', 'norm', 'context_kv', 'layers', 'lattice', 'tree_head', 'head'))
@dataclass(frozen=True)
class DraftWeights:
    projection: object
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    context_kv: object
    layers: tuple[dict, ...]
    lattice: dict | None
    tree_head: dict | None = None
    head: object = None

    @classmethod
    def load(cls, snapshot, config, device, *, shard=None, progress=None, draft_body_quantization=None):
        if draft_body_quantization not in DRAFT_BODY_QUANTIZATIONS:
            raise ValueError(f"unsupported LiLiCorr draft_body_quantization: {draft_body_quantization!r}")
        shard = TensorParallelShard(0, 1) if shard is None else shard
        config.validate_shard(shard)
        manifest = inspect_indexed_checkpoint(snapshot)
        c = config.text
        dim = c["head_dim"]
        q_range = shard.partition(c["num_attention_heads"] * dim, alignment=dim)
        kv_heads = shard.replicated_partition(c["num_key_value_heads"])
        kv_range = (kv_heads[0] * dim, kv_heads[1] * dim)
        local_q_width = config.local_attention_heads(shard) * dim
        mlp_range = shard.partition(c["intermediate_size"], alignment=16)

        def quantize_body(weight):
            if draft_body_quantization is None or not isinstance(weight, torch.Tensor):
                return weight
            if draft_body_quantization == "mxfp8":
                return quantize_bf16_linear_as_mxfp8(weight)
            return nvfp4_draft_projection(weight)

        context_parts = []
        context_kv_prefixes = []
        context_kv_ranges = []
        with DraftWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def body_projection(prefix, *, rows=None, columns=None):
                if draft_body_quantization is None or prefix in loader.quantization:
                    return loader.projection(prefix, rows=rows, columns=columns)
                return quantize_body(loader.projection(prefix, rows=rows, columns=columns, temporary=True))

            projection = body_projection("fc")
            hidden_norm, norm = loader.tensor("hidden_norm.weight"), loader.tensor("norm.weight")
            head = (loader.projection("lm_head", rows=shard.partition(c["vocab_size"]))
                    if config.has_own_lm_head else None)
            layers = []
            for index in range(config.layers):
                p = f"layers.{index}."
                qkv_prefixes = tuple(p + "self_attn." + name for name in ("q_proj", "k_proj", "v_proj"))
                qkv_formats = tuple(loader.linear_format(name) for name in qkv_prefixes)
                same_qkv_format = len(set(qkv_formats)) == 1 and (
                    not qkv_formats[0].startswith(("prq1_", "prq2_", "prq3_"))
                    or len({loader._prq_weight_scale_2(name) for name in qkv_prefixes}) == 1
                )
                quantize_qkv = draft_body_quantization is not None and not any(
                    name in loader.quantization for name in qkv_prefixes
                )
                if same_qkv_format and (qkv_formats[0] == "bfloat16" or not any(name in loader.quantization for name in qkv_prefixes)):
                    qkv_raw = loader.load_linear_group(
                        qkv_prefixes,
                        row_ranges=(q_range, kv_range, kv_range),
                        temporary=quantize_qkv,
                    )
                    context_slice = qkv_raw[local_q_width:]
                    context_parts.append(context_slice.clone() if quantize_qkv else context_slice)
                    qkv = quantize_body(qkv_raw) if quantize_qkv else qkv_raw
                    del qkv_raw, context_slice
                else:
                    qkv = loader.load_mixed_linear_group(
                        qkv_prefixes,
                        row_ranges=(q_range, kv_range, kv_range),
                    )
                    context_kv_prefixes.extend(qkv_prefixes[1:])
                    context_kv_ranges.extend((kv_range, kv_range))
                sink = (persistent_copy(loader.tensor(
                    p + "self_attn.attention_sink_bias",
                    extent=slice(*shard.partition(c["num_attention_heads"])),
                    temporary=True,
                ).float()) if config.has_sink_bias else None)
                gate_prefix, up_prefix = p + "mlp.gate_proj", p + "mlp.up_proj"
                down_weight = body_projection(p + "mlp.down_proj", columns=mlp_range)
                gate_fmt = loader.linear_format(gate_prefix)
                up_fmt = loader.linear_format(up_prefix)
                can_fuse_mlp = (
                    gate_prefix not in loader.quantization
                    and up_prefix not in loader.quantization
                ) or (
                    gate_prefix in loader.quantization
                    and up_prefix in loader.quantization
                    and gate_fmt == up_fmt
                    and (
                        gate_fmt != "nvfp4"
                        or loader._nvfp4_calibration(gate_prefix) == loader._nvfp4_calibration(up_prefix)
                    )
                    and (
                        not gate_fmt.startswith(("prq1_", "prq2_", "prq3_"))
                        or loader._prq_weight_scale_2(gate_prefix) == loader._prq_weight_scale_2(up_prefix)
                    )
                )
                if can_fuse_mlp:
                    quantize_mlp = draft_body_quantization is not None and gate_prefix not in loader.quantization
                    gate_up_raw = loader.load_linear_group(
                        (gate_prefix, up_prefix),
                        row_ranges=(mlp_range, mlp_range),
                        temporary=quantize_mlp,
                    )
                    gate_up = quantize_body(gate_up_raw) if quantize_mlp else gate_up_raw
                    del gate_up_raw
                    mlp = MLPWeights(gate_up=gate_up, down=down_weight)
                else:
                    mlp = (
                        body_projection(gate_prefix, rows=mlp_range),
                        body_projection(up_prefix, rows=mlp_range),
                        down_weight,
                    )
                layers.append(dict(qkv=qkv,
                    output=body_projection(p + "self_attn.o_proj", columns=q_range),
                    q_norm=loader.tensor(p + "self_attn.q_norm.weight"), k_norm=loader.tensor(p + "self_attn.k_norm.weight"),
                    sink=sink,
                    input_norm=loader.tensor(p + "input_layernorm.weight"),
                    post_norm=loader.tensor(p + "post_attention_layernorm.weight"),
                    mlp=mlp,
                    **{kind: dict(base=loader.tensor(p + kind + ".base_kernel"),
                        projection=loader.projection(p + kind + ".kernel_projection"))
                       for kind in ("attention_conv", "mlp_conv")}))
            if context_kv_prefixes:
                context_kv = loader.load_mixed_linear_group(context_kv_prefixes, row_ranges=context_kv_ranges)
            else:
                context_kv = None
            lattice = None if config.is_litetree else loader.lattice(config)
        tree_head = _load_litetree_head(snapshot, device) if config.is_litetree else None
        if context_kv is None:
            if draft_body_quantization is not None and all(isinstance(part, torch.Tensor) for part in context_parts):
                context_kv = quantize_body(torch.cat(context_parts))
            else:
                context_kv = persistent_cat(context_parts)
        return cls(projection, hidden_norm, norm, context_kv, tuple(layers), lattice, tree_head=tree_head, head=head)
