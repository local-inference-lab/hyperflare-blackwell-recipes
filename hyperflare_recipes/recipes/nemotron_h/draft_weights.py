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
        return self.tensors(((name, extent, temporary),))[0]

    def tensors(self, requests):
        """Validate BF16 dtype and transfer a batch of unquantized tensors in one flush."""
        self._require_open()
        requests = tuple(requests)
        for name, _extent, _temporary in requests:
            if self._sources[name].dtype != torch.bfloat16:
                raise ValueError(f"LiLiCorr requires BF16 unquantized parameters: {name}")
        targets = tuple(
            self._queue_tensor(name, extent=extent, temporary=temporary)
            for name, extent, temporary in requests
        )
        if targets:
            self._session.flush()
        return targets

    def biased(self, prefix, *, temporary=False):
        if prefix in self.quantization:
            return self.load_linear(prefix, temporary=temporary), self.tensor(prefix + ".bias", temporary=temporary)
        return self.tensors(((prefix + ".weight", None, temporary), (prefix + ".bias", None, temporary)))

    def lattice(self, config):
        prefix, c = "lilicorr.", config.text["dflash_config"]
        quantized = self.quantization
        num_layers = c["lilicorr_num_layers"]
        hidden = c["lilicorr_hidden_size"]

        # Queue every unquantized BF16 lattice parameter (embeddings, norms, biases,
        # unquantized projections, and per-layer attention/MLP weights) into one flush.
        batch_reqs: list[tuple[str, object | None, bool]] = []

        def queue_tensor(name: str, *, temporary: bool = False) -> int:
            idx = len(batch_reqs)
            batch_reqs.append((name, None, temporary))
            return idx

        def queue_proj(proj_prefix: str, *, temporary: bool = False):
            if proj_prefix in quantized:
                return ("quant", proj_prefix, temporary)
            return ("batch", queue_tensor(proj_prefix + ".weight", temporary=temporary))

        def queue_biased(proj_prefix: str, *, temporary: bool = False):
            return queue_proj(proj_prefix, temporary=temporary), queue_tensor(
                proj_prefix + ".bias", temporary=temporary
            )

        embed_slots = {
            name: queue_tensor(prefix + name)
            for name in ("slot_embedding", "rank_embedding", "relative_slot_bias", "same_slot_bias")
        }
        top_proj_slots = {
            name: queue_biased(prefix + name)
            for name in ("token_proj", "pass_hidden_proj", "context_proj", "anchor_out_head")
        }
        feature_norm_slots = (
            queue_tensor(prefix + "feature_norm.weight"),
            queue_tensor(prefix + "feature_norm.bias"),
        )
        norm_slots = {name: queue_tensor(prefix + name + ".weight") for name in ("output_norm", "anchor_norm")}
        feature_mlp_slots = tuple(
            queue_biased(prefix + "feature_mlp." + name) for name in ("up_proj", "down_proj")
        )
        factor_proj_slot = queue_proj(prefix + "factor_input_proj", temporary=True)
        factor_bias_slot = queue_tensor(prefix + "factor_input_proj.bias")
        edge_slots = tuple(queue_biased(prefix + name, temporary=True) for name in ("out_head", "in_head"))

        layer_slots = []
        for index in range(num_layers):
            p = f"{prefix}layers.{index}."
            layer_slots.append(
                (
                    queue_tensor(p + "attn_norm.weight"),
                    queue_tensor(p + "attn.in_proj_weight"),
                    queue_tensor(p + "attn.in_proj_bias"),
                    queue_biased(p + "attn.out_proj"),
                    queue_tensor(p + "mlp_norm.weight"),
                    tuple(queue_biased(p + "mlp." + name) for name in ("up_proj", "down_proj")),
                )
            )

        loaded = list(self.tensors(batch_reqs))

        def resolve_proj(slot, batch):
            kind = slot[0]
            if kind == "batch":
                tensor = batch[slot[1]]
                batch[slot[1]] = None
                return tensor
            return self.load_linear(slot[1], temporary=slot[2])

        def resolve_biased(pair, batch):
            bias = batch[pair[1]]
            batch[pair[1]] = None
            return resolve_proj(pair[0], batch), bias

        weights = {name: loaded[idx] for name, idx in embed_slots.items()}
        for name, pair in top_proj_slots.items():
            weights[name] = resolve_biased(pair, loaded)
        weights["feature_norm"] = (loaded[feature_norm_slots[0]], loaded[feature_norm_slots[1]])
        for name, idx in norm_slots.items():
            weights[name] = loaded[idx]
        weights["feature_mlp"] = tuple(resolve_biased(pair, loaded) for pair in feature_mlp_slots)
        factor = resolve_proj(factor_proj_slot, loaded)
        bias = loaded[factor_bias_slot]
        if factor.shape != (hidden, 3 * hidden):
            raise ValueError("LiLiCorr factor input must project candidate, anchor, and their product")
        parts = factor.split(hidden, dim=1)
        weights["factor"] = (
            persistent_cat((parts[0], parts[2]), dim=1),
            persistent_copy(parts[1].contiguous()),
        ), bias
        del factor, parts
        edges = [resolve_biased(pair, loaded) for pair in edge_slots]
        weights["edges"] = tuple(persistent_cat([edge[i] for edge in edges], dim=0) for i in (0, 1))
        del edges
        layers = []
        for attn_norm_i, in_w_i, in_b_i, out_pair, mlp_norm_i, mlp_pairs in layer_slots:
            layers.append(
                dict(
                    attn_norm=loaded[attn_norm_i],
                    qkv=(loaded[in_w_i], loaded[in_b_i]),
                    output=resolve_biased(out_pair, loaded),
                    mlp_norm=loaded[mlp_norm_i],
                    mlp=tuple(resolve_biased(pair, loaded) for pair in mlp_pairs),
                )
            )
        del loaded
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
        has_mixed_context_kv = False
        with DraftWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def proj_extent(*, rows=None, columns=None):
                if rows is None and columns is None:
                    return None
                return (
                    slice(*rows) if rows is not None else slice(None),
                    slice(*columns) if columns is not None else slice(None),
                )

            def body_projection(prefix, *, rows=None, columns=None):
                if draft_body_quantization is None or prefix in loader.quantization:
                    return loader.projection(prefix, rows=rows, columns=columns)
                return quantize_body(loader.projection(prefix, rows=rows, columns=columns, temporary=True))

            # Batch unquantized top-level tensors (hidden_norm, norm, and unquantized fc / lm_head) in one flush.
            top_reqs: list[tuple[str, object | None, bool]] = [
                ("hidden_norm.weight", None, False),
                ("norm.weight", None, False),
            ]
            fc_idx = None
            if "fc" not in loader.quantization:
                fc_idx = len(top_reqs)
                top_reqs.append(("fc.weight", None, draft_body_quantization is not None))
            head_idx = None
            if config.has_own_lm_head and "lm_head" not in loader.quantization:
                head_idx = len(top_reqs)
                top_reqs.append(("lm_head.weight", proj_extent(rows=shard.partition(c["vocab_size"])), False))
            top_loaded = loader.tensors(top_reqs)
            hidden_norm, norm = top_loaded[0], top_loaded[1]
            if fc_idx is not None:
                fc_raw = top_loaded[fc_idx]
                projection = quantize_body(fc_raw) if draft_body_quantization is not None else fc_raw
                del fc_raw
            else:
                projection = body_projection("fc")
            if not config.has_own_lm_head:
                head = None
            elif head_idx is not None:
                head = top_loaded[head_idx]
            else:
                head = loader.projection("lm_head", rows=shard.partition(c["vocab_size"]))
            del top_loaded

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
                context_kv_prefixes.extend(qkv_prefixes[1:])
                context_kv_ranges.extend((kv_range, kv_range))
                if same_qkv_format and (qkv_formats[0] == "bfloat16" or not any(name in loader.quantization for name in qkv_prefixes)):
                    qkv_raw = loader.load_linear_group(
                        qkv_prefixes,
                        row_ranges=(q_range, kv_range, kv_range),
                        temporary=quantize_qkv,
                    )
                    if not has_mixed_context_kv:
                        context_slice = qkv_raw[local_q_width:]
                        context_parts.append(context_slice.clone() if quantize_qkv else context_slice)
                        del context_slice
                    qkv = quantize_body(qkv_raw) if quantize_qkv else qkv_raw
                    del qkv_raw
                else:
                    qkv = loader.load_mixed_linear_group(
                        qkv_prefixes,
                        row_ranges=(q_range, kv_range, kv_range),
                    )
                    has_mixed_context_kv = True
                    context_parts.clear()

                gate_prefix, up_prefix = p + "mlp.gate_proj", p + "mlp.up_proj"
                down_prefix = p + "mlp.down_proj"
                o_prefix = p + "self_attn.o_proj"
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

                # Batch all per-layer unquantized norms, sink bias, conv kernels, and unquantized
                # projections (down_proj, o_proj, conv projections, unfused gate/up) into one flush.
                layer_reqs: list[tuple[str, object | None, bool]] = [
                    (p + "self_attn.q_norm.weight", None, False),
                    (p + "self_attn.k_norm.weight", None, False),
                    (p + "input_layernorm.weight", None, False),
                    (p + "post_attention_layernorm.weight", None, False),
                    (p + "attention_conv.base_kernel", None, False),
                    (p + "mlp_conv.base_kernel", None, False),
                ]
                sink_idx = None
                if config.has_sink_bias:
                    sink_idx = len(layer_reqs)
                    layer_reqs.append(
                        (
                            p + "self_attn.attention_sink_bias",
                            slice(*shard.partition(c["num_attention_heads"])),
                            True,
                        )
                    )

                def queue_body_proj(proj_prefix: str, *, rows=None, columns=None) -> int | None:
                    if proj_prefix in loader.quantization:
                        return None
                    idx = len(layer_reqs)
                    layer_reqs.append(
                        (
                            proj_prefix + ".weight",
                            proj_extent(rows=rows, columns=columns),
                            draft_body_quantization is not None,
                        )
                    )
                    return idx

                down_idx = queue_body_proj(down_prefix, columns=mlp_range)
                o_idx = queue_body_proj(o_prefix, columns=q_range)
                gate_idx = None if can_fuse_mlp else queue_body_proj(gate_prefix, rows=mlp_range)
                up_idx = None if can_fuse_mlp else queue_body_proj(up_prefix, rows=mlp_range)
                conv_proj_indices: dict[str, int | None] = {}
                for kind in ("attention_conv", "mlp_conv"):
                    cp = p + kind + ".kernel_projection"
                    if cp in loader.quantization:
                        conv_proj_indices[kind] = None
                    else:
                        conv_proj_indices[kind] = len(layer_reqs)
                        layer_reqs.append((cp + ".weight", None, False))

                layer_loaded = list(loader.tensors(layer_reqs))
                q_norm, k_norm, input_norm, post_norm, attn_conv_base, mlp_conv_base = layer_loaded[:6]
                if sink_idx is not None:
                    sink_raw = layer_loaded[sink_idx]
                    layer_loaded[sink_idx] = None
                    sink = persistent_copy(sink_raw.float())
                    del sink_raw
                else:
                    sink = None

                def resolve_body_proj(proj_prefix: str, idx: int | None, batch: list, *, rows=None, columns=None):
                    if idx is None:
                        return body_projection(proj_prefix, rows=rows, columns=columns)
                    raw = batch[idx]
                    batch[idx] = None
                    return quantize_body(raw) if draft_body_quantization is not None else raw

                down_weight = resolve_body_proj(down_prefix, down_idx, layer_loaded, columns=mlp_range)
                output_weight = resolve_body_proj(o_prefix, o_idx, layer_loaded, columns=q_range)
                conv_entries = {}
                for kind, base_tensor in (("attention_conv", attn_conv_base), ("mlp_conv", mlp_conv_base)):
                    c_idx = conv_proj_indices[kind]
                    c_proj = (
                        loader.projection(p + kind + ".kernel_projection")
                        if c_idx is None
                        else layer_loaded[c_idx]
                    )
                    conv_entries[kind] = dict(base=base_tensor, projection=c_proj)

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
                        resolve_body_proj(gate_prefix, gate_idx, layer_loaded, rows=mlp_range),
                        resolve_body_proj(up_prefix, up_idx, layer_loaded, rows=mlp_range),
                        down_weight,
                    )
                del layer_loaded
                layers.append(
                    dict(
                        qkv=qkv,
                        output=output_weight,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        sink=sink,
                        input_norm=input_norm,
                        post_norm=post_norm,
                        mlp=mlp,
                        **conv_entries,
                    )
                )
            if has_mixed_context_kv:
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
