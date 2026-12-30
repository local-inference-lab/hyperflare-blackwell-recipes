# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-preserving tensor partitions for Inkling2's dense DSpark decoder."""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import IndexedCheckpoint, _read_header
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


def mtp_quantization(configuration, names):
    groups = configuration.get("mtp", {}).get("parameter_groups", ())
    declared, quantized = set(), {}
    for group in groups:
        tensors = group.get("tensors", ())
        if not tensors or declared.intersection(tensors):
            raise ValueError("Inkling2 MTP precision groups must contain distinct tensor names")
        declared.update(tensors)
        if group.get("compute_dtype") == "bfloat16":
            if (group.get("output_dtype") != "bfloat16" or group.get("weight_transform") != "cast"
                    or group.get("required_activation_quantization") is not None
                    or group.get("weight_block_shape") != []):
                raise ValueError("Inkling2 MTP BF16 weights require an unquantized precision declaration")
        elif group.get("compute_dtype") == "mxfp8":
            if (group.get("output_dtype") != "float8_e4m3fn"
                    or group.get("weight_transform") != "mxfp8_nearest"
                    or group.get("weight_block_shape") != [1, 32]
                    or group.get("required_activation_quantization") != {
                        "block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest", "scale_dtype": "ue8m0"}):
                raise ValueError("Inkling2 MTP MXFP8 weights require nearest E4M3 activations and UE8M0 K32 scales")
            for name in tensors:
                if not name.endswith(".weight") or ".mlp." not in name:
                    raise ValueError("Inkling2 MTP MXFP8 storage is defined for dense MLP matrices")
                quantized[name.removesuffix(".weight")] = {"quant_algo": "MXFP8", "group_size": 32}
        else:
            raise ValueError("Inkling2 MTP weights require BF16 or MXFP8 precision groups")
    expected = declared | {prefix + ".weight_scale" for prefix in quantized}
    if expected != set(names):
        raise ValueError("Inkling2 MTP precision groups must cover exactly the sidecar tensors")
    return quantized


class DraftWeightLoader(DirectWeightLoader):
    @cached_property
    def quantization(self):
        configuration = json.loads((self.manifest.snapshot / "hf_quant_config.json").read_text())
        return mtp_quantization(configuration, self.manifest.tensors)


class DraftCheckpoint(IndexedCheckpoint):
    @property
    def index_path(self):
        return None


@weight_container(('qkv', 'context_kv', 'output', 'query_norm', 'key_norm', 'context_key_norm', 'context_norm', 'input_norm', 'post_attention_norm', 'mlp'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: torch.Tensor
    context_kv: torch.Tensor
    output: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    context_key_norm: torch.Tensor
    context_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(('embedding', 'state_weight', 'hidden_weight', 'context_weight', 'bias', 'head', 'head_bias', 'context_norm'))
@dataclass(frozen=True)
class RecurrentWeights:
    embedding: torch.Tensor
    state_weight: torch.Tensor
    context_weight: object
    bias: torch.Tensor
    head: object
    head_bias: torch.Tensor
    context_norm: torch.Tensor
    softcap: float = 30.
    hidden_weight: object | None = None


def fold_recurrent_head(head, hidden_out, hidden_bias, *, chunk=4096, temporary=False):
    """Fold the BF16 output map through the vocabulary head with FP64 products."""
    if (head.ndim != 2 or hidden_out.ndim != 2 or hidden_out.shape[0] != head.shape[1]
            or hidden_bias.shape != (head.shape[1],)
            or any(t.dtype != torch.bfloat16 or t.device != head.device for t in (head, hidden_out, hidden_bias))):
        raise ValueError("recurrent output folding requires compatible BF16 output and vocabulary matrices")
    shape = (head.shape[0], hidden_out.shape[1])
    weight = (torch.empty(shape, dtype=torch.bfloat16, device=head.device) if temporary
              else persistent_empty(shape, torch.bfloat16, head.device))
    bias = persistent_empty((head.shape[0],), torch.bfloat16, head.device)
    projection, offset = hidden_out.double(), hidden_bias.double()
    for start in range(0, head.shape[0], chunk):
        rows = slice(start, start + chunk)
        source = head[rows].double()
        weight[rows].copy_(source @ projection)
        bias[rows].copy_(source @ offset)
    return weight, bias


@weight_container(('alpha', 'mask_embedding', 'norm', 'layers', 'recurrent', 'draft_head'))
@dataclass(frozen=True)
class DraftWeights:
    alpha: torch.Tensor
    mask_embedding: torch.Tensor
    norm: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]
    recurrent: RecurrentWeights
    draft_head: object | None = None

    @classmethod
    def load(cls, snapshot, config, device, shard, *, target_head, progress=None,
             draft_head_quantization=None, markov_head_quantization=None,
             draft_body_quantization=None):
        if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported DSpark draft head quantization: {draft_head_quantization!r}")
        if markov_head_quantization not in (None, "nvfp4", "mxfp8", "fp8"):
            raise ValueError(f"unsupported DSpark Markov head quantization: {markov_head_quantization!r}")
        if draft_body_quantization not in (None, "mxfp8"):
            raise ValueError(f"unsupported DSpark draft body quantization: {draft_body_quantization!r}")
        quantize_body = draft_body_quantization == "mxfp8"
        snapshot = Path(snapshot)
        sidecar, tensors = _read_header(snapshot / "mtp.safetensors", "mtp.safetensors")
        manifest = DraftCheckpoint(snapshot, tensors, (sidecar,))
        d = config.draft
        hidden = config.text["hidden_size"]
        q_rows = shard.partition(d.heads * d.head_dim, alignment=d.head_dim)
        kv_rows = shard.partition(d.kv_heads * d.head_dim, alignment=d.head_dim)
        intermediate = shard.partition(d.text["intermediate_size"], alignment=32)
        with DraftWeightLoader(manifest, device, progress=progress, progress_label="Load DSpark weights") as loader:
            loader.quantization

            def check_vector(name, width):
                src = loader._sources[name]
                if src.dtype != torch.bfloat16 or src.shape != (width,):
                    raise ValueError(f"{name} requires BF16 shape [{width}]")

            def load_vectors(specs):
                for name, width in specs:
                    check_vector(name, width)
                return loader.load_tensors(tuple(name for name, _ in specs))

            def maybe_mxfp8(weight, enabled):
                if enabled and isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
                    return quantize_bf16_linear_as_mxfp8(weight)
                return weight

            layers = []
            for index in range(d.layers):
                prefix = f"layers.{index}"
                attention = prefix + ".self_attn."
                qkv = maybe_mxfp8(
                    loader.load_linear_group(tuple(attention + role + "_proj" for role in ("q", "k", "v")),
                        row_ranges=(q_rows, kv_rows, kv_rows), temporary=quantize_body),
                    quantize_body,
                )
                context = loader.load_linear_group(tuple(attention + role + "_proj_ctx" for role in ("k", "v")),
                    row_ranges=(kv_rows, kv_rows))
                output = maybe_mxfp8(
                    loader.load_linear(attention + "o_proj", columns=q_rows, temporary=quantize_body),
                    quantize_body,
                )
                gate_up_name = prefix + ".mlp.gate_proj"
                mlp_is_bf16 = gate_up_name not in loader.quantization
                q_mlp = quantize_body and mlp_is_bf16
                mlp = MLPWeights(
                    maybe_mxfp8(
                        loader.load_linear_group(tuple(prefix + ".mlp." + role + "_proj" for role in ("gate", "up")),
                            row_ranges=(intermediate, intermediate), temporary=q_mlp),
                        q_mlp,
                    ),
                    maybe_mxfp8(
                        loader.load_linear(prefix + ".mlp.down_proj", columns=intermediate, temporary=q_mlp),
                        q_mlp,
                    ),
                )
                norms = load_vectors((
                    (attention + "q_norm.weight", d.head_dim),
                    (attention + "k_norm.weight", d.head_dim),
                    (attention + "k_norm_ctx.weight", d.head_dim),
                    (prefix + ".dflare_norm.weight", hidden),
                    (prefix + ".input_layernorm.weight", hidden),
                    (prefix + ".post_attention_layernorm.weight", hidden),
                ))
                layers.append(DraftLayerWeights(qkv, context, output, *norms, mlp))

            rank = d.markov_rank
            fuse_src = loader._sources["fuse_weight"]
            if fuse_src.shape != (d.layers + 1, len(d.auxiliary_layers)) or fuse_src.dtype != torch.bfloat16:
                raise ValueError("Inkling2 fuse_weight must provide one BF16 target-tap mixture per draft layer and recurrence")
            state_src = loader._sources["markov_head.rnn_proj.weight"]
            if state_src.dtype != torch.bfloat16 or state_src.shape != (3 * rank, 2 * rank + 2 * hidden):
                raise ValueError("Inkling2 recurrent projection must consume state, predecessor embedding, draft hidden, and target context")
            emb_src = loader._sources["markov_head.markov_w1.weight"]
            if emb_src.dtype != torch.bfloat16 or emb_src.shape != (config.vocabulary, rank):
                raise ValueError("Inkling2 predecessor embedding must be a BF16 vocabulary by recurrent-rank matrix")
            for name, width in (
                ("markov_head.hidden_out.bias", hidden),
                ("markov_head.rnn_proj.bias", 3 * rank),
                ("markov_head.dflare_norm.weight", hidden),
                ("mask_embed", hidden),
                ("norm.weight", hidden),
            ):
                check_vector(name, width)

            loader._require_open()
            fuse = loader._queue_tensor("fuse_weight", temporary=True)
            state = loader._queue_tensor("markov_head.rnn_proj.weight", temporary=True)
            embedding = loader._queue_tensor("markov_head.markov_w1.weight")
            hidden_out = loader._queue_tensor("markov_head.hidden_out.weight", temporary=True)
            hidden_bias = loader._queue_tensor("markov_head.hidden_out.bias")
            rnn_bias = loader._queue_tensor("markov_head.rnn_proj.bias")
            context_norm = loader._queue_tensor("markov_head.dflare_norm.weight")
            mask_embedding = loader._queue_tensor("mask_embed")
            final_norm = loader._queue_tensor("norm.weight")
            loader._session.flush()

            alpha = persistent_copy(fuse.float().softmax(-1).bfloat16())
            head, head_bias = fold_recurrent_head(
                target_head, hidden_out, hidden_bias, temporary=markov_head_quantization is not None
            )
            if markov_head_quantization == "fp8":
                from hyperflare_recipes.components.markov_sampling import fp8_markov_head
                head = fp8_markov_head(head)
            elif markov_head_quantization is not None:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
                head = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}[markov_head_quantization](head)
            hidden_weight = state[:, 2 * rank:2 * rank + hidden].contiguous()
            context_weight = state[:, 2 * rank + hidden:].contiguous()
            hidden_weight = (quantize_bf16_linear_as_mxfp8(hidden_weight)
                             if quantize_body else persistent_copy(hidden_weight))
            context_weight = (quantize_bf16_linear_as_mxfp8(context_weight)
                              if quantize_body else persistent_copy(context_weight))
            recurrent = RecurrentWeights(
                embedding=embedding,
                state_weight=persistent_copy(state[:, :2 * rank].contiguous()),
                hidden_weight=hidden_weight,
                context_weight=context_weight,
                bias=persistent_copy(rnn_bias.float()),
                head=head,
                head_bias=head_bias,
                context_norm=context_norm,
            )
            draft_head = None
            if draft_head_quantization is not None:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
                draft_head = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}[draft_head_quantization](target_head)
            return cls(alpha, mask_embedding, final_norm, tuple(layers), recurrent, draft_head)
