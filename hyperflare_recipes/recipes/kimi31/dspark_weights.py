# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sharded Inferact Kimi K3.1 DSpark MLA, context, and Markov weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


@weight_container(('attention', 'input_norm', 'post_attention_norm', 'mlp'))
@dataclass(frozen=True)
class DraftLayerWeights:
    attention: dict
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'embedding', 'head', 'markov_embedding', 'markov_head', 'layers'))
@dataclass(frozen=True)
class DraftWeights:
    """One rank's MLA draft with the target embedding and output head shared.

    ``context_kv`` concatenates every layer's complete KV latent projection. The
    draft input projections reuse rank-local rows of those same weights. Query
    and KV normalization, absorbed keys and values, and Markov weights retain
    BF16 storage when the remaining projections use online MXFP8.
    """

    projection: torch.Tensor | Weight
    hidden_norm: torch.Tensor
    context_kv: torch.Tensor
    norm: torch.Tensor
    embedding: torch.Tensor
    head: torch.Tensor | None
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]

    @classmethod
    def load(cls, snapshot, config, device, shard, *, target_embedding, target_head,
             progress=None, online_mxfp8=False):
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

        d = config.draft
        d.validate_shard(shard)
        c, hidden = d.text, config.hidden
        h0, h1 = shard.partition(d.heads)
        q_rows = shard.partition(c["q_lora_rank"])
        kv_width = c["kv_lora_rank"] + c["qk_rope_head_dim"]
        kv_rows = shard.partition(kv_width)
        hidden_rows = shard.partition(hidden, alignment=64)
        intermediate = shard.partition(c["intermediate_size"], alignment=32)
        vocabulary = shard.partition(config.vocabulary, alignment=64)
        for name, tensor, shape in (("embedding", target_embedding,
                (config.vocabulary, hidden_rows[1] - hidden_rows[0])),
                ("head", target_head, (vocabulary[1] - vocabulary[0], hidden))):
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(f"Kimi K3.1 DSpark target {name} must be a BF16 tensor of shape {shape}")
        if target_embedding.device != target_head.device:
            raise ValueError("Kimi K3.1 DSpark target embedding and head must share a device")
        selected_device = torch.device(device)
        if (target_embedding.device.type != selected_device.type
                or selected_device.index is not None and target_embedding.device != selected_device):
            raise ValueError("Kimi K3.1 DSpark target weights must be on the draft device")
        manifest = inspect_indexed_checkpoint(snapshot)
        _validate_checkpoint(manifest, d)

        def stored(weight):
            return quantize_bf16_linear_as_mxfp8(weight) if online_mxfp8 else weight

        cat = torch.cat if online_mxfp8 else persistent_cat
        def extent(rows=None, columns=None):
            if rows is None and columns is None:
                return None
            return (slice(*(rows or (None, None))), slice(*(columns or (None, None))))

        def load_batch(loader, specs, *, temporary):
            if not specs:
                return {}
            names = tuple(name for name, _ in specs)
            extents = tuple(ext for _, ext in specs)
            return dict(zip(names, loader.load_tensors(names, extents=extents, temporary=temporary), strict=True))

        layers = []
        with DirectWeightLoader(manifest, device,
                prefixes=("context_", "final_norm.", "layers.", "markov_head."),
                progress=progress, progress_label="Load draft weights") as loader:
            persistent_specs = [
                ("context_norm.weight", None),
                ("final_norm.weight", None),
                ("markov_head.markov_w1.weight", None),
                ("markov_head.markov_w2.weight", extent(rows=vocabulary)),
            ]
            if not online_mxfp8:
                persistent_specs.append(("context_proj.weight", extent(rows=hidden_rows)))
            for index in range(d.layers):
                prefix = f"layers.{index}"
                attention = prefix + ".self_attn"
                persistent_specs.extend((
                    (attention + ".q_a_layernorm.weight", None),
                    (attention + ".kv_a_layernorm.weight", None),
                    (prefix + ".input_layernorm.weight", None),
                    (prefix + ".post_attention_layernorm.weight", None),
                ))
                if not online_mxfp8:
                    persistent_specs.append((attention + ".q_b_proj.weight", extent(rows=(h0 * 192, h1 * 192))))
                    persistent_specs.append((attention + ".o_proj.weight", extent(columns=(h0 * 128, h1 * 128))))
                    persistent_specs.append((prefix + ".mlp.down_proj.weight", extent(columns=intermediate)))
            persistent_tensors = load_batch(loader, persistent_specs, temporary=False)

            top_temp_specs = [
                (f"layers.{index}.self_attn.kv_a_proj_with_mqa.weight", None)
                for index in range(d.layers)
            ]
            if online_mxfp8:
                top_temp_specs.append(("context_proj.weight", extent(rows=hidden_rows)))
            top_temp = load_batch(loader, top_temp_specs, temporary=True)

            projection = stored(
                top_temp.pop("context_proj.weight")
                if online_mxfp8
                else persistent_tensors.pop("context_proj.weight")
            )
            hidden_norm = persistent_tensors.pop("context_norm.weight")
            norm = persistent_tensors.pop("final_norm.weight")
            context_kv = persistent_cat(tuple(
                top_temp.pop(f"layers.{index}.self_attn.kv_a_proj_with_mqa.weight")
                for index in range(d.layers)
            ))
            for index in range(d.layers):
                prefix = f"layers.{index}"
                attention = prefix + ".self_attn"
                layer_temp_specs = [
                    (attention + ".q_a_proj.weight", extent(rows=q_rows)),
                    (attention + ".kv_b_proj.weight", extent(rows=(h0 * 256, h1 * 256))),
                    (prefix + ".mlp.gate_proj.weight", extent(rows=intermediate)),
                    (prefix + ".mlp.up_proj.weight", extent(rows=intermediate)),
                ]
                if online_mxfp8:
                    layer_temp_specs.append((attention + ".q_b_proj.weight", extent(rows=(h0 * 192, h1 * 192))))
                    layer_temp_specs.append((attention + ".o_proj.weight", extent(columns=(h0 * 128, h1 * 128))))
                    layer_temp_specs.append((prefix + ".mlp.down_proj.weight", extent(columns=intermediate)))
                layer_temp = load_batch(loader, layer_temp_specs, temporary=True)

                query = layer_temp.pop(attention + ".q_a_proj.weight")
                key_value = context_kv[index * kv_width + kv_rows[0]:index * kv_width + kv_rows[1]]
                latent_width = query.shape[0] + key_value.shape[0]
                latent = cat((query, key_value, query.new_zeros((-latent_width % 8, hidden))))
                del query
                kv = layer_temp.pop(attention + ".kv_b_proj.weight").view(h1 - h0, 256, 512)
                key = persistent_empty((h1 - h0, 128, 512), dtype=kv.dtype, device=kv.device).copy_(kv[:, :128])
                value = persistent_empty((h1 - h0, 512, 128), dtype=kv.dtype, device=kv.device).copy_(
                    kv[:, 128:].transpose(1, 2)
                )
                del kv
                query_norm = persistent_tensors.pop(attention + ".q_a_layernorm.weight")
                kv_norm = persistent_tensors.pop(attention + ".kv_a_layernorm.weight")
                input_norm = persistent_tensors.pop(prefix + ".input_layernorm.weight")
                post_norm = persistent_tensors.pop(prefix + ".post_attention_layernorm.weight")
                q_b_raw = (
                    layer_temp.pop(attention + ".q_b_proj.weight")
                    if online_mxfp8
                    else persistent_tensors.pop(attention + ".q_b_proj.weight")
                )
                o_raw = (
                    layer_temp.pop(attention + ".o_proj.weight")
                    if online_mxfp8
                    else persistent_tensors.pop(attention + ".o_proj.weight")
                )
                projections = dict(
                    latent_gate=stored(latent),
                    q_b=stored(q_b_raw),
                    key=key,
                    value=value,
                    query_norm=query_norm,
                    kv_norm=kv_norm,
                    output=stored(o_raw),
                )
                del latent, q_b_raw, o_raw
                gate = layer_temp.pop(prefix + ".mlp.gate_proj.weight")
                up = layer_temp.pop(prefix + ".mlp.up_proj.weight")
                gate_up = stored(cat((gate, up)))
                del gate, up
                down_raw = (
                    layer_temp.pop(prefix + ".mlp.down_proj.weight")
                    if online_mxfp8
                    else persistent_tensors.pop(prefix + ".mlp.down_proj.weight")
                )
                mlp = MLPWeights(gate_up, stored(down_raw))
                del down_raw
                layers.append(DraftLayerWeights(projections, input_norm, post_norm, mlp))
            markov_embedding = persistent_tensors.pop("markov_head.markov_w1.weight")
            markov_head = persistent_tensors.pop("markov_head.markov_w2.weight")
        return cls(projection, hidden_norm, context_kv, norm, target_embedding, None,
                   markov_embedding, markov_head, tuple(layers))


def _validate_checkpoint(manifest, config):
    c, hidden = config.text, config.text["hidden_size"]
    shapes = {"context_proj.weight": (hidden, len(config.auxiliary_layers) * hidden),
              "context_norm.weight": (hidden,), "final_norm.weight": (hidden,),
              "markov_head.markov_w1.weight": (c["vocab_size"], config.markov_rank),
              "markov_head.markov_w2.weight": (c["vocab_size"], config.markov_rank)}
    if c.get("enable_confidence_head") is True:
        shapes["confidence_head.proj.weight"] = (1, hidden + (config.markov_rank
            if c.get("confidence_head_with_markov") is True else 0))
        shapes["confidence_head.proj.bias"] = (1,)
    attention = {"q_a_proj": (c["q_lora_rank"], hidden),
                 "q_b_proj": (config.heads * c["qk_head_dim"], c["q_lora_rank"]),
                 "q_a_layernorm": (c["q_lora_rank"],),
                 "kv_a_proj_with_mqa": (c["kv_lora_rank"] + c["qk_rope_head_dim"], hidden),
                 "kv_b_proj": (config.heads * (c["qk_nope_head_dim"] + c["v_head_dim"]), c["kv_lora_rank"]),
                 "kv_a_layernorm": (c["kv_lora_rank"],),
                 "o_proj": (hidden, config.heads * c["v_head_dim"])}
    for index in range(config.layers):
        prefix = f"layers.{index}"
        for name, shape in attention.items():
            shapes[f"{prefix}.self_attn.{name}.weight"] = shape
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[f"{prefix}.{name}.weight"] = (hidden,)
        for name in ("gate_proj", "up_proj"):
            shapes[f"{prefix}.mlp.{name}.weight"] = (c["intermediate_size"], hidden)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (hidden, c["intermediate_size"])
    missing, extra = shapes.keys() - manifest.tensors.keys(), manifest.tensors.keys() - shapes.keys()
    if missing or extra:
        raise ValueError(f"Kimi K3.1 DSpark tensor coverage differs from its configuration: "
                         f"missing={sorted(missing)}, unexpected={sorted(extra)}")
    for name, shape in shapes.items():
        tensor = manifest.tensors[name]
        if tensor.dtype != "BF16" or tuple(tensor.shape) != shape:
            raise ValueError(f"Kimi K3.1 DSpark {name} requires BF16 shape {shape}, "
                             f"found {tensor.dtype} {tuple(tensor.shape)}")
