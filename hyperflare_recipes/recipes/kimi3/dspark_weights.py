# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sharded Kimi K3 DSpark draft: Qwen3 sliding-window layers, context projections and the Markov head."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('qkv', 'output', 'query_norm', 'key_norm', 'input_norm', 'post_attention_norm', 'mlp'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: torch.Tensor
    output: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'embedding', 'head', 'markov_embedding', 'markov_head', 'layers'))
@dataclass(frozen=True)
class DraftWeights:
    """One rank's draft weights.

    ``projection`` holds this rank's rows of the auxiliary-state combination, gathered across ranks;
    ``context_kv`` stacks every layer's key and value rows, so accepted target states reach all draft
    caches through one projection. The embedding is column-sharded like the target's. The output head
    is the target's when the checkpoint's head is identical, and the Markov transition keeps its
    embedding replicated. The FP8 Markov mode also replicates the transition projection to score the
    full vocabulary locally. The Kimi K3.1 draft shares vocabulary tensors omitted by its checkpoint.
    Its all-projection MXFP8 mode includes the per-layer QKV and accepted-context K/V projections.
    """

    projection: torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: torch.Tensor
    norm: torch.Tensor
    embedding: torch.Tensor
    head: torch.Tensor | None
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]

    @classmethod
    def load(cls, snapshot, config, device, shard, *, target_head, progress=None, online_mxfp8=False,
             target_embedding=None, draft_head_quantization=None, markov_head_quantization=None):
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8 as mxfp8_rows

        stored = mxfp8_rows if online_mxfp8 else lambda weight: weight
        cat = torch.cat if online_mxfp8 else persistent_cat
        # The Kimi K3.1 all-projection conversion includes both uses of the draft K/V weights.
        convert_qkv = config.dsa is not None and online_mxfp8
        concat_qkv = torch.cat if convert_qkv else persistent_cat
        d = config.draft
        d.validate_shard(shard)
        c, hidden = d.text, config.hidden
        q_rows = shard.partition(d.heads * d.head_dim, alignment=d.head_dim)
        kv_rows = shard.partition(d.kv_heads * d.head_dim, alignment=d.head_dim)
        intermediate = shard.partition(c["intermediate_size"], alignment=32)
        vocabulary = shard.partition(config.vocabulary, alignment=64)
        manifest = inspect_indexed_checkpoint(snapshot)
        hidden_rows = shard.partition(hidden, alignment=64)
        load_embedding = target_embedding is None or "embed_tokens.weight" in manifest.tensors
        load_head = target_embedding is None or "lm_head.weight" in manifest.tensors
        replicate = markov_head_quantization == "fp8"
        layers, context = [], []

        def extent(rows=None, columns=None):
            if rows is None and columns is None:
                return None
            return (slice(*(rows or (None, None))), slice(*(columns or (None, None))))

        def check_matrix(name, value):
            if value.dtype != torch.bfloat16 or value.ndim != 2:
                raise ValueError(f"Kimi K3 DSpark requires BF16 matrices: {name}")
            return value

        def load_batch(loader, specs, *, temporary):
            if not specs:
                return {}
            names = tuple(name for name, _ in specs)
            extents = tuple(ext for _, ext in specs)
            return dict(zip(names, loader.load_tensors(names, extents=extents, temporary=temporary), strict=True))

        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            persistent_specs = [
                ("hidden_norm.weight", None),
                ("norm.weight", None),
                ("markov_head.markov_w1.weight", None),
            ]
            if not online_mxfp8:
                persistent_specs.append(("fc.weight", extent(rows=hidden_rows)))
            for index in range(d.layers):
                prefix = f"layers.{index}"
                persistent_specs.extend((
                    (prefix + ".self_attn.q_norm.weight", None),
                    (prefix + ".self_attn.k_norm.weight", None),
                    (prefix + ".input_layernorm.weight", None),
                    (prefix + ".post_attention_layernorm.weight", None),
                ))
                if not online_mxfp8:
                    persistent_specs.append((prefix + ".self_attn.o_proj.weight", extent(columns=q_rows)))
                    persistent_specs.append((prefix + ".mlp.down_proj.weight", extent(columns=intermediate)))
            if load_embedding:
                persistent_specs.append(("embed_tokens.weight", extent(columns=hidden_rows)))
            if not replicate:
                persistent_specs.append(("markov_head.markov_w2.weight", extent(rows=vocabulary)))
            persistent_tensors = load_batch(loader, persistent_specs, temporary=False)

            top_temp_specs = []
            if online_mxfp8:
                top_temp_specs.append(("fc.weight", extent(rows=hidden_rows)))
            if load_head:
                top_temp_specs.append(("lm_head.weight", extent(rows=vocabulary)))
            if replicate:
                top_temp_specs.append(("markov_head.markov_w2.weight", None))
            top_temp = load_batch(loader, top_temp_specs, temporary=True)

            projection = check_matrix(
                "fc",
                top_temp.pop("fc.weight") if online_mxfp8 else persistent_tensors.pop("fc.weight"),
            )
            if projection.shape[1] != len(d.auxiliary_layers) * hidden:
                raise ValueError("DSpark fc must combine one hidden state per auxiliary layer")
            projection = stored(projection)
            hidden_norm = persistent_tensors.pop("hidden_norm.weight")
            norm = persistent_tensors.pop("norm.weight")

            embedding = (
                check_matrix("embed_tokens", persistent_tensors.pop("embed_tokens.weight"))
                if load_embedding
                else target_embedding
            )
            if (embedding is None or embedding.dtype != torch.bfloat16
                    or embedding.shape != (config.vocabulary, hidden_rows[1] - hidden_rows[0])):
                raise ValueError("DSpark requires a BF16 embedding shard from the draft or target checkpoint")

            head = (
                check_matrix("lm_head", top_temp.pop("lm_head.weight"))
                if load_head
                else target_head
            )
            if (head is None or head.dtype != torch.bfloat16
                    or head.shape != (vocabulary[1] - vocabulary[0], hidden)):
                raise ValueError("DSpark requires a BF16 vocabulary head shard from the draft or target checkpoint")
            if draft_head_quantization is None:
                head = None if head is target_head or torch.equal(head, target_head) else persistent_copy(head)
            else:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
                head = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}[draft_head_quantization](head)

            markov_embedding = check_matrix(
                "markov_head.markov_w1", persistent_tensors.pop("markov_head.markov_w1.weight")
            )
            markov_head = check_matrix(
                "markov_head.markov_w2",
                top_temp.pop("markov_head.markov_w2.weight")
                if replicate
                else persistent_tensors.pop("markov_head.markov_w2.weight"),
            )
            if markov_embedding.shape[1] != d.markov_rank or markov_head.shape[1] != d.markov_rank:
                raise ValueError("DSpark Markov projections disagree with markov_rank")
            if replicate:
                from hyperflare_recipes.components.markov_sampling import fp8_markov_head
                markov_head = fp8_markov_head(markov_head)
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()

            for index in range(d.layers):
                prefix = f"layers.{index}"
                layer_temp_specs = [
                    (prefix + ".self_attn.k_proj.weight", extent(rows=kv_rows)),
                    (prefix + ".self_attn.v_proj.weight", extent(rows=kv_rows)),
                    (prefix + ".self_attn.q_proj.weight", extent(rows=q_rows)),
                    (prefix + ".mlp.gate_proj.weight", extent(rows=intermediate)),
                    (prefix + ".mlp.up_proj.weight", extent(rows=intermediate)),
                ]
                if online_mxfp8:
                    layer_temp_specs.append((prefix + ".self_attn.o_proj.weight", extent(columns=q_rows)))
                    layer_temp_specs.append((prefix + ".mlp.down_proj.weight", extent(columns=intermediate)))
                layer_temp = load_batch(loader, layer_temp_specs, temporary=True)

                key = check_matrix(prefix + ".self_attn.k_proj", layer_temp.pop(prefix + ".self_attn.k_proj.weight"))
                value = check_matrix(prefix + ".self_attn.v_proj", layer_temp.pop(prefix + ".self_attn.v_proj.weight"))
                query = check_matrix(prefix + ".self_attn.q_proj", layer_temp.pop(prefix + ".self_attn.q_proj.weight"))
                qkv = concat_qkv((query, key, value))
                del query
                if convert_qkv:
                    qkv = mxfp8_rows(qkv)
                context.extend((key, value))
                output_raw = (
                    layer_temp.pop(prefix + ".self_attn.o_proj.weight")
                    if online_mxfp8
                    else persistent_tensors.pop(prefix + ".self_attn.o_proj.weight")
                )
                output = stored(check_matrix(prefix + ".self_attn.o_proj", output_raw))
                del output_raw
                query_norm = persistent_tensors.pop(prefix + ".self_attn.q_norm.weight")
                key_norm = persistent_tensors.pop(prefix + ".self_attn.k_norm.weight")
                input_norm = persistent_tensors.pop(prefix + ".input_layernorm.weight")
                post_norm = persistent_tensors.pop(prefix + ".post_attention_layernorm.weight")
                gate = check_matrix(prefix + ".mlp.gate_proj", layer_temp.pop(prefix + ".mlp.gate_proj.weight"))
                up = check_matrix(prefix + ".mlp.up_proj", layer_temp.pop(prefix + ".mlp.up_proj.weight"))
                gate_up = stored(cat((gate, up)))
                del gate, up
                down_raw = (
                    layer_temp.pop(prefix + ".mlp.down_proj.weight")
                    if online_mxfp8
                    else persistent_tensors.pop(prefix + ".mlp.down_proj.weight")
                )
                down = stored(check_matrix(prefix + ".mlp.down_proj", down_raw))
                del down_raw
                mlp = MLPWeights(gate_up, down)
                layers.append(DraftLayerWeights(qkv, output, query_norm, key_norm, input_norm, post_norm, mlp))
            context_kv = concat_qkv(context)
            context.clear()
            if convert_qkv:
                context_kv = mxfp8_rows(context_kv)
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        return cls(projection, hidden_norm, context_kv, norm, embedding, head, markov_embedding,
                   markov_head, tuple(layers))
