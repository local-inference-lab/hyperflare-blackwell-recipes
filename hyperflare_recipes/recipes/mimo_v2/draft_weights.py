# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sharded DFlash projections and the checkpoint's learned mask embedding."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('qkv', 'output', 'query_norm', 'key_norm', 'sink', 'input_norm', 'post_attention_norm', 'mlp'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: torch.Tensor
    output: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    sink: torch.Tensor | None
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'mask_embedding', 'layers'))
@dataclass(frozen=True)
class DraftWeights:
    projection: torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: torch.Tensor
    norm: torch.Tensor
    mask_embedding: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]

    @classmethod
    def load(cls, snapshot, config, device, shard, *, progress=None):
        c, a = config.text, config.attention
        q_range = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        first, last = shard.replicated_partition(a.kv_heads)
        k_range = first * a.key_dim, last * a.key_dim
        v_range = first * a.value_dim, last * a.value_dim
        intermediate = shard.partition(c["intermediate_size"], alignment=128)
        manifest = inspect_indexed_checkpoint(snapshot)
        layers, context = [], []
        fc_rows = shard.partition(c["hidden_size"], alignment=64)
        o_cols = shard.partition(a.heads * a.value_dim, alignment=a.value_dim)
        sink_slice = slice(*shard.partition(a.heads)) if a.sinks else None
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix_extent(rows=None, columns=None):
                return slice(*(rows or (None, None))), slice(*(columns or (None, None)))

            def check_matrix(name, value):
                if value.dtype != torch.bfloat16 or value.ndim != 2:
                    raise ValueError(f"DFlash requires BF16 matrices: {name}")
                return value

            # Load all retained persistent tensors across every draft layer in one flush.
            persistent_specs = [
                ("fc.weight", None, matrix_extent(rows=fc_rows)),
                ("hidden_norm.weight", None, None),
                ("norm.weight", None, None),
            ]
            for i in range(config.layers):
                prefix = f"layers.{i}"
                persistent_specs.extend((
                    (prefix + ".self_attn.o_proj.weight", None, matrix_extent(columns=o_cols)),
                    (prefix + ".self_attn.q_norm.weight", None, None),
                    (prefix + ".self_attn.k_norm.weight", None, None),
                    (prefix + ".input_layernorm.weight", None, None),
                    (prefix + ".post_attention_layernorm.weight", None, None),
                    (prefix + ".mlp.down_proj.weight", None, matrix_extent(columns=intermediate)),
                ))
                if a.sinks:
                    persistent_specs.append((prefix + ".self_attn.attention_sink_bias", torch.float32, sink_slice))

            loader._require_open()
            pers_values = tuple(
                loader._queue_tensor(name, dtype=dtype, extent=ext)
                for name, dtype, ext in persistent_specs
            )
            loader._session.flush()

            pers_iter = iter(pers_values)
            projection = check_matrix("fc", next(pers_iter))
            hidden_norm = next(pers_iter)
            norm = next(pers_iter)
            q_rows = q_range[1] - q_range[0]
            for i in range(config.layers):
                prefix = f"layers.{i}"
                output = check_matrix(prefix + ".self_attn.o_proj", next(pers_iter))
                query_norm = next(pers_iter)
                key_norm = next(pers_iter)
                input_norm = next(pers_iter)
                post_norm = next(pers_iter)
                down_proj = check_matrix(prefix + ".mlp.down_proj", next(pers_iter))
                sink = next(pers_iter) if a.sinks else None

                temp_specs = (
                    (prefix + ".self_attn.q_proj", matrix_extent(rows=q_range)),
                    (prefix + ".self_attn.k_proj", matrix_extent(rows=k_range)),
                    (prefix + ".self_attn.v_proj", matrix_extent(rows=v_range)),
                    (prefix + ".mlp.gate_proj", matrix_extent(rows=intermediate)),
                    (prefix + ".mlp.up_proj", matrix_extent(rows=intermediate)),
                )
                temp_vals = loader.load_tensors(
                    tuple(name + ".weight" for name, _ in temp_specs),
                    extents=tuple(ext for _, ext in temp_specs),
                    temporary=True,
                )
                checked = [check_matrix(name, val) for (name, _), val in zip(temp_specs, temp_vals, strict=True)]
                qkv = persistent_cat(checked[:3])
                context.append(qkv[q_rows:])
                mlp = MLPWeights(persistent_cat(checked[3:]), down_proj)
                layers.append(DraftLayerWeights(qkv, output, query_norm, key_norm, sink, input_norm, post_norm, mlp))
                del temp_vals, checked
            del pers_iter, pers_values
        mask = torch.load(snapshot / "mask_embedding.pt", map_location="cpu", weights_only=True)
        if (not isinstance(mask, dict) or mask.get("mask_token_id") != config.noise_token
                or not isinstance(mask.get("embedding"), torch.Tensor)
                or mask["embedding"].shape != (c["hidden_size"],)
                or mask["embedding"].dtype != torch.bfloat16):
            raise ValueError("DFlash mask_embedding.pt disagrees with the draft configuration")
        mask_embedding = persistent_empty(mask["embedding"].shape, mask["embedding"].dtype, device).copy_(
            mask["embedding"]
        )
        return cls(projection, hidden_norm, persistent_cat(context), norm, mask_embedding, tuple(layers))
