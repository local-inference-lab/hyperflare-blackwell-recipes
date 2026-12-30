# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 vision projections with tensor-parallel attention and MLP partitions."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('norm1', 'norm2', 'qkv', 'qkv_bias', 'output', 'output_bias', 'sink', 'mlp', 'gate_up_bias', 'down_bias'))
@dataclass(frozen=True)
class VisionLayerWeights:
    norm1: torch.Tensor
    norm2: torch.Tensor
    qkv: torch.Tensor
    qkv_bias: torch.Tensor
    output: torch.Tensor
    output_bias: torch.Tensor
    sink: torch.Tensor | None
    mlp: MLPWeights
    gate_up_bias: torch.Tensor
    down_bias: torch.Tensor


@weight_container(('patch', 'layers', 'norm', 'merge_up', 'merge_down'))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    shard: object
    patch: torch.Tensor
    layers: tuple[VisionLayerWeights, ...]
    norm: torch.Tensor
    merge_up: torch.Tensor
    merge_down: torch.Tensor

    @classmethod
    def load(cls, manifest, config, device, shard, *, progress=None):
        c = config["vision_config"]
        if (c["hidden_size"] != 1280 or c["num_heads"] != 32 or c["num_key_value_heads"] != 8
                or c.get("qk_channels", 64) != 64 or c.get("kv_channels", 64) != 64
                or c["spatial_merge_size"] != 2 or c["temporal_patch_size"] != 2 or c["patch_size"] != 16
                or c["out_hidden_size"] != config["hidden_size"] or c["hidden_act"] != "silu"):
            raise ValueError("unsupported MiMo vision geometry")
        q = shard.partition(c["num_heads"] * 64, alignment=64)
        first, last = shard.replicated_partition(c["num_key_value_heads"])
        k = first * 64, last * 64
        intermediate = shard.partition(c["intermediate_size"], alignment=64)
        merge = shard.partition(c["hidden_size"] * 4, alignment=64)
        sink_heads = shard.partition(c["num_heads"])
        ranges = (q, (2048 + k[0], 2048 + k[1]), (2560 + k[0], 2560 + k[1]))
        layers = []
        with DirectWeightLoader(manifest, device, prefixes=("visual.",), progress=progress,
                                progress_label="Load image weights") as loader:
            def load_batch(specs, *, temporary=False):
                names = tuple("visual." + name for name, _ in specs)
                extents = tuple(extent for _, extent in specs)
                values = loader.load_tensors(names, extents=extents, temporary=temporary)
                for (name, _), value in zip(specs, values, strict=True):
                    if value.dtype != torch.bfloat16:
                        raise ValueError(f"MiMo vision requires BF16 weights: {name}")
                return values

            def matrix_extent(rows=None, columns=None):
                return slice(*(rows or (None, None))), slice(*(columns or (None, None)))

            persistent_specs = [
                ("patch_embed.proj.weight", None),
                ("merger.ln_q.weight", None),
                ("merger.mlp.0.weight", matrix_extent(rows=merge)),
                ("merger.mlp.2.weight", matrix_extent(columns=merge)),
            ]
            for i in range(c["depth"]):
                p = f"blocks.{i}"
                persistent_specs.extend((
                    (p + ".norm1.weight", None),
                    (p + ".norm2.weight", None),
                    (p + ".attn.proj.weight", matrix_extent(columns=q)),
                    (p + ".attn.proj.bias", None),
                    (p + ".mlp.down_proj.weight", matrix_extent(columns=intermediate)),
                    (p + ".mlp.down_proj.bias", None),
                ))
            persistent_values = load_batch(persistent_specs)
            patch, norm, merge_up, merge_down = persistent_values[:4]
            patch = patch.flatten(1)
            for i in range(c["depth"]):
                p = f"blocks.{i}"
                norm1, norm2, output, output_bias, down_proj, down_bias = persistent_values[4 + i * 6:10 + i * 6]
                has_sink = c["use_sink"] and i not in c["fullatt_block_indexes"]
                temp_specs = [
                    *((p + ".attn.qkv.weight", matrix_extent(rows=extent)) for extent in ranges),
                    *((p + ".attn.qkv.bias", slice(*extent)) for extent in ranges),
                    *((p + ".mlp." + kind + ".weight", matrix_extent(rows=intermediate))
                      for kind in ("gate_proj", "up_proj")),
                    *((p + ".mlp." + kind + ".bias", slice(*intermediate))
                      for kind in ("gate_proj", "up_proj")),
                ]
                if has_sink:
                    temp_specs.append((p + ".attn.sinks", slice(*sink_heads)))
                temp_values = load_batch(temp_specs, temporary=True)
                qkv = persistent_cat(list(temp_values[0:3]))
                bias = persistent_cat(list(temp_values[3:6]))
                sink = persistent_copy(temp_values[10].float()) if has_sink else None
                mlp = MLPWeights(persistent_cat(list(temp_values[6:8])), down_proj)
                gate_bias = persistent_cat(list(temp_values[8:10]))
                layers.append(VisionLayerWeights(norm1, norm2, qkv, bias, output, output_bias, sink,
                    mlp, gate_bias, down_bias))
            return cls(c, shard, patch, tuple(layers), norm, merge_up, merge_down)
