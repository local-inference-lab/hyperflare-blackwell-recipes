# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel BF16 perception-encoder projections and convolution weights."""

from dataclasses import dataclass

import torch
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('patch', 'position', 'norm', 'layers', 'first', 'second', 'projector'))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    patch: torch.Tensor
    position: torch.Tensor
    norm: tuple
    layers: tuple
    first: tuple
    second: tuple
    projector: torch.Tensor

    @classmethod
    def load(cls, loader):
        c, shard = loader.config.vision, loader.shard
        h = c["width"]
        first, last = shard.partition(h)
        m0, m1 = shard.partition(8960)
        d0, d1 = shard.partition(2 * h)

        requests: list[tuple[str, object]] = []

        def tensor(name, extent=None):
            idx = len(requests)
            requests.append(("vision_model." + name, extent))
            return idx

        def norm(name):
            return tensor(name + ".weight"), tensor(name + ".bias")

        def affine(name, rows=None, columns=None):
            return (
                tensor(
                    name + ".weight",
                    (slice(None) if rows is None else slice(*rows),
                     slice(None) if columns is None else slice(*columns)),
                ),
                tensor(name + ".bias", slice(None) if rows is None else slice(*rows)),
            )

        layer_specs = []
        for i in range(c["layers"]):
            prefix = f"transformer.resblocks.{i}."
            layer_specs.append((
                prefix,
                {
                    "norm1": norm(prefix + "ln_1"),
                    "norm2": norm(prefix + "ln_2"),
                    "scale1": tensor(prefix + "ls_1.gamma"),
                    "scale2": tensor(prefix + "ls_2.gamma"),
                    "output": affine(prefix + "attn.out_proj", columns=(first, last)),
                    "up": affine(prefix + "mlp.c_fc", rows=(m0, m1)),
                    "down": affine(prefix + "mlp.c_proj", columns=(m0, m1)),
                },
            ))
        conv1_idx, bias1_idx = affine("vit_downsampler1", rows=(d0, d1))
        conv2_idx, bias2_idx = affine("vit_downsampler2", columns=(d0, d1))
        patch_idx = tensor("conv1.weight")
        position_idx = tensor("positional_embedding")
        ln_pre_w_idx, ln_pre_b_idx = norm("ln_pre")

        for full_name, _ in requests:
            if loader._sources[full_name].dtype != torch.bfloat16:
                raise ValueError(f"{full_name}: expected BF16 storage")

        loaded = [loader._queue_tensor(full_name, extent=extent) for full_name, extent in requests]
        layers = []
        for prefix, spec in layer_specs:
            shape = (3 * (last - first), h)
            qkv = persistent_empty(shape, dtype=torch.bfloat16, device=loader.device)
            bias = persistent_empty(shape[0], dtype=torch.bfloat16, device=loader.device)
            for j in range(3):
                output = slice(j * (last - first), (j + 1) * (last - first))
                source = slice(j * h + first, j * h + last)
                loader._copy(qkv[output], loader._sources["vision_model." + prefix + "attn.in_proj_weight"][source])
                loader._copy(bias[output], loader._sources["vision_model." + prefix + "attn.in_proj_bias"][source])
            layers.append({
                "norm1": (loaded[spec["norm1"][0]], loaded[spec["norm1"][1]]),
                "norm2": (loaded[spec["norm2"][0]], loaded[spec["norm2"][1]]),
                "scale1": loaded[spec["scale1"]],
                "scale2": loaded[spec["scale2"]],
                "qkv": (qkv, bias),
                "output": (loaded[spec["output"][0]], loaded[spec["output"][1]]),
                "up": (loaded[spec["up"][0]], loaded[spec["up"][1]]),
                "down": (loaded[spec["down"][0]], loaded[spec["down"][1]]),
            })
        projector = loader._queue_tensor(
            "vit_large_projector.weight",
            extent=(slice(*shard.partition(loader.config.hidden)), slice(None)),
        )
        loader._session.flush()
        return cls(
            c,
            loaded[patch_idx].flatten(1),
            loaded[position_idx],
            (loaded[ln_pre_w_idx], loaded[ln_pre_b_idx]),
            tuple(layers),
            (loaded[conv1_idx].flatten(1), loaded[bias1_idx]),
            (loaded[conv2_idx].flatten(1), loaded[bias2_idx]),
            projector,
        )
