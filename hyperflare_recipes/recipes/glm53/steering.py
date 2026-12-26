# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared schema-v2 attention-output steering constants for GLM-5.3 decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2, project_subspace_steering
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


def projection_input_widths(language) -> tuple[int, ...]:
    """Return the full gated KDA or expanded MLA value width in checkpoint order."""
    config = language.config
    widths = {
        "linear_attention": config.linear_num_heads * config.linear_head_dim,
        "indexed_attention": config.num_attention_heads * config.v_head_dim,
    }
    return tuple(widths[layer.block_type] for layer in language.layers)


@weight_container(("basis", "read_basis", "head_read_basis", "strength"))
@dataclass(frozen=True)
class LayerSteering:
    strength: float | torch.Tensor
    basis: torch.Tensor
    read_basis: torch.Tensor | None = None
    read_site: str = "post_o_proj"
    head_read_basis: torch.Tensor | None = None

    @property
    def is_pre_o_proj(self) -> bool:
        return self.read_site == "pre_o_proj"

    def for_attention(self, shard: TensorParallelShard, *, row_shard: bool) -> LayerSteering:
        if not self.is_pre_o_proj or row_shard or shard.world_size == 1:
            return self
        start, end = shard.partition(self.read_basis.shape[1])
        if (self.head_read_basis is None or self.head_read_basis.shape != (self.basis.shape[0], end - start)
                or self.head_read_basis.storage_offset() != 0 or not self.head_read_basis.is_contiguous()):
            raise ValueError(f"pre_o_proj requires head_read_basis loaded for TP{shard.world_size}")
        return replace(self, read_basis=self.head_read_basis, head_read_basis=None)


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @classmethod
    def load(
        cls,
        path: str | Path | bytes,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
        pre_o_proj_widths: tuple[int, ...] | None = None,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
    ) -> SteeringSidecar:
        sidecar = SteeringSidecarV2.load(
            path,
            device,
            hidden_size=hidden_size,
            label="GLM-5.3",
            pre_o_proj_widths=pre_o_proj_widths,
            layer_count=layer_count,
        )
        layers = {}
        for index, layer in sidecar.layers.items():
            head_read_basis = None
            if sidecar.read_site == "pre_o_proj" and shard.world_size > 1:
                # Shared compiled forwards bind storage offsets. Keep the full basis for row sharding.
                rank, width = layer.read_basis.shape
                start, end = shard.partition(width)
                head_read_basis = persistent_empty((rank, end - start), torch.float32, device)
                head_read_basis.copy_(layer.read_basis[:, start:end], non_blocking=False)
                record_numeric_tensor(head_read_basis)
            layers[index] = LayerSteering(layer.strength, layer.basis, layer.read_basis,
                                          sidecar.read_site, head_read_basis)
        return cls(MappingProxyType(layers), sidecar.sha256)


def steer_attention(
    output: torch.Tensor,
    steering: LayerSteering,
    token_scale: torch.Tensor,
    *,
    read_input: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Read projection inputs before reduction or reduced outputs after reduction."""
    if steering.is_pre_o_proj != (read_input is not None):
        raise ValueError("only pre_o_proj steering requires a projection input")
    if steering.is_pre_o_proj and token_scale is None:
        raise ValueError("pre_o_proj steering requires per-token scale metadata")
    if read_input is None and steering.read_basis is not None:
        read_input = output
    return project_subspace_steering(
        output,
        steering.basis,
        steering.strength,
        token_scale,
        read_input=read_input,
        read_basis=steering.read_basis,
        inplace=inplace,
    )


def project_attention_output(o_proj, values, steering, token_scale, *, weight=None, attention_lora=None):
    h = values.reshape(values.shape[0], -1)
    output = o_proj(h) if weight is None else o_proj(h, weight=weight)
    return correct_attention_output(output, h, steering, token_scale, attention_lora=attention_lora)


def correct_attention_output(output, h, steering, token_scale, *, attention_lora=None):
    """Adapt the partial output, then read the original BF16 input before reduction."""
    if attention_lora is not None and "o_proj" in attention_lora.projections:
        output = attention_lora.projections["o_proj"].apply(output, h, token_scale)
    if steering is None or not steering.is_pre_o_proj:
        return output
    # Dynamo cannot compare storage objects. Functional projections allocate a fresh tensor;
    # project_subspace_steering also checks storage overlap before any in-place write.
    if torch.compiler.is_compiling():
        inplace = (output.is_contiguous() and output is not h and output._base is None
                   and h._base is not output)
    else:
        inplace = output.is_contiguous() and output.untyped_storage() is not h.untyped_storage()
    return steer_attention(output, steering, token_scale, read_input=h, inplace=inplace)
