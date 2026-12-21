# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replicated steering directions for reduced Ergo attention and shared-expert outputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from types import MappingProxyType

import torch

from hyperflare_recipes.components.steering import (
    LayerSteeringV2,
    load_sidecar_layers,
    project_subspace_steering,
    validate_steering_branch,
)
from ignition.preparation.rebuild_manifest import weight_container

from .config import ModelConfig

_FIELDS = ("basis", "strength", "read_basis")


@weight_container(("attention", "shared"))
@dataclass(frozen=True)
class LayerSteering:
    attention: LayerSteeringV2 | None
    shared: LayerSteeringV2 | None


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, config: ModelConfig) -> SteeringSidecar:
        metadata = {}
        effective = False

        def check_metadata(header):
            if header.get("read_site") == "pre_o_proj":
                raise ValueError("Ergo pre_o_proj steering is not implemented")

        def branch(layer, tensors, prefix, *, shared=False):
            nonlocal effective
            if not any(prefix + field in tensors for field in _FIELDS):
                return None
            if shared and not config.is_moe_layer(layer):
                raise ValueError(f"Ergo shared-expert steering is invalid on dense layer {layer}")
            value, active = validate_steering_branch(
                tensors, prefix, hidden_size=config.hidden, read_width=config.hidden, metadata=metadata,
            )
            effective |= active
            return value

        def parse(layer, tensors):
            prefix = f"layers.{layer}."
            return LayerSteering(
                attention=branch(layer, tensors, prefix),
                shared=branch(layer, tensors, prefix + "shared_", shared=True),
            )

        layers, digest = load_sidecar_layers(
            path, re.compile(r"layers\.([0-9]+)\.([a-z_]+)\Z"), (), parse,
            label="Ergo", layer_count=config.layers, metadata=metadata, validate_metadata=check_metadata,
            optional_names=(*_FIELDS, *("shared_" + field for field in _FIELDS)),
        )
        if not effective:
            raise ValueError("Ergo steering requires at least one effective positive-strength component")

        def prepare(value):
            return None if value is None else value.persist(device)

        return cls(MappingProxyType({
            index: LayerSteering(prepare(layer.attention), prepare(layer.shared))
            for index, layer in layers.items()
        }), digest)


def _project(output, branch, token_scale):
    if branch is None:
        return output
    return project_subspace_steering(
        output, branch.basis, branch.strength, token_scale,
        read_input=output if branch.read_basis is not None else None,
        read_basis=branch.read_basis, inplace=False,
    )


def steer_attention(output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor) -> torch.Tensor:
    return _project(output, steering.attention, token_scale)


def steer_shared_expert(output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor) -> torch.Tensor:
    return _project(output, steering.shared, token_scale)
