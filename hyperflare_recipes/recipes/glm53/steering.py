# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared schema-v2 attention-output steering constants for GLM-5.3 decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

from hyperflare_recipes.components.steering import SteeringSidecarV2, project_subspace_steering
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(("basis", "read_basis", "strength"))
@dataclass(frozen=True)
class LayerSteering:
    strength: float | torch.Tensor
    basis: torch.Tensor
    read_basis: torch.Tensor | None = None


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        sidecar = SteeringSidecarV2.load(
            path,
            device,
            hidden_size=hidden_size,
            layer_count=layer_count,
            label="GLM-5.3",
        )
        layers = {
            index: LayerSteering(layer.strength, layer.basis, layer.read_basis)
            for index, layer in sidecar.layers.items()
        }
        return cls(MappingProxyType(layers), sidecar.sha256)


def steer_attention(
    output: torch.Tensor,
    steering: LayerSteering,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply steering to reduced attention rows without mutating the caller's buffer."""
    return project_subspace_steering(
        output,
        steering.basis,
        steering.strength,
        token_scale,
        read_input=output if steering.read_basis is not None else None,
        read_basis=steering.read_basis,
        inplace=False,
    )
