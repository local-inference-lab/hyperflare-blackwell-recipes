# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared directional and schema-v2 subspace steering constants for DeepSeek V4.1 decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import NamedTuple

import torch

from hyperflare_recipes.components.steering import (
    MAX_HEADER_BYTES,
    MAX_SUBSPACE_RANK,
    LayerSteeringV2,
    SteeringSidecarV2,
    load_sidecar_layers,
    project_subspace_steering,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")
_V2_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(basis|read_basis|strength)$")


def _uses_schema_v2(path: str | Path) -> bool:
    """Detect schema-v2 subspace sidecars from bounded safetensors header metadata or tensor keys."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    file_size = resolved.stat().st_size
    if file_size < 8:
        raise ValueError(f"invalid or truncated steering sidecar file: {resolved}")
    with resolved.open("rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        if not 0 < header_len <= min(MAX_HEADER_BYTES, file_size - 8):
            raise ValueError(f"invalid or truncated steering sidecar header size: {resolved}")
        raw_header = handle.read(header_len)
    if len(raw_header) != header_len:
        raise ValueError(f"truncated steering sidecar header: {resolved}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"steering sidecar header must be UTF-8 JSON: {resolved}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"steering sidecar header must be a JSON object: {resolved}")
    raw_metadata = header.get("__metadata__")
    if raw_metadata is not None and not isinstance(raw_metadata, dict):
        raise ValueError(f"steering sidecar __metadata__ must be a JSON object: {resolved}")
    metadata = raw_metadata or {}
    if metadata.get("schema_version") == "2" or metadata.get("format") == "flare-runtime-steering-v2":
        return True
    return any(key != "__metadata__" and _V2_KEY_RE.match(key) is not None for key in header)


def _normalize_v2_scalar_strengths(
    sidecar: SteeringSidecarV2, device: torch.device
) -> SteeringSidecarV2:
    """Persist scalar strengths as FP32[1] tensors to share compiled layer templates and rebuild views."""
    from types import MappingProxyType

    normalized: dict[int, LayerSteeringV2] = {}
    changed = False
    for idx, branch in sidecar.layers.items():
        if isinstance(branch.strength, torch.Tensor):
            normalized[idx] = branch
        else:
            strength_dev = persistent_copy(torch.full((1,), float(branch.strength), dtype=torch.float32, device=device))
            record_numeric_tensor(strength_dev)
            normalized[idx] = LayerSteeringV2(
                basis=branch.basis,
                strength=strength_dev,
                read_basis=branch.read_basis,
            )
            changed = True
    if not changed:
        return sidecar
    return SteeringSidecarV2(
        layers=MappingProxyType(normalized),
        sha256=sidecar.sha256,
        read_site=sidecar.read_site,
    )


@weight_container(("alpha_tensor", "direction", "attention_gain_delta"))
@dataclass(frozen=True)
class LayerSteering:
    alpha_tensor: torch.Tensor
    direction: torch.Tensor
    attention_gain_delta: torch.Tensor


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
    ) -> SteeringSidecar | SteeringSidecarV2:
        if _uses_schema_v2(path):
            sidecar = SteeringSidecarV2.load(
                path,
                device,
                hidden_size=hidden_size,
                layer_count=layer_count,
                label="DeepSeek V4.1",
            )
            return _normalize_v2_scalar_strengths(sidecar, device)

        def _validate_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
            prefix = f"layers.{layer}"
            alpha_tensor = tensors[f"{prefix}.alpha"]
            direction = tensors[f"{prefix}.direction"]
            gain = tensors[f"{prefix}.attn_row_gain"]
            if alpha_tensor.dtype != torch.float32 or alpha_tensor.shape != torch.Size([]):
                raise ValueError(f"{prefix}.alpha must be a scalar FP32 tensor")
            if direction.dtype != torch.bfloat16 or direction.shape != (hidden_size,):
                raise ValueError(f"{prefix}.direction must be BF16[{hidden_size}]")
            if gain.dtype != torch.bfloat16 or gain.shape != (hidden_size,):
                raise ValueError(f"{prefix}.attn_row_gain must be BF16[{hidden_size}]")
            alpha = float(alpha_tensor.item())
            direction_fp32 = direction.float()
            gain_fp32 = gain.float()
            norm = float(direction_fp32.norm().item())
            if (
                not math.isfinite(alpha)
                or alpha <= 0.0
                or not bool(torch.isfinite(direction_fp32).all())
                or not bool(torch.isfinite(gain_fp32).all())
                or abs(norm - 1.0) >= 1e-3
            ):
                raise ValueError(
                    f"{prefix} contains non-finite, non-positive-alpha, or non-unit-norm steering values"
                )
            # A tensor binding lets a compiled layer accept different strengths without a value guard.
            alpha_dev = persistent_copy(torch.full((1,), alpha, dtype=torch.float32, device=device))
            dir_dev = persistent_copy(direction_fp32.to(device=device, non_blocking=False).contiguous())
            gain_dev = persistent_copy((gain_fp32 - 1.0).to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(alpha_dev)
            record_numeric_tensor(dir_dev)
            record_numeric_tensor(gain_dev)
            return LayerSteering(
                alpha_tensor=alpha_dev,
                direction=dir_dev,
                attention_gain_delta=gain_dev,
            )

        layers, digest = load_sidecar_layers(
            path,
            _KEY_RE,
            ("alpha", "attn_row_gain", "direction"),
            _validate_layer,
            label="DeepSeek V4.1",
            layer_count=layer_count,
        )
        return cls(layers, digest)


@weight_container(("basis", "strength"))
@dataclass(frozen=True)
class GlpLayer:
    basis: torch.Tensor
    strength: torch.Tensor


@weight_container(("layers",))
@dataclass(frozen=True)
class GlpSidecar:
    layers: Mapping[int, GlpLayer]
    fold_sites: Mapping[int, int | None]
    sha256: bytes

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int,
    ) -> GlpSidecar:
        from flare_heliopause import read_glp

        resolved = Path(path).expanduser().resolve()
        parsed = read_glp(str(resolved), hidden_size, layer_count)
        if parsed["spec_version"] != 3 or parsed["hook_point"] != "hc_fold_pre_engram":
            raise ValueError("DeepSeek V4.1 requires a GLP v3 hc_fold_pre_engram vector")
        rank = int(parsed["rank"])
        if rank < 1:
            raise ValueError("GLP rank must be positive")
        if rank > MAX_SUBSPACE_RANK:
            raise ValueError(f"GLP rank {rank} exceeds the prepared projection limit {MAX_SUBSPACE_RANK}")
        fold_sites = dict(parsed["fold_sites"])
        if set(fold_sites) != set(parsed["directions"]):
            raise ValueError("GLP fold sites must cover every direction exactly once")
        occupied_sites = set()
        has_post_loop = False
        for direction, site in fold_sites.items():
            if (
                isinstance(direction, bool)
                or not isinstance(direction, int)
                or direction <= 0
                or direction >= layer_count
            ):
                raise ValueError(f"GLP fold direction {direction!r} is invalid for {layer_count} layers")
            if site is None:
                if has_post_loop:
                    raise ValueError("GLP declares multiple post-loop fold sites")
                has_post_loop = True
                continue
            if isinstance(site, bool) or not isinstance(site, int) or not 2 <= site < layer_count:
                raise ValueError(f"GLP start-fold site {site!r} is invalid for {layer_count} layers")
            if site in occupied_sites:
                raise ValueError(f"GLP declares duplicate start-fold site {site}")
            occupied_sites.add(site)

        def store(value: torch.Tensor) -> torch.Tensor:
            tensor = persistent_copy(value.to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(tensor)
            return tensor

        layers = {}
        for layer, direction_bytes in parsed["directions"].items():
            basis = torch.stack([
                torch.frombuffer(bytearray(raw), dtype=torch.float32)
                for raw in direction_bytes
            ])
            if basis.shape != (rank, hidden_size):
                raise ValueError(f"GLP layer {layer} has an invalid direction shape")
            if not bool(torch.isfinite(basis).all()):
                raise ValueError(f"GLP layer {layer} has a non-finite direction")
            if layer not in parsed["alphas"]:
                raise ValueError(f"GLP layer {layer} is missing its effective alphas")
            strength = torch.tensor(parsed["alphas"][layer], dtype=torch.float32)
            if strength.ndim != 1 or strength.shape[0] not in (1, rank):
                raise ValueError(f"GLP layer {layer} has an invalid strength shape")
            if not bool(torch.isfinite(strength).all()):
                raise ValueError(f"GLP layer {layer} has a non-finite strength")
            strength = strength.expand(rank).clone()
            if not bool((strength != 0.0).any()):
                continue
            layers[layer] = GlpLayer(store(basis), store(strength))
        return cls(
            MappingProxyType(layers),
            MappingProxyType(fold_sites),
            bytes.fromhex(parsed["sha256"]),
        )

    def for_attention_writer(self, layer: int) -> GlpLayer | None:
        return self.layers.get(layer + 1)

    def for_start_fold(self, layer: int) -> GlpLayer | None:
        return next(
            (
                self.layers[direction]
                for direction, site in self.fold_sites.items()
                if site == layer and direction in self.layers
            ),
            None,
        )

    def for_post_loop(self) -> GlpLayer | None:
        return next(
            (
                self.layers[direction]
                for direction, site in self.fold_sites.items()
                if site is None and direction in self.layers
            ),
            None,
        )


def steer_attention(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | GlpLayer,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply scaled directional, schema-v2 subspace, or GLP projection to attention outputs or zero-bias TP partials."""
    if isinstance(steering, GlpLayer):
        return project_subspace_steering(
            output,
            steering.basis,
            steering.strength,
            token_scale,
            inplace=inplace,
        )
    if isinstance(steering, LayerSteeringV2):
        return project_subspace_steering(
            output,
            steering.basis,
            steering.strength,
            token_scale,
            read_input=output if steering.read_basis is not None else None,
            read_basis=steering.read_basis,
            inplace=inplace,
        )
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
        gain_delta=steering.attention_gain_delta,
        inplace=inplace,
    )


def steer_shared_expert(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | GlpLayer,
    token_scale: torch.Tensor,
    *,
    addend: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply sidecar steering to shared-expert partials; GLP's site has no shared-expert writer."""
    if isinstance(steering, GlpLayer):
        if addend is None:
            return output
        return output.add_(addend) if inplace else output + addend
    if isinstance(steering, LayerSteeringV2):
        return project_subspace_steering(
            output,
            steering.basis,
            steering.strength,
            token_scale,
            read_input=output if steering.read_basis is not None else None,
            read_basis=steering.read_basis,
            addend=addend,
            inplace=inplace,
        )
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
        addend=addend,
        inplace=inplace,
    )


def steer_ffn(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply scaled directional or subspace removal to a combined routed-and-shared FFN output."""
    return steer_shared_expert(output, steering, token_scale, inplace=inplace)


def steer_fold(
    stream: torch.Tensor, steering: GlpLayer, token_scale: torch.Tensor
) -> torch.Tensor:
    """Project the mean over hyperconnection copies and broadcast the edit to every copy."""
    if stream.ndim not in (2, 3) or token_scale.shape != (stream.shape[0], 1):
        raise ValueError("GLP fold expects stream [M,H] or [M,C,H] with matching token scales")
    folded = stream if stream.ndim == 2 else stream.mean(1, dtype=torch.float32)
    projected = project_subspace_steering(folded, steering.basis, steering.strength, token_scale)
    if stream.ndim == 2:
        adjusted = projected.to(stream.dtype)
    else:
        delta = folded - projected
        adjusted = (stream.float() - delta.unsqueeze(1)).to(stream.dtype)
    condition = token_scale != 0.0
    if stream.ndim == 3:
        condition = condition.unsqueeze(1)
    return torch.where(condition, adjusted, stream)


def steer_shared_expert_(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | GlpLayer,
    token_scale: torch.Tensor,
    *,
    addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Steer a private shared-expert partial, optionally fusing the routed addend in place."""
    return steer_shared_expert(output, steering, token_scale, addend=addend, inplace=True)


class SteeringScaleViews(NamedTuple):
    """Attention shard gathers and gathered-FFN half views for one decoder pass.

    Metadata refills the token scales in place, so the gathers cannot outlive the pass.
    DMA uses two shard gathers and two half views. RoCE uses a single shard gather
    and passes the full token scales to the gathered FFN.
    """

    token_scale: torch.Tensor
    half: int
    half_a: torch.Tensor | None
    half_b: torch.Tensor | None
    rows_a: torch.Tensor | None
    scale_a: torch.Tensor | None
    rows_b: torch.Tensor | None
    scale_b: torch.Tensor | None
    rows: torch.Tensor | None
    scale: torch.Tensor | None


def steering_scale_views(
    token_scale: torch.Tensor | None,
    *,
    dma_rows: tuple[torch.Tensor | None, torch.Tensor | None] | None,
    roce_rows: torch.Tensor | None,
) -> SteeringScaleViews | None:
    """Gather each requested shard once, without copying the two DMA token halves."""
    if token_scale is None:
        return None
    half = token_scale.shape[0] // 2
    rows_a, rows_b = dma_rows if dma_rows is not None else (None, None)
    half_a, half_b = (token_scale[:half], token_scale[half:]) if dma_rows is not None else (None, None)
    return SteeringScaleViews(
        token_scale,
        half,
        half_a,
        half_b,
        rows_a,
        None if rows_a is None else torch.index_select(token_scale, 0, rows_a),
        rows_b,
        None if rows_b is None else torch.index_select(token_scale, 0, rows_b),
        roce_rows,
        None if roce_rows is None else torch.index_select(token_scale, 0, roce_rows),
    )


def _matches_rows(candidate: torch.Tensor | None, token_scale: torch.Tensor, rows: int) -> bool:
    return (
        candidate is not None
        and candidate.dtype == token_scale.dtype
        and candidate.device == token_scale.device
        and candidate.shape == (rows, *token_scale.shape[1:])
    )


def shard_steering_scale(
    views: SteeringScaleViews | None,
    token_scale: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Reuse a gather only for the same source and row tensor, without reading device values."""
    if views is not None and views.token_scale is token_scale:
        if rows is views.rows_a:
            scale = views.scale_a
        elif rows is views.rows_b:
            scale = views.scale_b
        elif rows is views.rows:
            scale = views.scale
        else:
            scale = None
        if _matches_rows(scale, token_scale, rows.shape[0]):
            return scale
    return torch.index_select(token_scale, 0, rows)


def half_steering_scales(
    views: SteeringScaleViews | None,
    token_scale: torch.Tensor,
    half: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse the DMA half views when the source and split point match the gathered FFN."""
    if (
        views is not None
        and views.token_scale is token_scale
        and views.half == half
        and _matches_rows(views.half_a, token_scale, half)
        and _matches_rows(views.half_b, token_scale, token_scale.shape[0] - half)
    ):
        return views.half_a, views.half_b
    return token_scale[:half], token_scale[half:]
