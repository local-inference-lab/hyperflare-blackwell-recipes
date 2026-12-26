# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native W4A8 draft layers sharing one unpredicted row of a TrellisMX directory."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, ClassVar

import torch

from b12x.moe import fused_moe
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .packer import TieredExpertExtentPacker, TrellisSlabLayout, _write_bytes_atomic

# One reference per candidate, bounded by the directory kernel's shared-memory capacity.
DRAFT_SLOT_REFS = 1024
_GLOBALS = ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")


def _write_segment(root: Path, w1: torch.Tensor, w2: torch.Tensor) -> Path:
    """Interleave the two repacked value planes without retaining a second packed layer."""
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            for pair in zip(w1.detach().cpu().numpy(), w2.detach().cpu().numpy(), strict=True):
                for tensor in pair:
                    data = memoryview(tensor).cast("B")
                    stream.write(data)
                    digest.update(data)
            stream.flush()
            os.fsync(stream.fileno())
        path = root / f"draft-{digest.hexdigest()}.bin"
        tmp.replace(path)
        return path
    finally:
        tmp.unlink(missing_ok=True)


def append_draft_directory(
    directory: Path,
    segments: tuple[Path, ...],
    layout: TrellisSlabLayout,
    drafts: tuple[Path, ...],
    layers: int,
    experts: int,
) -> tuple[Path, tuple[Path, ...], TrellisSlabLayout]:
    """Publish a separate directory. Target-only exports can reuse the original manifest."""
    if (not isinstance(layout, TrellisSlabLayout) or layout.atoms_per_expert
            or "k4" not in layout.rate_set or len(layout.rate_bytes) != len(layout.rate_set)
            or layout.rate_bytes[layout.rate_set.index("k4")] != layout.max_slab_bytes):
        raise ValueError("tiered draft requires single-slab variable-rate TrellisMX with K4")
    data = bytearray(directory.read_bytes())
    entry = struct.Struct("<IIQQ")
    if len(data) != layers * experts * entry.size:
        raise ValueError("unexpected target extent directory size")
    if len(drafts) != 3 or experts % len(drafts):
        raise ValueError("draft layers must fill one directory row")
    size = layout.max_slab_bytes
    local = experts // len(drafts)
    for index, path in enumerate(drafts):
        if path.stat().st_size != size * local:
            raise ValueError("draft layer does not match the shared K4 directory")
        for expert in range(local):
            data.extend(entry.pack(len(segments) + index, 0, expert * size, size))
    paths = segments + drafts
    digest = hashlib.sha256(data)
    for path in paths:
        digest.update(os.fsencode(path.name))
    combined = directory.with_name(f"directory-{digest.hexdigest()}.bin")
    _write_bytes_atomic(combined, bytes(data))
    return combined, paths, replace(layout, total_model_bytes=layout.total_model_bytes + experts * size)


@weight_container((*_GLOBALS, "w1_blockscale", "w2_blockscale"))
@dataclass(frozen=True)
class DraftLayer:
    """The two blockscale planes and per-expert scalars stay in the exported core."""

    _is_offloaded_layer_scales: ClassVar[bool] = True

    layer: int
    segment: Path
    plan: Any
    impl_type: type
    rep_type: type
    rep_layout: Any
    value_type: type
    value_metadata: dict[str, Any]
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1_blockscale: torch.Tensor
    w2_blockscale: torch.Tensor
    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor

    @property
    def num_experts(self) -> int:
        return self.w1_blockscale.shape[0]

    @property
    def runtime(self):
        return self._runtime

    def bind_runtime(self, runtime) -> None:
        object.__setattr__(self, "_runtime", runtime)

    def staged(self, pool: torch.Tensor, slots: int) -> fused_moe.PreparedExperts:
        sizes = self.plane_bytes()
        count, planes = draft_staging(pool, slots, sizes)
        w1, w2, s1, s2 = (
            plane.view(count, *shape) for plane, shape in zip(
                planes[:4], (self.w1_shape, self.w2_shape, self.w1_blockscale.shape[1:], self.w2_blockscale.shape[1:]),
                strict=True,
            )
        )
        impl_plan = replace(self.plan._impl, num_experts=count)
        plan = replace(self.plan, geometry=replace(self.plan.geometry, num_experts=count), _impl=impl_plan)
        value = self.value_type(w13_rp=w1, w2_rp=w2, w13_sfb=s1, w2_sfb=s2, num_experts=count, **self.value_metadata)
        rep = self.rep_type(quant_mode="w4a8_mx", layout=self.rep_layout, value=value)
        impl = self.impl_type(
            plan=impl_plan, representation=rep,
            w1_fp4=w1, w2_fp4=w2, w1_blockscale=s1, w2_blockscale=s2,
            **dict(zip(_GLOBALS, planes[4:], strict=True)),
        )
        return fused_moe.PreparedExperts(plan=plan, _impl=impl)

    def plane_bytes(self) -> tuple[int, int, int, int]:
        s1, s2 = self.w1_blockscale[0].nbytes, self.w2_blockscale[0].nbytes
        return 16 * s1, 16 * s2, s1, s2


def draft_staging(
    pool: torch.Tensor, slots: int, sizes: tuple[int, int, int, int],
) -> tuple[int, list[torch.Tensor]]:
    """Use the front half of the bypass reserve. The second half remains available for misses."""
    reserved = (slots // 2) * (sizes[0] + sizes[1])
    count = reserved // (sum(sizes) + 16)
    if count < 3 or pool.nbytes < reserved or pool.dtype != torch.uint8:
        raise ValueError("insufficient draft staging space in the bypass reserve")
    storage = pool.view(-1)
    planes = []
    offset = 0
    for size in (*sizes, 4, 4, 4, 4):
        end = offset + count * size
        planes.append(storage[offset:end].view(torch.float32 if size == 4 else torch.int32))
        offset = end
    return count, planes


def draft_wave_rows(rows: int, capacity: int, top_k: int) -> int:
    """Use a single prepared b12x shape for all waves, padding only the last wave."""
    if rows <= 0 or top_k <= 0 or capacity < top_k:
        raise ValueError("invalid draft wave geometry")
    limit = capacity // top_k
    waves = (rows + limit - 1) // limit
    return (rows + waves - 1) // waves


def draft_route_ids(ids: torch.Tensor, layer: int, experts: int, valid: torch.Tensor | None) -> torch.Tensor:
    # Reject invalid local IDs before translation so they cannot alias an adjacent layer.
    live = (ids >= 0) & (ids < experts)
    if valid is not None:
        live = live & (torch.arange(ids.shape[0], device=ids.device)[:, None] < valid)
    return torch.where(live, ids + layer * experts, -1)


def draft_inputs(source, ids, weights, valid, *, layer: int, experts: int, rows: int):
    ids = draft_route_ids(ids, layer, experts, valid)
    pad = (-source.shape[0]) % rows
    if pad:
        ids = torch.nn.functional.pad(ids, (0, 0, 0, pad), value=-1)
        weights = torch.nn.functional.pad(weights, (0, 0, 0, pad))
        source = torch.nn.functional.pad(source, (0, 0, 0, pad))
    return source, ids, weights, pad


def ingest_draft_layer(packer: TieredExpertExtentPacker, layer: int, prepared: fused_moe.PreparedExperts) -> DraftLayer:
    cfg = packer.config
    experts, hidden, intermediate = prepared.num_experts, prepared.hidden_size, prepared.intermediate_size
    local = cfg.world_size == 1 or (cfg.cross_layer_slabs and cfg.world_size == 2)
    if (not local or intermediate != cfg.intermediate_size or (packer.lcm_shards or 1) > 1
            or layer != len(packer.draft_layers)
            or experts * 3 != cfg.num_experts or layer >= 3):
        raise ValueError("tiered draft requires three ordered rank-local layers filling one directory row")
    impl = prepared._impl
    rep = impl.representation
    if rep is None or rep.quant_mode != "w4a8_mx":
        raise ValueError("tiered draft requires native MXFP4 W4A8 weights")
    w1, w2, s1, s2 = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
    fields = ("w13_rp", "w2_rp", "w13_sfb", "w2_sfb")
    shapes = (
        fused_moe.w4a8_rp_shape(2 * intermediate, hidden), fused_moe.w4a8_rp_shape(hidden, intermediate),
        fused_moe.w4a8_sfb_shape(2 * intermediate, hidden), fused_moe.w4a8_sfb_shape(hidden, intermediate),
    )
    for field, tensor, shape in zip(fields, (w1, w2, s1, s2), shapes, strict=True):
        if (tensor.dtype != torch.int32 or tensor.shape != (experts, *shape) or not tensor.is_contiguous()
                or tensor.data_ptr() != getattr(rep.value, field).data_ptr()):
            raise ValueError(f"unexpected tiered draft W4A8 plane: {field}")
    metadata = {k: v for k, v in vars(rep.value).items() if k not in fields and k != "num_experts"}
    if any(isinstance(v, torch.Tensor) for v in metadata.values()):
        raise ValueError("unrecognized W4A8 tensor in the draft representation")
    scales = {name: getattr(impl, name) for name in _GLOBALS}
    for name, scale in scales.items():
        if scale.dtype != torch.float32 or scale.shape != (experts,) or not scale.is_contiguous():
            raise ValueError(f"unexpected tiered draft W4A8 scale vector: {name}")
    for tensor in (s1, s2, *scales.values()):
        record_numeric_tensor(tensor)
    draft = DraftLayer(
        layer, _write_segment(packer.extents_dir, w1, w2), prepared.plan,
        type(impl), type(rep), rep.layout, type(rep.value), metadata,
        shapes[0], shapes[1], s1, s2, **scales,
    )
    packer.draft_layers.append(draft)
    return draft
