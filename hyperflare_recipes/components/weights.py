# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct checkpoint transfers and compressed-scale preparation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import cached_property
from math import prod
import json
from pathlib import Path

from hyperflare_recipes.components.draft_snapshot import (
    has_draft_checkpoint_files as has_draft_checkpoint_files,
    resolve_draft_snapshot as resolve_draft_snapshot,
)
import sys
import weakref
from time import monotonic
from typing import TYPE_CHECKING

from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import active_core_storage, persistent_empty, persistent_zeros, persistent_copy
from ignition.preparation.rebuild_manifest import declare_container_fields, weight_container
from ignition.progress import phase
from ignition.preparation.quantization import linear_format, projection_group_format, quantized_layers


def retained_storage_context():
    """Return a context routing retained mutable allocations outside any active transient pool."""
    storage = active_core_storage()
    return nullcontext() if storage is None else storage.retained_storage()


def transient_storage_context(core_storage):
    """Return a strict CoreStorage.transient() context when core_storage is present."""
    return nullcontext() if core_storage is None else core_storage.transient()


def _is_cuda_tensor(value):
    import torch

    return isinstance(value, torch.Tensor) and value.is_cuda


def _retain_prepared_workspace(prepared):
    """Move mutable prepared-expert launch workspaces out of CoreStorage.transient().

    b12x W4A16 weight preparers allocate a mutable int32 split-K barrier workspace
    on the weight device via torch.zeros(). When weight loading runs inside
    strict CoreStorage.transient(), keeping that retained mutable tensor in the
    transient pool pins the pool on exit. Reallocating it inside
    CoreStorage.retained_storage() preserves contents and shared workspace
    identity across tiers while keeping temporary repacking buffers in the
    transient pool.
    """
    if active_core_storage() is None:
        return prepared
    impl = getattr(prepared, "_impl", None)
    rep = None if impl is None else getattr(impl, "representation", None)
    value = None if rep is None else getattr(rep, "value", None)
    if value is None:
        return prepared
    import torch

    retained_by_storage = {}

    def _move(tensor):
        key = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )
        moved = retained_by_storage.get(key)
        if moved is None:
            with retained_storage_context():
                moved = torch.empty_like(tensor)
                moved.copy_(tensor)
            retained_by_storage[key] = moved
        return moved

    updates = {}
    workspace = getattr(value, "workspace", None)
    if _is_cuda_tensor(workspace):
        updates["workspace"] = _move(workspace)
    tiers = getattr(value, "tiers", None)
    if isinstance(tiers, (tuple, list)):
        moved_tiers = []
        tiers_changed = False
        for tier in tiers:
            tier_workspace = getattr(tier, "workspace", None)
            if _is_cuda_tensor(tier_workspace):
                moved_tiers.append(replace(tier, workspace=_move(tier_workspace)))
                tiers_changed = True
            else:
                moved_tiers.append(tier)
        if tiers_changed:
            updates["tiers"] = type(tiers)(moved_tiers)
    if not updates:
        return prepared
    return replace(
        prepared,
        _impl=replace(
            impl,
            representation=replace(rep, value=replace(value, **updates)),
        ),
    )


W4A8_WEIGHT_PACK_STANDARD = "standard"
W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT = "canonical_presplit"
VALID_W4A8_WEIGHT_PACKS: tuple[str, ...] = (
    W4A8_WEIGHT_PACK_STANDARD,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
)


def normalize_w4a8_weight_pack(weight_pack: str | None) -> str:
    """Validate and normalize a b12x W4A8 weight pack name (defaulting to ``'standard'``)."""
    if weight_pack is None:
        return W4A8_WEIGHT_PACK_STANDARD
    if not isinstance(weight_pack, str):
        raise TypeError(f"weight_pack must be a str, got {type(weight_pack).__name__}")
    normalized = weight_pack.strip().lower()
    if normalized not in VALID_W4A8_WEIGHT_PACKS:
        raise ValueError(
            f"unsupported W4A8 weight_pack {weight_pack!r}; expected one of {VALID_W4A8_WEIGHT_PACKS}"
        )
    return normalized


def expert_w4a8_weight_pack(experts) -> str | None:
    """Return the normalized W4A8 weight pack on a prepared experts object or its ``_impl``."""
    raw = getattr(experts, "w4a8_weight_pack", None)
    if raw is None:
        impl = getattr(experts, "_impl", None)
        if impl is None:
            impl = experts
        raw = getattr(impl, "w4a8_weight_pack", None)
        if raw is None:
            rep = getattr(impl, "representation", None)
            rep_val = None if rep is None else getattr(rep, "value", None)
            raw = getattr(rep_val, "weight_pack", None)
    return None if raw is None else normalize_w4a8_weight_pack(raw)


def _accepts_explicit_kwarg(fn, name: str) -> bool:
    import inspect

    if fn is None:
        return False
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _has_w4a8_canonical_presplit_constant() -> bool:
    """Return True when the active b12x package defines ``W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT``."""
    from importlib import import_module

    for module_name in (
        "b12x.moe._shared.kernels.w4a8",
        "b12x.moe.fused_moe",
    ):
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT"):
            return True
    return False


def supports_w4a8_canonical_presplit() -> bool:
    """Return True when active b12x fused_moe supports ``w4a8_weight_pack='canonical_presplit'``."""
    if not _has_w4a8_canonical_presplit_constant():
        return False
    try:
        from b12x.moe.fused_moe import api as fused_api, planning as fused_planning
    except ImportError:
        return False
    # Check the canonical helpers rather than fused_moe.prepare_weights(**kwargs).
    return _accepts_explicit_kwarg(
        getattr(fused_api, "_canonical_prepare_weights", None), "w4a8_weight_pack"
    ) and _accepts_explicit_kwarg(
        getattr(fused_planning, "prepare_weights", None), "w4a8_weight_pack"
    )


def _plan_uses_w4a8_qmma(plan) -> bool:
    inner = getattr(plan, "_impl", plan)
    transforms = getattr(inner, "transforms", None)
    if transforms is None:
        return False
    try:
        return any(getattr(t, "value", t) == "w4a8_qmma" for t in transforms)
    except TypeError:
        return False


def prepare_experts_weights(*, plan, weights, w4a8_weight_pack: str | None = None, **kwargs):
    """Prepare b12x MoE weights and route any retained CUDA launch workspaces into retained storage."""
    from b12x.moe import fused_moe as moe

    if w4a8_weight_pack is None:
        resolved_pack = (
            W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
            if (_plan_uses_w4a8_qmma(plan) and supports_w4a8_canonical_presplit())
            else W4A8_WEIGHT_PACK_STANDARD
        )
    else:
        resolved_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    if resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
        if not supports_w4a8_canonical_presplit():
            raise ValueError(
                "W4A8 weight_pack='canonical_presplit' requires FlashInfer/b12x with "
                "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT and prepare_weights(..., w4a8_weight_pack=...) support"
            )
        kwargs["w4a8_weight_pack"] = resolved_pack
    prepared = _retain_prepared_workspace(moe.prepare_weights(plan=plan, weights=weights, **kwargs))
    _record_prepared_expert_numeric_tensors(prepared)
    return prepared


def _record_prepared_expert_numeric_tensors(root) -> None:
    """Mark every weight-bearing tensor inside prepared MoE containers as pure numeric data."""
    import torch
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    seen: set[int] = set()
    stack = [root]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            record_numeric_tensor(obj)
            continue
        if isinstance(obj, (tuple, list)):
            stack.extend(obj)
            continue
        if isinstance(obj, dict):
            stack.extend(obj.values())
            continue
        cls = type(obj)
        fqn = f"{cls.__module__}.{cls.__qualname__}"
        fields = CONTAINER_FIELDS.get(fqn) or CONTAINER_FIELDS.get(cls)
        if fields is None:
            for base in cls.__mro__[1:]:
                bfqn = f"{base.__module__}.{base.__qualname__}"
                fields = CONTAINER_FIELDS.get(bfqn) or CONTAINER_FIELDS.get(base)
                if fields is not None:
                    break
        if fields is not None:
            for field_name in fields:
                if hasattr(obj, field_name):
                    stack.append(getattr(obj, field_name))


# Weight-bearing fields of external b12x containers. Every other field of these
# types is runtime state: scale-expansion scratch buffers, planner representations,
# cached plans, and mutability counters, whose bytes are never stored as weights.
# Ignition's own weight containers declare their fields directly with @weight_container.
for _container, _fields in (
    ('b12x.moe.fused_moe.weights.PackedWeights',
     ('w13', 'w2', 'w13_block_scales', 'w2_block_scales')),
    ('b12x.moe.fused_moe.weights.NRV1Weights',
     ('w13_seeds', 'w13_scales', 'w2_seeds', 'w2_scales',
      'w13_global_scale', 'w2_global_scale')),
    ('b12x.moe.fused_moe.weights.NRV2Weights',
     ('w13_seeds', 'w13_scales', 'w2_seeds', 'w2_scales',
      'w13_prefill_global', 'w2_prefill_global', 'a1_gscale', 'a2_gscale',
      'w13_global_scale', 'w2_global_scale')),
    ('b12x.moe.fused_moe.weights.Mxfp4CsfWeights',
     ('w13', 'w2', 'w13_scales', 'w2_scales')),
    ('b12x.moe.fused_moe.weights.Nvfp4CsfWeights',
     ('packed', 'w13_scales', 'w2_scales')),
    ('b12x.moe.fused_moe._impl.B12XFP4ExpertWeights',
     ('a1_gscale', 'w1_fp4', 'w1_blockscale', 'w1_alphas',
      'a2_gscale', 'w2_fp4', 'w2_blockscale', 'w2_alphas',
      'nvfp4_csf')),
    ('b12x._lib.quant.nvfp4_csf.Nvfp4CsfDecoder',
     ('first', 'second', 'indexed_scales')),
    ('b12x._lib.quant.nvfp4_csf.Nvfp4CsfBatch',
     ('fixed', 'exceptions', 'task_offsets', 'value_lut')),
    ('b12x._lib.quant.csf_blocks.Nvfp4CompactBlockPlane',
     ('scales', 'value_lut')),
    ('b12x._lib.quant.csf_blocks.CsfBlockPayload',
     ('storage',)),
    ('b12x._lib.quant.csf_blocks.CsfBlockScales',
     ('storage',)),
    ('b12x._lib.quant.nvfp4_csf_indexed.IndexedNvfp4Scales',
     ('storage',)),
    ('b12x.moe.fused_moe.weights.PreparedExperts', ('_impl',)),
    ('b12x.moe._shared.kernels.w4a16.prepare.TrellisWeightState',
     ('gate_suh', 'up_suh', 'intermediate_rotations', 'intermediate_sign_table',
      'intermediate_sign_patterns', 'down_svh', 'fc1_pair_modes', 'fc2_pair_modes')),
    # b12x packed linear weight objects hold the stored projection bytes.
    ('b12x.gemm.blockscaled._linear.MXFP8LinearWeight', ('weight',)),
    ('b12x.gemm.blockscaled._linear.TensorFP8LinearWeight',
     ('values', 'scale_mma', 'block_scale', 'output_scale')),
    ('b12x.gemm.blockscaled._linear.MXFP4LinearWeight', ('values', 'scale_mma')),
    ('b12x.gemm.blockscaled._a16.NVFP4LinearWeight',
     ('values', 'scale_mma', 'global_scale', 'activation_global_scale')),
    ('b12x.gemm.blockscaled._iq2_xs.BlockQuantLinearWeight', ('values', 'metadata', 'global_scale')),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeLayerWeights',
     ('routed', 'shared', 'host_tier', 'csf_scales', 'split_down')),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeZeroTrimmedLayerWeights',
     ('shared', 'host_tier', 'csf_scales', 'split_down')),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeHostTier', ('weights',)),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeStaticL1HostTier', ('weights',)),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeStaticCsfHostTier', ('weights',)),
    ('hyperflare_recipes.components.megamoe_tiers.MegaMoeDynamicHostTier', ('weights',)),
):
    declare_container_fields(_container, _fields)

if TYPE_CHECKING:
    import torch
    from b12x.gemm.blockscaled import Weight


@weight_container(('gate_up', 'down'))
@dataclass(frozen=True)
class MLPWeights:
    gate_up: Weight | torch.Tensor
    down: Weight | torch.Tensor


@weight_container(('parts',))
@dataclass(frozen=True)
class GroupedLinearWeights:
    """Consecutive output partitions whose checkpoint formats prevent one GEMM."""

    parts: tuple[object, ...]
    widths: tuple[int, ...]


class SharedColumnReads:
    """Ranks on one host read each column-sharded checkpoint tensor once and copy their columns.

    A rank's column slice of a row-major tensor spans every row, so a direct read of the slice reads
    the whole tensor, and every rank of the host reads it again. Instead each tensor has one reader
    rank, which stages it whole in symmetric peer storage; after a barrier every rank copies its own
    columns from the readers' GPUs. Every rank must stage and copy the same tensors in the same order.
    """

    def __init__(self, group, peer_storage, device, capacity):
        import torch
        import torch.distributed as dist

        self.group, self.peer_storage, self.device = group, peer_storage, torch.device(device)
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.capacity = capacity
        self._closed_locally = False
        self.pointer = peer_storage.cudaMalloc(capacity)
        opened: list[int] = []
        try:
            handles = [None] * self.world
            dist.all_gather_object(handles, peer_storage.cudaIpcGetMemHandleBytes(self.pointer), group=group)
            self.bases = []
            for rank, handle in enumerate(handles):
                if rank == self.rank:
                    self.bases.append(self.pointer)
                else:
                    peer_ptr = peer_storage.cudaIpcOpenMemHandleBytes(handle)
                    opened.append(peer_ptr)
                    self.bases.append(peer_ptr)
        except BaseException:
            for peer_ptr in opened:
                try:
                    peer_storage.cudaIpcCloseMemHandle(peer_ptr)
                except Exception:
                    pass
            try:
                peer_storage.cudaFree(self.pointer)
            finally:
                self.pointer = None
                self.bases = []
            raise

    def reader(self, index):
        return index % self.world

    def view(self, rank, offset, shape, dtype):
        """``rank``'s staged bytes at ``offset``, addressed from this rank's GPU."""
        import torch

        nbytes = prod(shape) * dtype.itemsize
        if offset < 0 or offset % 256 or offset + nbytes > self.capacity:
            raise ValueError("shared column staging lies outside its aligned capacity")
        storage = torch._C._construct_storage_from_data_pointer(self.bases[rank] + offset, self.device, nbytes)
        strides = tuple(prod(shape[index + 1:]) for index in range(len(shape)))
        return torch.empty(0, dtype=dtype, device=self.device).set_(storage, 0, shape, strides)

    def read_columns(self, loader, source, columns, out):
        """Fill ``out`` with ``source[:, columns]``: ranks read disjoint blocks of whole rows and copy their columns.

        Each round every rank stages one row block in its staging slot zero, so the reads of one
        tensor proceed on all ranks at once and each checkpoint byte is read once.
        """
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        rows, width = source.shape
        first, last = columns
        if out.shape != (rows, last - first) or out.dtype != source.dtype:
            raise ValueError("shared column output must hold the selected columns of every row")
        block = max(1, min(-(-rows // self.world), self.capacity // (width * source.dtype.itemsize)))
        for start in range(0, rows, self.world * block):
            mine = start + self.rank * block
            if mine < rows:
                count = min(block, rows - mine)
                loader._copy(self.view(self.rank, 0, (count, width), source.dtype), source[mine:mine + count],
                             numeric=False)
            loader._session.flush()
            self.exchange()
            for reader in range(self.world):
                begin = start + reader * block
                if begin >= rows:
                    break
                count = min(block, rows - begin)
                if last > first:
                    out[begin:begin + count].copy_(self.view(reader, 0, (count, width), source.dtype)[:, first:last])
            self.exchange()
        record_numeric_tensor(out)
        return out

    def read_column_ranges(self, loader, source, ranges, outs):
        """Fill each ``outs[i]`` with ``source[:, ranges[i][0]:ranges[i][1]]`` in one shared pass."""
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        rows, width = source.shape
        ranges = tuple(ranges)
        outs = tuple(outs)
        if len(ranges) != len(outs):
            raise ValueError("shared column ranges and outputs must have equal length")
        for (first, last), out in zip(ranges, outs, strict=True):
            if out.shape != (rows, last - first) or out.dtype != source.dtype:
                raise ValueError("shared column output must hold the selected columns of every row")
        block = max(1, min(-(-rows // self.world), self.capacity // (width * source.dtype.itemsize)))
        for start in range(0, rows, self.world * block):
            mine = start + self.rank * block
            if mine < rows:
                count = min(block, rows - mine)
                loader._copy(self.view(self.rank, 0, (count, width), source.dtype), source[mine:mine + count],
                             numeric=False)
            loader._session.flush()
            self.exchange()
            for reader in range(self.world):
                begin = start + reader * block
                if begin >= rows:
                    break
                count = min(block, rows - begin)
                staged = self.view(reader, 0, (count, width), source.dtype)
                for (first, last), out in zip(ranges, outs, strict=True):
                    if last > first:
                        out[begin:begin + count].copy_(staged[:, first:last])
            self.exchange()
        for out in outs:
            record_numeric_tensor(out)
        return outs

    def exchange(self):
        """Complete this rank's staging or copies on its GPU, then wait for every rank."""
        import torch
        import torch.distributed as dist

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def _release_local(self):
        bases, self.bases = self.bases, []
        pointer, self.pointer = self.pointer, None
        for rank, base in enumerate(bases):
            if rank != self.rank and base is not None:
                try:
                    self.peer_storage.cudaIpcCloseMemHandle(base)
                except Exception:
                    pass
        if pointer is not None:
            self.peer_storage.cudaFree(pointer)

    def close_local(self):
        """Terminal, non-collective teardown: release peer IPC handles and local staging without a barrier (idempotent).

        All ranks in ``self.group`` must take the same teardown path (either all call ``close()`` or
        all call ``close_local()`` during exception/abort teardown); mixing ``close_local()`` on one
        rank with collective ``close()`` on peers would deadlock on the barrier in ``close()``. Once
        ``close_local()`` has been called on a rank, calling collective ``close()`` afterward raises
        ``RuntimeError`` to prevent asymmetric barrier skips.
        """
        self._closed_locally = True
        self._release_local()

    def close(self):
        if getattr(self, "_closed_locally", False):
            raise RuntimeError("SharedColumnReads.close() cannot be called after close_local()")
        if self.pointer is None and not self.bases:
            return
        self.exchange()
        bases, self.bases = self.bases, []
        for rank, base in enumerate(bases):
            if rank != self.rank and base is not None:
                self.peer_storage.cudaIpcCloseMemHandle(base)
        self.exchange()
        self._release_local()


def _record_nvfp4_linear_provenance(values, prefix, *, r0, r1, c0, c1):
    """Record the packed NVFP4 linear owner's exact checkpoint source range.

    The checkpoint tensor and the prepared owner both address packed byte
    columns (K/2), so the logical column range is halved. The pre-swizzle scale
    tensor is discarded by `pack_weight` and is never recorded.
    """
    from ignition.preparation import provenance

    provenance.record_sources(
        values,
        [dict(tensor=f"{prefix}.weight", ranges=((r0, r1), (c0 // 2, c1 // 2)))],
        packing="nvfp4", statistics_domain="tensor",
        packing_parameters=dict(format="nvfp4", group_size=16))


def fp4_down_staging_bytes(hidden_size, intermediate_size, group):
    """Bytes one whole packed FP4 down projection and its block scales occupy in shared staging."""
    return -(-(hidden_size * (intermediate_size // 2 + intermediate_size // group)) // 4096) * 4096


def _snapshot_fp4_sources(sources, names):
    """Keep only immutable source addressing metadata for deferred recording."""
    return {name: dict(element_size=sources[name].element_size(),
                       shape=tuple(sources[name].shape),
                       stride=tuple(sources[name].stride()))
            for name in names}


def _source_element_size(source):
    return source['element_size'] if isinstance(source, dict) else source.element_size()


def _record_iq2_expert_provenance(prepared, *, prefixes, sources, projection_names,
                                  weight_name, first, last, hidden_size, local, codec):
    """Record IQ2 tiled descriptor and metadata-plane coordinates."""
    import torch
    from b12x.quantization import block_codec
    from ignition.preparation import provenance

    if codec not in ('iq2_xs', 'iq2_xxs'):
        return
    spec = block_codec(codec)
    block = spec.block_weights
    block_bytes = spec.block_bytes
    up_name, down_name = projection_names
    count = len(prefixes)
    if hasattr(prepared, 'w13'):
        w13, w13_meta = prepared.w13, prepared.w13_scale
        w2, w2_meta = prepared.w2, prepared.w2_scale
    else:
        w13, w13_meta = prepared.w1_fp4, prepared.w1_blockscale
        w2, w2_meta = prepared.w2_fp4, prepared.w2_blockscale
    if any(tensor is None or tensor.element_size() not in (1, 4) for tensor in (w13, w2, w13_meta, w2_meta)):
        return
    if first % block or local % block or hidden_size % block:
        return
    nt13, kt13 = local // 64, hidden_size // 128
    nt2, kt2 = hidden_size // 64, local // 128
    kb13, kb2 = hidden_size // block, local // block
    # Descriptor tile is 512 int32 = 2048 bytes; metadata base blocks are two bytes;
    # XS scale-pair tiles are 512 bytes per K block.
    desc = 'iq2_%s_desc_n64_k128_v1' % codec.removeprefix('iq2_')
    base_enc = 'iq2_%s_base_k256_v1' % codec.removeprefix('iq2_')
    scale_enc = 'iq2_%s_scale_n64_k256_v1' % codec.removeprefix('iq2_')
    w13_sources, w2_sources, w13_meta_sources, w2_meta_sources = [], [], [], []
    for index, prefix in enumerate(prefixes):
        src13 = sources[f'{prefix}.{up_name}.{weight_name}']
        src2 = sources[f'{prefix}.{down_name}.{weight_name}']
        ranges13 = ((first, last), (0, hidden_size // block), (0, block_bytes))
        ranges2 = ((0, hidden_size), (first // block, last // block), (0, block_bytes))
        base13 = kb13 * local * 2
        base2 = kb2 * hidden_size * 2
        meta_scale13 = 0 if codec == 'iq2_xxs' else nt13 * kb13 * 512
        meta_scale2 = 0 if codec == 'iq2_xxs' else nt2 * kb2 * 512
        # w13 descriptor: owner tile grid [local/64, hidden/128]
        w13_sources.append(dict(tensor=f'{prefix}.{up_name}.{weight_name}', ranges=ranges13,
            piece_encoding=desc,
            pieces=(dict(source_offset=(first // 64) * kt13 * 2048,
                         destination_offset=index * (nt13 * kt13 * 2048),
                         contiguous_bytes=2048, extents=(nt13, kt13),
                         source_strides=(kt13 * 2048, 2048),
                         destination_strides=(kt13 * 2048, 2048)),)))
        w13_meta_sources.append(dict(tensor=f'{prefix}.{up_name}.{weight_name}', ranges=ranges13,
            piece_encoding=base_enc,
            pieces=(dict(source_offset=first * 2, destination_offset=index * base13,
                         contiguous_bytes=2, extents=(kb13, local),
                         source_strides=((src13.shape[0] * 2), 2),
                         destination_strides=((local * 2), 2)),)))
        if codec != 'iq2_xxs':
            w13_meta_sources.append(dict(tensor=f'{prefix}.{up_name}.{weight_name}', ranges=ranges13,
                piece_encoding=scale_enc,
                pieces=(dict(source_offset=(first // 64) * kb13 * 512,
                             destination_offset=count * base13 + index * meta_scale13,
                             contiguous_bytes=kb13 * 512, extents=(nt13,),
                             source_strides=(kb13 * 512,), destination_strides=(kb13 * 512,)),)))
        source_k = src2.shape[1] * block
        full_kt = source_k // 128
        w2_sources.append(dict(tensor=f'{prefix}.{down_name}.{weight_name}', ranges=ranges2,
            piece_encoding=desc,
            pieces=(dict(source_offset=(first // 128) * 2048,
                         destination_offset=index * (nt2 * kt2 * 2048),
                         contiguous_bytes=2048, extents=(nt2, kt2),
                         source_strides=(full_kt * 2048, 2048),
                         destination_strides=(kt2 * 2048, 2048)),)))
        w2_meta_sources.append(dict(tensor=f'{prefix}.{down_name}.{weight_name}', ranges=ranges2,
            piece_encoding=base_enc,
            pieces=(dict(source_offset=(first // block) * hidden_size * 2,
                         destination_offset=index * base2,
                         contiguous_bytes=base2, extents=(), source_strides=(), destination_strides=()),)))
        if codec != 'iq2_xxs':
            w2_meta_sources.append(dict(tensor=f'{prefix}.{down_name}.{weight_name}', ranges=ranges2,
                piece_encoding=scale_enc,
                pieces=(dict(source_offset=(first // block) * 512,
                             destination_offset=count * base2 + index * meta_scale2,
                             contiguous_bytes=512, extents=(nt2, kb2),
                             source_strides=(full_kt // 2 * 512, 512),
                             destination_strides=(kb2 * 512, 512)),)))
    params = dict(format=codec, block_size=block, group_size=block)
    if w13_sources:
        provenance.record_sources(w13, w13_sources, packing=codec, statistics_domain='tensor', packing_parameters=params)
    if w2_sources:
        provenance.record_sources(w2, w2_sources, packing=codec, statistics_domain='tensor', packing_parameters=params)
    if w13_meta_sources:
        provenance.record_sources(w13_meta, w13_meta_sources, packing=codec, statistics_domain='tensor', packing_parameters=params)
    if w2_meta_sources:
        provenance.record_sources(w2_meta, w2_meta_sources, packing=codec, statistics_domain='tensor', packing_parameters=params)


def _source_shape(source):
    return source['shape'] if isinstance(source, dict) else tuple(source.shape)


def _source_stride(source, axis):
    return source['stride'][axis] if isinstance(source, dict) else source.stride(axis)


def _record_fp4_expert_owner_provenance(prepared, *, prefixes, sources, projection_names,
                                        weight_name, scale_name, first, last, hidden_size,
                                        local, group, format, scale_compression=None,
                                        w13_layout=None):
    """Record affine byte maps for retained native FP4 expert owners.

    Only unchanged bytes are mapped. Padded or re-blocked scale owners remain
    unprovenanced rather than claiming a copy that did not happen. FC1 half
    order follows the retained storage after any b12x w31 normalization.
    """
    import torch
    from ignition.preparation import provenance

    impl = getattr(prepared, '_impl', None)
    if impl is None:
        return
    w13 = getattr(impl, 'w1_fp4', None)
    w2 = getattr(impl, 'w2_fp4', None)
    s13 = getattr(impl, 'w1_blockscale', None)
    s2 = getattr(impl, 'w2_blockscale', None)
    eligible = lambda tensor: (tensor is not None and tensor.element_size() == 1
                               and tensor.dim() == 3)
    w13_ok, w2_ok, s13_ok, s2_ok = (eligible(tensor) for tensor in (w13, w2, s13, s2))
    count = len(prefixes)
    half = hidden_size // 2
    local_half = local // 2
    scale_columns = hidden_size // group
    local_scale_columns = local // group
    ungated = len(projection_names) == 2
    if ungated:
        first_name, down_name = projection_names
        second_name = None
    else:
        first_name, second_name, down_name = projection_names
    w1_rows = local if ungated else 2 * local

    transforms = {getattr(transform, 'value', str(transform))
                 for transform in getattr(getattr(impl, 'plan', None), 'transforms', ())}
    transformed = bool(transforms & {'w4a16_packed', 'w4a8_qmma'})
    flipped = False
    if not ungated and w13_ok and s13_ok:
        from b12x.moe import fused_moe as moe

        flipped = moe.is_w13_normalized(w13, s13)
    # An unflipped w31 owner may be normalized later by graph execution; its
    # provenance would then describe bytes that no longer exist.
    gate_first = not ungated and str(w13_layout).lower() in ('w31', 'gate_up')
    w13_stable = ungated or transformed or not gate_first or flipped
    if flipped:
        first_name, second_name = second_name, first_name

    qmma_weight_pack = (
        (expert_w4a8_weight_pack(prepared) or W4A8_WEIGHT_PACK_STANDARD)
        if 'w4a8_qmma' in transforms
        else None
    )
    qmma_piece_encoding = (
        'w4a8_qmma_n256_k128_v1'
        if qmma_weight_pack in (None, W4A8_WEIGHT_PACK_STANDARD)
        else f'w4a8_qmma_{qmma_weight_pack}_n256_k128_v1'
    )
    if 'w4a16_packed' in transforms:
        layout = 'w4a16_mma_packed'
    elif 'w4a8_qmma' in transforms:
        layout = 'w4a8_qmma'
    else:
        layout = f'{format}_native'
    w13_parameters = dict(format=layout, group_size=group)
    w2_parameters = dict(format=layout, group_size=group)
    s13_parameters = dict(format=layout, group_size=group)
    s2_parameters = dict(format=layout, group_size=group)
    if not ungated and 'w4a16_packed' in transforms:
        rotation = local if str(w13_layout).lower() in ('w13', 'up_gate') else 0
        w13_parameters['row_rotation'] = rotation
        s13_parameters['row_rotation'] = rotation
    elif 'w4a8_qmma' in transforms:
        if not ungated:
            rotation = local if str(w13_layout).lower() in ('w31', 'gate_up') else 0
            w13_parameters['row_rotation'] = rotation
        if qmma_weight_pack != W4A8_WEIGHT_PACK_STANDARD:
            w13_parameters['weight_pack'] = qmma_weight_pack
            w2_parameters['weight_pack'] = qmma_weight_pack

    actual_local = last - first
    is_padded = actual_local != local
    w13_native = (w13_ok and w13_stable and not is_padded
                  and tuple(w13.shape) == (count, w1_rows, half)
                  and w13.stride(2) == 1)
    w2_native = (w2_ok and not is_padded
                 and tuple(w2.shape) == (count, hidden_size, local_half)
                 and w2.stride(2) == 1)
    w13_sources = []
    w2_sources = []
    for index, prefix in enumerate(prefixes):
        if w13 is not None and w13_stable:
            rotation = local if not gate_first else 0
            first_half = 0 if ungated else (1 if rotation else 0)
            w4a16_tiles = (transformed and 'w4a16_packed' in transforms and not is_padded
                           and hidden_size % 64 == 0 and local % 64 == 0
                           and first % 64 == 0 and w13.dtype == torch.int32
                           and tuple(w13.shape) == (count, hidden_size // 16,
                                                   (w1_rows // 64) * 128))
            qmma13_tiles = (transformed and 'w4a8_qmma' in transforms and not is_padded
                            and hidden_size % 128 == 0 and local % 256 == 0
                            and first % 256 == 0 and w13.dtype == torch.int32
                            and tuple(w13.shape) == (count, w1_rows // 256,
                                                    hidden_size // 128, 4, 8, 32, 4))
            fc1_parts = ((first_name, 0),) if ungated else ((first_name, first_half), (second_name, 1 - first_half))
            for offset, (projection, project_half) in enumerate(fc1_parts):
                source = sources[f'{prefix}.{projection}.{weight_name}']
                rows = offset * local
                entry = dict(tensor=f'{prefix}.{projection}.{weight_name}',
                             ranges=((first, last), (0, half)))
                if (w13_native and _source_element_size(source) == 1
                        and _source_stride(source, 1) == 1):
                    entry['pieces'] = (dict(
                        source_offset=first * _source_stride(source, 0),
                        destination_offset=index * w13.stride(0) + rows * w13.stride(1),
                        contiguous_bytes=half,
                        extents=(local,), source_strides=(_source_stride(source, 0),),
                        destination_strides=(w13.stride(1),)),)
                elif w4a16_tiles:
                    full_ntiles = _source_shape(source)[0] // 64
                    n_tiles = local // 64
                    entry['piece_encoding'] = 'w4a16_mma_k16_n64_v1'
                    entry['pieces'] = (dict(
                        source_offset=(first // 64) * 512,
                        destination_offset=index * w13.stride(0) * 4 + (
                            project_half * (local // 64) * 512),
                        contiguous_bytes=512,
                        extents=(hidden_size // 16, n_tiles),
                        source_strides=(full_ntiles * 512, 512),
                        destination_strides=(w13.stride(1) * 4, 512)),)
                elif qmma13_tiles:
                    full_ntiles = (_source_shape(source)[0] + 255) // 256
                    k_tiles = hidden_size // 128
                    n_tiles = local // 256
                    qmma_half = ((1 - offset) if gate_first else offset) * n_tiles
                    entry['piece_encoding'] = qmma_piece_encoding
                    entry['pieces'] = (dict(
                        source_offset=(first // 256) * k_tiles * 16384,
                        destination_offset=index * w13.stride(0) * 4 + (
                            qmma_half * k_tiles * 16384),
                        contiguous_bytes=16384,
                        extents=(k_tiles, n_tiles),
                        source_strides=(16384, k_tiles * 16384),
                        destination_strides=(16384, k_tiles * 16384)),)
                w13_sources.append(entry)
        if w2 is not None:
            source = sources[f'{prefix}.{down_name}.{weight_name}']
            entry = dict(tensor=f'{prefix}.{down_name}.{weight_name}',
                         ranges=((0, hidden_size), (first // 2, last // 2)))
            if (w2_native and _source_element_size(source) == 1
                    and _source_stride(source, 1) == 1):
                entry['pieces'] = (dict(
                    source_offset=first // 2,
                    destination_offset=index * w2.stride(0),
                    contiguous_bytes=local_half,
                    extents=(hidden_size,),
                    source_strides=(_source_stride(source, 0),),
                    destination_strides=(w2.stride(1),)),)
            elif (transformed and 'w4a16_packed' in transforms and not is_padded
                  and hidden_size % 64 == 0 and local % 16 == 0 and actual_local % 16 == 0
                  and first % 16 == 0 and w2.dtype == torch.int32
                  and tuple(w2.shape) == (count, local // 16, (hidden_size // 64) * 128)):
                full_ntiles = hidden_size // 64
                entry['piece_encoding'] = 'w4a16_mma_k16_n64_v1'
                entry['pieces'] = (dict(
                    source_offset=(first // 16) * full_ntiles * 512,
                    destination_offset=index * w2.stride(0) * 4,
                    contiguous_bytes=512,
                    extents=(actual_local // 16, full_ntiles),
                    source_strides=(full_ntiles * 512, 512),
                    destination_strides=(w2.stride(1) * 4, 512)),)
            elif (transformed and 'w4a8_qmma' in transforms and not is_padded
                  and hidden_size % 256 == 0 and local % 128 == 0 and first % 128 == 0
                  and w2.dtype == torch.int32
                  and tuple(w2.shape) == (count, hidden_size // 256,
                                          local // 128, 4, 8, 32, 4)):
                full_ktiles = _source_shape(source)[1] * 2 // 128
                n_tiles = hidden_size // 256
                k_tiles = local // 128
                entry['piece_encoding'] = qmma_piece_encoding
                entry['pieces'] = (dict(
                    source_offset=(first // 128) * 16384,
                    destination_offset=index * w2.stride(0) * 4,
                    contiguous_bytes=16384,
                    extents=(k_tiles, n_tiles),
                    source_strides=(16384, full_ktiles * 16384),
                    destination_strides=(16384, k_tiles * 16384)),)
            w2_sources.append(entry)

    if w13_sources:
        provenance.record_sources(w13, w13_sources, packing=layout,
                                  statistics_domain='tensor',
                                  packing_parameters=w13_parameters)
    if w2_sources:
        provenance.record_sources(w2, w2_sources, packing=layout,
                                  statistics_domain='tensor',
                                  packing_parameters=w2_parameters)

    if scale_compression is not None:
        return
    s13_sources = []
    s2_sources = []
    swizzled = format == 'nvfp4'
    scale_native = (scale_compression is None and swizzled and not is_padded
                    and first % 128 == 0 and local % 128 == 0
                    and (first // group) % 4 == 0 and local_scale_columns % 4 == 0)
    if s13 is not None and w13_stable:
        scale_parts = ((first_name, 0),) if ungated else ((first_name, 0), (second_name, local))
        for index, prefix in enumerate(prefixes):
            for projection, _rows in scale_parts:
                source = sources[f'{prefix}.{projection}.{scale_name}']
                entry = dict(tensor=f'{prefix}.{projection}.{scale_name}',
                             ranges=((first, last), (0, scale_columns)))
                if (scale_native and s13_ok
                        and tuple(s13.shape) == (count, w1_rows, scale_columns)
                        and s13.stride(2) == 1
                        and _source_element_size(source) == 1 and _source_stride(source, 1) == 1):
                    expert13 = index * s13.stride(0)
                    rows = 0 if projection == first_name else local
                    origin = expert13 + rows * s13.stride(1)
                    extents = (local // 128, 4, 32, scale_columns // 4)
                    source_strides = (128 * _source_stride(source, 0), 32 * _source_stride(source, 0),
                                      _source_stride(source, 0), 4)
                    destination_strides = (128 * s13.stride(1), 4, 16, 512)
                    entry['pieces'] = (dict(
                        source_offset=first * _source_stride(source, 0),
                        destination_offset=origin, contiguous_bytes=4,
                        extents=extents, source_strides=source_strides,
                        destination_strides=destination_strides),)
                s13_sources.append(entry)
    if s2 is not None:
        for index, prefix in enumerate(prefixes):
            source = sources[f'{prefix}.{down_name}.{scale_name}']
            entry = dict(tensor=f'{prefix}.{down_name}.{scale_name}',
                         ranges=((0, hidden_size), (first // group, last // group)))
            if (scale_native and s2_ok
                    and tuple(s2.shape) == (count, hidden_size, local_scale_columns)
                    and s2.stride(2) == 1
                    and _source_element_size(source) == 1 and _source_stride(source, 1) == 1):
                extents = (hidden_size // 128, 4, 32, local_scale_columns // 4)
                source_strides = (128 * _source_stride(source, 0), 32 * _source_stride(source, 0),
                                  _source_stride(source, 0), 4)
                destination_strides = (128 * s2.stride(1), 4, 16, 512)
                entry['pieces'] = (dict(
                    source_offset=(first // group) * _source_stride(source, 1),
                    destination_offset=index * s2.stride(0), contiguous_bytes=4,
                    extents=extents, source_strides=source_strides,
                    destination_strides=destination_strides),)
            s2_sources.append(entry)
    scale_domain = 'shard' if 'w4a16_packed' in transforms else 'tensor'
    if s13_sources:
        provenance.record_sources(s13, s13_sources, packing=layout,
                                  statistics_domain=scale_domain,
                                  packing_parameters=s13_parameters)
    if s2_sources:
        provenance.record_sources(s2, s2_sources, packing=layout,
                                  statistics_domain=scale_domain,
                                  packing_parameters=s2_parameters)

def _defer_fp4_expert_provenance(prepared, recorder):
    from ignition.preparation import provenance

    return provenance.defer_finalizer(prepared, recorder)


def record_final_fp4_expert_provenance(prepared):
    """Record retained-owner provenance after preparation binds/normalizes storage."""
    from ignition.preparation import provenance

    provenance.flush_finalizer(prepared)


def record_final_fp4_expert_provenance_all():
    """Flush deferred records during the post-warmup export catalog traversal."""
    from ignition.preparation import provenance

    provenance.flush_finalizers()


def quantize_bf16_linear_as_mxfp8(
    weight,
    *,
    retain_scale_rows: bool = True,
    allocate=persistent_empty,
    rows_per_chunk: int | None = None,
):
    """Convert a BF16 projection to b12x MXFP8 storage during loading.

    When ``rows_per_chunk`` is provided, quantizes in row chunks to bound
    temporary GPU memory for large projections and packs into ``allocate``.
    """
    import torch
    from b12x.gemm.blockscaled import MXFP8LinearWeight, pack_weight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or min(weight.shape) <= 0 or weight.shape[1] % 32):
        raise ValueError("MXFP8 conversion requires a BF16 CUDA matrix with 32-aligned input width")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("MXFP8 conversion requires finite BF16 weights")
    rows, columns = weight.shape
    padded = (columns + 127) // 128 * 128
    if rows_per_chunk is None:
        source = weight if columns == padded else torch.nn.functional.pad(weight, (0, padded - columns))
        packed = MXFP8LinearWeight(
            quantize_mxfp8_rows_torch(source, retain_scale_rows=retain_scale_rows, allocate=allocate),
            columns,
            padded,
            rows,
        )
    else:
        if rows_per_chunk < 1:
            raise ValueError("rows_per_chunk must be positive")
        if rows % 64 != 0 or columns % 128 != 0:
            raise ValueError(
                f"Chunked MXFP8 conversion requires 64-aligned rows and 128-aligned cols, got {(rows, columns)}"
            )
        alloc = torch.empty if allocate is None else allocate
        scale_alloc = alloc if retain_scale_rows else torch.empty
        values = alloc((rows, columns), dtype=torch.float8_e4m3fn, device=weight.device)
        scales = scale_alloc((rows, columns // 32), dtype=torch.uint8, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block = quantize_mxfp8_rows_torch(weight[start:end])
            values[start:end].copy_(block.values)
            scales[start:end].copy_(block.scale_rows.view(torch.uint8).reshape(-1, columns // 32))
        packed = pack_weight(
            values,
            scales,
            recipe="mxfp8",
            allocate=allocate,
            retain_scale_rows=retain_scale_rows,
        )
    for plane in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
        if plane is not None:
            record_numeric_tensor(plane)
    return packed


def quantize_bf16_linear_as_q8_0(weight, *, chunk_rows=8192, allocate=None):
    """Convert a BF16 projection to b12x Q8_0 block storage during loading.

    b12x's ``q8_0`` weight stores GGML blocks of one FP16 scale and 32 INT8
    values per 32 input columns. The installed b12x exposes no BF16 block
    encoder, so this function encodes those blocks and delegates the resident
    packed layout to :func:`b12x.gemm.blockscaled.pack_weight`, which owns the
    retiling and the packed-weight class.

    Each block scale is ``max(abs(block)) / 127`` rounded to FP16, and the
    stored values are rounded against that stored scale, so decoding the block
    reproduces the quantization the GEMM consumes. Blocks whose stored scale is
    zero, including FP16 underflow, carry zero values. The packed weight keeps
    the logical geometry: b12x's Q8_0 storage has no input-width padding.

    ``chunk_rows`` bounds the conversion's FP32 working tensors, which are four
    times the BF16 source. A whole-matrix conversion of Mini's 201,024 x 2,304
    vocabulary head reaches about 6 GiB of FP32 temporaries, and the caching
    allocator keeps the blocks of the released conversion reserved for the rest
    of the load: that reservation measured 11.5 GiB of the 32 GiB card during a
    q8-all export, and ``torch.cuda.empty_cache()`` returned none of it, so the
    raw VMM allocations of the loader could not use it. Every step below is
    elementwise or per-block, so a chunk boundary cannot change a stored scale
    or value.
    """
    import torch
    from b12x.gemm.blockscaled import pack_weight

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or min(weight.shape) <= 0 or weight.shape[1] % 32 or weight.shape[0] % 8):
        raise ValueError("Q8_0 conversion requires a BF16 CUDA matrix with a 32-aligned input width"
                         f" and an 8-aligned output row count, got {tuple(weight.shape)}")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("Q8_0 conversion requires a positive integer chunk_rows")
    rows, columns = weight.shape
    per_row = columns // 32
    blocks = torch.empty((rows, per_row, 34), dtype=torch.uint8, device=weight.device)
    all_source_finite = torch.ones((), dtype=torch.bool, device=weight.device)
    all_scale_finite = torch.ones((), dtype=torch.bool, device=weight.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        count = stop - start
        source = weight[start:stop].float().reshape(count, per_row, 32)
        amax = source.abs().amax(-1)
        # torch.amax propagates both NaN and +Inf, so checking the 32x-smaller amax
        # avoids a full-matrix HBM pass over weight while preserving exact nonfinite detection.
        all_source_finite = all_source_finite & torch.isfinite(amax).all()
        scale = (amax / 127).to(torch.float16)
        all_scale_finite = all_scale_finite & torch.isfinite(scale).all()
        stored = scale.float()
        divisor = torch.where(stored > 0, stored, torch.ones_like(stored))
        scaled = source / divisor[..., None]
        values = (torch.sign(scaled) * torch.floor(scaled.abs() + .5)).clamp(-127, 127)
        values = torch.where(stored[..., None] > 0, values, torch.zeros_like(values))
        blocks[start:stop, ..., :2] = scale.view(torch.uint8).reshape(count, per_row, 2)
        blocks[start:stop, ..., 2:] = values.to(torch.int8).view(torch.uint8)
    source_ok, scale_ok = torch.stack((all_source_finite, all_scale_finite)).tolist()
    if not source_ok:
        raise ValueError("Q8_0 conversion requires finite BF16 weights")
    if not scale_ok:
        raise ValueError("Q8_0 conversion requires block scales representable in FP16")
    return pack_weight(blocks, recipe="q8_0", allocate=persistent_empty if allocate is None else allocate)


def quantize_bf16_linear_as(weight, *, codec):
    """Convert a BF16 projection to the block storage `codec` names."""
    if codec == "mxfp8":
        return quantize_bf16_linear_as_mxfp8(weight)
    if codec == "q8_0":
        return quantize_bf16_linear_as_q8_0(weight)
    raise ValueError(f"unsupported online conversion codec: {codec!r}")


def _read_mode():
    """Checkpoint transport for a rank process that allocates only on its own GPU.

    Without the nvidia-fs driver, cuFile only emulates direct reads through host
    memory, yet still retains a context and bounce buffers on every visible GPU,
    about 0.5 GiB each. With many ranks per host those claims can exhaust a GPU
    before its weights fit. The bounce reader performs the same reads on its own
    device only.
    """
    import os

    return "auto" if os.path.exists("/proc/driver/nvidia-fs") else "bounce"


def _release_unused_contexts(device):
    """Destroy primary contexts that checkpoint reads opened on other visible GPUs.

    GPUDirect Storage reads retain a CUDA context, about 0.5 GiB, on every visible
    device. A rank process allocates only on its own device, so those contexts only
    take memory from its peers' KV pages.
    """
    import ctypes

    import torch

    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return
    for ordinal in range(torch.cuda.device_count()):
        if ordinal == device or torch.cuda.memory_reserved(ordinal):
            continue
        handle, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
        if (driver.cuDeviceGet(ctypes.byref(handle), ordinal) == 0
                and driver.cuDevicePrimaryCtxGetState(handle, ctypes.byref(flags), ctypes.byref(active)) == 0
                and active.value):
            driver.cuDevicePrimaryCtxReset_v2(handle)


_BF16_NVFP4_STAGE_BUDGET_BYTES = 128 << 20
_BF16_NVFP4_MAX_BATCH_EXPERTS = 16


def _bf16_nvfp4_stage_batch_size(
    count: int,
    hidden_size: int,
    local: int,
    padded: int,
) -> int:
    """Choose the number of BF16 experts staged per transfer batch within the staging budget."""
    if count <= 0:
        return 0
    # When local == padded, down transfers directly into the contiguous down buffer;
    # otherwise an extra (hidden_size, local) staging slice avoids strided copies.
    stage_cols = 3 * padded + (local if local < padded else 0)
    per_expert_bytes = 2 * hidden_size * stage_cols
    if per_expert_bytes <= 0:
        return min(count, _BF16_NVFP4_MAX_BATCH_EXPERTS)
    return min(count, _BF16_NVFP4_MAX_BATCH_EXPERTS, max(1, _BF16_NVFP4_STAGE_BUDGET_BYTES // per_expert_bytes))


def _bf16_batch_amax(tensor):
    """Per-expert abs-max without allocating a full-batch ``.abs()`` temporary."""
    import torch

    lo, hi = torch.aminmax(tensor.flatten(1), dim=1)
    return torch.maximum(hi, -lo).float()


class DirectWeightLoader:
    """Own b12x tensor views until direct transfers finish.

    Recipe subclasses select tensors and validate model-specific quantization.
    Source views partition weight rows or columns without materializing CPU weight tensors.
    Compressed scale payloads are gathered and indexed on CUDA one layer at a time.
    File reads use pinned-host staging and initialize only the destination GPU.
    """

    def __init__(
        self, manifest: IndexedCheckpoint, device: torch.device | str,
        *, prefixes: Sequence[str] | None = None,
        progress=None,
        progress_label: str = "Load weights",
    ):
        self.manifest = manifest
        self.device = device
        self.prefixes = None if prefixes is None else tuple(prefixes)
        if self.prefixes is not None and not self.prefixes:
            raise ValueError("prefixes must be nonempty when supplied")
        self.progress, self.progress_label = progress, progress_label
        self._display = None
        self._load_stats = None
        self._session = None
        self._sources = {}
        self._stack = None

    @cached_property
    def quantization(self):
        raw = json.loads((self.manifest.metadata_path / "config.json").read_text())
        return quantized_layers(raw) if raw.get("quantization_config") is not None else {}

    def load_linear(
        self, prefix, *, rows=None, columns=None, padded_rows=None, padded_columns=None, temporary=False
    ):
        """Load one projection using its checkpoint quantization declaration."""
        self._require_open()
        kwargs = {}
        if temporary:
            kwargs["temporary"] = True
        if padded_rows is not None:
            kwargs["padded_rows"] = padded_rows
        if padded_columns is not None:
            kwargs["padded_columns"] = padded_columns
        return self.load_linear_group((prefix,), row_ranges=(rows,), column_range=columns, **kwargs)

    def linear_format(self, prefix):
        """Require quantization metadata for packed weights and plain storage otherwise."""
        import torch

        if prefix in self.quantization:
            entry = self.quantization[prefix]
            algo = entry.get("quant_algo") if isinstance(entry, Mapping) else None
            if algo in ("NRV2", "NRV3"):
                group = entry.get("group_size")
                valid_groups = (16, 32, 64, 128) if algo == "NRV2" else (16, 32, 128)
                if group not in valid_groups or entry.get("weight_scale_encoding") is not None:
                    raise ValueError(f"{prefix}: unsupported {algo} linear quantization {entry!r}")
                return f"{algo.lower()}_g{group}"
            if algo in ("PRQ1", "PRQ2", "PRQ3"):
                group = entry.get("group_size")
                valid_groups = (16, 32, 64, 128, 256) if algo == "PRQ2" else (16, 32, 128)
                if group not in valid_groups or entry.get("weight_scale_encoding") is not None:
                    raise ValueError(f"{prefix}: unsupported {algo} linear quantization {entry!r}")
                return f"{algo.lower()}_g{group}"
            return linear_format(self.quantization, prefix)
        weight = self._sources[f"{prefix}.weight"]
        allowed_plain = (prefix + ".weight", prefix + ".bias", prefix + ".k_scale", prefix + ".v_scale")
        if (weight.dtype not in (torch.bfloat16, torch.float32) or weight.ndim != 2
                or any(name.startswith(prefix + ".") and name not in allowed_plain
                       for name in self._sources)):
            raise ValueError(f"{prefix}: missing quantized_layers declaration for non-plain weight storage")
        return str(weight.dtype).removeprefix("torch.")

    def load_mixed_linear_group(self, prefixes, *, row_ranges=None, column_range=None, temporary=False):
        """Fuse adjacent compatible projections while retaining every output's position."""
        self._require_open()
        prefixes = tuple(prefixes)
        if not prefixes:
            raise ValueError("projection group must be nonempty")
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        groups = []
        for prefix, rows in zip(prefixes, ranges, strict=True):
            fmt = self.linear_format(prefix)
            if groups and groups[-1][0] == fmt and (
                fmt not in ("nvfp4", "tensor_fp8") and not fmt.startswith(("prq1_", "prq2_", "prq3_"))
                or (fmt == "tensor_fp8"
                    and self._tensor_fp8_calibration(prefix) == self._tensor_fp8_calibration(groups[-1][1][0]))
                or (fmt.startswith(("prq1_", "prq2_", "prq3_"))
                    and self._prq_weight_scale_2(prefix) == self._prq_weight_scale_2(groups[-1][1][0]))
            ):
                groups[-1][1].append(prefix)
                groups[-1][2].append(rows)
            else:
                groups.append((fmt, [prefix], [rows]))
        parts = tuple(self.load_linear_group(names, row_ranges=rows, column_range=column_range,
                      **({"temporary": True} if temporary else {}))
                      for _, names, rows in groups)
        if len(parts) == 1:
            return parts[0]
        import torch

        widths = tuple(weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features
                       for weight in parts)
        return GroupedLinearWeights(parts, widths)

    def _nvfp4_calibration(self, prefix):
        import torch

        algorithm = self.quantization[prefix]["quant_algo"]
        names = ("weight_scale_2", "input_scale") if algorithm == "NVFP4" else ("weight_scale_2",)
        values = []
        for name in names:
            scalar = self._sources[f"{prefix}.{name}"]
            if (scalar.dtype != torch.float32 or scalar.numel() != 1
                    or not bool((torch.isfinite(scalar) & (scalar > 0)).all())):
                raise ValueError(f"{prefix}.{name} must be a positive finite FP32 scalar")
            values.append(float(scalar.item()))
        return algorithm, tuple(values)

    def _load_nvfp4_group(
        self,
        prefixes,
        *,
        row_ranges,
        columns=None,
        temporary=False,
        row_alignment=1,
        weight_name="weight",
        global_scale_name="weight_scale_2",
        global_scale_reciprocal=False,
        input_scale_name="input_scale",
        input_scale_reciprocal=True,
    ):
        if type(row_alignment) is not int or row_alignment <= 0:
            raise ValueError("row_alignment must be a positive integer")
        import torch
        from b12x.quantization import swizzle_block_scale
        from b12x.gemm.blockscaled import pack_weight
        from ignition.preparation import provenance

        calibration = self._nvfp4_calibration(prefixes[0])
        if any(self._nvfp4_calibration(prefix) != calibration for prefix in prefixes[1:]):
            raise ValueError("fused NVFP4 projections require identical weight and activation calibration")
        parts, sources = [], []
        for prefix, rows in zip(prefixes, row_ranges, strict=True):
            source = self._sources[f"{prefix}.{weight_name}"]
            scale = self._sources[f"{prefix}.weight_scale"]
            if source.ndim != 2 or source.dtype != torch.uint8:
                raise ValueError(f"{prefix}: NVFP4 {weight_name} must be a packed uint8 matrix")
            n, packed_k = source.shape
            k = packed_k * 2
            if (k % 16 or scale.ndim != 2 or scale.dtype != torch.float8_e4m3fn
                    or scale.shape[0] < n or scale.shape[1] < k // 16):
                raise ValueError(f"{prefix}: NVFP4 block scale geometry or dtype mismatch")
            r0, r1 = _aligned_range(rows, n, 1)
            c0, c1 = _aligned_range(columns, k, 16)
            parts.append((source[r0:r1, c0 // 2:c1 // 2], scale[r0:r1, c0 // 16:c1 // 16]))
            sources.append(dict(tensor=f"{prefix}.{weight_name}", ranges=((r0, r1), (c0 // 2, c1 // 2))))
        logical_k = parts[0][0].shape[1] * 2
        if any(part.shape[1] * 2 != logical_k for part, _ in parts):
            raise ValueError("packed projections must share input width")
        stored_k = (logical_k + 127) // 128 * 128
        total_rows = sum(part.shape[0] for part, _ in parts)
        total_rows = (total_rows + row_alignment - 1) // row_alignment * row_alignment
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        allocate = None if temporary else persistent_empty
        values = zeros((total_rows, stored_k // 2), dtype=torch.uint8, device=self.device)
        scales = torch.zeros((total_rows, stored_k // 16), dtype=torch.float8_e4m3fn, device=self.device)
        offset = 0
        for source, scale in parts:
            end = offset + source.shape[0]
            self._copy(values[offset:end, :logical_k // 2], source)
            self._copy(scales[offset:end, :logical_k // 16], scale)
            offset = end
        scalar = self._sources[f"{prefixes[0]}.{global_scale_name}"]
        if global_scale_reciprocal:
            scalar = scalar.reciprocal()
            if not bool((torch.isfinite(scalar) & (scalar > 0)).all()):
                raise ValueError(f"{prefixes[0]}.{global_scale_name} reciprocal must remain positive and finite")
        gain = empty(scalar.shape, dtype=torch.float32, device=self.device)
        self._copy(gain, scalar)
        activation_scale = None
        if calibration[0] == "NVFP4":
            activation = self._sources[f"{prefixes[0]}.{input_scale_name}"]
            if input_scale_reciprocal:
                activation = activation.reciprocal()
                if not bool(torch.isfinite(activation).all()):
                    raise ValueError(f"{prefixes[0]}.{input_scale_name} reciprocal must remain finite")
            activation_scale = empty(activation.shape, dtype=activation.dtype, device=self.device)
            self._copy(activation_scale, activation)
        self._session.flush()
        weight = pack_weight(values, swizzle_block_scale(scales, allocate=allocate), recipe="nvfp4",
                             global_scale=gain, global_scale_kind="multiplier",
                             activation_global_scale=activation_scale, allocate=allocate)
        provenance.record_sources(values, sources, packing="nvfp4", statistics_domain="tensor",
            concatenation_axis=0 if len(sources) > 1 else None,
            packing_parameters=dict(format="nvfp4", group_size=16))
        return replace(weight, in_features=logical_k)

    def _prq_weight_scale_2(self, prefix):
        import torch

        name = f"{prefix}.weight_scale_2"
        if name not in self._sources:
            return None
        scalar = self._sources[name]
        if (scalar.dtype != torch.float32 or scalar.numel() != 1
                or not bool((torch.isfinite(scalar) & (scalar > 0)).all())):
            raise ValueError(f"{name} must be a positive finite FP32 scalar")
        return float(scalar.item())

    def _load_packed_seed_group(
        self,
        prefixes,
        *,
        recipe,
        nrv_recipe,
        group_size,
        source_dtype,
        seed_cols_per_block,
        k_per_block,
        row_ranges,
        columns=None,
        scale_repeat=1,
        global_scale_prefix=None,
        temporary=False,
    ):
        import torch
        from b12x.gemm.blockscaled import pack_weight

        is_3bit = nrv_recipe == "nrv3"
        col_alignment = max(group_size, 32 if is_3bit else 8)
        parts = []
        logical_k = None
        for prefix, row_range in zip(prefixes, row_ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            scale = self._sources[f"{prefix}.weight_scale"]
            if source.ndim != 2 or source.dtype != source_dtype:
                raise ValueError(f"{prefix}: {recipe.upper()} weight must be a 2D {source_dtype} matrix")
            n, seed_cols = source.shape
            if seed_cols % seed_cols_per_block:
                raise ValueError(
                    f"{prefix}: {recipe.upper()} weight width {seed_cols} must be divisible by {seed_cols_per_block}"
                )
            k = (seed_cols // seed_cols_per_block) * k_per_block
            if (k % group_size or scale.ndim != 2 or scale.dtype != torch.float8_e4m3fn
                    or scale.shape != (n, k // group_size)):
                raise ValueError(f"{prefix}: {recipe.upper()} G{group_size} scale geometry or dtype mismatch")
            r0, r1 = _aligned_range(row_range, n, 8)
            c0, c1 = _aligned_range(columns, k, col_alignment)
            local_k = c1 - c0
            if logical_k is None:
                logical_k = local_k
            elif local_k != logical_k:
                raise ValueError("packed projections must share input width")
            s0 = (c0 // k_per_block) * seed_cols_per_block
            s1 = (c1 // k_per_block) * seed_cols_per_block
            seed_slice = source[r0:r1, s0:s1]
            scale_slice = scale[r0:r1, c0 // group_size : c1 // group_size]
            parts.append((seed_slice, scale_slice))
        total_rows = sum(seed_part.shape[0] for seed_part, _ in parts)
        local_seed_cols = (logical_k // k_per_block) * seed_cols_per_block
        seeds = torch.empty((total_rows, local_seed_cols), dtype=source_dtype, device=self.device)
        scales = torch.empty((total_rows, logical_k // group_size), dtype=torch.float8_e4m3fn, device=self.device)
        offset = 0
        for seed_part, scale_part in parts:
            end = offset + seed_part.shape[0]
            self._copy(seeds[offset:end], seed_part, numeric=False)
            self._copy(scales[offset:end], scale_part, numeric=False)
            offset = end
        ws2 = None
        if global_scale_prefix is not None:
            alloc_ws2 = torch.empty if temporary else persistent_empty
            ws2 = alloc_ws2((1,), dtype=torch.float32, device=self.device)
            self._copy(ws2, self._sources[f"{global_scale_prefix}.weight_scale_2"].reshape(1))
        self._session.flush()
        if scale_repeat > 1:
            scales = scales.repeat_interleave(scale_repeat, dim=1).contiguous()
        target_seed_dtype = torch.int32 if is_3bit else torch.uint16
        seed_words = seeds if source_dtype == target_seed_dtype else seeds.view(target_seed_dtype)
        allocate = None if temporary else persistent_empty
        pack_kwargs = {"global_scale": ws2} if ws2 is not None else {}
        return pack_weight(
            seed_words,
            scales,
            recipe=nrv_recipe,
            group_size=group_size // scale_repeat,
            allocate=allocate,
            **pack_kwargs,
        )

    def _load_prq_group(self, prefixes, *, fmt, row_ranges, columns=None, temporary=False):
        import torch

        recipe, group_text = fmt.split("_g", 1)
        if recipe not in ("prq2", "prq3"):
            raise ValueError(f"{prefixes[0]}: unsupported dense PRQ recipe {recipe!r}")
        group_size = int(group_text)
        ws2_val = self._prq_weight_scale_2(prefixes[0])
        if any(self._prq_weight_scale_2(prefix) != ws2_val for prefix in prefixes[1:]):
            raise ValueError("fused PRQ projections require identical weight_scale_2")
        # Lossless scale-group expansion for drafter PRQ2 G256 -> G128 and G64 -> G32.
        scale_repeat = 2 if (recipe == "prq2" and group_size in (64, 256)) else 1
        is_prq3 = recipe == "prq3"
        return self._load_packed_seed_group(
            prefixes,
            recipe=recipe,
            nrv_recipe="nrv3" if is_prq3 else "nrv2",
            group_size=group_size,
            source_dtype=torch.uint8,
            seed_cols_per_block=3 if is_prq3 else 1,
            k_per_block=8 if is_prq3 else 4,
            row_ranges=row_ranges,
            columns=columns,
            scale_repeat=scale_repeat,
            global_scale_prefix=prefixes[0] if ws2_val is not None else None,
            temporary=temporary,
        )

    def _load_nrv_group(self, prefixes, *, fmt, row_ranges, columns=None, temporary=False):
        import torch

        recipe, group_text = fmt.split("_g", 1)
        group_size = int(group_text)
        is_nrv3 = recipe == "nrv3"
        return self._load_packed_seed_group(
            prefixes,
            recipe=recipe,
            nrv_recipe=recipe,
            group_size=group_size,
            source_dtype=torch.int32 if is_nrv3 else torch.uint16,
            seed_cols_per_block=3 if is_nrv3 else 1,
            k_per_block=32 if is_nrv3 else 8,
            row_ranges=row_ranges,
            columns=columns,
            temporary=temporary,
        )

    def _selected_names(self):
        return {name for name in self.manifest.tensors
                if self.prefixes is None or name.startswith(self.prefixes)}

    def _tensor_fp8_calibration(self, prefix):
        import torch

        bits = []
        for suffix in ("weight_scale", "input_scale"):
            scalar = self._sources[f"{prefix}.{suffix}"]
            if (scalar.dtype != torch.float32 or scalar.numel() != 1
                    or not bool((torch.isfinite(scalar) & (scalar > 0)).all())):
                raise ValueError(f"{prefix}.{suffix} must be a positive finite FP32 scalar")
            bits.append(int(scalar.reshape(()).view(torch.int32).item()))
        return tuple(bits)

    def _load_tensor_fp8_group(self, prefixes, *, row_ranges=None, columns=None, temporary=False, row_alignment=1):
        if type(row_alignment) is not int or row_alignment <= 0:
            raise ValueError("row_alignment must be a positive integer")
        import torch
        from b12x.gemm.blockscaled import pack_weight
        from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight

        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("tensor-FP8 projection group requires matching prefixes and row ranges")
        calibration = self._tensor_fp8_calibration(prefixes[0])
        if any(self._tensor_fp8_calibration(prefix) != calibration for prefix in prefixes[1:]):
            raise ValueError("fused tensor-FP8 projections require bitwise-identical weight and activation scales")
        parts = []
        logical_k = None
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            if source.ndim != 2 or source.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{prefix}: tensor-FP8 weight must be an E4M3 matrix")
            r0, r1 = _aligned_range(row_range, source.shape[0], 1)
            c0, c1 = _aligned_range(columns, source.shape[1], 32)
            if logical_k is None:
                logical_k = c1 - c0
            elif c1 - c0 != logical_k:
                raise ValueError("fused tensor-FP8 projections must share input width")
            parts.append((prefix, source, r0, r1, c0, c1))
        raw_rows = sum(r1 - r0 for _, _, r0, r1, _, _ in parts)
        total_rows = (raw_rows + row_alignment - 1) // row_alignment * row_alignment
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        allocate = None if temporary else persistent_empty
        if logical_k % 128:
            values_alloc = torch.zeros if total_rows > raw_rows else torch.empty
        else:
            values_alloc = zeros if total_rows > raw_rows else empty
        values = values_alloc((total_rows, logical_k), dtype=torch.float8_e4m3fn, device=self.device)
        offset = 0
        provenance_sources = []
        for prefix, source, r0, r1, c0, c1 in parts:
            end = offset + (r1 - r0)
            self._copy(values[offset:end], source[r0:r1, c0:c1])
            provenance_sources.append(dict(tensor=f"{prefix}.weight", ranges=((r0, r1), (c0, c1))))
            offset = end
        scales = []
        for suffix in ("weight_scale", "input_scale"):
            scalar = self._sources[f"{prefixes[0]}.{suffix}"]
            scale = (torch.empty if suffix == "weight_scale" else empty)(
                scalar.shape, dtype=torch.float32, device=self.device)
            self._copy(scale, scalar)
            scales.append(scale)
        self._session.flush()
        # _tensor_fp8_calibration(prefixes[0]) already validated finite positive FP32 scalars on CPU.
        weight_scale, input_scale = (scale.reshape(()) for scale in scales)
        from ignition.preparation import provenance

        provenance.record_sources(
            values,
            provenance_sources,
            packing="tensor_fp8",
            concatenation_axis=0 if len(provenance_sources) > 1 else None,
            statistics_domain="tensor")
        combined_scale = weight_scale * input_scale
        if not temporary:
            combined_scale = persistent_copy(combined_scale)
        packed = pack_weight(values, combined_scale, recipe="tensor_fp8", allocate=allocate)
        return TensorFP8Weight(packed, input_scale)

    @contextmanager
    def _loading_display(self):
        from b12x.loader import CheckpointDisplay

        with phase(self.progress, self.progress_label) as stage, CheckpointDisplay(
            console=stage.console, transient=True,
        ) as display:
            self._display = display
            started = monotonic()
            stats = {}
            yield stats
            display.complete(dict(ranks=1, payload_bytes=stats["payload_bytes"],
                                  physical_bytes=stats["physical_bytes"],
                                  load_seconds=monotonic() - started))

    def __enter__(self):
        import torch
        from b12x.loader import DirectWeightSession

        if self._stack is not None:
            raise RuntimeError("weight loader context is already open")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        stack = ExitStack()
        try:
            if self.progress is not None:
                self._load_stats = stack.enter_context(self._loading_display())
            # Scalar calibration checks do not amortize intra-op thread dispatch.
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            selected = self._selected_names()
            shards = {self.manifest.tensors[name].shard for name in selected}
            from ignition.preparation.checkpoint_source import source_for

            source = source_for(self.manifest.snapshot)
            if source is None:
                self._session = stack.enter_context(DirectWeightSession(device=self.device.index, read_mode="bounce"))
            else:
                from ignition.preparation.remote_weights import RemoteWeightSession

                self._session = stack.enter_context(RemoteWeightSession(source, self.manifest, device=self.device.index))
            if self._display is not None:
                self._display.source(len(shards))

            def paths():
                for shard in sorted(shards):
                    if self._display is not None:
                        self._display.file(shard)
                    yield self.manifest.snapshot / shard
                    if self._display is not None:
                        self._display.advance(self._session.payload_bytes)

            # b12x validates source view mutations through tensor version counters.
            with torch.inference_mode(False):
                self._sources = dict(self._session.weights(
                    paths(),
                    index_path=self.manifest.index_path,
                    skip=lambda name: name not in selected,
                    needs_values=lambda entry: (
                        entry.name.endswith((
                            ".weight_scale_2", ".input_scale", ".weight_global_scale", ".input_global_scale",
                            "_weight_scale_2", "_input_scale", ".prefill_global"))
                        or (entry.name.endswith(".weight_scale") and prod(entry.shape) == 1)
                    ),
                ))
            if self._sources.keys() != selected:
                raise ValueError("direct loader tensor coverage differs from the inspected checkpoint")
            if self._display is not None:
                self._display.phase("execute")
            self._stack = stack
            return self
        except BaseException:
            stack.__exit__(*sys.exc_info())
            self._session = None
            self._display = self._load_stats = None
            self._sources.clear()
            raise

    def __exit__(self, *exc):
        try:
            if exc[0] is None and self._display is not None:
                try:
                    self._load_stats.update(self._session.stats())
                except BaseException:
                    self._stack.__exit__(*sys.exc_info())
                    raise
            return self._stack.__exit__(*exc)
        finally:
            self._stack = None
            self._session = None
            self._display = self._load_stats = None
            self._sources.clear()

    def _require_open(self):
        if self._session is None:
            raise RuntimeError(f"weight loading requires an open {type(self).__name__} context")

    def _copy(self, destination, source, *, numeric=True):
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        if not self._session(destination, source):
            raise RuntimeError("b12x rejected the direct weight transfer")
        if numeric:
            record_numeric_tensor(destination)
        if self._display is not None:
            self._display.update(self._session.payload_bytes)

    def load_tensor(self, name: str, *, dtype: torch.dtype | None = None, extent=None, temporary=False) -> torch.Tensor:
        """Transfer a selected resident weight or declared scalar to the GPU."""
        target = self._queue_tensor(name, dtype=dtype, extent=extent, temporary=temporary)
        self._session.flush()
        return target

    def load_tensors(self, names: Sequence[str], *, extents=None, temporary=False) -> tuple[torch.Tensor, ...]:
        """Transfer independent weights together, returning ready GPU tensors."""
        self._require_open()
        if extents is None:
            extents = (None,) * len(names)
        targets = tuple(self._queue_tensor(name, extent=extent, temporary=temporary)
                        for name, extent in zip(names, extents, strict=True))
        self._session.flush()
        return targets

    def load_padded_tensor(self, name: str, *, rows: tuple[int, int], temporary=False) -> torch.Tensor:
        """Load checkpoint rows unchanged and zero any partition tail beyond the source."""
        import torch

        self._require_open()
        source = self._sources[name]
        first, last = _aligned_range(rows, max(source.shape[0], rows[1]), 1)
        zeros = torch.zeros if temporary else persistent_zeros
        target = zeros((last - first, *source.shape[1:]), dtype=source.dtype, device=self.device)
        count = max(0, min(last, source.shape[0]) - first)
        if count:
            self._copy(target[:count], source[first:first + count])
        self._session.flush()
        return target

    def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        import torch

        self._require_open()
        source = self._sources[name]
        if extent is not None:
            source = source[extent]
        empty = torch.empty if temporary else persistent_empty
        target = empty(source.shape, dtype=source.dtype if dtype is None else dtype, device=self.device)
        self._copy(target, source)
        from ignition.preparation import provenance

        provenance.record(
            target, tensor_name=name,
            ranges=provenance.ranges_of(extent, self._sources[name].shape),
            packing=str(target.dtype).removeprefix("torch."))
        return target

    def load_linear_group(
        self, prefixes, *, row_ranges=None, column_range=None, scale_name="weight_scale",
        row_alignment: int = 1, padded_rows: int | None = None, padded_columns: int | None = None,
        temporary=False,
    ):
        """Pack compatible projection rows without changing their quantization."""
        self._require_open()
        prefixes = tuple(prefixes)
        formats = tuple(self.linear_format(prefix) for prefix in prefixes)
        if not formats or len(set(formats)) != 1:
            raise ValueError("fused projections must use the same quantization format")
        if (all(prefix in self.quantization for prefix in prefixes)
                and not formats[0].startswith(("nrv2_", "nrv3_", "prq1_", "prq2_", "prq3_"))):
            projection_group_format(self.quantization, prefixes)
        if type(row_alignment) is not int or row_alignment <= 0:
            raise ValueError("row_alignment must be a positive integer")
        fmt = formats[0]
        if row_alignment != 1 and fmt not in ("mxfp8", "mxfp4", "nvfp4", "tensor_fp8"):
            raise ValueError("row_alignment is only supported for MXFP8, MXFP4, NVFP4, and tensor-FP8 linear groups")
        if padded_rows is not None and (type(padded_rows) is not int or padded_rows <= 0):
            raise ValueError("padded_rows must be a positive integer")
        if padded_columns is not None and (type(padded_columns) is not int or padded_columns <= 0):
            raise ValueError("padded_columns must be a positive integer")
        if (padded_rows is not None or padded_columns is not None) and fmt not in ("bfloat16", "float32"):
            raise ValueError(
                f"padded_rows/padded_columns is only supported for bfloat16 and float32 linear groups, got {fmt!r}"
            )
        import torch
        from b12x.gemm.blockscaled import pack_weight
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        allocate = None if temporary else persistent_empty
        if row_ranges is None:
            row_ranges = (None,) * len(prefixes)
        if fmt in ("bfloat16", "float32", "block_fp8"):
            from hyperflare_recipes.components.block_fp8 import BlockFP8Weight

            sources, scale_sources, provenance_sources = [], [], []
            dtype = torch.float8_e4m3fn if fmt == "block_fp8" else getattr(torch, fmt)
            alignment = 128 if fmt == "block_fp8" else 1
            for prefix, rows in zip(prefixes, row_ranges, strict=True):
                source = self._sources[prefix + ".weight"]
                if source.ndim != 2 or source.dtype != dtype:
                    raise ValueError(f"{prefix}: weight dtype disagrees with {fmt} storage")
                n, k = source.shape
                r0, r1 = _aligned_range(rows, n, alignment)
                c0, c1 = _aligned_range(column_range, k, alignment)
                sources.append(source[r0:r1, c0:c1])
                provenance_sources.append(dict(tensor=prefix + ".weight", ranges=((r0, r1), (c0, c1))))
                if fmt == "block_fp8":
                    scale = self._sources[prefix + ".weight_scale"]
                    if scale.dtype != torch.float32 or scale.shape not in (
                            (n // 128, k // 128), (n // 128, 1, k // 128, 1)):
                        raise ValueError(f"{prefix}: expected FP32 scales for 128-by-128 weight blocks")
                    extent = ((slice(r0 // 128, r1 // 128), slice(c0 // 128, c1 // 128))
                              if scale.ndim == 2 else
                              (slice(r0 // 128, r1 // 128), slice(None), slice(c0 // 128, c1 // 128), slice(None)))
                    scale_sources.append(scale[extent])
            if any(source.shape[1] != sources[0].shape[1] for source in sources):
                raise ValueError("packed projections must share input width")
            actual_columns = sources[0].shape[1]
            if padded_rows is not None or padded_columns is not None:
                if padded_rows is not None and any(source.shape[0] > padded_rows for source in sources):
                    raise ValueError(f"padded_rows ({padded_rows}) smaller than projection slice")
                if padded_columns is not None and actual_columns > padded_columns:
                    raise ValueError(f"padded_columns ({padded_columns}) smaller than column slice ({actual_columns})")
                out_columns = actual_columns if padded_columns is None else int(padded_columns)
                row_strides = [
                    source.shape[0] if padded_rows is None else int(padded_rows)
                    for source in sources
                ]
                out_rows = sum(row_strides)
                values = zeros((out_rows, out_columns), dtype=dtype, device=self.device)
                offset = 0
                if out_columns > actual_columns:
                    from ignition.preparation.tensor_metadata import record_numeric_tensor

                    stages = []
                    for source, stride in zip(sources, row_strides, strict=True):
                        stage = torch.empty(source.shape, dtype=dtype, device=self.device)
                        self._copy(stage, source, numeric=False)
                        stages.append((offset, source.shape[0], stage))
                        offset += stride
                    self._session.flush()
                    for start_row, row_count, stage in stages:
                        values[start_row:start_row + row_count, :actual_columns].copy_(stage)
                    del stages
                    record_numeric_tensor(values)
                else:
                    for source, stride in zip(sources, row_strides, strict=True):
                        self._copy(values[offset:offset + source.shape[0]], source)
                        offset += stride
                    self._session.flush()
                return values
            rows, columns = sum(source.shape[0] for source in sources), actual_columns
            values = empty((rows, columns), dtype=dtype, device=self.device)
            scales = (empty((rows // 128, columns // 128), dtype=torch.float32, device=self.device)
                      if scale_sources else None)
            offset = 0
            for index, source in enumerate(sources):
                stop = offset + source.shape[0]
                self._copy(values[offset:stop], source)
                if scales is not None:
                    scale = scale_sources[index]
                    destination = scales[offset // 128:stop // 128]
                    self._copy(destination.view(scale.shape), scale)
                offset = stop
            self._session.flush()
            from ignition.preparation import provenance

            provenance.record_sources(values, provenance_sources,
                packing=fmt if len(sources) > 1 else str(dtype).removeprefix("torch."),
                concatenation_axis=0 if len(sources) > 1 else None, statistics_domain="tensor")
            return values if scales is None else BlockFP8Weight(values, scales)
        if fmt == "tensor_fp8":
            return self._load_tensor_fp8_group(
                prefixes,
                row_ranges=tuple(row_ranges),
                columns=column_range,
                temporary=temporary,
                row_alignment=row_alignment,
            )
        if fmt == "nvfp4":
            return self._load_nvfp4_group(
                prefixes,
                row_ranges=row_ranges,
                columns=column_range,
                temporary=temporary,
                row_alignment=row_alignment,
            )
        if fmt.startswith(("nrv2_", "nrv3_")):
            return self._load_nrv_group(prefixes, fmt=fmt, row_ranges=row_ranges, columns=column_range,
                                        temporary=temporary)
        if fmt.startswith(("prq1_", "prq2_", "prq3_")):
            return self._load_prq_group(prefixes, fmt=fmt, row_ranges=row_ranges, columns=column_range,
                                        temporary=temporary)
        if fmt in ("iq2_xxs", "q8_0"):
            from b12x.quantization import block_codec

            codec = block_codec(fmt)
            sources = []
            for prefix, row_range in zip(prefixes, row_ranges, strict=True):
                source = self._sources[f"{prefix}.weight"]
                if (source.ndim != 3 or source.dtype != torch.uint8
                        or source.shape[2] != codec.block_bytes):
                    raise ValueError(f"{prefix}: invalid {fmt} block payload")
                r0, r1 = _aligned_range(row_range, source.shape[0], 8)
                c0, c1 = _aligned_range(column_range, source.shape[1] * codec.block_weights, codec.block_weights)
                sources.append(source[r0:r1, c0 // codec.block_weights:c1 // codec.block_weights])
            columns = sources[0].shape[1]
            if any(source.shape[1] != columns for source in sources):
                raise ValueError("packed projections must share input width")
            values = torch.empty((sum(s.shape[0] for s in sources), columns, codec.block_bytes),
                                 dtype=torch.uint8, device=self.device)
            offset = 0
            for source in sources:
                self._copy(values[offset:offset + source.shape[0]], source)
                offset += source.shape[0]
            self._session.flush()
            return pack_weight(values, recipe=fmt, allocate=allocate)
        fp4 = fmt == "mxfp4"
        pack = 2 if fp4 else 1
        dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
        weights, block_scales = [], []
        for prefix, row_range in zip(prefixes, row_ranges, strict=True):
            weight = self._sources[f"{prefix}.weight"]
            scale = self._sources[f"{prefix}.{scale_name}"]
            if weight.ndim != 2 or weight.dtype != dtype:
                raise ValueError(f"{prefix}: {fmt.upper()} weight must be a {dtype} matrix")
            rows, stored_columns = weight.shape
            columns = stored_columns * pack
            r0, r1 = _aligned_range(row_range, rows, 1)
            c0, c1 = _aligned_range(column_range, columns, 32)
            if (scale.ndim != 2 or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                    or scale.shape[0] < rows or scale.shape[1] < columns // 32):
                raise ValueError(f"{prefix}: {fmt.upper()} block scale geometry mismatch")
            weights.append(weight[r0:r1, c0 // pack:c1 // pack])
            block_scales.append(scale[r0:r1, c0 // 32:c1 // 32].view(torch.uint8))
        columns = weights[0].shape[1] * pack
        if any(weight.shape[1] * pack != columns for weight in weights):
            raise ValueError("packed projections must share input width")
        rows = sum(weight.shape[0] for weight in weights)
        padded_rows = (rows + row_alignment - 1) // row_alignment * row_alignment
        stored_columns = (columns + 255) // 256 * 256 if fp4 else columns
        values = (torch.zeros if not fp4 and stored_columns % 128 else zeros)(
            (padded_rows, stored_columns // pack), dtype=dtype, device=self.device)
        scales = (torch.empty if fp4 or stored_columns % 128 else empty)(
            (padded_rows, stored_columns // 32), dtype=torch.uint8, device=self.device).fill_(127)
        offset = 0
        for weight, scale in zip(weights, block_scales, strict=True):
            end = offset + weight.shape[0]
            self._copy(values[offset:end, :columns // pack], weight)
            self._copy(scales[offset:end, :columns // 32], scale)
            offset = end
        self._session.flush()
        if fp4:
            from b12x.quantization import swizzle_block_scale

            return replace(pack_weight(values, swizzle_block_scale(scales, allocate=allocate), recipe="mxfp4", allocate=allocate),
                           in_features=columns)
        return pack_weight(values, scales, recipe="mxfp8", allocate=allocate)

    def load_block_quant_experts(self, prefixes, *, hidden_size, intermediate_size,
                                 intermediate_range=None, projection_names=("up_proj", "down_proj"),
                                 activation="relu2"):
        """Retile ungated GGML expert blocks without expanding or requantizing weights."""
        import torch
        from b12x.quantization import block_codec
        from b12x.moe import fused_moe as moe
        from ignition.preparation.quantization import expert_format

        self._require_open()
        prefixes = tuple(prefixes)
        if not prefixes or activation != "relu2":
            raise ValueError("block-quantized expert loading requires nonempty ungated ReLU-squared experts")
        up, down = projection_names
        formats = {expert_format(self.quantization, f"{p}.{n}")
                   for p in prefixes for n in projection_names}
        if len(formats) != 1:
            raise ValueError("expert projections must share their block encoding")
        fmt, mode = formats.pop()
        if fmt not in ("iq2_xxs", "q8_0"):
            raise ValueError("expected IQ2_XXS or Q8_0 experts")
        codec = block_codec(fmt)
        first, last = _aligned_range(intermediate_range, intermediate_size, codec.block_weights)
        local = last - first
        if hidden_size % codec.block_weights:
            raise ValueError("expert hidden width must contain complete quantization blocks")
        w1 = torch.empty((len(prefixes), local, hidden_size // codec.block_weights, codec.block_bytes),
                         dtype=torch.uint8, device=self.device)
        w2 = torch.empty((len(prefixes), hidden_size, local // codec.block_weights, codec.block_bytes),
                         dtype=torch.uint8, device=self.device)
        for index, prefix in enumerate(prefixes):
            for projection, target, rows, columns in (
                    (up, w1[index], intermediate_size, hidden_size),
                    (down, w2[index], hidden_size, intermediate_size)):
                source = self._sources[f"{prefix}.{projection}.weight"]
                if source.dtype != torch.uint8 or source.shape != (rows, columns // codec.block_weights, codec.block_bytes):
                    raise ValueError(f"{prefix}.{projection}: invalid {fmt} expert geometry")
                source = source[:, first // codec.block_weights:last // codec.block_weights] if projection == down else source[first:last]
                self._copy(target, source)
        self._session.flush()
        plan = moe.plan_weights(source=moe.PackedSource(format=fmt),
            activation=moe.ActivationSpec(mode=mode, nonlinearity=activation, io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=len(prefixes), hidden_size=hidden_size, intermediate_size=local))
        prepared = prepare_experts_weights(plan=plan, weights=moe.BlockQuantWeights(w1, w2, codec=fmt), allocate=persistent_empty)
        _record_iq2_expert_provenance(prepared, prefixes=prefixes, sources=self._sources,
            projection_names=projection_names, weight_name='weight', first=first, last=last,
            hidden_size=hidden_size, local=local, codec=fmt)
        return prepared

    def load_bf16_experts_as_nvfp4(
        self, prefix, *, num_experts, hidden_size, intermediate_size,
        intermediate_range=None, swiglu_limit=None, swiglu_clamp_after_silu=False,
        scale_compression=None, scale_scratch=None, expert_ids=None,
    ):
        """Quantize stacked BF16 expert shards once for NVFP4 W4A16 execution.

        Supports both separate ``{up,gate,down}_proj.weight`` and fused
        ``gate_up_proj`` (``[E, 2*I, H]`` with ``[gate, up]``) + ``down_proj``
        (``[E, H, I]``) layouts. Gate and up share one global scale per expert
        shard; down has its own. Staging batches experts within a 128 MiB
        budget to amortize direct-transfer flushes and host finiteness checks.
        Zero intermediate channels align packed W4A16 tiles without changing the
        live channels or their TP partition. CSF compression requires two
        caller-owned scale expansion buffers.
        """
        import torch
        from b12x.moe import fused_moe as moe
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        self._require_open()
        ids = tuple(range(num_experts)) if expert_ids is None else tuple(expert_ids)
        count = len(ids)
        fused_gu_name = f"{prefix}.gate_up_proj"
        fused_down_name = f"{prefix}.down_proj"
        fused = fused_gu_name in self._sources and fused_down_name in self._sources
        sources = {}
        if fused:
            gu = self._sources[fused_gu_name]
            dn = self._sources[fused_down_name]
            if gu.dtype != torch.bfloat16 or gu.shape != (num_experts, 2 * intermediate_size, hidden_size):
                raise ValueError(f"{fused_gu_name}: storage disagrees with fused BF16 expert geometry")
            if dn.dtype != torch.bfloat16 or dn.shape != (num_experts, hidden_size, intermediate_size):
                raise ValueError(f"{fused_down_name}: storage disagrees with fused BF16 expert geometry")
            sources["gate_up"] = gu
            sources["down"] = dn
        else:
            for projection in ("up", "gate", "down"):
                name = f"{prefix}.{projection}_proj.weight"
                source = self._sources[name]
                shape = ((num_experts, hidden_size, intermediate_size) if projection == "down"
                         else (num_experts, intermediate_size, hidden_size))
                if source.dtype != torch.bfloat16 or source.shape != shape:
                    raise ValueError(f"{name}: storage disagrees with BF16 expert geometry")
                sources[projection] = source
        if hidden_size % 128:
            raise ValueError("NVFP4 W4A16 experts require hidden size divisible by 128")
        first, last = _aligned_range(intermediate_range, intermediate_size, 16)
        local = last - first
        padded = (local + 127) // 128 * 128
        # BF16 experts quantized here are a numerical repack: they stay
        # unprovenanced rather than claiming checkpoint equivalence.
        plan = moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16,
                swiglu_limit=swiglu_limit, swiglu_clamp_after_silu=swiglu_clamp_after_silu),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size,
                                     intermediate_size=padded),
            constraints=moe.WeightPlanConstraints(scale_compression=scale_compression))
        w13 = persistent_empty((count, 2 * padded, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = persistent_empty((count, hidden_size, padded // 2), dtype=torch.uint8, device=self.device)
        scale_empty = persistent_empty if scale_compression is None and plan.prepared_format.packing.value == "source_native" else torch.empty
        s13 = scale_empty((count, 2 * padded, hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        s2 = scale_empty((count, hidden_size, padded // 16), dtype=torch.float8_e4m3fn, device=self.device)
        g13, g2 = (scale_empty((count,), dtype=torch.float32, device=self.device) for _ in range(2))
        def _copy_expert(b: int, expert_idx: int, up_gate, down, down_stage) -> None:
            expert = ids[expert_idx]
            if fused:
                # Fused gate_up_proj stores [gate, up]; w13_layout="w13" expects [up, gate].
                self._copy(up_gate[b, :local], sources["gate_up"][expert, intermediate_size + first:intermediate_size + last])
                self._copy(up_gate[b, padded:padded + local], sources["gate_up"][expert, first:last])
            else:
                self._copy(up_gate[b, :local], sources["up"][expert, first:last])
                self._copy(up_gate[b, padded:padded + local], sources["gate"][expert, first:last])
            self._copy(
                down[b] if down_stage is None else down_stage[b],
                sources["down"][expert, :, first:last],
            )

        self._stage_and_quantize_bf16_experts_as_nvfp4(
            count=count,
            hidden_size=hidden_size,
            local=local,
            padded=padded,
            w13=w13,
            w2=w2,
            s13=s13,
            s2=s2,
            g13=g13,
            g2=g2,
            copy_expert=_copy_expert,
            is_sf_swizzled_layout=True,
            nonfinite_error=lambda bad_index: f"{prefix}: expert {ids[bad_index]} contains nonfinite BF16 weights",
        )
        for tensor in (w13, w2, s13, s2, g13, g2):
            record_numeric_tensor(tensor)
        return prepare_experts_weights(plan=plan, weights=moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=g13, w2_global_scales=g2), scale_scratch=scale_scratch, allocate=persistent_empty)

    def _stage_and_quantize_bf16_experts_as_nvfp4(
        self,
        *,
        count: int,
        hidden_size: int,
        local: int,
        padded: int,
        w13,
        w2,
        s13,
        s2,
        g13,
        g2,
        copy_expert,
        is_sf_swizzled_layout: bool,
        nonfinite_error,
    ) -> None:
        """Stage BF16 experts in bounded batches and quantize directly into NVFP4 buffers."""
        import torch
        from flashinfer import fp4_quantize

        batch_size = _bf16_nvfp4_stage_batch_size(count, hidden_size, local, padded)
        if batch_size <= 0:
            return
        up_gate = torch.empty((batch_size, 2 * padded, hidden_size), dtype=torch.bfloat16, device=self.device)
        down = torch.empty((batch_size, hidden_size, padded), dtype=torch.bfloat16, device=self.device)
        if local < padded:
            up_gate[:, local:padded].zero_()
            up_gate[:, padded + local:].zero_()
            down[:, :, local:].zero_()
            down_stage = torch.empty((batch_size, hidden_size, local), dtype=torch.bfloat16, device=self.device)
        else:
            down_stage = None
        amaxes = torch.empty((count, 2), dtype=torch.float32, device=self.device)
        tiny = torch.finfo(torch.float32).tiny
        stream = torch.cuda.current_stream(self.device)
        stream.synchronize()
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            n = end - start
            for b in range(n):
                copy_expert(b, start + b, up_gate, down, down_stage)
            self._session.flush()
            if down_stage is not None:
                down[:n, :, :local].copy_(down_stage[:n])
            # Per-expert gain uses the local TP shard's amax because each rank transfers
            # only its intermediate slice; multi-TP exports treat these experts as Opaque.
            amax13 = _bf16_batch_amax(up_gate[:n])
            amax2 = _bf16_batch_amax(down[:n])
            amaxes[start:end, 0].copy_(amax13)
            amaxes[start:end, 1].copy_(amax2)
            gain13 = torch.where(amax13 > 0, (amax13 / (448 * 6)).clamp_min(tiny), 1.)
            gain2 = torch.where(amax2 > 0, (amax2 / (448 * 6)).clamp_min(tiny), 1.)
            inv13 = gain13.reciprocal()
            inv2 = gain2.reciprocal()
            g13[start:end].copy_(gain13)
            g2[start:end].copy_(gain2)
            for b in range(n):
                out_index = start + b
                packed, blocks = fp4_quantize(
                    up_gate[b],
                    inv13[b:b + 1],
                    sf_vec_size=16,
                    sf_use_ue8m0=False,
                    is_sf_swizzled_layout=is_sf_swizzled_layout,
                    nvfp4_4over6=None,
                )
                w13[out_index].copy_(packed)
                s13[out_index].copy_(blocks.view(torch.float8_e4m3fn))
                packed, blocks = fp4_quantize(
                    down[b],
                    inv2[b:b + 1],
                    sf_vec_size=16,
                    sf_use_ue8m0=False,
                    is_sf_swizzled_layout=is_sf_swizzled_layout,
                    nvfp4_4over6=None,
                )
                w2[out_index].copy_(packed)
                s2[out_index].copy_(blocks.view(torch.float8_e4m3fn))
            # Direct transfers may use another stream; finish quantization before reusing staging.
            if end < count:
                stream.synchronize()
        if not bool(torch.isfinite(amaxes).all()):
            bad_index = int((~torch.isfinite(amaxes).all(dim=1)).nonzero(as_tuple=False)[0].item())
            raise ValueError(nonfinite_error(bad_index))

    def load_mxfp8_experts(self, prefixes, *, hidden_size, intermediate_size,
                           intermediate_range=None, swiglu_limit=None,
                           activation="silu",
                           projection_names=("up_proj", "gate_proj", "down_proj"),
                           scale_name="weight_scale", weight_name="weight"):
        """Prepare E4M3 experts with their checkpoint E8M0 block scales."""
        import torch
        from b12x.moe import fused_moe as moe
        from .sm103 import is_sm103

        self._require_open()
        if is_sm103(self.device):
            raise ValueError("MXFP8 experts require SM120/121")
        prefixes = tuple(prefixes)
        ungated = activation == "relu2"
        if ungated:
            if len(projection_names) != 2:
                raise ValueError("ungated ReLU-squared MXFP8 experts require two projection names (up, down)")
            up_name, down_name = projection_names
            gate_name = None
        else:
            if len(projection_names) != 3:
                raise ValueError("gated MXFP8 experts require three projection names (up, gate, down)")
            up_name, gate_name, down_name = projection_names
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        local, count = last - first, len(prefixes)
        w1_rows = local if ungated else 2 * local
        # No provenance is recorded: _record_fp4_expert_owner_provenance maps unchanged FP4 owners, and
        # b12x swizzles the scale grids copied here, so these experts stay unprovenanced rather than
        # claim a byte mapping that the retained owners do not have.
        plan = moe.plan_weights(source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity=activation, io_dtype=torch.bfloat16,
                                          swiglu_limit=swiglu_limit),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local))
        w13 = persistent_empty((count, w1_rows, hidden_size), dtype=torch.float8_e4m3fn, device=self.device)
        w2 = persistent_empty((count, hidden_size, local), dtype=torch.float8_e4m3fn, device=self.device)
        s13 = torch.empty((count, w1_rows, hidden_size // 32), dtype=torch.uint8, device=self.device)
        s2 = torch.empty((count, hidden_size, local // 32), dtype=torch.uint8, device=self.device)
        for index, prefix in enumerate(prefixes):
            part_targets = (
                ((up_name, w13[index], s13[index]),
                 (down_name, w2[index], s2[index]))
                if ungated else
                ((up_name, w13[index, :local], s13[index, :local]),
                 (gate_name, w13[index, local:], s13[index, local:]),
                 (down_name, w2[index], s2[index]))
            )
            for projection, values, scales in part_targets:
                source = self._sources[f"{prefix}.{projection}.{weight_name}"]
                scale = self._sources[f"{prefix}.{projection}.{scale_name}"]
                is_down = projection == down_name
                rows, columns = ((hidden_size, intermediate_size) if is_down
                                 else (intermediate_size, hidden_size))
                if source.dtype != torch.float8_e4m3fn or source.shape != (rows, columns):
                    raise ValueError(f"{prefix}.{projection}: MXFP8 weight geometry or dtype mismatch")
                if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu) or scale.shape != (rows, columns // 32):
                    raise ValueError(f"{prefix}.{projection}: MXFP8 block scale geometry or dtype mismatch")
                self._copy(values, source[:, first:last] if is_down else source[first:last])
                scale = scale.view(torch.uint8)
                self._copy(scales, scale[:, first // 32:last // 32] if is_down else scale[first:last])
        self._session.flush()
        ones = persistent_copy(torch.ones(count, dtype=torch.float32, device=self.device))
        return prepare_experts_weights(plan=plan, weights=moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=ones, w2_global_scales=ones), allocate=persistent_empty)

    @cached_property
    def exl3_manifest(self):
        from b12x.moe.checkpoints.exl3 import read_exl3_manifest

        return read_exl3_manifest(self.manifest.snapshot)

    def load_exl3_experts(self, layer_index, *, num_experts, hidden_size, intermediate_size,
                          intermediate_range=None, activation="silu"):
        """Prepare an EXL3 extent in persistent storage and return its experts and Trellis side tables."""
        import torch
        from b12x.quantization import lut_e4m3_direct_table
        from b12x.moe import fused_moe as moe
        from b12x.moe.checkpoints.exl3 import read_exl3_layer, trellis_from_exl3
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        self._require_open()
        manifest = self.exl3_manifest
        geometry = manifest.geometry
        if (geometry.num_experts, geometry.hidden_size, geometry.intermediate_size) != (
                num_experts, hidden_size, intermediate_size):
            raise ValueError("EXL3 expert geometry differs from the model configuration")
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        manifest.validate_extent(first // 32, (last - first) // 32)
        with phase(self.progress, f"Load EXL3 expert layer {layer_index}"):
            layer = read_exl3_layer(self.manifest.snapshot, manifest, layer_index,
                first_slot=first // 32, slot_count=(last - first) // 32)
            source, weights = trellis_from_exl3(layer)
            self._session.flush()
            plan = moe.plan_weights(source=source,
                activation=moe.ActivationSpec(mode="a16", nonlinearity=activation,
                    io_dtype=torch.bfloat16, rotation_dtype=torch.float16),
                geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden_size,
                    intermediate_size=last - first))
            prepared = prepare_experts_weights(plan=plan, weights=weights, device=self.device,
                allocate=persistent_empty)
            direct_lut = lut_e4m3_direct_table(self.device, allocate=persistent_empty)
            record_numeric_tensor(direct_lut)
        representation = prepared.representation
        if representation is None or representation.value.trellis is None:
            raise ValueError("EXL3 preparation did not retain its Trellis scale tables")
        return prepared, representation.value.trellis

    def load_fp4_experts(self, prefixes, *, hidden_size, intermediate_size, format, activation_mode,
                         intermediate_range=None, padded_intermediate_size=None, scale_vectors=None, swiglu_limit=None,
                         swiglu_clamp_after_silu=False,
                         scale_compression=None, scale_scratch=None,
                         projection_names=("up_proj", "gate_proj", "down_proj"), scale_name="weight_scale",
                         weight_name="weight", activation="silu", w13_layout="w13", shared_columns=None,
                         global_scale_name="weight_scale_2", global_scale_kind="multiplier",
                         input_scale_name=None, activation_outer_scale="expert",
                         swiglu_alpha=None, swiglu_beta=None, a4_prefill=None, a16_max_tokens=0,
                         weight_pack: str | None = None):
        """Prepare NVFP4 or MXFP4 experts, optionally compressing their block scales.

        The first two projection names fill the first and second w13 halves in that
        order; ``w13_layout`` declares which halves hold up and gate. CSF compression
        requires two caller-owned expansion buffers. Serial routed layers may share
        those buffers; overlapping calls must not. With ``shared_columns``, each
        expert's down projection, whose intermediate columns partition across ranks,
        is read once per host (``SharedColumnReads``).
        ``a16_max_tokens`` retains an A16 execution view of the same NVFP4
        weights and selects it by default up to the inclusive token cutoff.
        """
        import torch
        from b12x.moe import fused_moe as moe
        from b12x.quantization import swizzle_block_scale
        from .sm103 import is_sm103
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        self._require_open()
        resolved_weight_pack = None if weight_pack is None else normalize_w4a8_weight_pack(weight_pack)
        prefixes = tuple(prefixes)
        sm103 = is_sm103(self.device)
        if sm103 and resolved_weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
            raise ValueError("SM103 FP4 experts do not support W4A8 canonical_presplit weight packing")
        if type(a16_max_tokens) is not int or a16_max_tokens < 0:
            raise ValueError("a16_max_tokens must be a nonnegative integer")
        if a16_max_tokens and sm103:
            raise ValueError("dual A4/A16 experts require SM120/121")
        if a4_prefill and (sm103 or format != "nvfp4" or activation_mode != "a16"
                           or activation != "silu" or activation_outer_scale != "expert"):
            raise ValueError("calibrated A4 prefill requires SM120/121 packed NVFP4 A16 SiLU experts")
        if global_scale_kind not in ("multiplier", "reciprocal"):
            raise ValueError("expert global scale kind must be multiplier or reciprocal")
        if activation_outer_scale not in ("expert", "token"):
            raise ValueError("expert activation outer scale must be expert or token")
        if activation_outer_scale == "token" and (format != "nvfp4" or activation_mode != "a4" or sm103):
            raise ValueError("per-token activation outer scales require SM120 NVFP4 A4 experts")
        if sm103 and (scale_compression is not None or scale_scratch is not None):
            raise ValueError("SM103 FP4 experts do not support load-time scale compression")
        ungated = activation == "relu2"
        if ungated:
            if len(projection_names) != 2:
                raise ValueError("ungated ReLU-squared FP4 experts require two projection names (up, down)")
            up_name, down_name = projection_names
            gate_name = None
        else:
            up_name, gate_name, down_name = projection_names
        if format not in ("nvfp4", "mxfp4"):
            raise ValueError("ordinary FP4 experts require NVFP4 or MXFP4")
        group = 16 if format == "nvfp4" else 32
        scale_dtype = torch.float8_e4m3fn if format == "nvfp4" else torch.uint8
        first, last = _aligned_range(intermediate_range, intermediate_size, group)
        local, count = last - first, len(prefixes)
        if padded_intermediate_size is not None:
            if type(padded_intermediate_size) is not int:
                raise ValueError(f"padded_intermediate_size must be an integer, got {padded_intermediate_size!r}")
            padded_local = padded_intermediate_size
            if padded_local < local or padded_local % 32:
                raise ValueError(
                    f"padded_intermediate_size ({padded_local}) must be 32-aligned and >= {local}"
                )
        else:
            # Pad ungated NVFP4 ReLU-squared intermediate widths to 128-channel MMA tiles.
            # Because ReLU^2(0) == 0 and 16-element NVFP4 scale blocks do not cross the
            # 16-aligned live boundary, zero-filled tail rows and columns preserve exact outputs.
            padded_local = ((local + 127) // 128 * 128) if (ungated and format == "nvfp4" and not sm103) else local
        w1_rows = padded_local if ungated else 2 * padded_local
        if not sm103:
            activation_options = {"a16_max_tokens": a16_max_tokens}
            if a4_prefill is not None:
                activation_options["a4_prefill"] = a4_prefill
            if swiglu_alpha is not None:
                activation_options["swiglu_alpha"] = swiglu_alpha
            if swiglu_beta is not None:
                activation_options["swiglu_beta"] = swiglu_beta
            if activation_outer_scale != "expert":
                activation_options["outer_scale"] = activation_outer_scale
            plan = moe.plan_weights(
                source=moe.PackedSource(format="modelopt_nvfp4" if format == "nvfp4" else "fp4_e8m0_k32",
                                        w13_layout=w13_layout),
                activation=moe.ActivationSpec(mode=activation_mode, nonlinearity=activation, io_dtype=torch.bfloat16,
                                              swiglu_limit=swiglu_limit,
                                              swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                                              **activation_options),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=padded_local),
                constraints=moe.WeightPlanConstraints(scale_compression=scale_compression))
        reuse13 = reuse2 = (True, False)
        if format == "mxfp4" and not sm103:
            packing = plan.prepared_format.packing.value if activation_mode == "a16" else None
            reuse13 = _mxfp4_source_reuse(w1_rows, hidden_size, activation_mode=activation_mode,
                                         packing=packing, n64_repack=padded_local % 128 == 64)
            reuse2 = _mxfp4_source_reuse(hidden_size, padded_local, activation_mode=activation_mode,
                                        packing=packing, n64_repack=padded_local % 128 == 64)
        alloc13 = (persistent_zeros if padded_local != local else persistent_empty) if reuse13[0] else (
            torch.zeros if padded_local != local else torch.empty)
        alloc2 = (persistent_zeros if padded_local != local else persistent_empty) if reuse2[0] else (
            torch.zeros if padded_local != local else torch.empty)
        alloc_s13 = (persistent_zeros if padded_local != local else persistent_empty) if (
            reuse13[1] and scale_compression is None) else (torch.zeros if padded_local != local else torch.empty)
        alloc_s2 = (persistent_zeros if padded_local != local else persistent_empty) if (
            reuse2[1] and scale_compression is None) else (torch.zeros if padded_local != local else torch.empty)
        w13 = alloc13((count, w1_rows, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = alloc2((count, hidden_size, padded_local // 2), dtype=torch.uint8, device=self.device)
        s13 = alloc_s13((count, w1_rows, hidden_size // group), dtype=scale_dtype, device=self.device)
        s2 = alloc_s2((count, hidden_size, padded_local // group), dtype=scale_dtype, device=self.device)
        globals13, globals2 = [], []
        shared = shared_columns
        if shared is not None:
            down_bytes = hidden_size * (intermediate_size // 2)
            slot_bytes = fp4_down_staging_bytes(hidden_size, intermediate_size, group)
            if -(-count // shared.world) * slot_bytes > shared.capacity:
                raise ValueError("shared column staging cannot hold this rank's down projections")
        for index, prefix in enumerate(prefixes):
            scales = {}
            part_targets = (
                ((up_name, w13[index, :local], s13[index, :local]),
                 (down_name, w2[index, :, :local // 2], s2[index, :, :local // group]))
                if ungated else
                ((up_name, w13[index, :local], s13[index, :local]),
                 (gate_name, w13[index, padded_local:padded_local + local],
                  s13[index, padded_local:padded_local + local]),
                 (down_name, w2[index, :, :local // 2], s2[index, :, :local // group]))
            )
            for projection, values, blocks in part_targets:
                source = self._sources[f"{prefix}.{projection}.{weight_name}"]
                scale = self._sources[f"{prefix}.{projection}.{scale_name}"]
                if format == "mxfp4":
                    if source.dtype == torch.int8:
                        source = source.view(torch.uint8)
                    if scale.dtype == torch.float8_e8m0fnu:
                        scale = scale.view(torch.uint8)
                rows, columns = ((hidden_size, intermediate_size) if projection == down_name
                                 else (intermediate_size, hidden_size))
                if source.dtype != torch.uint8 or source.shape != (rows, columns // 2):
                    raise ValueError(f"{prefix}.{projection}: packed FP4 weight geometry mismatch")
                if scale.shape != (rows, columns // group) or scale.dtype != scale_dtype:
                    raise ValueError(f"{prefix}.{projection}: {format.upper()} block scale geometry or dtype mismatch")
                if projection == down_name and shared is not None:
                    # The reader stages the whole projection; its rows are contiguous in the checkpoint.
                    if shared.reader(index) == shared.rank:
                        offset = index // shared.world * slot_bytes
                        self._copy(shared.view(shared.rank, offset, source.shape, torch.uint8), source, numeric=False)
                        self._copy(shared.view(shared.rank, offset + down_bytes, scale.shape, scale_dtype), scale,
                                   numeric=False)
                else:
                    self._copy(values, source[:, first // 2:last // 2] if projection == down_name
                               else source[first:last])
                    self._copy(blocks, scale[:, first // group:last // group] if projection == down_name
                               else scale[first:last])
                if format == "mxfp4" or scale_vectors is not None:
                    continue
                value = self._sources[f"{prefix}.{projection}.{global_scale_name}"]
                if value.dtype != torch.float32 or value.numel() != 1 or not bool(torch.isfinite(value) & (value > 0)):
                    raise ValueError(f"{prefix}.{projection}: expected a positive FP32 global weight scale")
                scales[projection] = value.item() if global_scale_kind == "multiplier" else 1. / value.item()
                if input_scale_name is not None:
                    input_scale = self._sources[f"{prefix}.{projection}.{input_scale_name}"]
                    if (input_scale.dtype != torch.float32 or input_scale.numel() != 1
                            or not bool(torch.isfinite(input_scale) & (input_scale > 0))):
                        raise ValueError(f"{prefix}.{projection}: expected a positive FP32 input scale")
                    if activation_outer_scale == "token" and input_scale.item() != 1.:
                        raise ValueError(f"{prefix}.{projection}: per-token activation placeholder must be one")
            if format == "mxfp4" or scale_vectors is not None:
                continue
            globals13.append(scales[up_name] if ungated else tuple(scales[p] for p in projection_names[:2]))
            globals2.append(scales[down_name])
        if shared is not None:
            # Every rank copies its intermediate columns of each staged down projection.
            self._session.flush()
            shared.exchange()
            for index in range(count):
                reader, offset = shared.reader(index), index // shared.world * slot_bytes
                down = shared.view(reader, offset, (hidden_size, intermediate_size // 2), torch.uint8)
                blocks = shared.view(reader, offset + down_bytes, (hidden_size, intermediate_size // group),
                                     scale_dtype)
                w2[index, :, :local // 2].copy_(down[:, first // 2:last // 2])
                s2[index, :, :local // group].copy_(blocks[:, first // group:last // group])
            record_numeric_tensor(w2)
            record_numeric_tensor(s2)
            shared.exchange()
        if (activation_mode == "a4" or a4_prefill) and activation_outer_scale == "expert":
            if scale_vectors is None or len(scale_vectors) != 4:
                raise ValueError("NVFP4 A4 experts require weight and activation scale vectors")
            vectors = scale_vectors
        elif format == "nvfp4" and scale_vectors is not None:
            if len(scale_vectors) < 2:
                raise ValueError("NVFP4 experts require at least w13 and w2 weight scale vectors")
            vectors = tuple(scale_vectors[:2])
        elif format == "nvfp4":
            first_scales = torch.tensor(globals13, dtype=torch.float32)
            if not ungated and bool((first_scales[:, 0] == first_scales[:, 1]).all()):
                first_scales = first_scales[:, 0].contiguous()
            vectors = (first_scales, torch.tensor(globals2, dtype=torch.float32))
        else:
            vectors = (torch.ones(count, dtype=torch.float32), torch.ones(count, dtype=torch.float32))
        device_scales = []
        for index, values in enumerate(vectors):
            shapes = ((count,), (count, 2)) if index == 0 else ((count,),)
            if (values.shape not in shapes or values.dtype != torch.float32
                    or not bool((torch.isfinite(values) & (values > 0)).all())):
                raise ValueError("expert scales must be positive finite FP32 vectors")
            retained = not sm103 and (index >= 2 or format == "mxfp4"
                                       or (activation_mode == "a16" and plan.prepared_format.packing.value == "source_native"))
            target = (persistent_empty if retained else torch.empty)(values.shape, dtype=torch.float32, device=self.device)
            self._copy(target, values)
            device_scales.append(target)
        self._session.flush()
        if sm103:
            if swiglu_clamp_after_silu:
                raise ValueError("SM103 FP4 experts do not support post-SiLU clamping")
            return _sm103_fp4_experts(w13, s13, w2, s2, vectors, format=format,
                                      activation_mode=activation_mode, swiglu_limit=swiglu_limit)
        gains = {} if not device_scales else dict(w13_global_scales=device_scales[0], w2_global_scales=device_scales[1])
        if (activation_mode == "a4" or a4_prefill) and activation_outer_scale == "expert":
            gains.update(input_scale=device_scales[2], intermediate_scale=device_scales[3], immutable_input_scales=True)
        scale_allocate = (persistent_empty if scale_compression is None
                          and (activation_mode != "a16" or plan.prepared_format.packing.value == "source_native")
                          else None)
        packed = moe.PackedWeights(
            w13=w13, w2=w2,
            w13_block_scales=swizzle_block_scale(s13, allocate=scale_allocate) if format == "nvfp4" else s13,
            w2_block_scales=swizzle_block_scale(s2, allocate=scale_allocate) if format == "nvfp4" else s2, **gains)
        del s13, s2, blocks
        pack_kwargs = {} if resolved_weight_pack is None else {"w4a8_weight_pack": resolved_weight_pack}
        prepared = prepare_experts_weights(
            plan=plan, weights=packed, scale_scratch=scale_scratch, allocate=persistent_empty, **pack_kwargs,
        )
        source_metadata = _snapshot_fp4_sources(self._sources, tuple(
            f'{prefix}.{projection}.{name}'
            for prefix in prefixes for projection in projection_names
            for name in (weight_name, scale_name)))
        recorder = lambda value: _record_fp4_expert_owner_provenance(
            value, prefixes=prefixes, sources=source_metadata,
            projection_names=projection_names, weight_name=weight_name,
            scale_name=scale_name, first=first, last=last, hidden_size=hidden_size,
            local=padded_local, group=group, format=format,
            scale_compression=scale_compression, w13_layout=w13_layout)
        recorder(prepared)
        _defer_fp4_expert_provenance(prepared, recorder)
        return prepared

    def load_mxfp4_logical_experts(
        self,
        prefixes,
        *,
        hidden_size: int,
        intermediate_size: int,
        intermediate_range=None,
        projection_names=("w3", "w1", "w2"),
        weight_name: str = "weight",
    ):
        """Load raw packed logical MXFP4 expert weight slices ``(up_u8, gate_u8, down_u8)``.

        Returns three contiguous temporary uint8 tensors on ``self.device`` with shapes
        ``([E, I_local, H // 2], [E, I_local, H // 2], [E, H, I_local // 2])`` holding exact
        checkpoint bytes before b12x W4A8 MMA repacking.
        """
        import torch

        self._require_open()
        prefixes = tuple(prefixes)
        if not prefixes or len(projection_names) != 3:
            raise ValueError(
                "logical MXFP4 expert loading requires nonempty prefixes and three projection names"
            )
        up_name, gate_name, down_name = projection_names
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        local, count = last - first, len(prefixes)
        w3_u8 = torch.empty((count, local, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w1_u8 = torch.empty((count, local, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2_u8 = torch.empty((count, hidden_size, local // 2), dtype=torch.uint8, device=self.device)
        for index, prefix in enumerate(prefixes):
            for projection, destination, rows, columns in (
                (up_name, w3_u8[index], intermediate_size, hidden_size),
                (gate_name, w1_u8[index], intermediate_size, hidden_size),
                (down_name, w2_u8[index], hidden_size, intermediate_size),
            ):
                source = self._sources[f"{prefix}.{projection}.{weight_name}"]
                if source.dtype == torch.int8:
                    source = source.view(torch.uint8)
                if source.dtype != torch.uint8 or source.shape != (rows, columns // 2):
                    raise ValueError(f"{prefix}.{projection}: packed MXFP4 weight geometry mismatch")
                self._copy(
                    destination,
                    source[:, first // 2 : last // 2] if projection == down_name else source[first:last],
                    numeric=False,
                )
        self._session.flush()
        return w3_u8, w1_u8, w2_u8

    def load_mxfp4_experts(
        self, prefixes, *, hidden_size, intermediate_size, scale_scratch,
        intermediate_range=None, swiglu_limit=None, scale_compression=None,
        projection_names=("up_proj", "gate_proj", "down_proj"), scale_name="weight_scale",
        shared_columns=None, weight_pack: str | None = None,
    ):
        """Load MXFP4 storage, optionally compressing native scales losslessly.

        ``scale_scratch`` is a caller-owned dictionary keyed by expert geometry.
        Sharing it between calls requires serialized routed-expert execution;
        overlapping expert branches must provide separate dictionaries.
        ``scale_compression="csf"`` losslessly encodes native scales during loading;
        checkpoints that already contain CSF retain their encoded storage.
        """
        import torch

        self._require_open()
        resolved_weight_pack = None if weight_pack is None else normalize_w4a8_weight_pack(weight_pack)
        pack_kwargs = {} if resolved_weight_pack is None else {"weight_pack": resolved_weight_pack}
        if scale_compression not in (None, "csf"):
            raise ValueError("MXFP4 expert scale compression must be None or 'csf'")
        prefixes = tuple(prefixes)
        compressed = getattr(self.manifest, "compressed_scales", frozenset())
        def encoded_scale(name):
            for suffixes in (("csf32_bases", "csf32_codes", "csf32_page_bases", "csf32_offsets", "csf32_exceptions"),
                             ("mxfp4_csf_fixed", "mxfp4_csf_exceptions")):
                present = [f"{name}.{suffix}" in self._sources for suffix in suffixes]
                if any(present):
                    if not all(present):
                        raise ValueError(f"MXFP4 scale encoding requires complete planes: {name}")
                    return True
            return name in compressed
        encoded = [encoded_scale(f"{prefix}.{projection}.{scale_name}")
                   for prefix in prefixes for projection in projection_names]
        geometry = dict(hidden_size=hidden_size, intermediate_size=intermediate_size,
                        intermediate_range=intermediate_range, swiglu_limit=swiglu_limit,
                        scale_name=scale_name)
        if not any(encoded) and scale_compression is None:
            return self.load_fp4_experts(prefixes, **geometry, format="mxfp4", activation_mode="a8",
                                         projection_names=projection_names, shared_columns=shared_columns,
                                         **pack_kwargs)
        if any(encoded) and not all(encoded):
            raise ValueError("each routed expert group must use one complete MXFP4 scale encoding")
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        local, count = last - first, len(prefixes)
        key = count, hidden_size, local
        if key not in scale_scratch:
            with retained_storage_context():
                scale_scratch[key] = tuple(
                    torch.empty(shape, dtype=torch.uint8, device=self.device)
                    for shape in ((count, hidden_size // 32, 2 * local), (count, local // 32, hidden_size))
                )
        if not any(encoded):
            return self.load_fp4_experts(prefixes, **geometry, format="mxfp4", activation_mode="a8",
                projection_names=projection_names, scale_compression=scale_compression,
                scale_scratch=scale_scratch[key], shared_columns=shared_columns, **pack_kwargs)
        up, gate, down = projection_names
        return self.load_mxfp4_csf_experts(prefixes, **geometry,
            scale_scratch=scale_scratch[key], projection_names=(gate, up, down), **pack_kwargs)

    def load_mxfp4_csf_experts(
        self, prefixes, *, hidden_size, intermediate_size, scale_scratch=None,
        intermediate_range=None, swiglu_limit=None,
        projection_names=("gate_proj", "up_proj", "down_proj"), scale_name="weight_scale",
        weight_name="weight", activation="silu", activation_mode="a8",
        weight_pack: str | None = None,
    ):
        """Load MXFP4-CSF experts, keeping scales compressed or expanding once at load.

        Gate and up weights use b12x's w31 source order. With ``scale_scratch``,
        scales stay CSF-compressed and expand into caller-owned scratch on each
        call (which serialized expert layers may share until every captured graph
        drains). Without ``scale_scratch``, CSF scales expand once during loading
        into native row-major E8M0 block scales. Activations are quantized to
        MXFP8 (``a8``) or kept in BF16 (``a16``).
        """
        import torch
        from b12x.moe import fused_moe as moe
        from .sm103 import is_sm103

        self._require_open()
        resolved_weight_pack = None if weight_pack is None else normalize_w4a8_weight_pack(weight_pack)
        if is_sm103(self.device) and resolved_weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
            raise ValueError("SM103 MXFP4-CSF experts do not support W4A8 canonical_presplit weight packing")
        pack_kwargs = {} if resolved_weight_pack is None else {"w4a8_weight_pack": resolved_weight_pack}
        prefixes = tuple(prefixes)
        if not prefixes or hidden_size <= 0 or hidden_size % 128:
            raise ValueError("MXFP4-CSF experts require nonempty prefixes and 128-aligned hidden width")
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        local, count = last - first, len(prefixes)
        shapes = ((count, hidden_size // 32, 2 * local),
                  (count, local // 32, hidden_size))
        if scale_scratch is not None:
            if len(scale_scratch) != 2:
                raise ValueError("MXFP4-CSF experts require two caller-owned scale buffers")
            for scratch, shape in zip(scale_scratch, shapes, strict=True):
                if (scratch.device != torch.device(self.device) or scratch.dtype != torch.uint8
                        or scratch.numel() < prod(shape) or not scratch.is_contiguous()):
                    raise ValueError("MXFP4-CSF scale scratch shape, dtype, device, or layout mismatch")
        gate, up, down = projection_names
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
            activation=moe.ActivationSpec(mode=activation_mode, nonlinearity=activation, io_dtype=torch.bfloat16,
                                          swiglu_limit=swiglu_limit),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local))
        packing = plan.prepared_format.packing.value if activation_mode == "a16" else None
        reuse13 = _mxfp4_source_reuse(2 * local, hidden_size, activation_mode=activation_mode,
                                      packing=packing, n64_repack=local % 128 == 64)
        reuse2 = _mxfp4_source_reuse(hidden_size, local, activation_mode=activation_mode,
                                     packing=packing, n64_repack=local % 128 == 64)
        w13 = (persistent_empty if reuse13[0] else torch.empty)(
            (count, 2 * local, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = (persistent_empty if reuse2[0] else torch.empty)(
            (count, hidden_size, local // 2), dtype=torch.uint8, device=self.device)
        for index, prefix in enumerate(prefixes):
            for projection, destination, rows, columns in (
                (gate, w13[index, :local], intermediate_size, hidden_size),
                (up, w13[index, local:], intermediate_size, hidden_size),
                (down, w2[index], hidden_size, intermediate_size),
            ):
                source = self._sources[f"{prefix}.{projection}.{weight_name}"]
                if source.dtype == torch.int8:
                    source = source.view(torch.uint8)
                if source.dtype != torch.uint8 or source.shape != (rows, columns // 2):
                    raise ValueError(f"{prefix}.{projection}: packed MXFP4 weight geometry mismatch")
                self._copy(destination, source[:, first // 2:last // 2]
                           if projection == down else source[first:last])
        scales13 = self._queue_csf_sources(
            [f"{prefix}.{projection}.{scale_name}" for prefix in prefixes for projection in (gate, up)],
            rows=intermediate_size, columns=hidden_size // 32, quantization="mxfp4", temporary=True,
            join=2, row_range=(first, last))
        scales2 = self._queue_csf_sources(
            [f"{prefix}.{down}.{scale_name}" for prefix in prefixes],
            rows=hidden_size, columns=intermediate_size // 32, quantization="mxfp4", temporary=True,
            column_range=(first // 32, last // 32))
        self._session.flush()
        if scale_scratch is None:
            from b12x.quantization import expand_source_scales, validate_csf_source as validate_source

            native_shapes = ((count, 2 * local, hidden_size // 32), (count, hidden_size, local // 32))
            expanded = []
            for source, shape, reuse_scale in zip(
                (scales13, scales2), native_shapes, (reuse13[1], reuse2[1]), strict=True,
            ):
                validate_source(source)
                scale_allocate = persistent_empty if reuse_scale else torch.empty
                out = scale_allocate(shape, dtype=torch.uint8, device=self.device)
                expand_source_scales(source, out, swizzled=False)
                expanded.append(out)
            del scales13, scales2
            ones13 = persistent_empty((count,), dtype=torch.float32, device=self.device)
            ones13.fill_(1.0)
            ones2 = persistent_empty((count,), dtype=torch.float32, device=self.device)
            ones2.fill_(1.0)
            packed = moe.PackedWeights(
                w13=w13, w2=w2,
                w13_block_scales=expanded[0], w2_block_scales=expanded[1],
                w13_global_scales=ones13, w2_global_scales=ones2,
            )
            del expanded
            prepared = prepare_experts_weights(plan=plan, weights=packed, allocate=persistent_empty, **pack_kwargs)
        else:
            prepared = prepare_experts_weights(plan=plan, weights=moe.Mxfp4CsfWeights(
                w13=w13, w2=w2, w13_scales=scales13, w2_scales=scales2,
                w13_scale_scratch=scale_scratch[0], w2_scale_scratch=scale_scratch[1]),
                allocate=persistent_empty, **pack_kwargs)
        # Checkpoint source scales are CSF planes rather than bare `{scale_name}` tensors, so
        # scale-owner provenance is skipped even when expanded to native E8M0 at load time.
        _record_fp4_expert_owner_provenance(
            prepared, prefixes=prefixes, sources=self._sources,
            projection_names=(gate, up, down), weight_name=weight_name,
            scale_name=scale_name, first=first, last=last, hidden_size=hidden_size,
            local=local, group=32, format='mxfp4', scale_compression='csf',
            w13_layout='w31')
        return prepared

    def load_nvfp4_experts(
        self, prefixes, *, hidden_size, intermediate_size, scale_vectors,
        intermediate_range=None, padded_intermediate_size=None, scale_scratch=None, swiglu_limit=None,
        activation_mode="a4", a4_prefill=None,
    ):
        """Prepare routed NVFP4 experts from packed rank-local checkpoint views.

        ``scale_vectors`` supplies up/gate and down global multipliers followed
        by their activation reciprocal scales. Gate/up scalar compatibility is
        the recipe's responsibility. ``a4_prefill=True`` retains calibrated A4
        prefill execution on the A16 packed weight owner. Without ``scale_scratch``
        (and always on SM103), CSF scales expand once during loading. Source scales
        replaced by weight preparation use temporary storage. With scratch, each
        call expands them into the caller-owned buffers, which serialized layers
        can share through replay.
        """
        import torch
        from b12x.moe import fused_moe as moe

        self._require_open()
        prefixes = tuple(prefixes)
        if not prefixes or hidden_size <= 0 or hidden_size % 128:
            raise ValueError("NVFP4 experts require nonempty prefixes and 128-aligned hidden width")
        first, last = _aligned_range(intermediate_range, intermediate_size, 32)
        actual_local = last - first
        if padded_intermediate_size is not None and type(padded_intermediate_size) is not int:
            raise ValueError(f"NVFP4 padded_intermediate_size must be an integer, got {padded_intermediate_size!r}")
        local = actual_local if padded_intermediate_size is None else padded_intermediate_size
        if local < actual_local or local % 32:
            raise ValueError(
                f"NVFP4 padded_intermediate_size ({local}) must be 32-aligned and >= slice width ({actual_local})"
            )
        padded = local > actual_local
        count = len(prefixes)
        shapes = ((count, (2 * local + 127) // 128 * 128, hidden_size // 16),
                  (count, hidden_size, (local // 16 + 3) // 4 * 4))
        from .sm103 import is_sm103

        sm103 = is_sm103(self.device)
        # Expanding once at load spends the expanded scales' memory to keep the expansion,
        # its scratch writes and their rereads off every forward's critical path.
        expand = sm103 or scale_scratch is None
        if a4_prefill and (sm103 or activation_mode != "a16"):
            raise ValueError("calibrated A4 prefill requires SM120/121 packed NVFP4 A16 experts")
        for scratch, shape in zip(() if scale_scratch is None else scale_scratch,
                                  () if scale_scratch is None else shapes, strict=True):
            if (scratch.device != self.device or scratch.dtype != torch.float8_e4m3fn
                    or tuple(scratch.shape) != shape or not scratch.is_contiguous()):
                raise ValueError("expert scale scratch shape, dtype, device, or layout mismatch")
        if len(scale_vectors) != 4 or any(
            scale.device.type != "cpu" or scale.dtype != torch.float32 or scale.shape != (count,)
            or not bool((torch.isfinite(scale) & (scale > 0)).all()) for scale in scale_vectors
        ):
            raise ValueError("expert scales require four positive finite CPU float32 vectors")

        weight_alloc = persistent_zeros if padded else persistent_empty
        w13 = weight_alloc((count, 2 * local, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = weight_alloc((count, hidden_size, local // 2), dtype=torch.uint8, device=self.device)
        w2_stage = (
            torch.empty((count, hidden_size, actual_local // 2), dtype=torch.uint8, device=self.device)
            if padded else None
        )
        for index, prefix in enumerate(prefixes):
            for projection, destination, rows, columns, rr, cr in (
                ("up_proj", w13[index, :actual_local], intermediate_size, hidden_size, (first, last), None),
                ("gate_proj", w13[index, local:local + actual_local], intermediate_size, hidden_size, (first, last), None),
                ("down_proj", w2_stage[index] if padded else w2[index], hidden_size, intermediate_size, None, (first, last)),
            ):
                source = self._sources[f"{prefix}.{projection}.weight"]
                if source.dtype != torch.uint8 or source.shape != (rows, columns // 2):
                    raise ValueError(f"{prefix}.{projection}: packed NVFP4 weight geometry mismatch")
                r0, r1 = (0, rows) if rr is None else rr
                c0, c1 = (0, columns) if cr is None else cr
                self._copy(destination, source[r0:r1, c0 // 2:c1 // 2],
                           numeric=not (padded and projection == "down_proj"))
        device_scales = []
        for index, scale in enumerate(scale_vectors):
            target = (persistent_empty if index >= 2 and not sm103 else torch.empty)(
                scale.shape, dtype=scale.dtype, device=self.device)
            self._copy(target, scale)
            device_scales.append(target)
        scales13 = self._queue_csf_sources(
            [f"{prefix}.{projection}.weight_scale" for prefix in prefixes
             for projection in ("up_proj", "gate_proj")],
            rows=intermediate_size, columns=hidden_size // 16, join=2, temporary=True,
            row_range=(first, last),
            **({"padded_rows": local} if padded else {}))
        scales2 = self._queue_csf_sources(
            [f"{prefix}.down_proj.weight_scale" for prefix in prefixes],
            rows=hidden_size, columns=intermediate_size // 16, temporary=True,
            column_range=(first // 16, last // 16),
            **({"padded_columns": local // 16} if padded else {}))
        self._session.flush()
        if w2_stage is not None:
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            w2[:, :, :actual_local // 2].copy_(w2_stage)
            del w2_stage
            record_numeric_tensor(w13)
            record_numeric_tensor(w2)
        if self._display is not None:
            self._display.update(self._session.payload_bytes)
        if not sm103:
            plan = moe.plan_weights(
                source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
                activation=moe.ActivationSpec(mode=activation_mode, nonlinearity="silu", io_dtype=torch.bfloat16,
                                              swiglu_limit=swiglu_limit,
                                              **({} if a4_prefill is None else {"a4_prefill": a4_prefill})),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
        if expand:
            from b12x.quantization import expand_source_scales, validate_csf_source as validate_source

            # SM103's kernels take row-major scales; b12x takes the native swizzled F8_128x4 grid.
            native = ((count, 2 * local, hidden_size // 16), (count, hidden_size, local // 16))
            scale_allocate = (persistent_empty if not sm103 and plan.prepared_format.packing.value == "source_native"
                              else torch.empty)
            expanded = []
            for source, shape in zip((scales13, scales2), native if sm103 else shapes, strict=True):
                validate_source(source)
                expanded.append(scale_allocate(shape, dtype=torch.uint8 if sm103 else torch.float8_e4m3fn,
                                               device=self.device))
                expand_source_scales(source, expanded[-1], swizzled=not sm103)
            if sm103:
                return _sm103_fp4_experts(w13, expanded[0], w2, expanded[1], scale_vectors, format="nvfp4",
                                          activation_mode=activation_mode, swiglu_limit=swiglu_limit)
            block_scales = expanded
        else:
            block_scales = scale_scratch
        # A multi-expert buffer concatenates experts on axis 0 and up/gate on
        # axis 1; the core schema's single concatenation axis cannot express
        # both, so these buffers stay unprovenanced rather than claim a mapping
        # the consumer would misread.
        packed = moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=block_scales[0], w2_block_scales=block_scales[1],
            w13_global_scales=device_scales[0], w2_global_scales=device_scales[1],
            input_scale=device_scales[2], intermediate_scale=device_scales[3],
            immutable_input_scales=True,
        )
        if expand:
            prepared = prepare_experts_weights(plan=plan, weights=packed, allocate=persistent_empty)
        else:
            prepared = prepare_experts_weights(plan=plan, weights=moe.Nvfp4CsfWeights(
                packed=packed, w13_scales=scales13, w2_scales=scales2), allocate=persistent_empty)
        _record_fp4_expert_owner_provenance(
            prepared, prefixes=prefixes, sources=self._sources,
            projection_names=('up_proj', 'gate_proj', 'down_proj'),
            weight_name='weight', scale_name='weight_scale', first=first, last=last,
            hidden_size=hidden_size, local=local, group=16, format='nvfp4',
            scale_compression='csf', w13_layout='w13')
        return prepared

    def _queue_csf_sources(self, prefixes, *, rows, columns, quantization="nvfp4", temporary=False, **selection):
        from b12x.loader import stage_csf_sources
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        encoding = "csf_32x2_v1" if f"{prefixes[0]}.csf32_bases" in self._sources else "csf"
        suffixes = (tuple(f"csf32_{field}" for field in
                    ("bases", "codes", "page_bases", "offsets", "exceptions"))
                    if encoding == "csf_32x2_v1" else (f"{quantization}_csf_fixed", f"{quantization}_csf_exceptions"))
        components = [tuple(self._sources[f"{prefix}.{suffix}"] for suffix in suffixes) for prefix in prefixes]
        copy = self._session
        if encoding == "csf" and quantization == "mxfp4":
            from types import SimpleNamespace

            # Lossless MXFP4 checkpoints store each slab stream flat; this view changes only metadata.
            components = [(fixed.reshape(rows // 16, 16 * (1 + (columns + 7) // 8)), exceptions)
                          for fixed, exceptions in components]
            # Direct transfers validate the original checkpoint geometry. Only the destination
            # needs the slab shape; source byte streams remain whole, unmodified flat tensors.
            copy = SimpleNamespace(concatenate=lambda destination, sources: self._session.concatenate(
                destination, [source.reshape(-1) for source in sources]))
        result = stage_csf_sources(
            components, rows=rows, columns=columns, quantization=quantization, device=self.device,
            encoding=encoding, copy=copy, allocate=None if temporary else persistent_empty, **selection)
        for tensor in (*result.components, result.starts):
            record_numeric_tensor(tensor)
        return result


def _mxfp4_source_reuse(rows, columns, *, activation_mode, packing, n64_repack):
    if activation_mode == "a16":
        return True, packing == "mma_packed"
    if n64_repack:
        return True, True
    from b12x.moe.fused_moe import (
        w4a8_rp_shape as _w4a8_rp_shape,
        w4a8_sfb_shape as _w4a8_sfb_shape,
    )

    return (prod(_w4a8_rp_shape(rows, columns)) * 4 == rows * columns // 2,
            prod(_w4a8_sfb_shape(rows, columns)) * 4 == rows * columns // 32)


def _sm103_fp4_experts(w13, s13, w2, s2, scale_vectors, *, format, activation_mode, swiglu_limit):
    """Prepare packed NVFP4 experts with row-major scales for FlashInfer's SM103 MoE kernels."""
    from .moe_sm103 import prepare_cute_w4a16_experts, prepare_trtllm_nvfp4_experts

    if format != "nvfp4":
        raise ValueError("SM103 routed experts support NVFP4 storage")
    if activation_mode == "a4":
        return prepare_trtllm_nvfp4_experts(w13, s13, w2, s2, scale_vectors, swiglu_limit=swiglu_limit)
    if activation_mode == "a16":
        return prepare_cute_w4a16_experts(w13, s13, w2, s2, *scale_vectors[:2], swiglu_limit=swiglu_limit)
    raise ValueError(f"SM103 routed experts do not support activation mode {activation_mode!r}")


def _aligned_range(selected, extent, alignment):
    start, end = (0, extent) if selected is None else selected
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= extent
            or start % alignment or end % alignment):
        raise ValueError("weight partition must be aligned, nonempty and in range")
    return start, end
