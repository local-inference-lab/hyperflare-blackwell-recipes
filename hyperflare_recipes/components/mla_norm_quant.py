# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 MLA normalization with MXFP8 query encoding.

Fused split-K reduce-norm (with optional fused SWA cache write) is backed
directly by ``b12x.quantization.mla_norm_mxfp8``.
"""

import inspect
from dataclasses import fields as dataclass_fields

import torch
from b12x.preparation import PreparedCall
from b12x.quantization import mla_norm_mxfp8, mxfp8

from hyperflare_recipes.components.linear import mxfp8_dense_bases
from hyperflare_recipes.fixtures.projection import input_factory
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


def _query_field_names() -> frozenset[str]:
    try:
        return frozenset(f.name for f in dataclass_fields(mla_norm_mxfp8.Query))
    except (TypeError, ValueError):
        return frozenset()


def _supports_kv_rope() -> bool:
    try:
        has_field = "kv_rope_dim" in _query_field_names()
        params = inspect.signature(mla_norm_mxfp8.run).parameters
        return has_field and "cos" in params and "sin" in params
    except (TypeError, ValueError):
        return False


def _supports_fuse_kv_rope() -> bool:
    try:
        has_field = "fuse_kv_rope" in _query_field_names()
        params = inspect.signature(mla_norm_mxfp8.run).parameters
        return has_field and "angles" in params
    except (TypeError, ValueError):
        return False


def supports_reduce_norm() -> bool:
    """Return True when native b12x mla_norm_mxfp8 exposes split-K reduce-norm."""
    return all(
        hasattr(mla_norm_mxfp8, name)
        for name in ("prepare_reduce_norm", "run_reduce_norm", "run_reduce_norm_with_swa")
    )


def dense_bases_with_pads(layout, device, mma_pads=None):
    """``mxfp8_dense_bases`` whose MMA scales reuse a shared zero-padded buffer.

    ``mma_pads`` is a tuple of buffers zeroed once at forward entry (one per
    padded MMA-scale layout) and shared across layers whose quantizer uses that
    layout. Real rows are overwritten before each GEMM reads them; 128-row tile
    padding rows retain the initial zero fill.
    """
    (values_shape, values_dtype), (rows_shape, rows_dtype), (mma_shape, mma_dtype) = layout
    pad = None
    for candidate in mma_pads or ():
        if tuple(candidate.shape) == tuple(mma_shape) and candidate.dtype == mma_dtype:
            pad = candidate
            break
    if pad is None:
        return mxfp8_dense_bases(layout, device)
    return (
        torch.empty(values_shape, dtype=values_dtype, device=device),
        torch.empty(rows_shape, dtype=rows_dtype, device=device),
        pad,
    )


def padded_mma_layout(layout):
    """Return ``(shape, dtype)`` of padded MXFP8 MMA-scale tiles, or None when rows % 128 == 0."""
    (values_shape, _), _, (mma_shape, mma_dtype) = layout
    return None if values_shape[0] % 128 == 0 else (tuple(mma_shape), mma_dtype)


# Pickle-safe per-projection override attribute so split-K write_scale_rows
# survives compile-worker serialization and participates in Dynamo attribute guards.
_SPLIT_K_WRITE_SCALE_ROWS_ATTR = "_mla_split_k_write_scale_rows"


def _set_split_k_write_scale_rows(projection: object, value: bool) -> None:
    setattr(projection, _SPLIT_K_WRITE_SCALE_ROWS_ATTR, bool(value))


def _get_split_k_write_scale_rows(projection: object, default: bool) -> bool:
    override = getattr(projection, _SPLIT_K_WRITE_SCALE_ROWS_ATTR, None)
    return bool(default) if override is None else bool(override)


class PreparedMLANormQuant:
    """Normalize query and KV slices, then encode the rounded BF16 query."""

    @staticmethod
    def supports_kv_rope() -> bool:
        return _supports_kv_rope()

    @staticmethod
    def supports_fuse_kv_rope() -> bool:
        return _supports_fuse_kv_rope()

    @staticmethod
    def supports_reduce_norm() -> bool:
        return supports_reduce_norm()

    def __init__(self, projected, weights, query, kv, *, eps, session, name, buffers=None,
                 release_dependents=False, examples=None, plan_override=None,
                 fuse_kv_rope=False, split_angles=False,
                 write_qbf=True, write_scale_rows=True,
                 kv_rope_dim=0, angles=None):
        rows = projected.shape[0]
        if (projected.shape != (rows, 1792) or projected.dtype != torch.bfloat16
                or not projected.is_contiguous() or query.shape != (rows, 1280)
                or kv.shape != (rows, 512) or query.dtype != torch.bfloat16
                or kv.dtype != torch.bfloat16 or not query.is_contiguous()
                or not kv.is_contiguous() or eps != 1e-20):
            raise ValueError("MLA normalization requires contiguous BF16 1280+512 rows and model epsilon")
        if type(kv_rope_dim) is not int or kv_rope_dim not in (0, 64):
            raise ValueError("MLA normalization kv_rope_dim must be 0 or 64")
        if kv_rope_dim > 0 and fuse_kv_rope:
            raise ValueError("MLA normalization kv_rope_dim and fuse_kv_rope are mutually exclusive")
        if kv_rope_dim > 0 and not self.supports_kv_rope():
            raise ValueError("installed b12x mla_norm_mxfp8 does not support fused KV RoPE")
        if fuse_kv_rope and not self.supports_fuse_kv_rope():
            raise ValueError("installed b12x mla_norm_mxfp8 does not support fuse_kv_rope")
        self.kv_rope_dim = kv_rope_dim
        self.weights, self.query, self.kv = tuple(weights), query, kv
        self.device = projected.device
        self.fuse_kv_rope = bool(fuse_kv_rope)
        self.split_angles = bool(split_angles) if self.fuse_kv_rope else False
        self.write_qbf = bool(write_qbf)
        self.write_scale_rows = bool(write_scale_rows)
        for weight, width in zip(self.weights, (1280, 512), strict=True):
            if (weight.shape != (width,) or weight.dtype not in (torch.bfloat16, torch.float32)
                    or weight.device != projected.device or not weight.is_contiguous()):
                raise ValueError("MLA normalization affine weights must match their output slices")
            record_numeric_tensor(weight)

        def allocate(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, "mla.query." + role, shape, dtype, projected.device)
            return (torch.zeros(shape, dtype=dtype, device=projected.device) if buffers is None
                    else buffers.zeros(shape, dtype))

        values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
        self.encoded_bases = (allocate("values", values_shape, torch.float8_e4m3fn),
                              allocate("scale_rows", rows_shape, torch.uint8),
                              allocate("scale_mma", mma_shape, torch.uint8))
        self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
        projected_example = allocate("projected", tuple(projected.shape), projected.dtype) if examples is not None else projected
        query_example = allocate("query", tuple(query.shape), query.dtype) if examples is not None else query
        kv_example = allocate("kv", tuple(kv.shape), kv.dtype) if examples is not None else kv
        angles_example = None
        if self.fuse_kv_rope:
            angles_shape = (rows, 64) if self.split_angles else (rows, 32, 2)
            angles_example = allocate("kv_rope_angles", angles_shape, torch.float32)
        decl_angles = decl_cos = decl_sin = None
        if kv_rope_dim > 0:
            half_rope = kv_rope_dim // 2
            if angles is not None:
                if (angles.device != projected.device or angles.dtype != torch.float32
                        or tuple(angles.shape) != (rows, kv_rope_dim) or not angles.is_contiguous()):
                    raise ValueError("MLA normalization angles must be contiguous FP32 [rows, kv_rope_dim]")
                decl_angles = angles
            else:
                decl_angles = allocate("kv_rope_angles", (rows, kv_rope_dim), torch.float32)
            decl_cos, decl_sin = decl_angles[:, :half_rope], decl_angles[:, half_rope:]

        from .linear import _overridden

        query_fields = _query_field_names()
        query_kwargs = {}
        if kv_rope_dim > 0:
            query_kwargs["kv_rope_dim"] = kv_rope_dim
        if "fuse_kv_rope" in query_fields:
            query_kwargs["fuse_kv_rope"] = self.fuse_kv_rope
        if "split_angles" in query_fields:
            query_kwargs["split_angles"] = self.split_angles
        if "write_qbf" in query_fields:
            query_kwargs["write_qbf"] = self.write_qbf
        if "write_scale_rows" in query_fields:
            query_kwargs["write_scale_rows"] = self.write_scale_rows
        self.plan = _overridden(mla_norm_mxfp8.plan, mla_norm_mxfp8.Query(
            rows=rows, query_weight_dtype=str(weights[0].dtype).removeprefix("torch."),
            kv_weight_dtype=str(weights[1].dtype).removeprefix("torch."),
            query_features=1280, kv_features=512, epsilon=eps, min_amax=1e-4,
            affine_prefetch_ready=True, release_dependents=release_dependents,
            **query_kwargs), plan_override)
        representative = input_factory(projected_example, projected_example,
            storage=getattr(session, "benchmark_storage", None), session=session)

        encoded_bases, encoded = self.encoded_bases, self.encoded

        def prepare(state, fixture=None):
            if fixture is not None:
                source = fixture.source
                query_buf = torch.empty(query_example.shape, dtype=query_example.dtype, device=self.device)
                kv_buf = torch.empty(kv_example.shape, dtype=kv_example.dtype, device=self.device)
                bases_buf = tuple(
                    torch.zeros(t.shape, dtype=t.dtype, device=self.device) for t in encoded_bases
                )
                extra_owners = (query_buf, kv_buf, *bases_buf)
                if kv_rope_dim > 0:
                    half_rope = kv_rope_dim // 2
                    angles_buf = torch.zeros((rows, kv_rope_dim), dtype=torch.float32, device=self.device)
                    angles_buf[:, :half_rope].fill_(1.0)
                    cos_buf, sin_buf = angles_buf[:, :half_rope], angles_buf[:, half_rope:]
                    return PreparedCall(
                        run=lambda: state.run(source, *self.weights, query_buf, kv_buf, *bases_buf,
                                              cos=cos_buf, sin=sin_buf),
                        produce=fixture.produce,
                        output=(query_buf, kv_buf, *bases_buf),
                        owners=(fixture, *extra_owners, angles_buf),
                    )
                if angles_example is not None:
                    fuse_angles_buf = torch.zeros(angles_example.shape, dtype=angles_example.dtype, device=self.device)
                    if self.split_angles:
                        fuse_angles_buf[:, :32].fill_(1.0)
                    else:
                        fuse_angles_buf[..., 0].fill_(1.0)
                    return PreparedCall(
                        run=lambda: state.run(source, *self.weights, query_buf, kv_buf, *bases_buf,
                                              angles=fuse_angles_buf),
                        produce=fixture.produce,
                        output=(query_buf, kv_buf, *bases_buf),
                        owners=(fixture, *extra_owners, fuse_angles_buf),
                    )
                return PreparedCall(
                    run=lambda: state.run(source, *self.weights, query_buf, kv_buf, *bases_buf),
                    produce=fixture.produce,
                    output=(query_buf, kv_buf, *bases_buf),
                    owners=(fixture, *extra_owners),
                )
            source = projected_example
            if kv_rope_dim > 0:
                return PreparedCall(
                    run=lambda: state.run(source, *self.weights, query_example, kv_example, *encoded_bases,
                                          cos=decl_cos, sin=decl_sin),
                    produce=None,
                    output=(query_example, kv_example, *encoded_bases),
                    owners=(encoded, decl_angles),
                )
            if angles_example is not None:
                return PreparedCall(
                    run=lambda: state.run(source, *self.weights, query_example, kv_example, *encoded_bases,
                                          angles=angles_example),
                    produce=None,
                    output=(query_example, kv_example, *encoded_bases),
                    owners=(encoded, angles_example),
                )
            return PreparedCall(
                run=lambda: state.run(source, *self.weights, query_example, kv_example, *encoded_bases),
                produce=None,
                output=(query_example, kv_example, *encoded_bases),
                owners=(encoded,),
            )

        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: prepare(state),
            benchmark_call=lambda state: prepare(state, representative())),))

    def functional(self, *, session):
        self.layouts = tuple((tuple(t.shape), t.dtype) for t in (self.query, self.kv, *self.encoded_bases))
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.query = self.kv = self.encoded_bases = self.encoded = None

    @property
    def padded_mma_layout(self):
        """Functional: the q_b activation's MMA-scale layout when its tiles have padding rows, else None."""
        layouts = getattr(self, "layouts", None)
        if layouts is None:
            return None
        return padded_mma_layout(layouts[2:])

    def _allocate_outputs(self, device, mma_pads):
        (query_shape, query_dtype), (kv_shape, kv_dtype), *encoded = self.layouts
        query = torch.empty(query_shape, dtype=query_dtype, device=device)
        kv = torch.empty(kv_shape, dtype=kv_dtype, device=device)
        bases = tuple(dense_bases_with_pads(encoded, device, mma_pads))
        return query, kv, bases

    def prepare_split_k_projection(self, projection, *, write_projected=False, write_qbf=True,
                                   fuse_kv_rope=False, split_angles=False, write_scale_rows=None,
                                   fuse_swa_write=False, swa_page_size=128, swa_slot_dtype=torch.int64,
                                   write_kv=True, skip_q8=False):
        """Prepare fused split-K reduce-norm; returning ``False`` (here or from ``prepare_reduce_norm``) intentionally directs callers to the non-fused fallback."""
        if not fuse_swa_write and not write_kv:
            raise ValueError("split-K MLA reduce-norm requires write_kv=True when fuse_swa_write=False")
        if not supports_reduce_norm():
            return False
        from b12x.preparation.types import require_prepared

        gemm = require_prepared(projection.plan, "gemm.mm", self.device)
        normalization = require_prepared(self.plan, "quantization.mla_norm_mxfp8", self.device)
        wsr = self.write_scale_rows if write_scale_rows is None else bool(write_scale_rows)
        ok = bool(mla_norm_mxfp8.prepare_reduce_norm(
            gemm, normalization,
            write_projected=write_projected,
            write_qbf=write_qbf,
            fuse_kv_rope=fuse_kv_rope,
            split_angles=split_angles,
            write_scale_rows=wsr,
            fuse_swa_write=fuse_swa_write,
            swa_page_size=swa_page_size,
            swa_slot_dtype=swa_slot_dtype,
            write_kv=write_kv,
            skip_q8=skip_q8,
        ))
        if ok:
            _set_split_k_write_scale_rows(projection, wsr)
            if getattr(projection, "packed_qkv", None) is not None:
                from .packed_qkv import can_project

                projection.packed_qkv_direct = can_project(gemm, normalization)
        return ok

    def project_and_normalize(self, projection, source, encoded_bases, *, mma_pads=None,
                              angles=None, write_projected=False, write_qbf=True, prequantized=False,
                              swa_cache=None, swa_slots=None, swa_page_size=128, write_kv=True,
                              skip_q8=False):
        if swa_cache is None and not write_kv:
            raise ValueError("project_and_normalize requires write_kv=True when swa_cache is None")
        wsr = _get_split_k_write_scale_rows(projection, self.write_scale_rows)
        query, kv, bases = self._allocate_outputs(source.device, mma_pads)
        shape, stride, dtype = projection.output_layout
        projected = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if not prequantized:
            mxfp8.quantize_dense_rows(source, *encoded_bases, plan=projection.quantizer_plan)
        if getattr(projection, "packed_qkv", None) is not None:
            from . import packed_qkv

            if projection.packed_qkv_direct:
                partials = torch.empty((5, *shape), dtype=torch.float32, device=source.device)
                torch.ops.flare.packed_qkv_out(
                    encoded_bases[0], encoded_bases[2], projection.packed_qkv.stored, partials,
                    getattr(projection, "short_attention", False),
                )
                packed_qkv.normalize(
                    partials, *self.weights, projected, query, kv, *bases, angles, swa_cache, swa_slots,
                    swa_page_size, write_projected, write_qbf, wsr, write_kv, skip_q8,
                )
                return projected, query, kv, bases
            w_values, w_scales = packed_qkv.expanded_parts(projection.packed_qkv)
        else:
            w_values, w_scales = projection.parts[0], projection.parts[1]
        workspace = torch.empty(projection.workspace_nbytes, dtype=torch.uint8, device=source.device)
        if swa_cache is not None:
            mla_norm_mxfp8.run_reduce_norm_with_swa(
                encoded_bases[0], encoded_bases[2], w_values, w_scales,
                *self.weights, projected, workspace, query, kv, *bases, swa_cache, swa_slots,
                projection.plan.handle, self.plan.handle, swa_page_size=swa_page_size,
                angles=angles, write_projected=write_projected, write_qbf=write_qbf,
                write_scale_rows=wsr, write_kv=write_kv, skip_q8=skip_q8,
            )
        else:
            mla_norm_mxfp8.run_reduce_norm(
                encoded_bases[0], encoded_bases[2], w_values, w_scales,
                *self.weights, projected, workspace, query, kv, *bases, projection.plan.handle, self.plan.handle,
                angles=angles, write_projected=write_projected, write_qbf=write_qbf,
                write_scale_rows=wsr, skip_q8=skip_q8,
            )
        return projected, query, kv, bases

    def __call__(self, projected, *, mma_pads=None, angles=None, cos=None, sin=None):
        if self.kv_rope_dim > 0:
            if cos is None or sin is None:
                raise ValueError("MLA normalization with fused KV RoPE requires cos and sin tensors")
            if angles is not None:
                raise ValueError("MLA normalization angles cannot be combined with kv_rope_dim > 0")
            rope_kwargs = {"cos": cos, "sin": sin}
        elif self.fuse_kv_rope:
            if cos is not None or sin is not None:
                raise ValueError("MLA normalization cos/sin requires kv_rope_dim > 0")
            if angles is None:
                raise ValueError("MLA normalization with fuse_kv_rope=True requires angles tensor")
            rope_kwargs = {"angles": angles}
        else:
            if cos is not None or sin is not None:
                raise ValueError("MLA normalization cos/sin requires kv_rope_dim > 0")
            if angles is not None:
                raise ValueError("MLA normalization angles requires fuse_kv_rope=True")
            rope_kwargs = {}
        if self.query is None:
            query, kv, bases = self._allocate_outputs(projected.device, mma_pads)
            mla_norm_mxfp8.run(projected, *self.weights, query, kv, *bases, plan=self.plan, **rope_kwargs)
            return query, kv, bases
        mla_norm_mxfp8.run(projected, *self.weights, self.query, self.kv,
                            *self.encoded_bases, plan=self.plan, **rope_kwargs)
        return self.query, self.kv
