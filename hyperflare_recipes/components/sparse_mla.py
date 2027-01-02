# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared paged latent-cache writes and sparse attention with shared scratch."""

import math

import torch
from b12x.attention import sparse_mla
from b12x.preparation import PreparedCall, plan_from_handle

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer


@torch.library.custom_op("flare::sparse_mla", mutates_args=("output", "lse", "scratch"))
def _attend(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
            lengths: torch.Tensor, selected_lengths: torch.Tensor, sink: torch.Tensor | None,
            output: torch.Tensor, lse: torch.Tensor | None, scratch: torch.Tensor, handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    if isinstance(result, tuple):
        output.copy_(result[0])
        if lse is not None:
            lse.copy_(result[1])
    else:
        output.copy_(result)


@_attend.register_fake
def _fake_attend(query, cache, selected, lengths, selected_lengths, sink, output, lse, scratch, handle):
    pass


@torch.library.custom_op("flare::sparse_mla_dual", mutates_args=("output", "lse", "scratch"))
def _attend_dual(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                 lengths: torch.Tensor, selected_lengths: torch.Tensor,
                 extra_cache: torch.Tensor, extra_selected: torch.Tensor,
                 extra_selected_lengths: torch.Tensor, sink: torch.Tensor | None,
                 output: torch.Tensor, lse: torch.Tensor | None, scratch: torch.Tensor,
                 handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths,
        extra_kv_cache=extra_cache, extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    if isinstance(result, tuple):
        output.copy_(result[0])
        if lse is not None:
            lse.copy_(result[1])
    else:
        output.copy_(result)


@_attend_dual.register_fake
def _fake_attend_dual(query, cache, selected, lengths, selected_lengths,
                      extra_cache, extra_selected, extra_selected_lengths, sink,
                      output, lse, scratch, handle):
    pass


@torch.library.custom_op("flare::sparse_mla_expand", mutates_args=("expanded", "scratch"))
def _attend_and_expand(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                       lengths: torch.Tensor, selected_lengths: torch.Tensor,
                       sink: torch.Tensor | None, expand_weight: torch.Tensor,
                       expanded: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    attended = result[0] if isinstance(result, tuple) else result
    torch.bmm(attended.transpose(0, 1), expand_weight, out=expanded.transpose(0, 1))


@_attend_and_expand.register_fake
def _fake_attend_and_expand(query, cache, selected, lengths, selected_lengths, sink,
                            expand_weight, expanded, scratch, handle):
    pass


@torch.library.custom_op("flare::sparse_mla_dual_expand", mutates_args=("expanded", "scratch"))
def _attend_dual_and_expand(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                            lengths: torch.Tensor, selected_lengths: torch.Tensor,
                            extra_cache: torch.Tensor, extra_selected: torch.Tensor,
                            extra_selected_lengths: torch.Tensor, sink: torch.Tensor | None,
                            expand_weight: torch.Tensor, expanded: torch.Tensor,
                            scratch: torch.Tensor, handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths,
        extra_kv_cache=extra_cache, extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    attended = result[0] if isinstance(result, tuple) else result
    torch.bmm(attended.transpose(0, 1), expand_weight, out=expanded.transpose(0, 1))


@_attend_dual_and_expand.register_fake
def _fake_attend_dual_and_expand(query, cache, selected, lengths, selected_lengths,
                                 extra_cache, extra_selected, extra_selected_lengths, sink,
                                 expand_weight, expanded, scratch, handle):
    pass


@torch.library.custom_op("flare::sparse_mla_expand_mxfp8", mutates_args=("expanded", "scratch"))
def _attend_and_expand_mxfp8(
    query: torch.Tensor,
    cache: torch.Tensor,
    selected: torch.Tensor,
    lengths: torch.Tensor,
    selected_lengths: torch.Tensor,
    sink: torch.Tensor | None,
    b_values: torch.Tensor,
    b_scales: torch.Tensor,
    expanded: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
    bmm_handles: list[int],
    slice_starts: list[int],
    slice_ends: list[int],
) -> None:
    from b12x import gemm

    binding = sparse_mla.bind(
        plan_from_handle(handle),
        scratch=scratch,
        q=query,
        kv_cache=cache,
        selected_indices=selected,
        cache_lengths=lengths,
        selected_lengths=selected_lengths,
        attention_sink=sink,
    )
    result = sparse_mla.run(binding)
    attended = result[0] if isinstance(result, tuple) else result
    lhs = attended.transpose(0, 1)
    out_t = expanded.transpose(0, 1)
    rhs = (b_values, b_scales)
    for start, end, bmm_handle in zip(slice_starts, slice_ends, bmm_handles, strict=True):
        gemm.bmm(
            lhs[:, start:end],
            rhs,
            out_t[:, start:end],
            plan=plan_from_handle(bmm_handle),
            a_dtype="bfloat16",
            b_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=32,
            b_major="k",
            sf_axis="k",
        )


@_attend_and_expand_mxfp8.register_fake
def _fake_attend_and_expand_mxfp8(
    query,
    cache,
    selected,
    lengths,
    selected_lengths,
    sink,
    b_values,
    b_scales,
    expanded,
    scratch,
    handle,
    bmm_handles,
    slice_starts,
    slice_ends,
):
    pass


@torch.library.custom_op("flare::sparse_mla_dual_expand_mxfp8", mutates_args=("expanded", "scratch"))
def _attend_dual_and_expand_mxfp8(
    query: torch.Tensor,
    cache: torch.Tensor,
    selected: torch.Tensor,
    lengths: torch.Tensor,
    selected_lengths: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_selected: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    sink: torch.Tensor | None,
    b_values: torch.Tensor,
    b_scales: torch.Tensor,
    expanded: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
    bmm_handles: list[int],
    slice_starts: list[int],
    slice_ends: list[int],
) -> None:
    from b12x import gemm

    binding = sparse_mla.bind(
        plan_from_handle(handle),
        scratch=scratch,
        q=query,
        kv_cache=cache,
        selected_indices=selected,
        cache_lengths=lengths,
        selected_lengths=selected_lengths,
        extra_kv_cache=extra_cache,
        extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_selected_lengths,
        attention_sink=sink,
    )
    result = sparse_mla.run(binding)
    attended = result[0] if isinstance(result, tuple) else result
    lhs = attended.transpose(0, 1)
    out_t = expanded.transpose(0, 1)
    rhs = (b_values, b_scales)
    for start, end, bmm_handle in zip(slice_starts, slice_ends, bmm_handles, strict=True):
        gemm.bmm(
            lhs[:, start:end],
            rhs,
            out_t[:, start:end],
            plan=plan_from_handle(bmm_handle),
            a_dtype="bfloat16",
            b_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=32,
            b_major="k",
            sf_axis="k",
        )


@_attend_dual_and_expand_mxfp8.register_fake
def _fake_attend_dual_and_expand_mxfp8(
    query,
    cache,
    selected,
    lengths,
    selected_lengths,
    extra_cache,
    extra_selected,
    extra_selected_lengths,
    sink,
    b_values,
    b_scales,
    expanded,
    scratch,
    handle,
    bmm_handles,
    slice_starts,
    slice_ends,
):
    pass


@torch.library.custom_op("flare::sparse_mla_in_scratch", mutates_args=("scratch",))
def _attend_in_scratch(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                       lengths: torch.Tensor, selected_lengths: torch.Tensor, sink: torch.Tensor | None,
                       scratch: torch.Tensor, handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths, attention_sink=sink)
    sparse_mla.run(binding)


@_attend_in_scratch.register_fake
def _fake_attend_in_scratch(query, cache, selected, lengths, selected_lengths, sink, scratch, handle):
    pass


def _fits_in_scratch(offset: int, nbytes: int, scratch_nbytes: int, align: int = 1) -> bool:
    return 0 <= offset and offset % align == 0 and offset + nbytes <= scratch_nbytes


class PreparedLatentCacheWriter:
    """Write GLM_NEXT latent records into fixed paged storage.

    Source, slots, and cache remain live graph inputs at their captured addresses.
    Preparation invokes the writer; the bootstrap must restore cache contents
    before admitting requests. The b12x writer has a fixed configuration.
    """

    def __init__(self, source, cache, slots, *, session, name):
        self.source, self.cache, self.slots = source, cache, slots
        self.plan = sparse_mla.plan_cache_writer(source, cache, slots)
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, cache, slots), owners=(source, cache, slots))),))

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.source = self.slots = None

    def __call__(self, source=None, slots=None):
        sparse_mla.concat_and_cache_glm_next_mla(self.source if source is None else source, self.cache,
                                               self.slots if slots is None else slots, plan=self.plan)


class PreparedGlmNsaLatentCacheWriter:
    """Write 656-byte GLM_NSA FP8 latent and BF16 RoPE records into fixed paged storage.

    Latent, RoPE key, slot mapping, and cache remain live graph inputs at their
    captured addresses. Preparation invokes the writer; the bootstrap must
    restore cache contents before admitting requests.
    """

    def __init__(self, latent, k_pe, cache, slots, *, session, name):
        self.latent, self.k_pe, self.cache, self.slots = latent, k_pe, cache, slots
        self.plan = sparse_mla.plan_glm_nsa_cache_writer(latent, k_pe, cache, slots)
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(latent, k_pe, cache, slots),
                owners=(cache,))),))

    def rebind_cache(self, cache):
        """Bind replacement paged storage before capture."""
        if cache is None:
            raise ValueError("GLM_NSA cache writer rebind_cache requires a non-None tensor")
        self.cache = cache

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.latent = self.k_pe = self.slots = None

    def __call__(self, latent=None, k_pe=None, slots=None, *, cache=None):
        sparse_mla.concat_and_cache_glm_nsa_mla(
            self.latent if latent is None else latent,
            self.k_pe if k_pe is None else k_pe,
            self.cache if cache is None else cache,
            self.slots if slots is None else slots,
            plan=self.plan,
        )


class PreparedSparseMLA:
    """Attend to caller-selected physical records and copy out before arena reuse.

    Recipes supply b12x geometry, paged storage, and device selection metadata,
    including optional secondary bank storage and selection inputs when
    ``caps.has_extra_cache`` is enabled. Plans participate in session
    preparation, default plan-owned decode split autotuning, and scratch
    finalization. In bound mode, output storage must outlive this call while
    shared arena scratch can be overwritten by the next serialized operator. In
    functional mode, single-bank non-split plans whose output and optional LSE
    spans fit disjointly and aligned inside the graph-local scratch tensor
    return zero-copy views directly into that scratch tensor.
    """

    has_extra_cache: bool = False

    def __init__(self, query, cache, selected, cache_lengths, selected_lengths, output, *,
                 caps, session, name, workspace, attention_sink=None, lse=None,
                 extra_cache=None, extra_selected=None, extra_selected_lengths=None):
        if (output.shape != (*query.shape[:2], caps.v_head_dim)
                or output.dtype != torch.bfloat16 or output.device != query.device):
            raise ValueError("sparse MLA output requires BF16 [rows,heads,value_dim] on the query device")
        if bool(lse is not None) != caps.return_lse:
            raise ValueError("sparse MLA LSE output must match the plan's return_lse setting")
        if lse is not None and (lse.shape != query.shape[:2] or lse.dtype != torch.float32
                                or lse.device != query.device):
            raise ValueError("sparse MLA LSE output requires FP32 [rows,heads] on the query device")
        self.has_extra_cache = bool(getattr(caps, "has_extra_cache", False))
        extra_args = (extra_cache, extra_selected, extra_selected_lengths)
        if self.has_extra_cache:
            if any(arg is None for arg in extra_args):
                raise ValueError(
                    "dual-bank sparse MLA requires extra_cache, extra_selected, and extra_selected_lengths"
                )
        elif any(arg is not None for arg in extra_args):
            raise ValueError(
                "extra_cache, extra_selected, and extra_selected_lengths require caps.has_extra_cache=True"
            )
        self.output, self.lse = output, lse
        self.plan = sparse_mla.plan(caps)
        self.inputs = {"q": query, "kv_cache": cache, "selected_indices": selected,
            "cache_lengths": cache_lengths, "selected_lengths": selected_lengths, "attention_sink": attention_sink}
        if self.has_extra_cache:
            self.inputs.update({
                "extra_kv_cache": extra_cache,
                "extra_selected_indices": extra_selected,
                "extra_selected_lengths": extra_selected_lengths,
            })

        def prepare(state):
            storage = planned_scratch(state.scratch_specs(), workspace)
            extra = (
                {
                    "extra_kv_cache": extra_cache,
                    "extra_selected_indices": extra_selected,
                    "extra_selected_lengths": extra_selected_lengths,
                }
                if self.has_extra_cache
                else {}
            )
            runtime = state.bind(scratch=storage, q=query, kv_cache=cache, selected_indices=selected,
                cache_seqlens_int32=cache_lengths, nsa_cache_seqlens_int32=selected_lengths, **extra)
            run_kwargs = {"kv_cache": cache, "attention_sink": attention_sink}
            if self.has_extra_cache:
                run_kwargs["extra_kv_cache"] = extra_cache
            return PreparedCall(run=lambda: state.run(runtime, **run_kwargs),
                                owners=prime_owners(workspace, storage, runtime))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))

        def finalize():
            if self.output is None:
                return
            self.binding = sparse_mla.bind(self.plan,
                scratch=planned_scratch(self.plan.scratch_specs(), workspace), **self.inputs)

        self._finalize = finalize
        register_finalizer(session, finalize, workspace=workspace)

    def rebind_cache(self, cache):
        """Bind replacement paged storage before capture; the plan's max_kv_rows bounds its size."""
        self.inputs["kv_cache"] = cache
        if self._finalize is not None:
            self._finalize()

    def rebind_extra_cache(self, extra_cache):
        """Bind replacement secondary paged storage before capture for dual-bank plans."""
        if not self.has_extra_cache:
            raise ValueError("rebind_extra_cache requires caps.has_extra_cache=True")
        if extra_cache is None:
            raise ValueError("rebind_extra_cache requires a non-None tensor")
        self.inputs["extra_kv_cache"] = extra_cache
        if self._finalize is not None:
            self._finalize()

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.return_lse = self.lse is not None
        self.lse_layout = None if self.lse is None else (tuple(self.lse.shape), tuple(self.lse.stride()))
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self._scratch_output_view = None
        self._scratch_lse_view = None
        if (not self.has_extra_cache
                and len(self.scratch_layout) == 1
                and len(self.scratch_layout[0][0]) == 1
                and self.scratch_layout[0][1] == torch.uint8):
            try:
                from b12x.attention.sparse_mla._preparation import state as _mla_state

                prepared = _mla_state(self.plan, device=self.inputs["kv_cache"].device)
            except (ImportError, KeyError, AttributeError):
                prepared = None
            if prepared is not None:
                caps = prepared.caps
                layout = prepared.layout.layout
                scratch_nbytes = math.prod(self.scratch_layout[0][0])
                out_shape, out_stride, out_dtype = self.output_layout
                # Non-split plans place contiguous output_buffer and final_lse inside scratch
                # with negligible extra storage (~256 B), so returning views avoids both
                # zero-filling and copying 67+ MB per prefill attention slice.
                expected_stride = (out_shape[1] * out_shape[2], out_shape[2], 1)
                if (not layout.split and not caps.head_major_output
                        and out_dtype == caps.dtype and out_stride == expected_stride
                        and out_shape[0] <= int(caps.max_q_rows)
                        and out_shape[1] == int(caps.num_q_heads)
                        and out_shape[2] == int(caps.v_head_dim)):
                    full_out_shape = (int(caps.max_q_rows), int(caps.num_q_heads), int(caps.v_head_dim))
                    out_off = int(layout.output_offset_bytes)
                    out_bytes = full_out_shape[0] * full_out_shape[1] * full_out_shape[2] * out_dtype.itemsize
                    out_fits = _fits_in_scratch(out_off, out_bytes, scratch_nbytes, out_dtype.itemsize)
                    lse_view = None
                    if self.return_lse:
                        lse_shape, lse_stride = self.lse_layout
                        if (lse_stride == (lse_shape[1], 1)
                                and lse_shape[0] <= int(caps.max_q_rows)
                                and lse_shape[1] == int(caps.num_q_heads)):
                            full_lse_shape = (int(caps.max_q_rows), int(caps.num_q_heads))
                            lse_off = int(layout.final_lse_offset_bytes)
                            lse_bytes = full_lse_shape[0] * full_lse_shape[1] * 4
                            if _fits_in_scratch(lse_off, lse_bytes, scratch_nbytes, 4):
                                lse_view = (lse_off, lse_off + lse_bytes, full_lse_shape)
                    lse_disjoint = (
                        lse_view is not None
                        and (lse_view[1] <= out_off or out_off + out_bytes <= lse_view[0])
                    )
                    if out_fits and (not self.return_lse or lse_disjoint):
                        self._scratch_output_view = (out_off, out_off + out_bytes, full_out_shape, out_dtype)
                        self._scratch_lse_view = lse_view
        keep = ("kv_cache", "attention_sink", "extra_kv_cache") if self.has_extra_cache else ("kv_cache", "attention_sink")
        self.inputs = {key: value for key, value in self.inputs.items() if key in keep}
        self.output = self.lse = self.binding = self._finalize = None

    def __call__(self, query=None, selected=None, cache_lengths=None, selected_lengths=None, *,
                 cache=None, extra_cache=None, extra_selected=None, extra_selected_lengths=None):
        if not self.has_extra_cache and (
            extra_cache is not None or extra_selected is not None or extra_selected_lengths is not None
        ):
            raise ValueError(
                "extra_cache, extra_selected, and extra_selected_lengths require caps.has_extra_cache=True"
            )
        if self.output is None:
            scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
            resolved_cache = self.inputs["kv_cache"] if cache is None else cache
            if not self.has_extra_cache and self._scratch_output_view is not None:
                _attend_in_scratch(query, resolved_cache, selected, cache_lengths, selected_lengths,
                                   self.inputs["attention_sink"], scratch, self.plan.handle)
                rows, heads = query.shape[:2]
                out_off, out_end, out_shape, out_dtype = self._scratch_output_view
                output = scratch[out_off:out_end].view(out_dtype).view(out_shape)[:rows, :heads]
                if self.return_lse:
                    lse_off, lse_end, lse_shape = self._scratch_lse_view
                    lse = scratch[lse_off:lse_end].view(torch.float32).view(lse_shape)[:rows, :heads]
                    return output, lse
                return output
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
            lse = torch.empty_strided(*self.lse_layout, dtype=torch.float32, device=query.device) if self.return_lse else None
            if self.has_extra_cache:
                if extra_selected is None or extra_selected_lengths is None:
                    raise ValueError(
                        "functional dual-bank sparse MLA requires extra_selected and extra_selected_lengths"
                    )
                resolved_extra_cache = self.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
                _attend_dual(query, resolved_cache, selected, cache_lengths, selected_lengths,
                             resolved_extra_cache, extra_selected, extra_selected_lengths,
                             self.inputs["attention_sink"], output, lse, scratch, self.plan.handle)
            else:
                _attend(query, resolved_cache, selected, cache_lengths, selected_lengths,
                        self.inputs["attention_sink"], output, lse, scratch, self.plan.handle)
            return (output, lse) if self.return_lse else output
        result = sparse_mla.run(self.binding)
        if isinstance(result, tuple):
            self.output.copy_(result[0])
            if self.lse is not None:
                self.lse.copy_(result[1])
        else:
            self.output.copy_(result)
        return self.output

    def attend_and_expand(self, query, selected, cache_lengths, selected_lengths, expand_weight, *,
                          cache=None, extra_cache=None, extra_selected=None, extra_selected_lengths=None):
        """Attend and immediately project V heads from scratch without zeroing or copying the latent output."""
        from hyperflare_recipes.components.linear import BatchedQuantizedProjection

        if self.output is not None or self.return_lse:
            raise RuntimeError("attend_and_expand requires functional sparse MLA without LSE")
        if not self.has_extra_cache and (
            extra_cache is not None or extra_selected is not None or extra_selected_lengths is not None
        ):
            raise ValueError(
                "extra_cache, extra_selected, and extra_selected_lengths require caps.has_extra_cache=True"
            )
        rows, heads, _ = self.output_layout[0]
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        resolved_cache = self.inputs["kv_cache"] if cache is None else cache
        if isinstance(expand_weight, BatchedQuantizedProjection):
            if expand_weight.expanded is not None:
                expand_tensor = expand_weight.expanded
            else:
                b_values, b_scales = expand_weight.weight
                if b_scales.dtype == torch.float8_e8m0fnu:
                    b_scales = b_scales.view(torch.uint8)
                v_dim = int(b_values.shape[1])
                expanded = torch.empty((rows, heads, v_dim), dtype=self.output_layout[2], device=query.device)
                bmm_handles = [int(p.handle) for p in expand_weight.plans]
                slice_starts = [int(s) for s, _ in expand_weight.slices]
                slice_ends = [int(e) for _, e in expand_weight.slices]
                if self.has_extra_cache:
                    if extra_selected is None or extra_selected_lengths is None:
                        raise ValueError(
                            "dual-bank attend_and_expand requires extra_selected and extra_selected_lengths"
                        )
                    resolved_extra_cache = self.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
                    _attend_dual_and_expand_mxfp8(
                        query, resolved_cache, selected, cache_lengths, selected_lengths,
                        resolved_extra_cache, extra_selected, extra_selected_lengths,
                        self.inputs["attention_sink"], b_values, b_scales, expanded, scratch,
                        self.plan.handle, bmm_handles, slice_starts, slice_ends,
                    )
                    return expanded
                _attend_and_expand_mxfp8(
                    query, resolved_cache, selected, cache_lengths, selected_lengths,
                    self.inputs["attention_sink"], b_values, b_scales, expanded, scratch,
                    self.plan.handle, bmm_handles, slice_starts, slice_ends,
                )
                return expanded
        else:
            expand_tensor = expand_weight
        expanded = torch.empty((rows, heads, expand_tensor.shape[2]), dtype=self.output_layout[2], device=query.device)
        if self.has_extra_cache:
            if extra_selected is None or extra_selected_lengths is None:
                raise ValueError(
                    "dual-bank attend_and_expand requires extra_selected and extra_selected_lengths"
                )
            resolved_extra_cache = self.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
            _attend_dual_and_expand(query, resolved_cache, selected, cache_lengths, selected_lengths,
                                    resolved_extra_cache, extra_selected, extra_selected_lengths,
                                    self.inputs["attention_sink"], expand_tensor, expanded, scratch,
                                    self.plan.handle)
            return expanded
        _attend_and_expand(query, resolved_cache, selected, cache_lengths, selected_lengths,
                           self.inputs["attention_sink"], expand_tensor, expanded, scratch,
                           self.plan.handle)
        return expanded

    def attend_in_scratch(self):
        """Attend without copying out: the output (and LSE) alias arena scratch at fixed addresses.

        The caller must consume them before the next operator that uses the arena.
        """
        result = sparse_mla.run(self.binding)
        if isinstance(result, tuple):
            return result if self.lse is not None else (result[0], None)
        return result, None
