# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared paged latent-cache writes and sparse attention with shared scratch."""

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


@torch.library.custom_op("flare::sparse_mla_raw_lse", mutates_args=("output", "lse", "scratch"))
def _attend_raw_lse(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                    lengths: torch.Tensor, selected_lengths: torch.Tensor, sink: torch.Tensor | None,
                    output: torch.Tensor, lse: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    output.copy_(result[0])
    lse.copy_(result[1])


@_attend_raw_lse.register_fake
def _fake_attend_raw_lse(query, cache, selected, lengths, selected_lengths, sink, output, lse, scratch, handle):
    pass


@torch.library.custom_op("flare::sparse_mla_dual_raw_lse", mutates_args=("output", "lse", "scratch"))
def _attend_dual_raw_lse(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                         lengths: torch.Tensor, selected_lengths: torch.Tensor,
                         extra_cache: torch.Tensor, extra_selected: torch.Tensor,
                         extra_selected_lengths: torch.Tensor, sink: torch.Tensor | None,
                         output: torch.Tensor, lse: torch.Tensor, scratch: torch.Tensor,
                         handle: int) -> None:
    binding = sparse_mla.bind(plan_from_handle(handle), scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths,
        extra_kv_cache=extra_cache, extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_selected_lengths, attention_sink=sink)
    result = sparse_mla.run(binding)
    output.copy_(result[0])
    lse.copy_(result[1])


@_attend_dual_raw_lse.register_fake
def _fake_attend_dual_raw_lse(query, cache, selected, lengths, selected_lengths,
                              extra_cache, extra_selected, extra_selected_lengths, sink,
                              output, lse, scratch, handle):
    pass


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
                owners=(latent, k_pe, cache, slots))),))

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
    finalization. Output storage must outlive this call; scratch can be
    overwritten by the next serialized operator.
    """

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
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device).zero_()
            lse = torch.empty_strided(*self.lse_layout, dtype=torch.float32, device=query.device).zero_() if self.return_lse else None
            scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
            resolved_cache = self.inputs["kv_cache"] if cache is None else cache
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

    def attend_raw_lse(self, query, selected, cache_lengths, selected_lengths, *,
                       cache=None, extra_cache=None, extra_selected=None, extra_selected_lengths=None):
        """Attend and return ``(output, lse)`` without pre-zeroing output/lse buffers.

        Safe on SM120 GLM_NSA sparse MLA because the kernel unconditionally writes
        ``out = 0.0`` and ``lse = -inf`` for rows with ``selected_lengths == 0``.
        Eliminates 2 memset CUDA Graph nodes per attention call.
        """
        if self.output is not None or not self.return_lse:
            raise RuntimeError("attend_raw_lse requires functional sparse MLA with return_lse=True")
        if not self.has_extra_cache and (
            extra_cache is not None or extra_selected is not None or extra_selected_lengths is not None
        ):
            raise ValueError(
                "extra_cache, extra_selected, and extra_selected_lengths require caps.has_extra_cache=True"
            )
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        lse = torch.empty_strided(*self.lse_layout, dtype=torch.float32, device=query.device)
        scratch, = (torch.empty(s_shape, dtype=s_dtype, device=query.device) for s_shape, s_dtype in self.scratch_layout)
        resolved_cache = self.inputs["kv_cache"] if cache is None else cache
        if self.has_extra_cache:
            if extra_selected is None or extra_selected_lengths is None:
                raise ValueError(
                    "functional dual-bank sparse MLA requires extra_selected and extra_selected_lengths"
                )
            resolved_extra_cache = self.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
            _attend_dual_raw_lse(query, resolved_cache, selected, cache_lengths, selected_lengths,
                                 resolved_extra_cache, extra_selected, extra_selected_lengths,
                                 self.inputs["attention_sink"], output, lse, scratch, self.plan.handle)
        else:
            _attend_raw_lse(query, resolved_cache, selected, cache_lengths, selected_lengths,
                            self.inputs["attention_sink"], output, lse, scratch, self.plan.handle)
        return output, lse

    def attend_and_expand(self, query, selected, cache_lengths, selected_lengths, expand_weight, *,
                          cache=None, extra_cache=None, extra_selected=None, extra_selected_lengths=None):
        """Attend and immediately project V heads from scratch without zeroing or copying the latent output."""
        if self.output is not None or self.return_lse:
            raise RuntimeError("attend_and_expand requires functional sparse MLA without LSE")
        if not self.has_extra_cache and (
            extra_cache is not None or extra_selected is not None or extra_selected_lengths is not None
        ):
            raise ValueError(
                "extra_cache, extra_selected, and extra_selected_lengths require caps.has_extra_cache=True"
            )
        rows, heads, _ = self.output_layout[0]
        expanded = torch.empty((rows, heads, expand_weight.shape[2]), dtype=self.output_layout[2], device=query.device)
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        resolved_cache = self.inputs["kv_cache"] if cache is None else cache
        if self.has_extra_cache:
            if extra_selected is None or extra_selected_lengths is None:
                raise ValueError(
                    "dual-bank attend_and_expand requires extra_selected and extra_selected_lengths"
                )
            resolved_extra_cache = self.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
            _attend_dual_and_expand(query, resolved_cache, selected, cache_lengths, selected_lengths,
                                    resolved_extra_cache, extra_selected, extra_selected_lengths,
                                    self.inputs["attention_sink"], expand_weight, expanded, scratch,
                                    self.plan.handle)
            return expanded
        _attend_and_expand(query, resolved_cache, selected, cache_lengths, selected_lengths,
                           self.inputs["attention_sink"], expand_weight, expanded, scratch,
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
