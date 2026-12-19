# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite varlen-attention operands with one full-capacity sequence."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from .resources import candidate_inputs, restore_seed, tensor_byte_span, vmm_span_is_backed


@dataclass(frozen=True)
class AttentionBenchmarkInputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    seed_q: torch.Tensor
    seed_k: torch.Tensor
    seed_v: torch.Tensor
    cu_seqlens_q: torch.Tensor
    out: torch.Tensor | None = None

    @property
    def nbytes(self):
        return sum({value.untyped_storage()._cdata: value.untyped_storage().nbytes()
                    for value in vars(self).values() if value is not None}.values())

    def produce(self):
        restored = set()
        for value, seed in ((self.q, self.seed_q), (self.k, self.seed_k), (self.v, self.seed_v)):
            storage = value.untyped_storage()._cdata
            if storage not in restored:
                restore_seed(value, seed)
                restored.add(storage)


def attention_benchmark_inputs(arguments, *, reuse_disposable=False):
    """Build finite QKV and one full-capacity image for attention tuning."""
    query = arguments["q"]
    out = arguments.get("out")
    private_out = None
    if out is not None and out.is_cuda and out.numel():
        out_lo, out_hi, _, _ = tensor_byte_span(out)
        if not vmm_span_is_backed(out_lo, out_hi, device=out.device):
            private_out = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype, device=out.device)
            out_lo, out_hi, _, _ = tensor_byte_span(private_out)
    else:
        out_lo = out_hi = 0
    generator = torch.Generator(device=query.device).manual_seed(89017)
    result, groups = {}, {}
    for name in ("q", "k", "v"):
        source = arguments[name]
        groups.setdefault(source.untyped_storage()._cdata, []).append((name, source))
    backings = []
    for operands in groups.values():
        first = min(source.storage_offset() for _, source in operands)
        last = max(source.storage_offset() + 1 + sum((size - 1) * stride
                   for size, stride in zip(source.shape, source.stride(), strict=True))
                   for _, source in operands)
        source = operands[0][1]
        byte_start = first * source.element_size()
        byte_end = last * source.element_size()
        need_bytes = byte_end - byte_start
        borrow = False
        if reuse_disposable and source.is_cuda:
            base = source.untyped_storage().data_ptr()
            lo, hi = base + byte_start, base + byte_end
            if out is None or out.device != source.device or hi <= out_lo or out_hi <= lo:
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(source.device)
                except Exception:
                    free_bytes = None
                borrow = (
                    free_bytes is not None and free_bytes < need_bytes + (256 << 20)
                    and vmm_span_is_backed(lo, hi, device=source.device)
                )
        if borrow:
            slice_storage = source.untyped_storage()[byte_start:byte_end]
            backing = torch.empty(0, dtype=source.dtype, device=source.device).set_(
                slice_storage, 0, (last - first,)
            )
            backing.zero_()
        else:
            backing = torch.zeros(last - first, dtype=source.dtype, device=source.device)
        for name, source in operands:
            value = backing.as_strided(source.shape, source.stride(), source.storage_offset() - first)
            result[name] = value
        backings.append((backing, operands, first))
    for name in ("q", "k", "v"):
        result[name].normal_(generator=generator)
    for backing, operands, first in backings:
        seed = torch.empty(backing.shape, dtype=backing.dtype, device="cpu", pin_memory=backing.is_cuda)
        seed.copy_(backing)
        for name, source in operands:
            result[f"seed_{name}"] = seed.as_strided(source.shape, source.stride(), source.storage_offset() - first)
    count = arguments["cu_seqlens_q"].numel()
    maximum = arguments["max_seqlen_q"]
    if (count - 1) * maximum < query.shape[0]:
        raise ValueError("attention benchmark segments cannot hold the prepared query rows")
    lengths = (torch.arange(count, device=query.device, dtype=torch.int32) * maximum).clamp_max(query.shape[0])
    return AttentionBenchmarkInputs(**result, cu_seqlens_q=lengths, out=private_out)


def input_factory(arguments, *, storage=None, session=None):
    def allocate():
        with (nullcontext() if storage is None else storage.transient(allow_pinned=True)):
            return attention_benchmark_inputs(arguments, reuse_disposable=storage is not None)

    return candidate_inputs(allocate, session=session)


def benchmark_call(state, *, arguments, inputs, workspace):
    """Reuse the caller's output only while its backing is available."""
    inputs = inputs()
    arguments = {**arguments, **{key: getattr(inputs, key)
                                  for key in ("q", "k", "v", "cu_seqlens_q")}}
    if inputs.out is not None:
        arguments["out"] = inputs.out
    scratch = planned_scratch(state.scratch_plan.scratch_specs(), workspace)
    binding = state.bind(scratch=scratch, **arguments)
    return PreparedCall(run=lambda: state.run(binding), produce=inputs.produce,
                        owners=(inputs, scratch, binding))
