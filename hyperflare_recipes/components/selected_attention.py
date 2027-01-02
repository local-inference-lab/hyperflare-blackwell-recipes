# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared b12x paged GQA over caller-selected logical token positions."""

from dataclasses import dataclass, replace

import torch
from b12x.attention import paged
from b12x.attention.qsa import (
    compile_sparse_paged_gqa,
    launch_sparse_paged_gqa,
    split_row_limit,
)
from b12x.preparation import (
    CompileJob,
    PreparedCall,
    attach_programs,
    compile_only_launches,
    load_programs,
    program_cache,
    scratch_buffer_spec,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from ._cuda_device import cuda_device_context
from .native_operator import native_contract, native_plan


def tensor_facts(tensor):
    return tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype).removeprefix("torch.")


def metadata_tensor(facts):
    shape, stride, dtype = facts
    return torch.empty_strided(shape, stride, dtype=getattr(torch, dtype), device="meta")


# Direct selected-position attention launches rows * kv_heads CTAs without
# partial-output merge scratch. Exposing direct tactics alongside split tactics
# starting at 64 CTAs lets autotuning pick direct on smaller-SM GPUs (such as
# 48-SM GB10 at M=64..128 with kv_heads=1 or M=32..64 with kv_heads=2) while
# keeping small decode batches split-only and preserving split defaults when
# autotune=False.
_MIN_DIRECT_CTAS = 64


def _is_contiguous_facts(facts):
    shape, stride, _ = facts
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride), strict=True):
        if size > 1 and step != expected:
            return False
        expected *= size
    return True


def _is_page_token_head_facts(facts):
    shape, stride, _ = facts
    if len(shape) != 4 or stride[3] != 1:
        return False
    _, page_size, kv_heads, inner_dim = shape
    page_stride, token_stride, head_stride, _ = stride
    if min(page_stride, token_stride, head_stride) <= 0:
        return False
    token_span = (kv_heads - 1) * head_stride + inner_dim
    page_span = (page_size - 1) * token_stride + token_span
    return head_stride >= inner_dim and token_stride >= token_span and page_stride >= page_span


@dataclass(frozen=True)
class Query:
    operands: tuple
    output_gate: tuple | None = None
    key_scales: tuple | None = None
    value_scales: tuple | None = None
    return_lse: bool = False
    output_contiguous: bool = True

    @property
    def rows(self):
        return self.operands[0][0][0]

    @property
    def direct(self):
        return self.rows > split_row_limit(self.operands[1][0][2])

    @property
    def allows_direct(self):
        if self.direct:
            return True
        kv_heads = self.operands[1][0][2]
        if kv_heads <= 0 or self.rows * kv_heads < _MIN_DIRECT_CTAS:
            return False
        return (
            self.output_contiguous
            and _is_contiguous_facts(self.operands[0])
            and _is_page_token_head_facts(self.operands[1])
            and _is_page_token_head_facts(self.operands[2])
        )

    @property
    def supports_fp8_direct(self):
        if not self.allows_direct or self.return_lse:
            return False
        q_shape, _, q_dtype = self.operands[0]
        k_shape, _, k_dtype = self.operands[1]
        v_shape, _, v_dtype = self.operands[2]
        sel_shape = self.operands[4][0]
        if q_dtype != "bfloat16" or k_dtype != "float8_e4m3fn" or v_dtype != "float8_e4m3fn":
            return False
        if q_shape[-1] != 256 or k_shape[-1] != 256 or v_shape[-1] != 256:
            return False
        if k_shape[2] <= 0 or q_shape[1] % k_shape[2] != 0 or q_shape[1] // k_shape[2] > 16:
            return False
        if len(sel_shape) > 2 and sel_shape[1] != 1:
            return False
        if self.key_scales is None and self.value_scales is None:
            return True
        if self.key_scales is None or self.value_scales is None:
            return False
        ks_shape, _, ks_dtype = self.key_scales
        vs_shape, _, vs_dtype = self.value_scales
        return (
            ks_dtype == "float32"
            and vs_dtype == "float32"
            and ks_shape == (*k_shape[:-1], 2)
            and vs_shape == (*v_shape[:-1], 2)
        )


def _direct_tactics(query):
    tactics = tuple((1, warps, False) for warps in (4, 2, 1))
    return tactics + ((1, 2, True),) if query.supports_fp8_direct else tactics


def _tactics(query):
    if query.direct:
        return _direct_tactics(query)
    tactics = tuple((n, 2, False) for n in (4, 8, 16, 32, 64))
    return tactics + _direct_tactics(query) if query.allows_direct else tactics


CONTRACT = native_contract(
    component_id="flare.selected_gqa", query_type=Query, tactics=_tactics, semantic_version=5
)


@program_cache(scope="preparation")
def compile_attention(
    operands,
    gate_facts,
    warps,
    ordinal,
    selected_forward_fp8=False,
    key_scales_facts=None,
    value_scales_facts=None,
    return_lse=False,
):
    q, k, v, requests, selected = map(metadata_tensor, operands)
    lse_kwargs = {"return_lse": True} if bool(return_lse) else {}
    with torch.cuda.device(ordinal), compile_only_launches():
        return compile_sparse_paged_gqa(query=q, key_cache=k, value_cache=v,
            request_ids=requests, selected_positions=selected, direct_kv_warps=warps,
            selected_forward_fp8=selected_forward_fp8,
            output_gate=metadata_tensor(gate_facts) if gate_facts is not None else None,
            key_scales=metadata_tensor(key_scales_facts) if key_scales_facts is not None else None,
            value_scales=metadata_tensor(value_scales_facts) if value_scales_facts is not None else None,
            **lse_kwargs)


@dataclass(frozen=True)
class State:
    query: Query
    tactic: tuple
    programs: dict


def _run(query, key, value, pages, requests, positions, selected, output, output_gate, descale, scratch, state,
         key_scales=None, value_scales=None, output_lse=None):
    rows, heads, dim = query.shape
    splits, warps, selected_forward_fp8 = state.tactic
    is_direct = splits == 1
    partial = lse = None
    if not is_direct:
        size = rows * splits * heads * dim
        values = scratch.view(torch.float32)
        partial = values[:size].view(rows, splits, heads, dim)
        lse = values[size:size + rows * splits * heads].view(rows, splits, heads)
    k_descale = None if key_scales is not None else descale
    v_descale = None if value_scales is not None else descale
    lse_kwargs = {"output_lse": output_lse} if output_lse is not None else {}
    with cuda_device_context(query.device, tensor=query):
        launch_sparse_paged_gqa(query=query, key_cache=key, value_cache=value, block_table=pages,
            request_ids=requests, query_positions=positions, selected_positions=selected, output=output,
            partial_output=partial, partial_lse=lse, softmax_scale=dim ** -.5, block_n=16,
            splits=splits, direct_kv_warps=warps, selected_forward_fp8=selected_forward_fp8,
            direct=is_direct, output_gate=output_gate, k_descale=k_descale, v_descale=v_descale,
            key_scales=key_scales, value_scales=value_scales, _prepared=state.programs, **lse_kwargs)


@torch.library.custom_op("flare::selected_gqa", mutates_args=("output", "output_lse", "scratch"))
def _execute(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, pages: torch.Tensor,
             requests: torch.Tensor, positions: torch.Tensor, selected: torch.Tensor,
             output: torch.Tensor, output_gate: torch.Tensor | None, descale: torch.Tensor | None,
             scratch: torch.Tensor, handle: int,
             key_scales: torch.Tensor | None = None, value_scales: torch.Tensor | None = None,
             output_lse: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    _run(query, key, value, pages, requests, positions, selected, output, output_gate, descale, scratch,
         require_prepared(plan, plan.component_id, query.device),
         key_scales=key_scales, value_scales=value_scales, output_lse=output_lse)


@_execute.register_fake
def _fake(query, key, value, pages, requests, positions, selected, output, output_gate, descale, scratch, handle,
          key_scales=None, value_scales=None, output_lse=None):
    pass


class PreparedSelectedAttention:
    key_scales = None
    value_scales = None
    output_lse = None
    lse_layout = None
    scale_caches = (None, None)

    def __init__(self, query, key, value, pages, requests, positions, selected, output, *,
                 output_gate=None, output_lse=None, key_scales=None, value_scales=None, session, workspace, name):
        if (key_scales is None) != (value_scales is None):
            raise ValueError("key_scales and value_scales must be provided together")
        if output_lse is not None and (
            output_lse.ndim != 2
            or int(output_lse.shape[0]) < int(query.shape[0])
            or int(output_lse.shape[1]) != int(query.shape[1])
            or output_lse.dtype != torch.float32
            or not output_lse.is_contiguous()
            or output_lse.device != query.device
        ):
            raise ValueError("output_lse must be contiguous float32 [>=rows, heads] on the query device")
        self.arguments = query, key, value, pages, requests, positions, selected, output
        paged.validate_output_gate(output_gate, query)
        self.output_gate = output_gate
        self.output_lse = output_lse
        self.key_scales = key_scales
        self.value_scales = value_scales
        self.descale = None if key_scales is not None else persistent_empty((1,), torch.float32, query.device).fill_(1)
        q = Query(tuple(tensor_facts(x) for x in (query, key, value, requests, selected)),
                  tensor_facts(output_gate) if output_gate is not None else None,
                  tensor_facts(key_scales) if key_scales is not None else None,
                  tensor_facts(value_scales) if value_scales is not None else None,
                  return_lse=output_lse is not None,
                  output_contiguous=output.is_contiguous())
        if q.return_lse:
            extra_args = (q.key_scales, q.value_scales, True)
        elif q.key_scales is not None:
            extra_args = (q.key_scales, q.value_scales)
        else:
            extra_args = ()

        device, heads, dim = query.device, query.shape[1], query.shape[2]

        def materialize(tactic):
            programs = compile_attention(
                q.operands, q.output_gate, tactic[1], device.index, tactic[2], *extra_args
            )
            with cuda_device_context(device):
                load_programs(programs)
            return attach_programs(State(q, tactic, programs), *programs.values())

        self.plan = native_plan(contract=CONTRACT, query=q, device=query.device,
            scratch_bytes=lambda t: 0 if t[0] == 1 else q.rows * t[0] * heads * (dim + 1) * 4,
            materialize=materialize, compile_jobs=lambda t, d: (CompileJob.create(
                "hyperflare_recipes.components.selected_attention:compile_attention",
                q.operands, q.output_gate, t[1], CompileJob.DEVICE_ORDINAL, t[2], *extra_args),))

        declaration, declaration_gate = self.arguments, self.output_gate
        declaration_scales = (self.key_scales, self.value_scales)
        declaration_lse = self.output_lse

        def call(state, benchmark=False):
            args, gate, lse = declaration, declaration_gate, declaration_lse
            produce = None
            if benchmark:
                def inputs():
                    a, k, v, pt, r, pos, ids, out = declaration
                    a, pt, r, pos, ids, out = (torch.empty_like(x) for x in (a, pt, r, pos, ids, out))
                    a.normal_(std=.2)
                    pt.zero_()
                    r.zero_()
                    length = min(4096, pt.shape[1] * key.shape[1])
                    pos.fill_(length - 1)
                    indices = torch.arange(ids.shape[-1], device=ids.device)
                    ids.copy_(torch.where(indices < length, indices, -1))
                    return (a, k, v, pt, r, pos, ids, out), a.clone()
                args, seed = benchmark_resource(session, ("selected_gqa", name), inputs)
                produce = lambda: args[0].copy_(seed)
                if gate is not None:
                    gate = benchmark_resource(session, ("selected_gqa_gate", name),
                        lambda: torch.empty_strided(output_gate.shape, output_gate.stride(),
                            device=output_gate.device, dtype=output_gate.dtype).normal_())
                if lse is not None:
                    lse = benchmark_resource(session, ("selected_gqa_lse", name),
                        lambda: torch.empty_like(declaration_lse))
            nbytes = 0 if state.tactic[0] == 1 else q.rows * state.tactic[0] * query.shape[1] * (query.shape[2] + 1) * 4
            scratch = planned_scratch((scratch_buffer_spec(CONTRACT.component_id, nbytes=nbytes,
                                                          device=query.device),), workspace)
            return PreparedCall(
                run=lambda: _run(*args, gate, self.descale, scratch, state, *declaration_scales, output_lse=lse),
                output=args[-1], produce=produce,
                owners=prime_owners(workspace, scratch, (args, gate, declaration_scales, lse)),
            )

        declare(session, (self.plan.request(name=name, prepare_call=lambda state: replace(call(state, True), owners=()),
            benchmark_call=lambda state: call(state, True)),))
        register_finalizer(session, lambda: self._bind(workspace), workspace=workspace)

    def _bind(self, workspace):
        self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)

    def functional(self, *, session):
        self.cache = self.arguments[1:3]
        self.scale_caches = (self.key_scales, self.value_scales)
        self.output_layout = tuple(self.arguments[-1].shape), tuple(self.arguments[-1].stride())
        self.lse_layout = (
            None
            if self.output_lse is None
            else (tuple(self.output_lse.shape), tuple(self.output_lse.stride()), self.output_lse.dtype)
        )
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.arguments = self.output_gate = self.output_lse = self.scratch = self.key_scales = self.value_scales = None

    def __call__(self, query=None, pages=None, requests=None, positions=None, selected=None, *, output_gate=None):
        if self.arguments is not None:
            _execute(*self.arguments, self.output_gate, self.descale, self.scratch, self.plan.handle,
                     self.key_scales, self.value_scales, self.output_lse)
            return self.arguments[-1] if self.output_lse is None else (self.arguments[-1], self.output_lse)
        output = torch.empty_strided(*self.output_layout, dtype=query.dtype, device=query.device).zero_()
        output_lse = (
            None
            if self.lse_layout is None
            else torch.empty_strided(self.lse_layout[0], self.lse_layout[1], dtype=self.lse_layout[2], device=query.device)
        )
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        _execute(query, *self.cache, pages, requests, positions, selected, output, output_gate,
                 self.descale, scratch, self.plan.handle, *self.scale_caches, output_lse)
        return output if output_lse is None else (output, output_lse)
