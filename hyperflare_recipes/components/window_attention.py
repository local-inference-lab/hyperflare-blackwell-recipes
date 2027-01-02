# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged attention over circular continuations and private candidate sequences."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
import math

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from b12x.attention import paged
from b12x.preparation import (
    CompileJob,
    PreparedCall,
    attach_programs,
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
from .selected_attention import metadata_tensor, tensor_facts
from .window_staging import mixed_window_tile


def stage_windows(history, values, output, metadata, *, counts=None, first_position=0, scale=None):
    """Linearize circular prefixes and append packed candidates into caller storage."""
    if scale is not None and (not isinstance(scale, torch.Tensor) or scale.numel() != 1 or not scale.is_floating_point()):
        raise ValueError("window staging scale must be a single-element floating-point tensor")
    m = metadata
    rows, window = m.starts.numel(), history.shape[1]
    capacity = output.shape[0] * output.shape[1] // rows
    offsets = torch.arange(capacity, device=values.device)[None, :]
    first = (m.starts - window).clamp_min(first_position)[:, None]
    positions = first + offsets
    indices = (m.query_start_loc[:-1, None] + positions - m.starts[:, None]).clamp(0, values.shape[0] - 1)
    counts = m.lengths if counts is None else counts
    valid = (m.lengths[:, None] > 0) & (positions < (m.starts + counts)[:, None])
    if output.dtype == torch.float8_e4m3fn and scale is not None:
        inv_scale = (1.0 / scale.float()).reshape(1, 1, 1, 1)
        previous = history[m.state_rows[:, None], positions.remainder(window)].float()
        if history.dtype != torch.float8_e4m3fn:
            previous = (previous * inv_scale).clamp(-448.0, 448.0)
        current = (values[indices].float() * inv_scale).clamp(-448.0, 448.0)
        staged = torch.where(valid[:, :, None, None],
            torch.where((positions < m.starts[:, None])[:, :, None, None], previous, current), 0.0)
        output.view(rows, capacity, *values.shape[1:]).copy_(staged.to(output.dtype))
        return
    previous = history[m.state_rows[:, None], positions.remainder(window)].to(values.dtype)
    current = values[indices]
    staged = torch.where(valid[:, :, None, None],
        torch.where((positions < m.starts[:, None])[:, :, None, None], previous, current), 0)
    if output.dtype == torch.float8_e4m3fn:
        staged = staged.clamp(-448, 448)
    output.view(rows, capacity, *values.shape[1:]).copy_(staged.to(output.dtype))


def commit_window(history, values, row, start, length, *, scale=None):
    """Retain the final window with token positions selecting their circular slots."""
    if scale is not None and (not isinstance(scale, torch.Tensor) or scale.numel() != 1 or not scale.is_floating_point()):
        raise ValueError("window commit scale must be a single-element floating-point tensor")
    offsets = torch.arange(history.shape[1], device=values.device)
    end = start + length
    positions = end - 1 - (end - 1 - offsets).remainder(history.shape[1])
    rows = row.expand_as(offsets)
    mask = ((positions >= start) & (positions < end))[:, None, None]
    if history.dtype == torch.float8_e4m3fn and scale is not None:
        inv_scale = (1.0 / scale.float()).reshape(1, 1, 1)
        current = (values[(positions - start).clamp(0, values.shape[0] - 1)].float() * inv_scale).clamp(-448.0, 448.0)
        previous = history[rows, offsets].float()
        committed = torch.where(mask, current, previous)
        history[rows, offsets] = committed.to(history.dtype)
        return
    current = values[(positions - start).clamp(0, values.shape[0] - 1)]
    previous = history[rows, offsets].to(values.dtype)
    committed = torch.where(mask, current, previous)
    if history.dtype == torch.float8_e4m3fn:
        committed = committed.clamp(-448, 448)
    history[rows, offsets] = committed.to(history.dtype)


def circular_kv_commit_grid(rows, key_tokens, window, width, max_tokens, *, mixed_decode_width=None, block=256):
    """Bound the work per request by the number of candidate tokens its ring can retain."""
    long_tokens = min(window, max_tokens, key_tokens)
    blocks = triton.cdiv(width, block)
    if rows > 1 and mixed_decode_width is not None:
        if type(mixed_decode_width) is not int or mixed_decode_width < 1:
            raise ValueError("mixed decode width must be a positive integer")
        short_tokens = min(window, mixed_decode_width, key_tokens)
        if long_tokens > short_tokens:
            return long_tokens + (rows - 1) * short_tokens, 1, blocks
    return rows, long_tokens, blocks


@triton.jit
def _commit_circular_kv(
    Keys,
    Values,
    HistoryKeys,
    HistoryValues,
    Starts,
    Begins,
    Counts,
    StateRows,
    HKS: tl.constexpr,
    HVS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    CLAMP_FP8: tl.constexpr,
    BLOCK: tl.constexpr,
    EVICT_LOADS: tl.constexpr,
    PromptRow=None,
    ROWS: tl.constexpr = 1,
    LONG_TOKENS: tl.constexpr = 0,
    SHORT_TOKENS: tl.constexpr = 0,
):
    if SHORT_TOKENS:
        request, distance, _ = mixed_window_tile(PromptRow, ROWS, LONG_TOKENS, SHORT_TOKENS)
    else:
        request, distance = tl.program_id(0), tl.program_id(1)
    dim = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(Starts + request).to(tl.int64)
    count = tl.load(Counts + request).to(tl.int64)
    begin = tl.load(Begins + request).to(tl.int64)
    state = tl.load(StateRows + request).to(tl.int64)
    end = start + count
    absolute = end - 1 - distance
    ring_slot = absolute % WINDOW
    valid = (state > 0) & (count > 0) & (absolute >= start) & (dim < WIDTH)
    src_row = begin + absolute - start
    if EVICT_LOADS:
        k_val = tl.load(Keys + src_row * KS + dim, valid, other=0.0, eviction_policy="evict_first")
        v_val = tl.load(Values + src_row * VS + dim, valid, other=0.0, eviction_policy="evict_first")
    else:
        k_val = tl.load(Keys + src_row * KS + dim, valid, other=0.0)
        v_val = tl.load(Values + src_row * VS + dim, valid, other=0.0)
    if CLAMP_FP8:
        k_val = tl.clamp(k_val.to(tl.float32), -448.0, 448.0)
        v_val = tl.clamp(v_val.to(tl.float32), -448.0, 448.0)
    tl.store(HistoryKeys + state * HKS + ring_slot * WIDTH + dim, k_val, valid)
    tl.store(HistoryValues + state * HVS + ring_slot * WIDTH + dim, v_val, valid)


def commit_circular_kv(key, value, history_key, history_value, metadata, counts=None):
    """Batched circular KV commit for accepted prefixes across all active requests."""
    if key.ndim != 3 or value.shape != key.shape or history_key.ndim != 4 or history_value.shape != history_key.shape:
        raise ValueError("circular KV commit requires 3D candidate and 4D circular history tensors with matching shapes")
    if history_key.shape[2:] != key.shape[1:] or history_key.dtype != history_value.dtype:
        raise ValueError("circular KV commit requires matching head geometry and history dtypes")
    counts = metadata.lengths if counts is None else counts
    width = key.shape[1] * key.shape[2]
    flat_k, flat_v = key.reshape(key.shape[0], width), value.reshape(value.shape[0], width)
    window = history_key.shape[1]
    if (
        history_key.stride(1) != width
        or history_value.stride(1) != width
        or history_key.stride(2) != history_key.shape[3]
        or history_value.stride(2) != history_value.shape[3]
        or history_key.stride(-1) != 1
        or history_value.stride(-1) != 1
    ):
        raise ValueError("circular KV history slots must be contiguous along (kv_heads, head_dim)")
    if flat_k.stride(-1) != 1 or flat_v.stride(-1) != 1:
        raise ValueError("circular KV candidate rows must be contiguous")
    if (
        counts.ndim != 1
        or counts.numel() != metadata.starts.numel()
        or metadata.state_rows.numel() != counts.numel()
        or metadata.query_start_loc.numel() != counts.numel() + 1
    ):
        raise ValueError("circular KV commit counts and metadata row lengths must match")
    clamp_fp8 = history_key.dtype == torch.float8_e4m3fn
    max_tokens = getattr(metadata, "max_query_tokens", key.shape[0])
    rows = counts.numel()
    prompt_row = getattr(metadata, "mixed_prompt_row", None)
    decode_width = getattr(metadata, "mixed_decode_width", None) if prompt_row is not None else None
    grid = circular_kv_commit_grid(rows, key.shape[0], window, width, max_tokens, mixed_decode_width=decode_width)
    # Only the flattened mixed grid has more than one program per row on the first axis.
    if grid[0] > rows:
        if (not isinstance(prompt_row, torch.Tensor) or prompt_row.numel() != 1 or prompt_row.ndim > 1
                or prompt_row.dtype not in (torch.int32, torch.int64) or prompt_row.device != key.device):
            raise ValueError("mixed_prompt_row must be a single int32 or int64 tensor on the candidate device")
        long_tokens = min(window, max_tokens, key.shape[0])
        short_tokens = decode_width
    else:
        prompt_row = None
        long_tokens = short_tokens = 0
    read_bytes = grid[0] * grid[1] * width * key.element_size() * 2
    evict_loads = bool(
        key.device.type == "cuda"
        and torch.cuda.is_available()
        and read_bytes * 8 >= torch.cuda.get_device_properties(key.device).L2_cache_size
    )
    launch_ctx = (
        nullcontext()
        if (torch.compiler.is_compiling() or get_proxy_mode() is not None)
        else cuda_device_context(key.device, tensor=key)
    )
    with launch_ctx:
        torch.library.wrap_triton(_commit_circular_kv)[grid](
            flat_k,
            flat_v,
            history_key,
            history_value,
            metadata.starts,
            metadata.query_start_loc,
            counts,
            metadata.state_rows,
            history_key.stride(0),
            history_value.stride(0),
            flat_k.stride(0),
            flat_v.stride(0),
            width,
            window,
            clamp_fp8,
            256,
            evict_loads,
            prompt_row,
            rows if short_tokens else 1,
            long_tokens,
            short_tokens,
        )


@dataclass(frozen=True)
class Query:
    operands: tuple
    first_position: int
    output_gate: tuple | None = None

    @property
    def rows(self):
        return self.operands[0][0][0]

    def scratch_bytes(self, tactic):
        splits, _ = tactic
        _, heads, dim = self.operands[0][0]
        return 0 if splits == 1 else self.rows * splits * heads * (dim + 1) * 4


def _tactics(query):
    direct = tuple((1, warps) for warps in (1, 2, 4))
    if query.rows > 64:
        return direct
    window = query.operands[3][0][1]
    return direct + tuple((splits, 2) for splits in (2, 4, 8, 16) if splits <= (window + 31) // 32)


CONTRACT = native_contract(component_id="flare.window_gqa", query_type=Query, tactics=_tactics)


@program_cache(scope="preparation")
def compile_attention(payload, tactic, ordinal):
    q = Query(**dict(payload))
    query, _key, _value, history_key, history_value, requests, _positions, _starts, _begins, _states, output = map(metadata_tensor, q.operands)
    splits, warps = tactic
    gate = metadata_tensor(q.output_gate) if q.output_gate is not None else None
    return paged.compile_window_attention(
        query=query,
        history_key=history_key,
        history_value=history_value,
        requests=requests,
        output=output,
        rows=q.rows,
        splits=splits,
        warps=warps,
        first_position=q.first_position,
        output_gate=gate,
        device_ordinal=ordinal,
    )


@dataclass(frozen=True)
class State:
    query: Query
    tactic: tuple
    programs: dict


def _run(query, key, value, history_key, history_value, requests, positions, starts, begins, states, output, output_gate, descale, scratch, state):
    splits, _ = state.tactic
    with cuda_device_context(query.device, tensor=query):
        paged.run_window_attention(
            state.programs,
            splits=splits,
            query=query,
            key=key,
            value=value,
            history_key=history_key,
            history_value=history_value,
            requests=requests,
            positions=positions,
            starts=starts,
            begins=begins,
            states=states,
            output=output,
            output_gate=output_gate,
            descale=descale,
            scratch=scratch,
        )


def _query_scale_for(softmax_scale: float | None, dim: int) -> float | None:
    # b12x.paged.run_window_attention hardcodes dim**-0.5; pre-scale queries by softmax_scale * sqrt(dim).
    # For dim=256 and softmax_scale=1.0, factor 16.0 is an exact BF16 exponent shift; non-square dims (e.g. 192) round in BF16.
    if softmax_scale is None:
        return None
    scale = softmax_scale * math.sqrt(dim)
    return None if math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12) else scale


@torch.library.custom_op("flare::window_gqa", mutates_args=("output", "scratch"))
def _execute(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, history_key: torch.Tensor,
             history_value: torch.Tensor, requests: torch.Tensor, positions: torch.Tensor,
             starts: torch.Tensor, begins: torch.Tensor, states: torch.Tensor, output: torch.Tensor,
             output_gate: torch.Tensor | None, descale: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    plan = plan_from_handle(handle)
    _run(query, key, value, history_key, history_value, requests, positions, starts, begins, states,
         output, output_gate, descale, scratch, require_prepared(plan, plan.component_id, query.device))


@_execute.register_fake
def _fake(query, key, value, history_key, history_value, requests, positions, starts, begins, states, output, output_gate, descale, scratch, handle):
    pass


class PreparedWindowAttention:
    """Read circular KV and packed candidates through b12x's paged-forward engine."""

    softmax_scale: float | None = None

    def __init__(self, query, key, value, history_key, history_value, metadata, output, *,
                 first_position=0, proposal=None, output_gate=None, softmax_scale=None,
                 session, workspace, name):
        self.key, self.value, self.proposal = key, value, proposal
        if (query.ndim != 3 or key.ndim != 3 or history_key.ndim != 4
                or query.dtype != torch.bfloat16 or query.shape[-1] not in (192, 256)
                or key.shape != value.shape or history_key.shape != history_value.shape
                or output.shape != query.shape or history_key.shape[2:] != key.shape[1:]
                or key.shape[-1] != query.shape[-1] or key.shape[1] <= 0 or history_key.shape[1] <= 0
                or query.shape[1] % key.shape[1] or query.shape[0] != key.shape[0]
                or key.dtype != torch.bfloat16 or value.dtype != key.dtype
                or history_key.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                or output.dtype != query.dtype
                or any(not t.is_contiguous() for t in (query, key, value, output))
                or any(t.dtype != history_key.dtype or t.stride(-1) != 1 for t in (history_key, history_value))):
            raise ValueError("circular GQA requires BF16 queries, BF16 candidates, matching BF16/FP8 history, and 192/256-dimensional heads")
        if softmax_scale is not None:
            if type(softmax_scale) is not float or not math.isfinite(softmax_scale) or softmax_scale <= 0:
                raise ValueError("circular GQA softmax_scale must be a positive finite float")
            self.softmax_scale = softmax_scale
        m = metadata
        if proposal is not None:
            key, value = (t.flatten(0, 1) for t in proposal[:2])
        self.arguments = query, key, value, history_key, history_value, m.requests, m.positions, m.starts, m.query_start_loc, m.state_rows, output
        paged.validate_output_gate(output_gate, query)
        self.output_gate = output_gate
        self.descale = persistent_empty((1,), torch.float32, query.device).fill_(1)
        q = Query(tuple(tensor_facts(x) for x in self.arguments), first_position,
                  tensor_facts(output_gate) if output_gate is not None else None)
        payload = CONTRACT.encode_query(q)

        device = query.device

        def materialize(tactic):
            programs = compile_attention(payload, tactic, device.index)
            with cuda_device_context(device):
                load_programs(programs)
            return attach_programs(State(q, tactic, programs), *programs.values())

        self.plan = native_plan(contract=CONTRACT, query=q, device=query.device,
            scratch_bytes=q.scratch_bytes, materialize=materialize,
            compile_jobs=lambda t, d: (CompileJob.create(
                "hyperflare_recipes.components.window_attention:compile_attention",
                payload, t, CompileJob.DEVICE_ORDINAL),))

        declaration, declaration_gate = self.arguments, self.output_gate

        def call(state, benchmark=False):
            args, produce, gate = declaration, None, declaration_gate
            if benchmark:
                def inputs():
                    a, k, v, hk, hv, r, pos, start, begin, rows, out = declaration
                    a, k, v, r, pos, start, begin, rows, out = (
                        torch.empty_like(t) for t in (a, k, v, r, pos, start, begin, rows, out))
                    a.normal_(std=.2)
                    k.normal_(std=.2)
                    v.normal_(std=.2)
                    width = a.shape[0] // start.numel()
                    r.copy_(torch.arange(a.shape[0], device=a.device) // width)
                    pos.copy_(hk.shape[1] + torch.arange(a.shape[0], device=a.device) % width)
                    start.fill_(hk.shape[1])
                    begin.copy_(torch.arange(begin.numel(), device=a.device) * (k.shape[0] // start.numel()))
                    rows.fill_(1)
                    return (a, k, v, hk, hv, r, pos, start, begin, rows, out), a.clone()
                args, seed = benchmark_resource(session, ("window_gqa", name), inputs)
                produce = lambda: args[0].copy_(seed)
                if gate is not None:
                    gate = benchmark_resource(session, ("window_gqa_gate", name),
                        lambda: torch.empty_strided(output_gate.shape, output_gate.stride(),
                            device=output_gate.device, dtype=output_gate.dtype).normal_())
            scratch = planned_scratch((scratch_buffer_spec(CONTRACT.component_id,
                nbytes=q.scratch_bytes(state.tactic), device=query.device),), workspace)
            return PreparedCall(run=lambda: _run(*args, gate, self.descale, scratch, state), output=args[-1], produce=produce,
                                owners=prime_owners(workspace, scratch, (args, gate)))
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: replace(call(state, True), owners=()),
            benchmark_call=lambda state: call(state, True)),))
        register_finalizer(session, lambda: self._bind(workspace), workspace=workspace)

    def _bind(self, workspace):
        self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)

    def functional(self, *, session):
        self.history = self.arguments[3:5]
        self.output_shape = tuple(self.arguments[-1].shape)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.arguments = self.output_gate = self.scratch = None
        self.key = self.value = self.proposal = None

    def __call__(self, query=None, key=None, value=None, metadata=None, *, output_gate=None, proposal=None):
        if self.arguments is not None:
            return self._bound_call()
        if proposal is not None:
            keys, values, step = proposal
            keys[:, step].copy_(key)
            values[:, step].copy_(value)
            key, value = keys.flatten(0, 1), values.flatten(0, 1)
        query_scale = _query_scale_for(self.softmax_scale, query.shape[-1])
        if query_scale is not None:
            query = query * query_scale
        m = metadata
        output = torch.zeros(self.output_shape, dtype=query.dtype, device=query.device)
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        _execute(query, key, value, *self.history, m.requests, m.positions, m.starts,
                 m.query_start_loc, m.state_rows, output, output_gate, self.descale, scratch, self.plan.handle)
        return output

    def _bound_call(self):
        if self.proposal is not None:
            key, value, step = self.proposal
            key[:, step].copy_(self.key)
            value[:, step].copy_(self.value)
        query_scale = _query_scale_for(self.softmax_scale, self.arguments[0].shape[-1])
        args = self.arguments
        if query_scale is not None:
            args = (args[0] * query_scale, *args[1:])
        _execute(*args, self.output_gate, self.descale, self.scratch, self.plan.handle)
        return self.arguments[-1]

    def scratch_tensors(self):
        return ()
