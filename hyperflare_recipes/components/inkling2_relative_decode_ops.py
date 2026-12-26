# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120 TMA relative decode and verification attention with fused KV write and gate-sink."""

from __future__ import annotations

from dataclasses import replace

import torch
from b12x.preparation import PreparedCall, plan_from_handle

from ignition.preparation.scratch import prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from .native_operator import (
    is_sm12x,
    load_b12x_symbol,
    operand_aligned,
    persistent_zero_buffer,
    resolve_scratch,
    valid_attention_sink,
    valid_relative_logits,
)


@torch.library.custom_op(
    "flare::inkling2_relative_decode_attention",
    mutates_args=("key_cache", "value_cache", "staged_key", "staged_value", "gated", "scratch"),
)
def _execute_relative_decode(
    query: torch.Tensor,
    new_key: torch.Tensor,
    new_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    staged_key: torch.Tensor,
    staged_value: torch.Tensor,
    page_table: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    relative_logits: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    gated: torch.Tensor,
    scratch: list[torch.Tensor],
    softmax_scale: float,
    handle: int,
) -> None:
    from b12x.attention import relative_decode

    plan = plan_from_handle(handle)
    binding = relative_decode.bind(
        plan,
        scratch=scratch,
        q=query,
        new_k=new_key,
        new_v=new_value,
        k_cache=key_cache,
        v_cache=value_cache,
        staged_k=staged_key,
        staged_v=staged_value,
        page_table=page_table,
        state_rows=state_rows,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=relative_logits,
        gate=gate,
        sink=sink,
        gated=gated,
        softmax_scale=softmax_scale,
    )
    relative_decode.run(binding)


@_execute_relative_decode.register_fake
def _fake_relative_decode(
    query,
    new_key,
    new_value,
    key_cache,
    value_cache,
    staged_key,
    staged_value,
    page_table,
    state_rows,
    starts,
    cu_seqlens_q,
    relative_logits,
    gate,
    sink,
    gated,
    scratch,
    softmax_scale,
    handle,
):
    pass


def supports_relative_decode(
    *,
    query,
    key_cache,
    value_cache,
    is_window: bool,
    commit_ring: bool,
    window: int,
    rel_extent: int,
    max_q_per_req: int,
    new_key=None,
    new_value=None,
    relative_logits=None,
    gate=None,
    sink=None,
    gated=None,
) -> bool:
    """Whether SM120/SM121 TMA direct relative decode/verify attention supports this layer."""
    if not is_sm12x(query.device) or query.dtype != torch.bfloat16:
        return False
    relative_decode = load_b12x_symbol("b12x.attention.relative_decode")
    if relative_decode is None:
        return False
    if key_cache.device != query.device or value_cache.device != query.device:
        return False
    if key_cache.dtype != torch.float8_e4m3fn or value_cache.dtype != torch.float8_e4m3fn:
        return False
    if key_cache.ndim != 4 or value_cache.ndim != 4 or key_cache.shape != value_cache.shape:
        return False
    if query.ndim != 3 or query.shape[2] != key_cache.shape[3]:
        return False
    if not (
        operand_aligned(query, 16)
        and operand_aligned(key_cache, 16)
        and operand_aligned(value_cache, 16)
    ):
        return False
    if new_key is not None and (
        new_key.device != query.device
        or new_key.dtype != torch.bfloat16
        or not operand_aligned(new_key, 16)
    ):
        return False
    if new_value is not None and (
        new_value.device != query.device
        or new_value.dtype != torch.bfloat16
        or not operand_aligned(new_value, 16)
    ):
        return False
    if relative_logits is not None and not valid_relative_logits(
        relative_logits, query, rel_extent=rel_extent
    ):
        return False
    if gate is not None and (
        gate.device != query.device
        or gate.dtype != torch.bfloat16
        or not operand_aligned(gate, 8)
    ):
        return False
    if sink is not None and not valid_attention_sink(sink, query):
        return False
    if gated is not None and (
        gated.device != query.device
        or gated.dtype != torch.bfloat16
        or not operand_aligned(gated, 8)
    ):
        return False
    page_or_window = int(key_cache.shape[1])
    if is_window and (page_or_window < window or page_or_window % 16 != 0):
        return False
    return relative_decode.supports(
        num_q_heads=int(query.shape[1]),
        num_kv_heads=int(key_cache.shape[2]),
        head_dim=int(query.shape[2]),
        is_window=is_window,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=(window - 1) if is_window else -1,
        rel_extent=int(rel_extent),
        max_q_per_req=int(max_q_per_req),
        device=query.device,
    )


class PreparedRelativeDecodeAttention:
    """Fused SM120 TMA relative-position decode/verify attention, KV write, and gate-sink."""

    def __init__(
        self,
        *,
        query,
        new_key,
        new_value,
        key_cache,
        value_cache,
        metadata,
        relative_logits,
        gate,
        sink,
        gated,
        is_window: bool,
        commit_ring: bool,
        window: int,
        softmax_scale: float,
        max_q_per_req: int,
        session,
        workspace,
        name: str,
        examples=None,
    ):
        if not valid_relative_logits(relative_logits, query):
            raise ValueError(
                "relative decode attention requires unit-stride 3-D BF16 relative_logits "
                f"matching query leading shape {tuple(query.shape[:2])} on {query.device}"
            )
        if not valid_attention_sink(sink, query):
            raise ValueError(
                "relative decode attention requires unit-stride 1-D or 2-D BF16 sink "
                f"with shape ({int(query.shape[1])},), (1, {int(query.shape[1])}), "
                f"or ({int(query.shape[0])}, {int(query.shape[1])}) on {query.device}"
            )

        from b12x.attention import relative_decode

        device = query.device
        batch = int(metadata.starts.numel())
        page_or_window = int(key_cache.shape[1])
        self.softmax_scale = float(softmax_scale)
        self.is_window = bool(is_window)
        self.commit_ring = bool(commit_ring)
        self.batch = batch
        self.page_or_window = page_or_window
        self.max_q_per_req = int(max_q_per_req)
        self.kv_heads = int(key_cache.shape[2])
        self.head_dim = int(key_cache.shape[3])

        self.dummy_pt = persistent_zero_buffer(examples, (1, 1), torch.int32, device) if self.is_window else None
        self.dummy_sr = None if self.is_window else persistent_zero_buffer(examples, (1,), torch.int64, device)

        sink_2d = sink.view(-1, int(query.shape[1])) if sink.ndim == 1 else sink
        self.cache = (key_cache, value_cache)
        self.output_layout = (tuple(gated.shape), tuple(gated.stride()), gated.dtype)
        self.scratch_layout = None

        self.plan = relative_decode.plan(
            relative_decode.Caps(
                device=device,
                num_q_heads=int(query.shape[1]),
                num_kv_heads=self.kv_heads,
                head_dim=int(query.shape[2]),
                is_window=self.is_window,
                commit_ring=self.commit_ring,
                page_or_window=page_or_window,
                window_left=(window - 1) if self.is_window else -1,
                rel_extent=int(relative_logits.shape[2]),
                max_batch=batch,
                max_q_per_req=self.max_q_per_req,
                max_total_q=int(query.shape[0]),
            )
        )

        q_shape, q_dtype = tuple(query.shape), query.dtype
        new_k_shape, new_k_dtype = tuple(new_key.shape), new_key.dtype
        new_v_shape, new_v_dtype = tuple(new_value.shape), new_value.dtype
        bias_shape, bias_dtype = tuple(relative_logits.shape), relative_logits.dtype
        gate_shape, gate_dtype = tuple(gate.shape), gate.dtype
        sink_shape, sink_dtype = tuple(sink_2d.shape), sink_2d.dtype
        gated_shape, gated_dtype = tuple(gated.shape), gated.dtype

        def benchmark(state):
            from b12x.attention.relative_decode._preparation import scratch_specs

            def inputs():
                b_q = torch.empty(q_shape, dtype=q_dtype, device=device).normal_(std=0.2)
                b_nk = torch.empty(new_k_shape, dtype=new_k_dtype, device=device).normal_(std=0.2)
                b_nv = torch.empty(new_v_shape, dtype=new_v_dtype, device=device).normal_(std=0.2)
                cache_blocks = max(batch + 1, 2) if self.is_window else max(batch * 2, 2)
                b_kc = torch.zeros(
                    (cache_blocks, page_or_window, self.kv_heads, self.head_dim),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                b_vc = torch.zeros_like(b_kc)
                if self.is_window and not self.commit_ring:
                    stage_shape = (batch, page_or_window + self.max_q_per_req, self.kv_heads, self.head_dim)
                    b_sk = torch.zeros(stage_shape, dtype=torch.float8_e4m3fn, device=device)
                    b_sv = torch.zeros(stage_shape, dtype=torch.float8_e4m3fn, device=device)
                else:
                    b_sk = torch.zeros((1, 1, self.kv_heads, self.head_dim), dtype=torch.uint8, device=device)
                    b_sv = torch.zeros((1, 1, self.kv_heads, self.head_dim), dtype=torch.uint8, device=device)
                b_pt = (
                    self.dummy_pt
                    if self.is_window
                    else torch.arange(batch * 2, dtype=torch.int32, device=device).view(batch, 2)
                )
                b_sr = (
                    torch.arange(1, batch + 1, dtype=torch.int64, device=device)
                    if self.is_window
                    else self.dummy_sr
                )
                b_starts = torch.full((batch,), min(page_or_window, 128), dtype=torch.int64, device=device)
                total_q = int(q_shape[0])
                active = min(batch, total_q)
                per = max(1, min(self.max_q_per_req, total_q // max(1, active)))
                b_cu = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
                if active > 0:
                    b_cu[1 : active + 1] = torch.arange(1, active + 1, dtype=torch.int32, device=device) * per
                    if active < batch:
                        b_cu[active + 1 :] = active * per
                b_bias = torch.zeros(bias_shape, dtype=bias_dtype, device=device)
                b_gate = torch.empty(gate_shape, dtype=gate_dtype, device=device).normal_(std=0.2)
                b_sink = torch.zeros(sink_shape, dtype=sink_dtype, device=device)
                b_gated = torch.empty(gated_shape, dtype=gated_dtype, device=device)
                operands = dict(
                    q=b_q,
                    new_k=b_nk,
                    new_v=b_nv,
                    k_cache=b_kc,
                    v_cache=b_vc,
                    staged_k=b_sk,
                    staged_v=b_sv,
                    page_table=b_pt,
                    state_rows=b_sr,
                    starts=b_starts,
                    cu_seqlens_q=b_cu,
                    bias=b_bias,
                    gate=b_gate,
                    sink=b_sink,
                    gated=b_gated,
                )
                return operands, b_q.clone()

            operands, seed = benchmark_resource(session, ("inkling2_relative_decode", name), inputs)
            specs = scratch_specs(state.query, state.config, device)
            sc = resolve_scratch(specs, workspace)
            binding = state.bind(plan=self.plan, scratch=sc, softmax_scale=self.softmax_scale, **operands)
            return PreparedCall(
                run=lambda: state.run(binding),
                output=operands["gated"],
                produce=lambda: operands["q"].copy_(seed),
                owners=(*prime_owners(workspace, sc, binding), operands, seed),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: replace(benchmark(state), owners=()),
                    benchmark_call=benchmark,
                ),
            ),
        )
        register_finalizer(session, self._finalize_functional)

    def functional(self, *, session=None):
        """Return the functional callable allocating output and split scratch per forward."""
        del session
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())

    def __call__(
        self,
        query,
        *,
        new_key,
        new_value,
        key_cache=None,
        value_cache=None,
        page_table=None,
        state_rows=None,
        starts=None,
        cu_seqlens_q=None,
        relative_logits=None,
        gate=None,
        sink=None,
    ):
        if self.scratch_layout is None:
            raise RuntimeError("functional relative decode attention requires finalized preparation")
        kc = self.cache[0] if key_cache is None else key_cache
        vc = self.cache[1] if value_cache is None else value_cache
        if self.is_window and not self.commit_ring:
            stage_shape = (self.batch, self.page_or_window + self.max_q_per_req, self.kv_heads, self.head_dim)
            sk = torch.empty(stage_shape, dtype=torch.float8_e4m3fn, device=query.device)
            sv = torch.empty(stage_shape, dtype=torch.float8_e4m3fn, device=query.device)
        else:
            sk = torch.empty((1, 1, self.kv_heads, self.head_dim), dtype=torch.uint8, device=query.device)
            sv = torch.empty((1, 1, self.kv_heads, self.head_dim), dtype=torch.uint8, device=query.device)
        if self.is_window and page_table is not None:
            raise ValueError("window relative decode attention does not accept page_table")
        if not self.is_window and state_rows is not None:
            raise ValueError("non-window relative decode attention does not accept state_rows")
        pt = self.dummy_pt if self.is_window else page_table
        sr = state_rows if self.is_window else self.dummy_sr
        sink_2d = sink.view(-1, int(query.shape[1])) if sink.ndim == 1 else sink
        shape, stride, dtype = self.output_layout
        gated = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        scratch = [torch.empty(s_shape, dtype=s_dtype, device=query.device) for s_shape, s_dtype in self.scratch_layout]
        _execute_relative_decode(
            query,
            new_key,
            new_value,
            kc,
            vc,
            sk,
            sv,
            pt,
            sr,
            starts,
            cu_seqlens_q,
            relative_logits,
            gate,
            sink_2d,
            gated,
            scratch,
            self.softmax_scale,
            self.plan.handle,
        )
        return gated
