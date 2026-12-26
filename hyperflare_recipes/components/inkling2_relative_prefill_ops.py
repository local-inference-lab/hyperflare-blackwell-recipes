# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120 4D-TMA relative prefill attention with fused gate-sink."""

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

_BOUND_OPERAND = object()
PREFILL_BLOCK_ALIGN = 64


@torch.library.custom_op(
    "flare::inkling2_relative_prefill_attention",
    mutates_args=("gated", "scratch"),
)
def _execute_relative_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    relative_logits: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    gated: torch.Tensor,
    scratch: list[torch.Tensor],
    softmax_scale: float,
    handle: int,
) -> None:
    from b12x.attention import relative_prefill

    plan = plan_from_handle(handle)
    binding = relative_prefill.bind(
        plan,
        scratch=scratch,
        q=query,
        k_cache=key_cache,
        v_cache=value_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu_seqlens_q,
        bias=relative_logits,
        gate=gate,
        sink=sink,
        gated=gated,
        softmax_scale=softmax_scale,
    )
    relative_prefill.run(binding)


@_execute_relative_prefill.register_fake
def _fake_relative_prefill(
    query,
    key_cache,
    value_cache,
    page_table,
    lengths,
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


def supports_relative_prefill(
    *,
    query,
    gate,
    gated,
    window: int,
    key_cache=None,
    value_cache=None,
    relative_logits=None,
    sink=None,
    rel_extent: int | None = None,
    num_kv_heads: int | None = None,
    staged_cap: int | None = None,
) -> bool:
    """Whether SM120/SM121 4D-TMA relative prefill attention supports this layer."""
    if not is_sm12x(query.device) or query.dtype != torch.bfloat16:
        return False
    relative_prefill = load_b12x_symbol("b12x.attention.relative_prefill")
    if relative_prefill is None:
        return False
    if (
        gate.device != query.device
        or gated.device != query.device
        or gate.dtype != torch.bfloat16
        or gated.dtype != torch.bfloat16
    ):
        return False
    if not (
        operand_aligned(query, 16)
        and operand_aligned(gate, 8)
        and operand_aligned(gated, 8)
    ):
        return False
    if relative_logits is not None:
        if not valid_relative_logits(relative_logits, query):
            return False
        extent = int(relative_logits.shape[2])
    elif rel_extent is not None and rel_extent > 0:
        extent = int(rel_extent)
    else:
        return False
    if sink is not None and not valid_attention_sink(sink, query):
        return False
    head_dim = int(query.shape[2])
    is_window = window > 0
    if key_cache is not None or value_cache is not None:
        if key_cache is None or value_cache is None:
            return False
        if key_cache.device != query.device or value_cache.device != query.device:
            return False
        if key_cache.dtype != torch.float8_e4m3fn or value_cache.dtype != torch.float8_e4m3fn:
            return False
        if key_cache.ndim != 4 or value_cache.ndim != 4 or key_cache.shape != value_cache.shape:
            return False
        if not (operand_aligned(key_cache, 16) and operand_aligned(value_cache, 16)):
            return False
        kv_heads = int(key_cache.shape[2])
        cache_len = int(key_cache.shape[1])
    else:
        if not is_window or num_kv_heads is None or staged_cap is None:
            return False
        if head_dim % 16 != 0 or (int(num_kv_heads) * head_dim) % 16 != 0:
            return False
        kv_heads = int(num_kv_heads)
        cache_len = int(staged_cap)
    if is_window:
        if cache_len < window + int(query.shape[0]) or cache_len % PREFILL_BLOCK_ALIGN != 0:
            return False
        page_size = PREFILL_BLOCK_ALIGN
    else:
        page_size = cache_len
        if page_size <= 0 or page_size % PREFILL_BLOCK_ALIGN != 0:
            return False
    return relative_prefill.supports(
        num_q_heads=int(query.shape[1]),
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        rel_extent=extent,
        max_total_q=int(query.shape[0]),
        window_left=(window - 1) if is_window else -1,
        device=query.device,
    )


class PreparedRelativePrefillAttention:
    """Fused SM120 4D-TMA relative-position prefill attention and gate-sink."""

    def __init__(
        self,
        *,
        query,
        key_cache,
        value_cache,
        lengths,
        relative_logits,
        gate,
        sink,
        gated,
        window: int,
        softmax_scale: float,
        session,
        workspace,
        name: str,
        examples=None,
    ):
        if not valid_relative_logits(relative_logits, query):
            raise ValueError(
                "relative prefill attention requires unit-stride 3-D BF16 relative_logits "
                f"matching query leading shape {tuple(query.shape[:2])} on {query.device}"
            )
        if not valid_attention_sink(sink, query):
            raise ValueError(
                "relative prefill attention requires unit-stride 1-D or 2-D BF16 sink "
                f"with shape ({int(query.shape[1])},), (1, {int(query.shape[1])}), "
                f"or ({int(query.shape[0])}, {int(query.shape[1])}) on {query.device}"
            )

        from b12x.attention import relative_prefill

        device = query.device
        batch = int(lengths.numel())
        is_window = window > 0
        page_size = PREFILL_BLOCK_ALIGN if is_window else int(key_cache.shape[1])
        self.softmax_scale = float(softmax_scale)
        self.is_window = is_window

        self.dummy_pt = persistent_zero_buffer(examples, (1, 1), torch.int32, device) if is_window else None
        sink_2d = sink.view(-1, int(query.shape[1])) if sink.ndim == 1 else sink

        self.cache = (key_cache, value_cache)
        self.output_layout = (tuple(gated.shape), tuple(gated.stride()), gated.dtype)
        self.scratch_layout = None

        self.plan = relative_prefill.plan(
            relative_prefill.Caps(
                device=device,
                num_q_heads=int(query.shape[1]),
                num_kv_heads=int(key_cache.shape[2]),
                head_dim=int(query.shape[2]),
                page_size=page_size,
                rel_extent=int(relative_logits.shape[2]),
                max_batch=batch,
                max_total_q=int(query.shape[0]),
                window_left=(window - 1) if is_window else -1,
            )
        )

        q_shape, q_dtype = tuple(query.shape), query.dtype
        kc_shape = tuple(key_cache.shape)
        bias_shape, bias_dtype = tuple(relative_logits.shape), relative_logits.dtype
        gate_shape, gate_dtype = tuple(gate.shape), gate.dtype
        sink_shape, sink_dtype = tuple(sink_2d.shape), sink_2d.dtype
        gated_shape, gated_dtype = tuple(gated.shape), gated.dtype

        def benchmark(state):
            from b12x.attention.relative_prefill._preparation import scratch_specs

            def inputs():
                b_q = torch.empty(q_shape, dtype=q_dtype, device=device).normal_(std=0.2)
                total_q = int(q_shape[0])
                active = min(batch, total_q)
                per = max(1, total_q // active)
                b_cu = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
                b_cu[1 : active + 1] = (
                    torch.arange(1, active + 1, dtype=torch.int32, device=device) * per
                )
                if active < batch:
                    b_cu[active + 1 :] = active * per
                if is_window:
                    staged_cap = int(kc_shape[1])
                    b_kc = torch.zeros(
                        (batch, staged_cap, kc_shape[2], kc_shape[3]),
                        dtype=torch.float8_e4m3fn,
                        device=device,
                    )
                    b_vc = torch.zeros_like(b_kc)
                    b_pt = self.dummy_pt
                    hist = min(window, max(0, staged_cap - per))
                    b_lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
                    b_lengths[:active] = hist + per
                else:
                    b_pages = max(2, (per + page_size - 1) // page_size)
                    b_kc = torch.zeros(
                        (b_pages, page_size, kc_shape[2], kc_shape[3]),
                        dtype=torch.float8_e4m3fn,
                        device=device,
                    )
                    b_vc = torch.zeros_like(b_kc)
                    b_pt = (
                        torch.arange(b_pages, dtype=torch.int32, device=device)
                        .view(1, -1)
                        .expand(batch, -1)
                        .contiguous()
                    )
                    b_lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
                    b_lengths[:active] = per
                b_bias = torch.zeros(bias_shape, dtype=bias_dtype, device=device)
                b_gate = torch.empty(gate_shape, dtype=gate_dtype, device=device).normal_(std=0.2)
                b_sink = torch.zeros(sink_shape, dtype=sink_dtype, device=device)
                b_gated = torch.empty(gated_shape, dtype=gated_dtype, device=device)
                operands = dict(
                    q=b_q,
                    k_cache=b_kc,
                    v_cache=b_vc,
                    page_table=b_pt,
                    lengths=b_lengths,
                    cu_seqlens_q=b_cu,
                    bias=b_bias,
                    gate=b_gate,
                    sink=b_sink,
                    gated=b_gated,
                )
                return operands, b_q.clone()

            operands, seed = benchmark_resource(session, ("inkling2_relative_prefill", name), inputs)
            specs = scratch_specs(state.query, state.config, device)
            sc = resolve_scratch(specs, workspace)
            binding = state.bind(
                plan=self.plan, scratch=sc, softmax_scale=self.softmax_scale, **operands
            )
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

    def functional(self, *, session=None, k_cache=_BOUND_OPERAND, v_cache=_BOUND_OPERAND):
        """Return the functional callable allocating output and split scratch per forward."""
        del session
        kc = self.cache[0] if k_cache is _BOUND_OPERAND else k_cache
        vc = self.cache[1] if v_cache is _BOUND_OPERAND else v_cache
        self.cache = (kc, vc)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())

    def __call__(
        self,
        query,
        *,
        key_cache=None,
        value_cache=None,
        page_table=None,
        lengths=None,
        cu_seqlens_q=None,
        relative_logits=None,
        gate=None,
        sink=None,
    ):
        if self.scratch_layout is None:
            raise RuntimeError("functional relative prefill attention requires finalized preparation")
        kc = self.cache[0] if key_cache is None else key_cache
        vc = self.cache[1] if value_cache is None else value_cache
        if kc is None or vc is None:
            raise ValueError("functional relative prefill attention requires key_cache and value_cache")
        pt = self.dummy_pt if self.is_window else page_table
        sink_2d = sink.view(-1, int(query.shape[1])) if sink.ndim == 1 else sink
        shape, stride, dtype = self.output_layout
        gated = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        scratch = [torch.empty(s_shape, dtype=s_dtype, device=query.device) for s_shape, s_dtype in self.scratch_layout]
        _execute_relative_prefill(
            query,
            kc,
            vc,
            pt,
            lengths,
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
