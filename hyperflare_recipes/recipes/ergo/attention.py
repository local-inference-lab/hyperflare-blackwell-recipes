# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo hybrid GQA: 512-token sliding window with interleaved FP64-angle RoPE and global NoPE."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.collectives import ConcurrentAllReduce, PreparedChunkedAllReduce, _roce
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from .pool import KV_DTYPE, PAGE_TOKENS


def rotary_inv_freq(head_dim: int, theta: float, device) -> torch.Tensor:
    """Compute FP64 inverse frequencies for 1M-context phase-accurate interleaved RoPE."""
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / float(head_dim)
    return persistent_copy(1.0 / (float(theta) ** exponents))


@triton.jit
def _qk_norm_rope_kernel(
    qkv_ptr,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    inv_freq_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    QKV_STRIDE: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Per-head FP32 Q/K RMSNorm, optional FP64-angle interleaved RoPE, and contiguous V copy."""
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < NUM_TOKENS
    tok64 = tokens.to(tl.int64)[:, None]
    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = head - NUM_Q_HEADS - NUM_KV_HEADS
        cols = tl.arange(0, HEAD_DIM)[None, :]
        mask = token_mask[:, None]
        src = qkv_ptr + tok64 * QKV_STRIDE + (NUM_Q_HEADS + NUM_KV_HEADS + v_head) * HEAD_DIM + cols
        dst = v_out_ptr + (tok64 * NUM_KV_HEADS + v_head) * HEAD_DIM + cols
        tl.store(dst, tl.load(src, mask=mask, other=0.0), mask=mask)
        return

    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    mask = token_mask[:, None]
    row = qkv_ptr + tok64 * QKV_STRIDE + head * HEAD_DIM + 2 * pairs
    x0 = tl.load(row, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(row + 1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + EPS)[:, None]
    n0 = (x0 * rstd * w0).to(tl.bfloat16).to(tl.float32)
    n1 = (x1 * rstd * w1).to(tl.bfloat16).to(tl.float32)
    if APPLY_ROPE:
        pos = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
        inv_f = tl.load(inv_freq_ptr + pairs).to(tl.float64)
        angles = pos * inv_f
        cos = libdevice.cos(angles).to(tl.float32)
        sin = libdevice.sin(angles).to(tl.float32)
        r0 = n0 * cos - n1 * sin
        n1 = n1 * cos + n0 * sin
        n0 = r0
    o0 = n0.to(tl.bfloat16)
    o1 = n1.to(tl.bfloat16)
    if QK_SCALE != 1.0:
        scale_bf16 = tl.full((), QK_SCALE, tl.bfloat16)
        o0 = o0 * scale_bf16
        o1 = o1 * scale_bf16
    if is_q:
        q_out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
        tl.store(q_out, o0, mask=mask)
        tl.store(q_out + 1, o1, mask=mask)
    else:
        k_head = head - NUM_Q_HEADS
        k_out = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
        tl.store(k_out, o0, mask=mask)
        tl.store(k_out + 1, o1, mask=mask)


class PreparedQKNormRoPE:
    """Fused Q/K headwise RMSNorm, optional interleaved RoPE, and V extraction from packed QKV."""

    def __init__(
        self,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        inv_freq: torch.Tensor | None = None,
        global_attention_scale: float | None = None,
        examples=None,
    ):
        if (
            qkv.ndim != 2
            or qkv.dtype != torch.bfloat16
            or not qkv.is_contiguous()
            or qkv.shape[1] != (num_q_heads + 2 * num_kv_heads) * head_dim
            or head_dim & (head_dim - 1)
        ):
            raise ValueError("Ergo QK-norm requires contiguous BF16 packed QKV and power-of-two head_dim")
        for w in (q_weight, k_weight):
            if w.shape != (head_dim,) or w.dtype != torch.float32 or not w.is_contiguous() or w.device != qkv.device:
                raise ValueError("Ergo Q/K norm weights must be contiguous FP32 [head_dim]")
            record_numeric_tensor(w)
        if inv_freq is not None:
            if inv_freq.shape != (head_dim // 2,) or inv_freq.dtype != torch.float64 or not inv_freq.is_contiguous():
                raise ValueError("Ergo interleaved RoPE requires contiguous FP64 [head_dim // 2] inverse frequencies")
            record_numeric_tensor(inv_freq)

        self.q_weight = q_weight
        self.k_weight = k_weight
        self.inv_freq = inv_freq
        self.tokens = qkv.shape[0]
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.apply_rope = inv_freq is not None
        block_t = 16
        self.grid = (triton.cdiv(self.tokens, block_t), num_q_heads + 2 * num_kv_heads, 1)
        qk_scale = 1.0 if global_attention_scale is None else math.sqrt(float(global_attention_scale))
        self.options = dict(
            QKV_STRIDE=qkv.stride(0),
            NUM_TOKENS=self.tokens,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            EPS=float(eps),
            APPLY_ROPE=self.apply_rope,
            QK_SCALE=qk_scale,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
        declarations = {} if examples is None else examples
        q_ex = declaration_tensor(declarations, "ergo.attn.q", (self.tokens, num_q_heads, head_dim), torch.bfloat16, qkv.device)
        k_ex = declaration_tensor(declarations, "ergo.attn.k", (self.tokens, num_kv_heads, head_dim), torch.bfloat16, qkv.device)
        v_ex = declaration_tensor(declarations, "ergo.attn.v", (self.tokens, num_kv_heads, head_dim), torch.bfloat16, qkv.device)
        freq_ex = inv_freq if self.apply_rope else q_weight
        self.compiled = prepare_triton(
            _qk_norm_rope_kernel,
            (qkv, positions, q_weight, k_weight, freq_ex, q_ex, k_ex, v_ex),
            self.grid,
            **self.options,
        ).compiled

    def __call__(self, qkv: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = qkv.device
        q = torch.empty((self.tokens, self.num_q_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        k = torch.empty((self.tokens, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        v = torch.empty((self.tokens, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        launch_triton(
            _qk_norm_rope_kernel,
            self.compiled,
            (qkv, positions, self.q_weight, self.k_weight, self.inv_freq if self.apply_rope else self.q_weight, q, k, v),
            self.grid,
            **self.options,
        )
        return q, k, v


class PreparedAttention(torch.nn.Module):
    """Functional hybrid GQA attention with FP8 sliding windows and FP8 or NVFP4 paged global caches."""

    def __init__(
        self,
        layer: int,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        inv_freq: torch.Tensor | None,
        unit_scale: torch.Tensor,
        pipeline_prefill: bool = False,
    ):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Ergo attention mode: {mode}")
        self.layer = layer
        self.mode = mode
        self.geometry = geometry = config.attention(layer)
        self.heads, self.kv_heads = geometry.local(shard)
        self.dim = geometry.key_dim
        self.tokens = tokens = source.shape[0]
        device = source.device

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.attn." + role, shape, dtype, device)

        qkv_width = (self.heads + 2 * self.kv_heads) * self.dim
        qkv_ex = example("qkv", (tokens, qkv_width))
        q_ex = example("q", (tokens, self.heads, self.dim))
        k_ex = example("k", (tokens, self.kv_heads, self.dim))
        v_ex = example("v", (tokens, self.kv_heads, self.dim))
        attended_ex = example("attended", (tokens, self.heads, self.dim))
        partial_ex = example("partial", (tokens, config.hidden))
        reduced_ex = example("reduced", (tokens, config.hidden))

        def _proj(src, weight, dst, proj_name):
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(src, weight, dst, session=session, name=proj_name).functional(session=session)
            return QuantizedProjection(
                src, weight, dst, session=session, name=proj_name, activation_mode="auto", workspace=workspace
            ).functional(session=session)

        self.qkv_proj = _proj(source, weights.wqkv, qkv_ex, name + ".wqkv")
        self.qk_norm_rope = PreparedQKNormRoPE(
            qkv_ex,
            weights.q_norm,
            weights.k_norm,
            metadata.positions,
            num_q_heads=self.heads,
            num_kv_heads=self.kv_heads,
            head_dim=self.dim,
            eps=config.eps,
            inv_freq=inv_freq if geometry.rotary_dim else None,
            global_attention_scale=geometry.global_attention_scale,
            examples=examples,
        )
        reduce_op = PreparedChunkedAllReduce(
            partial_ex,
            reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        )
        can_pipeline = (
            pipeline_prefill
            and mode == "prefill"
            and runtime is not None
            and not _roce(runtime)
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and tokens % 2 == 0
            and len(reduce_op.parts) == 2
            and reduce_op.bounds == [(0, tokens // 2), (tokens // 2, tokens)]
            and not reduce_op.parts[0].single
        )
        self.can_pipeline_prefill = can_pipeline
        if can_pipeline:
            half = tokens // 2
            self.half_tokens = half
            attended_half_ex = example("attended_half", (half, self.heads * self.dim))
            partial_half_ex = example("partial_half", (half, config.hidden))
            self.o_proj_half = _proj(attended_half_ex, weights.wo, partial_half_ex, name + ".wo_half")
            self.o_proj = None
            self.concurrent_reduce_0 = ConcurrentAllReduce(
                reduce_op.parts[0],
                workspace=workspace,
                session=session,
                parallel_plans=(self.o_proj_half.plan,),
            ).functional(session=session)
            self.reduce_part_1 = reduce_op.parts[1]
            self.reduce = reduce_op.functional(session=session)
        else:
            self.half_tokens = 0
            self.o_proj_half = None
            self.o_proj = _proj(
                attended_ex.view(tokens, self.heads * self.dim), weights.wo, partial_ex, name + ".wo"
            )
            self.concurrent_reduce_0 = None
            self.reduce_part_1 = None
            self.reduce = reduce_op.functional(session=session)

        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        key_scales = pool.cache_scales(layer, "key")
        value_scales = pool.cache_scales(layer, "value")
        slots_ex = example("slots", (tokens,), torch.int64)
        lengths_ex = example("lengths", metadata.lengths.shape, metadata.lengths.dtype)

        self.window_pages_shape = None
        self.window_row_stride = 0
        self.window_columns = None
        self.staged_pages = None
        self.commit_writer = None
        self.writer = None

        window_arg = -1
        scale_arguments = {}
        descale_arguments = dict(k_descale=unit_scale, v_descale=unit_scale)
        if geometry.window > 0:
            rows = metadata.lengths.numel()
            if mode in ("prefill", "verify"):
                if mode == "prefill":
                    page_count = (tokens + geometry.window + PAGE_TOKENS - 1) // PAGE_TOKENS
                else:
                    page_count = rows * ((geometry.window + metadata.max_query_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS)
                self.window_pages_shape = (page_count, PAGE_TOKENS, self.kv_heads, self.dim)
                key_ex = example("window_key", self.window_pages_shape, KV_DTYPE)
                value_ex = example("window_value", self.window_pages_shape, KV_DTYPE)
                pages_ex = persistent_copy(
                    torch.arange(page_count, dtype=torch.int32, device=device).view(rows, -1)
                )
                self.staged_pages = pages_ex
                window_arg = geometry.window - 1
                tuning_page_count = page_count
                if mode == "verify":
                    self.commit_writer = PreparedPagedKVWriter(
                        k_ex,
                        v_ex,
                        self.key_cache,
                        self.value_cache,
                        slots_ex,
                        k_scale=unit_scale,
                        v_scale=unit_scale,
                        session=session,
                        name=name + ".commit",
                        caller_owned_placeholders=True,
                    ).functional()
            else:
                key_ex = pool.window_pages(layer, "key")
                value_ex = pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(geometry.window // PAGE_TOKENS, dtype=torch.int32, device=device)
                )
                pages_ex = example("window_page_table", (rows, self.window_columns.numel()), torch.int32)
                self.decode_key_pages = key_ex
                self.decode_value_pages = value_ex
                tuning_page_count = (
                    (int(pool.memory_capacity[0].item()) - 1) * self.window_row_stride
                    + geometry.window // PAGE_TOKENS
                )
                self.writer = PreparedPagedKVWriter(
                    k_ex,
                    v_ex,
                    key_ex,
                    value_ex,
                    slots_ex,
                    k_scale=unit_scale,
                    v_scale=unit_scale,
                    session=session,
                    name=name + ".cache_write",
                    caller_owned_placeholders=True,
                ).functional()
        else:
            key_ex, value_ex, pages_ex = self.key_cache, self.value_cache, metadata.page_table
            tuning_page_count = int(pool.memory_capacity[1].item())
            if key_scales is not None:
                scale_arguments = dict(k_scales=key_scales, v_scales=value_scales)
                descale_arguments = {}
                writer_scales = scale_arguments
            else:
                writer_scales = dict(k_scale=unit_scale, v_scale=unit_scale)
            self.writer = PreparedPagedKVWriter(
                k_ex,
                v_ex,
                key_ex,
                value_ex,
                slots_ex,
                session=session,
                name=name + ".cache_write",
                caller_owned_placeholders=True,
                **writer_scales,
            ).functional()

        self.attention = PreparedPagedAttention(
            q_ex,
            key_ex,
            value_ex,
            pages_ex,
            lengths_ex,
            metadata.query_start_loc,
            attended_ex,
            mode=mode,
            window=window_arg,
            width=1 if mode == "prefill" else metadata.max_query_tokens,
            tuning_page_count=tuning_page_count,
            session=session,
            workspace=workspace,
            name=name + ".attention",
            caller_owned_placeholders=True,
            **descale_arguments,
            **scale_arguments,
        ).functional(
            session=session,
            k_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else key_ex,
            v_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else value_ex,
            page_table=None if (geometry.window < 0 or mode == "decode") else pages_ex,
            cache_seqlens=None,
            cu_seqlens_q=None,
        )

    def _forward_attended(
        self, hidden: torch.Tensor, metadata, *, defer_window_commit: bool = False
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        m, a = metadata, self.geometry
        qkv = self.qkv_proj(hidden)
        q, k, v = self.qk_norm_rope(qkv, m.positions)
        retained = None
        deferred_commit = None
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages = m.token_page_table[rows, columns]
            slots = torch.where((m.positions >= 0) & (pages >= 0), pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1)
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
            self.writer(k, v, slots)
            attended = self.attention(q, page_table=m.page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        elif self.mode == "decode":
            page_table = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).clamp(max=a.window).int(), 0)
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests] * self.window_row_stride * PAGE_TOKENS + m.positions.remainder(a.window),
                -1,
            )
            self.writer(k, v, slots)
            attended = self.attention(q, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        else:
            window_key = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            window_value = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            stage_windows(self.key_cache, k, window_key, m)
            stage_windows(self.value_cache, v, window_value, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window).int() + m.lengths, 0)
            attended = self.attention(
                q,
                k_cache=window_key,
                v_cache=window_value,
                cache_seqlens=lengths,
                cu_seqlens_q=m.query_start_loc,
            )
            if self.mode == "prefill":
                if defer_window_commit:
                    deferred_commit = (k, v)
                else:
                    commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
                    commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])
            else:
                retained = (k, v)
        return attended, retained, deferred_commit

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attended, retained, _ = self._forward_attended(hidden, metadata, defer_window_commit=False)
        flat = attended.reshape(self.tokens, self.heads * self.dim)
        if self.can_pipeline_prefill:
            half = self.half_tokens
            partial_0 = self.o_proj_half(flat[:half])
            pending_0 = self.concurrent_reduce_0.start(partial_0)
            partial_1 = self.o_proj_half(flat[half:])
            attn_out_0 = self.concurrent_reduce_0.finish(pending_0, partial_1)
            attn_out_1 = self.reduce(partial_1, parts=(1, 2), dependencies=(attn_out_0,))
            return torch.cat((attn_out_0, attn_out_1), dim=0), retained
        partial = self.o_proj(flat)
        return self.reduce(partial), retained

    def forward_pipelined_start(self, hidden: torch.Tensor, metadata, concurrent_reduce_1):
        """Run prefill attention overlapping reduce[0] with o_proj[1]+window_commit, then launch reduce[1]."""
        attended, retained, deferred_commit = self._forward_attended(hidden, metadata, defer_window_commit=True)
        flat = attended.reshape(self.tokens, self.heads * self.dim)
        half = self.half_tokens
        partial_0 = self.o_proj_half(flat[:half])
        pending_0 = self.concurrent_reduce_0.start(partial_0)
        if deferred_commit is not None:
            k, v = deferred_commit
            commit_window(self.key_cache, k, metadata.state_rows[0], metadata.starts[0], metadata.lengths[0])
            commit_window(self.value_cache, v, metadata.state_rows[0], metadata.starts[0], metadata.lengths[0])
        partial_1 = self.o_proj_half(flat[half:])
        attn_out_0 = self.concurrent_reduce_0.finish(pending_0, partial_1)
        pending_1 = concurrent_reduce_1.start(partial_1, dependencies=(attn_out_0,))
        return attn_out_0, pending_1, retained

    def commit(self, retained, counts, metadata):
        if self.commit_writer is not None and retained is not None:
            key, value = retained
            m, window = metadata, self.geometry.window
            offset = m.positions - m.starts[m.requests]
            slots = torch.where(
                (m.positions >= 0) & (offset >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window),
                -1,
            )
            self.commit_writer(key, value, slots)
