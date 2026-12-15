# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L2-ring-windowed GDN prefill fusing short_conv, chunked GDN, and MXFP8 gated RMSNorm.

Reuses b12x PrepareKernel and RecurrenceKernel with ring-indexed Q/K/V/O buffers
that stay resident inside SM121 24 MiB L2 cache, eliminating full-chunk conv_qkv
and recurrence output DRAM traffic while preserving bit-exact semantics.
"""

from __future__ import annotations

import itertools
from typing import Any
import weakref

import torch
import triton
import triton.language as tl
from b12x.gemm.blockscaled import mxfp8_scale_offset as _scale_offset
from b12x.sequence import _short_conv as sc_kernels
from b12x.sequence._shared.delta_prefill import _cute_kernels as dp_kernels
from b12x.preparation import load_programs, require_prepared
from ignition.preparation.triton import launch_triton, warmup_triton


_CONV_RING_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_NORM_RING_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_TAIL_ZERO_CONFIG = triton.Config({}, num_warps=4, num_stages=1)


@triton.autotune(configs=[_CONV_RING_CONFIG], key=[])
@triton.jit(do_not_specialize=["window"])
def _short_conv_gdn_window_kernel(
    input_ptr,
    gathered_state_ptr,
    conv_weight_ptr,
    cu_seqlens_ptr,
    pos_seq_ptr,
    pos_local_ptr,
    state_slot_ids_ptr,
    conv_ring_ptr,
    window,
    input_row_stride,
    CHANNELS: tl.constexpr,
    STATE_LENGTH: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    WINDOW_TILES: tl.constexpr,
    TILES_CAPACITY: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROUND_CONV: tl.constexpr,
):
    """Run exact 4-tap short_conv + SiLU for one GDN pipeline window into L2 conv_ring."""
    local_tile = tl.program_id(0)
    tile = window * WINDOW_TILES + local_tile
    if tile >= TILES_CAPACITY:
        return
    seq = tl.load(pos_seq_ptr + tile).to(tl.int32)
    if seq < 0:
        return
    local = tl.load(pos_local_ptr + tile).to(tl.int32)
    slot = tl.load(state_slot_ids_ptr + seq).to(tl.int64)
    seq_start = tl.load(cu_seqlens_ptr + seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int32)

    channels = tl.max_contiguous(
        tl.multiple_of(tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C), BLOCK_C),
        BLOCK_C,
    )
    ch_mask = channels < CHANNELS
    rows = tl.arange(0, 16)
    token_base = seq_start + local * 16
    tok = token_base + rows
    live = (slot >= 0) & (tok < seq_end)

    acc = tl.zeros((16, BLOCK_C), dtype=tl.float32)
    if local == 0:
        qrel = rows
        for tap in tl.static_range(0, KERNEL_SIZE):
            dist = KERNEL_SIZE - 1 - tap
            srel = qrel - dist
            from_q = srel >= 0
            q_rows = (seq_start + srel).to(tl.int64) * input_row_stride
            qv = tl.load(
                input_ptr + q_rows[:, None] + channels[None, :],
                mask=(live & from_q)[:, None] & ch_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            hpos = STATE_LENGTH + srel
            hoff = (seq.to(tl.int64) * CHANNELS + channels.to(tl.int64))[None, :] * STATE_LENGTH + hpos[:, None]
            hv = tl.load(
                gathered_state_ptr + hoff,
                mask=(live & ~from_q & (hpos >= 0) & (hpos < STATE_LENGTH))[:, None] & ch_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            src = tl.where(from_q[:, None], qv, hv)
            w = tl.load(conv_weight_ptr + channels.to(tl.int64) * KERNEL_SIZE + tap, mask=ch_mask, other=0.0).to(tl.float32)
            acc += src * w[None, :]
    else:
        for tap in tl.static_range(0, KERNEL_SIZE):
            dist = KERNEL_SIZE - 1 - tap
            q_rows = (tok - dist).to(tl.int64) * input_row_stride
            qv = tl.load(
                input_ptr + q_rows[:, None] + channels[None, :],
                mask=live[:, None] & ch_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            w = tl.load(conv_weight_ptr + channels.to(tl.int64) * KERNEL_SIZE + tap, mask=ch_mask, other=0.0).to(tl.float32)
            acc += qv * w[None, :]

    conv_f = acc.to(tl.bfloat16).to(tl.float32) if ROUND_CONV else acc
    act = tl.where(live[:, None], conv_f * tl.sigmoid(conv_f), 0.0).to(tl.bfloat16)
    ring_slot = window & 1
    ring_rows = ((ring_slot * WINDOW_TILES + local_tile) * 16 + rows).to(tl.int64) * CHANNELS
    tl.store(conv_ring_ptr + ring_rows[:, None] + channels[None, :], act, mask=ch_mask[None, :])


@triton.autotune(configs=[_NORM_RING_CONFIG], key=[])
@triton.jit(do_not_specialize=["window"])
def _gated_rms_norm_mxfp8_gdn_window_kernel(
    o_ring_ptr,
    gate_ptr,
    weight_ptr,
    cu_seqlens_ptr,
    pos_seq_ptr,
    pos_local_ptr,
    values_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    window,
    gate_row_stride,
    EPS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WINDOW_TILES: tl.constexpr,
    TILES_CAPACITY: tl.constexpr,
    ROUND_NORMALIZED: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
    SILU_GATE: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    WEIGHT_PER_HEAD: tl.constexpr,
):
    """Consume L2-resident o_ring for one GDN window and emit MXFP8 directly."""
    local_tile = tl.program_id(0)
    head = tl.program_id(1)
    tile = window * WINDOW_TILES + local_tile
    if tile >= TILES_CAPACITY:
        return
    seq = tl.load(pos_seq_ptr + tile).to(tl.int32)
    if seq < 0:
        return
    local = tl.load(pos_local_ptr + tile).to(tl.int32)
    seq_start = tl.load(cu_seqlens_ptr + seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int32)

    rows = tl.arange(0, 16)
    tok = seq_start + local * 16 + rows
    rmask = tok < seq_end
    col = tl.max_contiguous(tl.multiple_of(tl.arange(0, DIM), DIM), DIM)

    ring_rows = (((window & 1) * WINDOW_TILES + local_tile) * 16 + rows).to(tl.int64)
    o_off = ring_rows[:, None] * (HEADS * DIM) + head * DIM + col[None, :]
    hidden = tl.load(o_ring_ptr + o_off, mask=rmask[:, None], other=0.0).to(tl.float32)

    g_off = tok.to(tl.int64)[:, None] * gate_row_stride + head * DIM + col[None, :]
    gate = tl.load(gate_ptr + g_off, mask=rmask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
    gate = gate * tl.sigmoid(gate) if SILU_GATE else tl.sigmoid(gate)
    if not NORM_BEFORE_GATE:
        hidden = hidden * gate

    w_off = (head * DIM if WEIGHT_PER_HEAD else 0) + col
    weight = tl.load(weight_ptr + w_off).to(tl.float32)
    variance = tl.sum(hidden * hidden, axis=1)[:, None] / DIM
    hidden = hidden * tl.rsqrt(variance + EPS)
    if ROUND_NORMALIZED:
        hidden = hidden.to(tl.bfloat16)
        if BF16_WEIGHT:
            hidden = (hidden * weight).to(tl.bfloat16).to(tl.float32)
        else:
            hidden = weight * hidden.to(tl.float32)
    else:
        hidden = weight * hidden
    value = (hidden * gate if NORM_BEFORE_GATE else hidden).to(tl.bfloat16)

    groups: tl.constexpr = HEADS * DIM // 32
    head_groups: tl.constexpr = DIM // 32
    xf = tl.reshape(value.to(tl.float32), (16, head_groups, 32))
    amax = tl.max(tl.abs(xf), axis=2)
    ratio = tl.where(amax > 0.0, amax / 448.0, 1.0)
    exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
    scale = tl.exp2(exponent)
    q = (xf / scale[:, :, None]).to(tl.float8e4nv)

    out_off = tok.to(tl.int64)[:, None] * (HEADS * DIM) + head * DIM + col[None, :]
    tl.store(values_ptr + out_off, tl.reshape(q, (16, DIM)), mask=rmask[:, None], eviction_policy="evict_first")

    grp = head * head_groups + tl.arange(0, head_groups)
    byte = (exponent + 127.0).to(tl.uint8)
    tl.store(scale_rows_ptr + tok.to(tl.int64)[:, None] * groups + grp[None, :], byte, mask=rmask[:, None])
    tl.store(scale_mma_ptr + _scale_offset(tok[:, None], grp[None, :], groups), byte, mask=rmask[:, None])


@triton.autotune(configs=[_TAIL_ZERO_CONFIG], key=[])
@triton.jit
def _zero_inactive_mxfp8_tail_kernel(
    num_tokens_ptr,
    values_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    MAX_TOKENS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Zero padded suffix rows [num_tokens, MAX_TOKENS) with unit MXFP8 scales (127)."""
    live = tl.load(num_tokens_ptr).to(tl.int32)
    row = live + tl.program_id(0)
    if row >= MAX_TOKENS:
        return
    stride = tl.num_programs(0)
    h0 = tl.program_id(1) * BLOCK_H
    cols = h0 + tl.arange(0, BLOCK_H)
    cmask = cols < HIDDEN
    zeros = tl.zeros((BLOCK_H,), dtype=tl.float8e4nv)
    groups: tl.constexpr = HIDDEN // 32
    local_g: tl.constexpr = BLOCK_H // 32
    grp = (h0 // 32) + tl.arange(0, local_g)
    gmask = grp < groups
    unit = tl.full((local_g,), 127, dtype=tl.uint8)
    while row < MAX_TOKENS:
        tl.store(values_ptr + row.to(tl.int64) * HIDDEN + cols, zeros, mask=cmask)
        tl.store(scale_rows_ptr + row.to(tl.int64) * groups + grp, unit, mask=gmask)
        tl.store(scale_mma_ptr + _scale_offset(row, grp, groups), unit, mask=gmask)
        row += stride


_RING_CONTEXTS = weakref.WeakValueDictionary()
_RING_HANDLES = itertools.count()


@torch.library.custom_op(
    "flare::gdn_prefill_l2_ring",
    mutates_args=(
        "conv_state",
        "recurrent_state",
        "workspace",
        "gathered_conv",
        "conv_ring",
        "o_ring",
        "out_values",
        "out_scale_rows",
        "out_scale_mma",
    ),
)
def _gdn_prefill_l2_ring_op(
    projected: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    convolution_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted_tokens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    workspace: torch.Tensor,
    gathered_conv: torch.Tensor,
    conv_ring: torch.Tensor,
    o_ring: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor,
    out_scale_mma: torch.Tensor,
    handle: int,
) -> None:
    _RING_CONTEXTS[handle].run(
        projected=projected,
        z=z,
        a=a,
        b=b,
        conv_weight=conv_weight,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        query_start_loc=query_start_loc,
        convolution_slots=convolution_slots,
        fresh=fresh,
        accepted_tokens=accepted_tokens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        workspace=workspace,
        gathered_conv=gathered_conv,
        conv_ring=conv_ring,
        o_ring=o_ring,
        out_values=out_values,
        out_scale_rows=out_scale_rows,
        out_scale_mma=out_scale_mma,
    )


@_gdn_prefill_l2_ring_op.register_fake
def _fake_gdn_prefill_l2_ring_op(*args, **kwargs):
    return None


class PreparedGdnL2Ring:
    """Prepared L2-ring-windowed GDN prefill runner (short_conv + gdn_prefill + gated_rms_norm_mxfp8)."""

    def __init__(
        self,
        *,
        recurrent_plan,
        conv_plan,
        key_heads: int,
        value_heads: int,
        tokens: int,
        max_seqs: int,
        conv_state: torch.Tensor,
        gate_row_stride: int,
        norm_eps: float,
        round_normalized: bool,
        bf16_weight: bool,
        silu_gate: bool,
        norm_before_gate: bool,
        weight_per_head: bool,
        scale: float,
        eps: float,
        device: torch.device,
    ) -> None:
        state = require_prepared(recurrent_plan, "sequence.gdn_prefill")
        if getattr(state, "algorithm", getattr(getattr(state, "config", None), "algorithm", "sequential")) != "sequential":
            raise ValueError("L2-ring GDN prefill requires sequential windowed gdn_prefill plan")
        base = state.layout
        expected_ws_windows = 2 if int(base.max_windows) > 1 else 1
        if int(base.workspace_windows) == expected_ws_windows:
            self.layout = base
        else:
            from b12x.sequence._shared.delta_prefill.contract import materialize_layout

            target_w = max(1, min(int(base.window_tiles), int(base.caps.tiles_capacity)))
            max_w = -(-int(base.caps.tiles_capacity) // target_w)
            expected_ws_windows = 2 if max_w > 1 else 1
            self.layout = materialize_layout(
                base.caps,
                layout_type=type(base),
                v_split=base.v_split,
                k_split=base.k_split,
                stages=base.stages,
                window_tiles=target_w,
                workspace_windows=expected_ws_windows,
                max_sequence_tiles=base.max_sequence_tiles,
            )
        expected_ws_windows = 2 if int(self.layout.max_windows) > 1 else 1
        if int(self.layout.workspace_windows) != expected_ws_windows:
            raise ValueError(
                f"L2-ring GDN prefill requires workspace_windows == {expected_ws_windows} "
                f"for max_windows == {self.layout.max_windows}, got {self.layout.workspace_windows}"
            )
        self.caps = self.layout.caps
        self.window_tiles = int(self.layout.window_tiles)
        self.max_windows = int(self.layout.max_windows)
        self.ring_slots = expected_ws_windows
        self.workspace_nbytes = int(self.layout.scratch_specs()[0].nbytes)
        self.tiles_capacity = int(self.caps.tiles_capacity)
        self.key_heads = int(key_heads)
        self.value_heads = int(value_heads)
        self.channels = (2 * self.key_heads + self.value_heads) * 128
        self.tokens = int(tokens)
        self.max_seqs = int(max_seqs)
        self.gate_row_stride = int(gate_row_stride)
        self.scale = float(scale)
        self.eps = float(eps)
        self.device = device
        self.conv_ring_shape = (self.ring_slots * self.window_tiles * 16, self.channels)
        self.o_ring_shape = (self.ring_slots * self.window_tiles * 16, self.value_heads * 128)
        self.conv_state_length = int(conv_plan.query.state_length)
        self.conv_kernel_size = int(conv_plan.query.kernel_size)
        self.conv_state_capacity = int(conv_plan.query.state_capacity)
        self.conv_max_speculative = int(conv_plan.query.max_speculative_tokens)
        self.conv_strides = (
            int(conv_state.stride(0)),
            int(conv_state.stride(1)),
            int(conv_state.stride(2)),
        )
        self.norm_opts = {
            "EPS": float(norm_eps),
            "HEADS": self.value_heads,
            "DIM": 128,
            "WINDOW_TILES": self.window_tiles,
            "TILES_CAPACITY": self.tiles_capacity,
            "ROUND_NORMALIZED": bool(round_normalized),
            "BF16_WEIGHT": bool(bf16_weight),
            "SILU_GATE": bool(silu_gate),
            "NORM_BEFORE_GATE": bool(norm_before_gate),
            "WEIGHT_PER_HEAD": bool(weight_per_head),
        }
        self.conv_opts = {
            "CHANNELS": self.channels,
            "STATE_LENGTH": self.conv_state_length,
            "KERNEL_SIZE": self.conv_kernel_size,
            "WINDOW_TILES": self.window_tiles,
            "TILES_CAPACITY": self.tiles_capacity,
            "BLOCK_C": 128,
            "ROUND_CONV": True,
        }
        self.tail_zero_opts = {
            "MAX_TOKENS": self.tokens,
            "HIDDEN": self.value_heads * 128,
            "BLOCK_H": 256,
        }
        self.state_opts = (
            self.channels,
            self.conv_state_length,
            self.conv_state_capacity,
            self.conv_strides[0],
            self.conv_strides[1],
            self.conv_strides[2],
            self.conv_max_speculative,
            False,  # DECODE
            False,  # MIXED
            128,    # BLOCK_C
        )
        self.resources = dp_kernels._side_resources(device, self.max_windows)
        self.programs = None
        self._prep_hist_compiled = None
        self._upd_state_compiled = None
        self._conv_compiled = None
        self._norm_compiled = None
        self._tail_zero_compiled = None
        self._warmed = False
        self.handle = next(_RING_HANDLES)
        _RING_CONTEXTS[self.handle] = self

    def __getstate__(self) -> dict[str, Any]:
        """Omit non-picklable retained program and stream handles when serializing forwards for AOT workers."""
        state = self.__dict__.copy()
        for key in (
            "layout",
            "caps",
            "resources",
            "programs",
            "_prep_hist_compiled",
            "_upd_state_compiled",
            "_conv_compiled",
            "_norm_compiled",
            "_tail_zero_compiled",
        ):
            state[key] = None
        return state

    def _build_binding(
        self,
        *,
        conv_ring,
        o_ring,
        workspace,
        a,
        b,
        A_log,
        dt_bias,
        recurrent_state,
        query_start_loc,
        initial_state_indices,
        final_state_indices,
        checkpoint_state_indices,
        checkpoint_offsets,
        num_seqs,
        num_tokens,
    ):
        from b12x.sequence._shared.delta_prefill.contract import Binding, _record_view

        plan = self.layout
        caps = self.caps
        tiles = caps.tiles_capacity
        ring = plan.workspace_windows * plan.window_tiles
        ring_rows = conv_ring.shape[0]
        o_rows = o_ring.shape[0]
        q_ring = conv_ring[:, : self.key_heads * 128].view(ring_rows, self.key_heads, 128)
        k_ring = conv_ring[:, self.key_heads * 128 : 2 * self.key_heads * 128].view(ring_rows, self.key_heads, 128)
        v_ring = conv_ring[:, 2 * self.key_heads * 128 :].view(ring_rows, self.value_heads, 128)
        o_ring_3d = o_ring.view(o_rows, self.value_heads, 128)
        return Binding(
            _state=plan,
            scratch=workspace,
            band_base=_record_view(workspace, plan, "band_base", (tiles + 2,), torch.int32),
            sorted_seq=_record_view(workspace, plan, "sorted_seq", (caps.max_seqs,), torch.int32),
            rank_of=_record_view(workspace, plan, "rank_of", (caps.max_seqs,), torch.int32),
            pos_seq=_record_view(workspace, plan, "pos_seq", (tiles,), torch.int32),
            pos_local=_record_view(workspace, plan, "pos_local", (tiles,), torch.int32),
            window_table=_record_view(workspace, plan, "window_table", (plan.max_windows, 2), torch.int32),
            ready_flags=_record_view(workspace, plan, "ready_flags", (ring, caps.heads), torch.int32),
            ws=_record_view(workspace, plan, "ws", (ring, caps.heads, 14080), torch.uint8),
            q=q_ring,
            k=k_ring,
            v=v_ring,
            raw_g=a,
            raw_beta=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            cu_seqlens=query_start_loc,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_offsets=checkpoint_offsets,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=o_ring_3d,
            token_capacity=self.tokens,
            seq_capacity=self.max_seqs,
        )

    def prewarm(
        self,
        *,
        projected, z, a, b, conv_weight, A_log, dt_bias, norm_weight,
        query_start_loc, convolution_slots, fresh, accepted_tokens,
        initial_state_indices, final_state_indices, checkpoint_state_indices, checkpoint_offsets,
        num_seqs, num_tokens, conv_state, recurrent_state, workspace,
        gathered_conv, out_values, out_scale_rows, out_scale_mma,
    ) -> None:
        if self._warmed:
            return
        conv_ring = torch.empty(self.conv_ring_shape, dtype=torch.bfloat16, device=self.device)
        o_ring = torch.empty(self.o_ring_shape, dtype=torch.bfloat16, device=self.device)
        binding = self._build_binding(
            conv_ring=conv_ring,
            o_ring=o_ring,
            workspace=workspace,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_offsets=checkpoint_offsets,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        self.programs = dp_kernels.compile_binding(binding, ring_qkv=True, ring_out=True)

        in_rs = int(projected.stride(0))
        ch_grid = triton.cdiv(self.channels, 128)
        # Warmup Triton kernels and materialize CUDA module handles before session freeze.
        self._prep_hist_compiled = sc_kernels._prepare_history_kernel.warmup(
            conv_state, convolution_slots, fresh, accepted_tokens, fresh, num_seqs, gathered_conv,
            *self.state_opts, num_warps=4, grid=(self.max_seqs, ch_grid, 1),
        )
        self._upd_state_compiled = sc_kernels._update_state_kernel.warmup(
            projected, gathered_conv, query_start_loc, convolution_slots, fresh, num_seqs, conv_state,
            *self.state_opts, in_rs, num_warps=4, grid=(self.max_seqs, ch_grid, 1),
        )
        self._conv_compiled = warmup_triton(
            _short_conv_gdn_window_kernel.fn,
            (projected, gathered_conv, conv_weight, query_start_loc, binding.pos_seq, binding.pos_local,
             convolution_slots, conv_ring, 0, in_rs),
            (self.window_tiles, ch_grid, 1),
            num_warps=_CONV_RING_CONFIG.num_warps,
            num_stages=_CONV_RING_CONFIG.num_stages,
            **self.conv_opts,
        )
        self._norm_compiled = warmup_triton(
            _gated_rms_norm_mxfp8_gdn_window_kernel.fn,
            (o_ring, z, norm_weight, query_start_loc, binding.pos_seq, binding.pos_local,
             out_values, out_scale_rows, out_scale_mma, 0, self.gate_row_stride),
            (self.window_tiles, self.value_heads, 1),
            num_warps=_NORM_RING_CONFIG.num_warps,
            num_stages=_NORM_RING_CONFIG.num_stages,
            **self.norm_opts,
        )
        self._tail_zero_compiled = warmup_triton(
            _zero_inactive_mxfp8_tail_kernel.fn,
            (num_tokens, out_values, out_scale_rows, out_scale_mma),
            (min(self.tokens, 192), triton.cdiv(self.value_heads * 128, 256), 1),
            num_warps=_TAIL_ZERO_CONFIG.num_warps,
            num_stages=_TAIL_ZERO_CONFIG.num_stages,
            **self.tail_zero_opts,
        )
        for compiled in (
            self._prep_hist_compiled,
            self._upd_state_compiled,
            self._conv_compiled,
            self._norm_compiled,
            self._tail_zero_compiled,
        ):
            load_programs(compiled)
        self._warmed = True

    def run(
        self,
        *,
        projected, z, a, b, conv_weight, A_log, dt_bias, norm_weight,
        query_start_loc, convolution_slots, fresh, accepted_tokens,
        initial_state_indices, final_state_indices, checkpoint_state_indices, checkpoint_offsets,
        num_seqs, num_tokens, conv_state, recurrent_state, workspace,
        gathered_conv, conv_ring, o_ring, out_values, out_scale_rows, out_scale_mma,
    ) -> None:
        if self._prep_hist_compiled is None or self._upd_state_compiled is None:
            raise RuntimeError("PreparedGdnL2Ring.run requires a prewarmed parent-process instance")
        # 1. Gather initial conv history and commit updated conv_state ONCE (tiny: <= max_seqs x 3 rows)
        ch_grid = triton.cdiv(self.channels, 128)
        in_rs = int(projected.stride(0))
        self._prep_hist_compiled[(self.max_seqs, ch_grid, 1)](
            conv_state, convolution_slots, fresh, accepted_tokens, fresh, num_seqs, gathered_conv,
            *self.state_opts,
        )
        self._upd_state_compiled[(self.max_seqs, ch_grid, 1)](
            projected, gathered_conv, query_start_loc, convolution_slots, fresh, num_seqs, conv_state,
            *self.state_opts, in_rs,
        )

        # 2. Construct ring-indexed binding (replacing q/k/v/output pointers with conv_ring/o_ring)
        binding = self._build_binding(
            conv_ring=conv_ring,
            o_ring=o_ring,
            workspace=workspace,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_offsets=checkpoint_offsets,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )

        conv_grid = (self.window_tiles, ch_grid, 1)
        norm_grid = (self.window_tiles, self.value_heads, 1)
        conv_opts = self.conv_opts
        norm_opts = self.norm_opts
        gate_rs = int(z.stride(0))

        def on_prep(b_cur, window):
            launch_triton(
                _short_conv_gdn_window_kernel,
                self._conv_compiled,
                (projected, gathered_conv, conv_weight, query_start_loc,
                 b_cur.pos_seq, b_cur.pos_local, convolution_slots, conv_ring, window, in_rs),
                conv_grid,
                **conv_opts,
            )

        def on_out(b_cur, window):
            launch_triton(
                _gated_rms_norm_mxfp8_gdn_window_kernel,
                self._norm_compiled,
                (o_ring, z, norm_weight, query_start_loc,
                 b_cur.pos_seq, b_cur.pos_local,
                 out_values, out_scale_rows, out_scale_mma, window, gate_rs),
                norm_grid,
                **norm_opts,
            )

        dp_kernels.run_prefill(
            binding,
            programs=self.programs,
            resources=self.resources,
            lower_bound=0.0,
            scale=self.scale,
            eps=self.eps,
            windows=self.max_windows,
            on_window_prepare=on_prep,
            on_window_output=on_out,
        )

        # 3. Zero any padded suffix rows [num_tokens, tokens)
        launch_triton(
            _zero_inactive_mxfp8_tail_kernel,
            self._tail_zero_compiled,
            (num_tokens, out_values, out_scale_rows, out_scale_mma),
            (min(self.tokens, 192), triton.cdiv(self.value_heads * 128, 256), 1),
            **self.tail_zero_opts,
        )
