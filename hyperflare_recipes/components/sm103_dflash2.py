# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103-native Triton DFlash2 circular FP8 KV ring writer and non-causal split-K GQA attention.

Replaces SM120-only ``PreparedPagedKVWriter``, ``PreparedWindowStaging``, and
``PreparedPagedAttention`` (``b12x.attention.paged``) for DFlash2 on GB300 SM103
(and also executes cleanly on SM120 for testing) while attending directly over
the circular FP8 draft KV rings with zero staging copy.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.dflash2 import _inverse, _norm, _rotary
from hyperflare_recipes.components.grouped_convolution import can_qwen3_rmsnorm, qwen3_rmsnorm
from hyperflare_recipes.components.head_norm_rope import (
    can_context_kv_qwen3_norm_rope_scatter,
    can_qkv_qwen3_norm_rope,
    context_kv_qwen3_norm_rope_scatter,
    qkv_qwen3_norm_rope,
    rotary_cos_sin as _rotary_cos_sin,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_batch import rotary_positions
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _sm103_write_draft_kv_ring_kernel(
    KeyPtr,
    ValPtr,
    HistKeyPtr,
    HistValPtr,
    SlotsPtr,
    k_s0,
    k_s1,
    v_s0,
    v_s1,
    hk_s0,
    hk_s1,
    hk_s2,
    hv_s0,
    hv_s1,
    hv_s2,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    slot = tl.load(SlotsPtr + tok)
    if slot < 0:
        return
    state_row = slot // WINDOW
    pos_mod = slot % WINDOW
    d = tl.arange(0, HEAD_DIM)
    k = tl.load(KeyPtr + tok * k_s0 + kv_h * k_s1 + d).to(tl.float32)
    v = tl.load(ValPtr + tok * v_s0 + kv_h * v_s1 + d).to(tl.float32)
    k_fp8 = tl.maximum(tl.minimum(k, 448.0), -448.0).to(tl.float8e4nv)
    v_fp8 = tl.maximum(tl.minimum(v, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(HistKeyPtr + state_row * hk_s0 + pos_mod * hk_s1 + kv_h * hk_s2 + d, k_fp8)
    tl.store(HistValPtr + state_row * hv_s0 + pos_mod * hv_s1 + kv_h * hv_s2 + d, v_fp8)


def write_draft_kv_ring(
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Write BF16 draft context K/V into circular FP8 E4M3 continuation rings (respecting row_bytes stride)."""
    tokens, kv_heads, head_dim = key.shape
    window = int(history_key.shape[1])
    if key.device.type != "cuda":
        valid = slots >= 0
        if bool(valid.any()):
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            s = slots[idx]
            rows = s // window
            pos = s % window
            history_key[rows, pos] = key[idx].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            history_value[rows, pos] = value[idx].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return
    torch.library.wrap_triton(_sm103_write_draft_kv_ring_kernel)[(tokens, kv_heads)](
        key,
        value,
        history_key,
        history_value,
        slots,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        history_key.stride(0),
        history_key.stride(1),
        history_key.stride(2),
        history_value.stride(0),
        history_value.stride(1),
        history_value.stride(2),
        WINDOW=window,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


@triton.jit
def _sm103_dflash2_gqa_splitk_kernel(
    QueryPtr,
    KeyPtr,
    ValPtr,
    HistKeyPtr,
    HistValPtr,
    StartsPtr,
    StateRowsPtr,
    LengthsPtr,
    QueryStartLocPtr,
    PartOutPtr,
    PartLsePtr,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    v_s0,
    v_s1,
    hk_s0,
    hk_s1,
    hk_s2,
    hv_s0,
    hv_s1,
    hv_s2,
    po_s0,
    po_s1,
    po_s2,
    po_s3,
    pl_s0,
    pl_s1,
    pl_s2,
    softmax_scale_log2,
    GQA_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_Q_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    prop_len = tl.load(LengthsPtr + b).to(tl.int32)
    qi = tl.arange(0, BLOCK_Q_PAD)
    d = tl.arange(0, HEAD_DIM)
    q_count = BLOCK_SIZE * GQA_GROUP

    po_base = PartOutPtr + b * po_s0 + kv_h * po_s1 + split_id * po_s2
    pl_base = PartLsePtr + b * pl_s0 + kv_h * pl_s1 + split_id * pl_s2

    if prop_len <= 0:
        tl.store(pl_base + qi, tl.full((BLOCK_Q_PAD,), float("-inf"), dtype=tl.float32), mask=qi < q_count)
        tl.store(
            po_base + qi[:, None] * po_s3 + d[None, :],
            tl.zeros((BLOCK_Q_PAD, HEAD_DIM), dtype=tl.float32),
            mask=(qi < q_count)[:, None],
        )
        return
    tl.device_assert(prop_len <= BLOCK_SIZE, "sm103_dflash2_gqa requires prop_len <= block_size")
    eff_prop_len = tl.minimum(tl.maximum(prop_len, 0), BLOCK_SIZE)

    q_start = tl.load(QueryStartLocPtr + b).to(tl.int64)
    start_pos = tl.load(StartsPtr + b).to(tl.int64)
    srow = tl.load(StateRowsPtr + b).to(tl.int64)

    tok_i = qi // GQA_GROUP
    gh_i = qi % GQA_GROUP
    head_i = kv_h * GQA_GROUP + gh_i
    q_valid = (qi < q_count) & (tok_i < eff_prop_len)

    q = tl.load(
        QueryPtr + (q_start + tok_i)[:, None] * q_s0 + head_i[:, None] * q_s1 + d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_Q_PAD,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q_PAD,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q_PAD, HEAD_DIM), dtype=tl.float32)

    # 1. Attend over this split's slice of circular FP8 target history [hist_start .. start_pos - 1].
    hist_len = tl.maximum(tl.minimum(start_pos, WINDOW), 0)
    hist_start = start_pos - hist_len
    chunk = tl.cdiv(hist_len, SPLIT_K)
    s_begin = split_id * chunk
    s_end = tl.minimum(s_begin + chunk, hist_len)

    hk_base = HistKeyPtr + srow * hk_s0 + kv_h * hk_s2
    hv_base = HistValPtr + srow * hv_s0 + kv_h * hv_s2

    n_pos = s_begin
    while n_pos < s_end:
        offs_n = n_pos + tl.arange(0, BLOCK_N)
        n_mask = offs_n < s_end
        ring_idx = (hist_start + offs_n) % WINDOW
        k_fp8 = tl.load(hk_base + ring_idx[:, None] * hk_s1 + d[None, :], mask=n_mask[:, None], other=0.0)
        v_fp8 = tl.load(hv_base + ring_idx[:, None] * hv_s1 + d[None, :], mask=n_mask[:, None], other=0.0)
        k_bf16 = k_fp8.to(tl.bfloat16)
        v_bf16 = v_fp8.to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf16), out_dtype=tl.float32) * softmax_scale_log2
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf16, out_dtype=tl.float32)
        m_i = m_new
        n_pos += BLOCK_N

    # 2. Split 0 also attends non-causally over the proposal block's BF16 K/V tokens.
    if split_id == 0:
        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < eff_prop_len
        kp = tl.load(
            KeyPtr + (q_start + p_offs)[:, None] * k_s0 + kv_h * k_s1 + d[None, :],
            mask=p_mask[:, None],
            other=0.0,
        )
        vp = tl.load(
            ValPtr + (q_start + p_offs)[:, None] * v_s0 + kv_h * v_s1 + d[None, :],
            mask=p_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(kp), out_dtype=tl.float32) * softmax_scale_log2
        qk = tl.where(p_mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vp, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_norm = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))
    tl.store(pl_base + qi, lse, mask=qi < q_count)
    tl.store(po_base + qi[:, None] * po_s3 + d[None, :], out_norm, mask=(qi < q_count)[:, None])


@triton.jit
def _sm103_dflash2_gqa_combine_kernel(
    PartOutPtr,
    PartLsePtr,
    LengthsPtr,
    QueryStartLocPtr,
    OutPtr,
    po_s0,
    po_s1,
    po_s2,
    po_s3,
    pl_s0,
    pl_s1,
    pl_s2,
    o_s0,
    o_s1,
    GQA_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    tok_i = tl.program_id(2).to(tl.int64)

    prop_len = tl.load(LengthsPtr + b).to(tl.int64)
    eff_prop_len = tl.minimum(tl.maximum(prop_len, 0), BLOCK_SIZE)
    if tok_i >= eff_prop_len:
        return
    q_start = tl.load(QueryStartLocPtr + b).to(tl.int64)

    gh = tl.arange(0, GQA_GROUP)
    d = tl.arange(0, HEAD_DIM)
    qi = tok_i * GQA_GROUP + gh
    head_i = kv_h * GQA_GROUP + gh

    m_max = tl.full((GQA_GROUP,), float("-inf"), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(PartLsePtr + b * pl_s0 + kv_h * pl_s1 + s * pl_s2 + qi)
        m_max = tl.maximum(m_max, lse_s)

    w_sum = tl.zeros((GQA_GROUP,), dtype=tl.float32)
    acc = tl.zeros((GQA_GROUP, HEAD_DIM), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(PartLsePtr + b * pl_s0 + kv_h * pl_s1 + s * pl_s2 + qi)
        w_s = tl.where(m_max == float("-inf"), 0.0, tl.exp2(lse_s - m_max))
        part_s = tl.load(PartOutPtr + b * po_s0 + kv_h * po_s1 + s * po_s2 + qi[:, None] * po_s3 + d[None, :])
        w_sum += w_s
        acc += part_s * w_s[:, None]

    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    out = (acc * inv_w[:, None]).to(tl.bfloat16)
    tl.store(OutPtr + (q_start + tok_i) * o_s0 + head_i[:, None] * o_s1 + d[None, :], out)


def dflash2_gqa_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    block_size: int | None = None,
) -> torch.Tensor:
    """Pure PyTorch FP32 reference for non-causal DFlash2 GQA over circular FP8 rings + BF16 proposals."""
    tokens, num_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    window = history_key.shape[1]
    gqa_group = num_heads // kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros_like(query)
    batch = int(starts.numel())

    for b in range(batch):
        prop_len = int(lengths[b].item())
        if prop_len <= 0:
            continue
        if block_size is not None and prop_len > block_size:
            raise ValueError(
                f"dflash2_gqa requires lengths[{b}]={prop_len} <= block_size={block_size}"
            )
        q_off = int(query_start_loc[b].item())
        start_pos = int(starts[b].item())
        srow = int(state_rows[b].item())
        hist_len = max(0, min(start_pos, window))
        hist_start = start_pos - hist_len

        q_b = query[q_off : q_off + prop_len].float()  # [P, H, D]
        kp_b = key[q_off : q_off + prop_len].float()   # [P, Hkv, D]
        vp_b = value[q_off : q_off + prop_len].float()

        if hist_len > 0:
            ring_idx = (torch.arange(hist_len, device=query.device, dtype=torch.int64) + hist_start) % window
            kh_b = history_key[srow, ring_idx].to(torch.bfloat16).float()
            vh_b = history_value[srow, ring_idx].to(torch.bfloat16).float()
            k_all = torch.cat((kh_b, kp_b), dim=0)  # [hist_len + P, Hkv, D]
            v_all = torch.cat((vh_b, vp_b), dim=0)
        else:
            k_all = kp_b
            v_all = vp_b

        # Expand KV heads across GQA group.
        k_exp = k_all.repeat_interleave(gqa_group, dim=1)  # [N, H, D]
        v_exp = v_all.repeat_interleave(gqa_group, dim=1)
        scores = torch.einsum("phd,nhd->hpn", q_b, k_exp) * scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("hpn,nhd->phd", probs, v_exp)
        out[q_off : q_off + prop_len] = attn.to(query.dtype)
    return out


def sm103_dflash2_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    block_size: int,
    split_k: int = 4,
    part_out: torch.Tensor | None = None,
    part_lse: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    splitk_op=None,
    combine_op=None,
) -> torch.Tensor:
    """Launch SM103-native non-causal split-K GQA directly over circular FP8 history rings + BF16 proposals.

    Callers must satisfy ``0 <= lengths[b] <= block_size <= 16`` for every batch row ``b``.
    Optional ``part_out``, ``part_lse``, ``out``, and pre-warmed ``splitk_op``/``combine_op``
    (from ``prepare_triton``) eliminate hot-path GPU allocations and JIT dispatch overhead.
    """
    tokens, num_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    if num_heads % kv_heads != 0:
        raise ValueError(f"GQA requires num_heads ({num_heads}) divisible by kv_heads ({kv_heads})")
    gqa_group = num_heads // kv_heads
    if gqa_group <= 0 or (gqa_group & (gqa_group - 1)) != 0:
        raise ValueError(
            f"SM103 DFlash2 GQA requires power-of-two num_heads // kv_heads, got {gqa_group}"
        )
    if block_size <= 0 or block_size > 16:
        raise ValueError(f"SM103 DFlash2 attention supports block_size in [1, 16], got {block_size}")
    if query.device.type != "cuda":
        res = dflash2_gqa_reference(
            query,
            key,
            value,
            history_key,
            history_value,
            starts,
            state_rows,
            lengths,
            query_start_loc,
            block_size=block_size,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res
    batch = int(starts.numel())
    window = int(history_key.shape[1])

    q_count = block_size * gqa_group
    block_q_pad = triton.next_power_of_2(max(16, q_count))
    block_p = 16
    block_n = 64
    softmax_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    expected_po = (batch, kv_heads, split_k, q_count, head_dim)
    expected_pl = (batch, kv_heads, split_k, q_count)
    if part_out is None:
        part_out = torch.empty(expected_po, dtype=torch.float32, device=query.device)
    elif tuple(part_out.shape) != expected_po or part_out.dtype != torch.float32:
        raise ValueError(f"part_out must be float32 {expected_po}, got {tuple(part_out.shape)} {part_out.dtype}")
    if part_lse is None:
        part_lse = torch.empty(expected_pl, dtype=torch.float32, device=query.device)
    elif tuple(part_lse.shape) != expected_pl or part_lse.dtype != torch.float32:
        raise ValueError(f"part_lse must be float32 {expected_pl}, got {tuple(part_lse.shape)} {part_lse.dtype}")
    if out is None:
        out = torch.zeros_like(query)
    else:
        if tuple(out.shape) != tuple(query.shape) or out.dtype != query.dtype:
            raise ValueError(f"out must match query {tuple(query.shape)} {query.dtype}")
        out.zero_()

    splitk_args = (
        query,
        key,
        value,
        history_key,
        history_value,
        starts,
        state_rows,
        lengths,
        query_start_loc,
        part_out,
        part_lse,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        history_key.stride(0),
        history_key.stride(1),
        history_key.stride(2),
        history_value.stride(0),
        history_value.stride(1),
        history_value.stride(2),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_out.stride(3),
        part_lse.stride(0),
        part_lse.stride(1),
        part_lse.stride(2),
        softmax_scale_log2,
    )
    splitk_opts = dict(
        GQA_GROUP=gqa_group,
        BLOCK_SIZE=block_size,
        BLOCK_Q_PAD=block_q_pad,
        BLOCK_N=block_n,
        BLOCK_P=block_p,
        WINDOW=window,
        HEAD_DIM=head_dim,
        SPLIT_K=split_k,
        num_warps=4,
    )
    if splitk_op is not None and not torch.compiler.is_compiling():
        launch_triton(splitk_op.kernel, splitk_op.compiled, splitk_args, splitk_op.grid, **splitk_op.options)
    else:
        torch.library.wrap_triton(_sm103_dflash2_gqa_splitk_kernel)[(batch, kv_heads, split_k)](
            *splitk_args,
            **splitk_opts,
        )

    combine_args = (
        part_out,
        part_lse,
        lengths,
        query_start_loc,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_out.stride(3),
        part_lse.stride(0),
        part_lse.stride(1),
        part_lse.stride(2),
        out.stride(0),
        out.stride(1),
    )
    combine_opts = dict(
        GQA_GROUP=gqa_group,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        SPLIT_K=split_k,
        num_warps=4,
    )
    if combine_op is not None and not torch.compiler.is_compiling():
        launch_triton(combine_op.kernel, combine_op.compiled, combine_args, combine_op.grid, **combine_op.options)
    else:
        torch.library.wrap_triton(_sm103_dflash2_gqa_combine_kernel)[(batch, kv_heads, block_size)](
            *combine_args,
            **combine_opts,
        )
    return out


class Sm103PreparedContext:
    """SM103-native drop-in replacement for ``dflash2.PreparedContext`` (zero b12x SM120 KV writer)."""

    def __init__(
        self,
        weights,
        auxiliary,
        metadata,
        pool,
        *,
        session,
        name,
        workspace,
        runtime=None,
        coordinator=None,
        compact_prefill=False,
        examples=None,
    ):
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window
        if compact and tokens != self.window:
            raise ValueError("compact prefill context requires one retained window of auxiliary rows")
        self.compact = compact
        _, kv_heads = a.local(weights.shard)
        self.kv_heads, self.key_dim, self.value_dim = kv_heads, a.key_dim, a.value_dim
        self.inverse = _inverse(a, auxiliary.device)
        local = declaration_tensor(
            examples,
            "dflash.context.local",
            (tokens, hidden // weights.shard.world_size),
            torch.bfloat16,
            auxiliary.device,
        )
        projected = declaration_tensor(
            examples, "dflash.context.projected", (tokens, hidden), torch.bfloat16, auxiliary.device
        )
        self.project = prepare_projection(
            auxiliary,
            weights.draft.projection,
            local,
            session=session,
            name=name + ".project",
            workspace=workspace,
        ).functional(session=session)
        self.gather = PreparedChunkedAllGather(
            local,
            projected,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".gather",
        )
        self.gather.functional(session=session)
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv_shape = (tokens, c.layers * kv_heads * (a.key_dim + a.value_dim))
        kv = declaration_tensor(examples, "dflash.context.kv", kv_shape, torch.bfloat16, auxiliary.device)
        self.project_kv = prepare_projection(
            projected,
            weights.draft.context_kv,
            kv,
            session=session,
            name=name + ".kv",
            workspace=workspace,
        ).functional(session=session)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            hist_k = pool.reserved_region(f"draft{index}.key")
            hist_v = pool.reserved_region(f"draft{index}.value")
            self.layers.append((norm, hist_k, hist_v))
        self._fused_scatter = self._prepare_fused_scatter(pool)

    def _prepare_fused_scatter(self, pool):
        if not self.layers or self.value_dim != self.key_dim:
            return None
        base = getattr(pool, "reserved_backing", None)
        if base is None:
            base = getattr(pool, "backing", None)
        if (
            not isinstance(base, torch.Tensor)
            or not base.is_cuda
            or base.dtype != torch.uint8
            or base.ndim != 2
            or base.shape[0] <= 0
            or base.shape[1] <= 0
            or base.stride(0) <= 0
            or base.stride(1) != 1
        ):
            return None
        first_norm = self.layers[0][0]
        if not isinstance(first_norm, Qwen3RMSNorm):
            return None
        eps = first_norm.variance_epsilon
        base_ptr, storage_ptr = base.data_ptr(), base.untyped_storage().data_ptr()
        expected_shape = (base.shape[0], self.window, self.kv_heads, self.key_dim)
        tok_stride = head_stride = None
        k_weights_list, offset_pairs = [], []
        for norm, hist_k, hist_v in self.layers:
            if (
                not isinstance(norm, Qwen3RMSNorm)
                or norm.variance_epsilon != eps
                or not norm.weight.is_cuda
                or norm.weight.device != base.device
                or norm.weight.dtype != torch.bfloat16
                or norm.weight.shape != (self.key_dim,)
                or not norm.weight.is_contiguous()
            ):
                return None
            pair = []
            for cache in (hist_k, hist_v):
                if (
                    not cache.is_cuda
                    or cache.device != base.device
                    or cache.dtype != torch.float8_e4m3fn
                    or cache.shape != expected_shape
                    or cache.stride(0) != base.stride(0)
                    or cache.stride(3) != 1
                    or cache.stride(1) < 0
                    or cache.stride(2) < 0
                    or cache.untyped_storage().data_ptr() != storage_ptr
                ):
                    return None
                if tok_stride is None:
                    tok_stride, head_stride = cache.stride(1), cache.stride(2)
                elif (cache.stride(1), cache.stride(2)) != (tok_stride, head_stride):
                    return None
                ring_span = (self.window - 1) * tok_stride + (self.kv_heads - 1) * head_stride + self.key_dim
                offset = cache.data_ptr() - base_ptr
                if offset < 0 or offset + ring_span > base.shape[1]:
                    return None
                pair.append(offset)
            k_weights_list.append(norm.weight)
            offset_pairs.append(pair)
        k_weights = persistent_copy(torch.stack(k_weights_list, dim=0).contiguous())
        kv_offsets = persistent_copy(torch.tensor(offset_pairs, dtype=torch.int64, device=base.device))
        return (
            base,
            k_weights,
            kv_offsets,
            tok_stride,
            head_stride,
            eps,
            tuple(norm for norm, _, _ in self.layers),
            tuple((hist_k, hist_v) for _, hist_k, hist_v in self.layers),
        )

    def functional(self):
        return self

    def _try_fused_kv_scatter(self, kv: torch.Tensor, rope: torch.Tensor, slots: torch.Tensor) -> bool:
        fused = getattr(self, "_fused_scatter", None)
        if (
            fused is None
            or not kv.is_cuda
            or kv.dtype != torch.bfloat16
            or self.inverse.ndim != 1
            or self.inverse.numel() * 2 != self.key_dim
            or rope.device != kv.device
            or self.inverse.device != kv.device
            or rope.ndim not in (1, 2)
            or rope.shape[0] != kv.shape[0]
        ):
            return False
        cache_base, k_weights, kv_offsets, tok_stride, head_stride, eps, orig_norms, orig_caches = fused
        if len(self.layers) != len(orig_norms):
            return False
        for (norm, hist_k, hist_v), orig_norm, (orig_k, orig_v) in zip(
            self.layers, orig_norms, orig_caches, strict=True
        ):
            if norm is not orig_norm or hist_k is not orig_k or hist_v is not orig_v or not isinstance(norm, Qwen3RMSNorm):
                return False
        if not can_context_kv_qwen3_norm_rope_scatter(
            kv,
            k_weights,
            None,
            slots,
            cache_base,
            kv_offsets,
            kv_heads=self.kv_heads,
            head_dim=self.key_dim,
            window=self.window,
            cache_tok_stride=tok_stride,
            cache_head_stride=head_stride,
            value_dim=self.value_dim,
            eps=eps,
        ):
            return False
        cos_sin = _rotary_cos_sin(rope, self.inverse, kv.dtype)
        context_kv_qwen3_norm_rope_scatter(
            kv,
            k_weights,
            cos_sin,
            slots,
            cache_base,
            kv_offsets,
            kv_heads=self.kv_heads,
            head_dim=self.key_dim,
            window=self.window,
            cache_tok_stride=tok_stride,
            cache_head_stride=head_stride,
            eps=eps,
        )
        return True

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if not self.compact:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            valid = (positions >= 0) & (offset >= 0) & (offset < count)
            valid &= offset >= (count - self.window).clamp_min(0)
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            offsets = torch.arange(auxiliary.shape[0], device=auxiliary.device)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            valid = (offsets < kept) & (positions >= 0)
            states = m.state_rows[0]
        rope, axes = positions, rotary_positions(m)
        if axes is not m.positions:
            rope = axes[indices] if self.compact else axes
        slots = torch.where(valid, states * self.window + positions.remainder(self.window), -1)
        gathered = self.gather(self.project(auxiliary))
        if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(gathered, self.norm.weight):
            projected = qwen3_rmsnorm(gathered, self.norm.weight, self.norm.variance_epsilon)
        else:
            projected = self.norm(gathered)
        kv = self.project_kv(projected)
        if self._try_fused_kv_scatter(kv, rope, slots):
            return
        key_shape = (auxiliary.shape[0], self.kv_heads, self.key_dim)
        val_shape = (auxiliary.shape[0], self.kv_heads, self.value_dim)
        width = self.kv_heads * self.key_dim
        chunks = kv.view(auxiliary.shape[0], len(self.layers), width + self.kv_heads * self.value_dim)
        for index, (norm, hist_k, hist_v) in enumerate(self.layers):
            key = _rotary(norm(chunks[:, index, :width].view(key_shape)), rope, self.inverse).contiguous()
            value = chunks[:, index, width:].view(val_shape).contiguous()
            write_draft_kv_ring(key, value, hist_k, hist_v, slots)

    def scratch_tensors(self):
        return ()


class Sm103DraftAttention:
    """SM103-native drop-in replacement for ``dflash2.DraftAttention`` (zero window staging, zero b12x)."""

    accepts_shared_inverse: bool = True
    accepts_rotary_cos_sin: bool = True

    def __init__(
        self,
        index,
        weights,
        source,
        config,
        shard,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        inverse=None,
    ):
        a, self.window = config.attention, config.attention.window
        self.block_size = int(scratch.block_size)
        self.split_k = 4
        self.qkv = prepare_projection(
            source,
            weights.qkv,
            scratch.qkv,
            session=session,
            name=name + ".qkv",
            workspace=workspace,
        ).functional(session=session)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device) if inverse is None else inverse
        self.history_key = pool.reserved_region(f"draft{index}.key")
        self.history_value = pool.reserved_region(f"draft{index}.value")
        self.output = prepare_projection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".output",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedAllReduce(
            scratch.partial,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)
        self.hidden_size = config.text["hidden_size"]
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)

        # Pre-warm Triton kernels once during preparation without retaining any ScratchArena views
        # (functional capture allocates part_out/part_lse/out directly from core_storage.graph_pool).
        batch = int(metadata.starts.numel())
        q_heads, head_dim = self.query_shape[1], self.query_shape[2]
        kv_heads = self.key_shape[1]
        gqa_group = q_heads // kv_heads
        q_count = self.block_size * gqa_group
        self._warm_batch = batch
        self._warm_q_shape = self.query_shape
        self._warm_dtype = scratch.attended.dtype
        self._splitk_op = None
        self._combine_op = None
        if source.device.type == "cuda" and 1 <= self.block_size <= 16:
            softmax_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634
            block_q_pad = triton.next_power_of_2(max(16, q_count))
            warm_part_out = torch.empty(
                (batch, kv_heads, self.split_k, q_count, head_dim), dtype=torch.float32, device=source.device
            )
            warm_part_lse = torch.empty(
                (batch, kv_heads, self.split_k, q_count), dtype=torch.float32, device=source.device
            )
            self._splitk_op = prepare_triton(
                _sm103_dflash2_gqa_splitk_kernel,
                (
                    scratch.query,
                    scratch.key,
                    scratch.value,
                    self.history_key,
                    self.history_value,
                    metadata.starts,
                    metadata.state_rows,
                    metadata.lengths,
                    metadata.query_start_loc,
                    warm_part_out,
                    warm_part_lse,
                    scratch.query.stride(0),
                    scratch.query.stride(1),
                    scratch.key.stride(0),
                    scratch.key.stride(1),
                    scratch.value.stride(0),
                    scratch.value.stride(1),
                    self.history_key.stride(0),
                    self.history_key.stride(1),
                    self.history_key.stride(2),
                    self.history_value.stride(0),
                    self.history_value.stride(1),
                    self.history_value.stride(2),
                    warm_part_out.stride(0),
                    warm_part_out.stride(1),
                    warm_part_out.stride(2),
                    warm_part_out.stride(3),
                    warm_part_lse.stride(0),
                    warm_part_lse.stride(1),
                    warm_part_lse.stride(2),
                    softmax_scale_log2,
                ),
                (batch, kv_heads, self.split_k),
                GQA_GROUP=gqa_group,
                BLOCK_SIZE=self.block_size,
                BLOCK_Q_PAD=block_q_pad,
                BLOCK_N=64,
                BLOCK_P=16,
                WINDOW=int(self.history_key.shape[1]),
                HEAD_DIM=head_dim,
                SPLIT_K=self.split_k,
                num_warps=4,
            )
            self._combine_op = prepare_triton(
                _sm103_dflash2_gqa_combine_kernel,
                (
                    warm_part_out,
                    warm_part_lse,
                    metadata.lengths,
                    metadata.query_start_loc,
                    scratch.attended,
                    warm_part_out.stride(0),
                    warm_part_out.stride(1),
                    warm_part_out.stride(2),
                    warm_part_out.stride(3),
                    warm_part_lse.stride(0),
                    warm_part_lse.stride(1),
                    warm_part_lse.stride(2),
                    scratch.attended.stride(0),
                    scratch.attended.stride(1),
                ),
                (batch, kv_heads, self.block_size),
                GQA_GROUP=gqa_group,
                BLOCK_SIZE=self.block_size,
                HEAD_DIM=head_dim,
                SPLIT_K=self.split_k,
                num_warps=4,
            )
            del warm_part_out, warm_part_lse

    def functional(self):
        return self

    def project(self, source, metadata, *, rotary_cos_sin=None):
        m = metadata
        q_heads, key_dim = self.query_shape[1], self.query_shape[2]
        kv_heads, value_dim = self.key_shape[1], self.value_shape[2]
        q_width = q_heads * key_dim
        kv_width = kv_heads * key_dim
        projected = self.qkv(source)
        if (
            isinstance(self.q_norm, Qwen3RMSNorm)
            and isinstance(self.k_norm, Qwen3RMSNorm)
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and projected.shape[0] == self.query_shape[0]
            and self.key_shape[2] == key_dim
            and self.value_shape[1] == kv_heads
            and self.inverse.ndim == 1
            and self.inverse.numel() * 2 == key_dim
            and projected.is_cuda
            and projected.dtype == torch.bfloat16
        ):
            cos_sin = rotary_cos_sin
            if cos_sin is None:
                rope_pos = rotary_positions(m)
                if (
                    rope_pos.device == projected.device
                    and self.inverse.device == projected.device
                    and rope_pos.ndim in (1, 2)
                    and rope_pos.shape[0] == projected.shape[0]
                ):
                    cos_sin = _rotary_cos_sin(rope_pos, self.inverse, projected.dtype)
            if cos_sin is not None and can_qkv_qwen3_norm_rope(
                projected,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=key_dim,
                value_dim=value_dim,
                eps=self.q_norm.variance_epsilon,
            ):
                query, key, value = qkv_qwen3_norm_rope(
                    projected,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_sin,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    head_dim=key_dim,
                    eps=self.q_norm.variance_epsilon,
                )
                return projected, query, key, value
        q, k, v = projected.split((q_width, kv_width, kv_heads * value_dim), -1)
        query = _rotary(self.q_norm(q.view(self.query_shape)), rotary_positions(m), self.inverse).contiguous()
        key = _rotary(self.k_norm(k.view(self.key_shape)), rotary_positions(m), self.inverse).contiguous()
        value = v.view(self.value_shape).contiguous()
        return projected, query, key, value

    def attend(self, query, key, value, metadata):
        m = metadata
        use_warm_ops = (
            self._splitk_op is not None
            and self._combine_op is not None
            and tuple(query.shape) == self._warm_q_shape
            and query.dtype == self._warm_dtype
            and int(m.starts.numel()) == self._warm_batch
        )
        return sm103_dflash2_gqa(
            query,
            key,
            value,
            self.history_key,
            self.history_value,
            m.starts,
            m.state_rows,
            m.lengths,
            m.query_start_loc,
            block_size=self.block_size,
            split_k=self.split_k,
            splitk_op=self._splitk_op if use_warm_ops else None,
            combine_op=self._combine_op if use_warm_ops else None,
        )

    def __call__(self, source, metadata, *, rotary_cos_sin=None):
        _, query, key, value = self.project(source, metadata, rotary_cos_sin=rotary_cos_sin)
        attended = self.attend(query, key, value, metadata)
        return self.reduce(self.output(attended.flatten(1)))
