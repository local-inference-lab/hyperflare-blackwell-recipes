# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 attention and 5-layer DSpark parallel drafter blocks for Inkling-2-Small Parallax.

All SM103 operators execute natively on Blackwell SM103:
- Target attention: ``tml-fa4`` (prefill, ``page_size=64``) + Blackwell Gluon ``tcgen05`` TMA (decode/verify)
- DSpark draft: Blackwell Gluon ``tcgen05`` TMA block attention + fused 8x8 LSE merge + SM103 RNN head
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.preparation import get_active_sm_count
from flashinfer.activation import silu_and_mul
from flashinfer.gemm import mm_bf16
from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
from flashinfer.norm import rmsnorm as fi_rmsnorm

tldevice = triton.language.extra.cuda.libdevice

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
from hyperflare_recipes.components.inkling2_sm103_attention import (
    fused_kv_conv_clip_write,
    plan_decode_splits,
    prepare_prefill_subchunk_meta,
    qr_clip_and_shear,
    retain_local_kv_bf16,
    rotated_ring_table,
    sm103_gluon_decode_attention,
    sm103_tml_fa4_prefill_attention,
    stage_local_kv_bf16,
    write_kv_interleaved,
)
from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.recipes.inkling2.attention import Columns
from hyperflare_recipes.recipes.inkling2.dspark import DraftForwards, inverse_frequencies
from hyperflare_recipes.recipes.inkling2.dspark_state import context_slots, mix_features, rotary
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros

from . import sm103_dspark_kernel
from .pool import ContinuationPool, KV_DTYPE, PAGE_TOKENS
from .weights import Sm103AttentionWeights


_MXFP8_QMOD = None
_MXFP8_RUNNERS: dict[tuple[str, int, int], object] = {}
PREFILL_ATTN_SUBCHUNK = 4096


def _get_mxfp8_exec(backend: str, device: torch.device):
    global _MXFP8_QMOD
    if _MXFP8_QMOD is None:
        from flashinfer.quantization.fp8_quantization import gen_mxfp8_quantization_sm100_module

        _MXFP8_QMOD = gen_mxfp8_quantization_sm100_module().build_and_load()
    major, minor = torch.cuda.get_device_capability(device)
    key = (backend, major, minor)
    runner = _MXFP8_RUNNERS.get(key)
    if runner is None:
        from flashinfer.gemm import gemm_base

        runner = (
            gemm_base.get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()
            if backend == "cutlass"
            else gemm_base._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)
        )
        _MXFP8_RUNNERS[key] = runner
    return _MXFP8_QMOD, runner


_MXFP8_OPROJ_TACTIC_M16 = ((128, 8), (1, 1), True, False, 2)


def _mxfp8_linear_prequant(
    aq: torch.Tensor,
    asf: torch.Tensor,
    weight,
    ws: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native SM103 MXFP8 GEMM from pre-quantized ``(aq, asf)`` (zero separate quantize launch)."""
    try:
        from b12x.gemm.blockscaled import scale_storage
    except ImportError:
        from b12x.gemm.blockscaled._a16 import scale_storage

    m, k = aq.shape
    backend = "cute-dsl" if m <= 64 else "cutlass"
    _, runner = _get_mxfp8_exec(backend, aq.device)
    w_q = weight.weight.values
    w_sf = scale_storage(weight.weight.scale_mma, weight.out_features, weight.padded_in_features, 32)
    if out is None:
        out = torch.empty((m, weight.out_features), dtype=torch.bfloat16, device=aq.device)
    tactic = _MXFP8_OPROJ_TACTIC_M16 if (backend == "cute-dsl" and m <= 16 and k == 6144 and weight.out_features == 4608) else -1
    if tactic != -1:
        try:
            runner(inputs=[aq, w_q.T, asf, w_sf, torch.bfloat16, out, ws], tactic=tactic)
            return out
        except Exception:
            pass
    runner(inputs=[aq, w_q.T, asf, w_sf, torch.bfloat16, out, ws], tactic=-1)
    return out


def _mxfp8_linear(
    x: torch.Tensor,
    weight,
    ws: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    aq_buf: torch.Tensor | None = None,
    asf_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native SM103 MXFP8 GEMM using caller-owned workspace (zero unowned CUDA graph pools)."""
    from flashinfer import SfLayout

    x_2d = x.contiguous()
    m, k = x_2d.shape
    backend = "cute-dsl" if m <= 64 else "cutlass"
    qmod, _ = _get_mxfp8_exec(backend, x_2d.device)
    aq_elems = m * k
    aq = (
        aq_buf[:aq_elems].view(torch.float8_e4m3fn).view(m, k)
        if (aq_buf is not None and aq_buf.numel() >= aq_elems)
        else torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    )
    sf_size = triton.cdiv(m, 128) * triton.cdiv(k // 32, 4) * 512
    asf = (
        asf_buf[:sf_size]
        if (asf_buf is not None and asf_buf.numel() >= sf_size)
        else torch.empty((sf_size,), dtype=torch.uint8, device=x_2d.device)
    )
    qmod.mxfp8_quantize(x_2d, aq, asf, SfLayout.layout_128x4.value, 32, True)
    return _mxfp8_linear_prequant(aq, asf, weight, ws, out=out)


def _bf16_linear(
    x: torch.Tensor,
    weight,
    ws: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    aq_buf: torch.Tensor | None = None,
    asf_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native SM103 BF16 or MXFP8 GEMM using CuTe DSL at M <= 64 and cuBLASLt/CUTLASS above."""
    if not isinstance(weight, torch.Tensor):
        return _mxfp8_linear(x, weight, ws, out=out, aq_buf=aq_buf, asf_buf=asf_buf)
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    backend = "cute-dsl" if m <= 64 and weight.shape[0] % 8 == 0 and weight.shape[1] % 8 == 0 else "cublaslt"
    try:
        mm_bf16(x, weight.T, out=out, backend=backend, pdl=(backend == "cute-dsl"), workspace_buffer=ws)
    except Exception:
        mm_bf16(x, weight.T, out=out, backend="cublaslt", workspace_buffer=ws)
    return out


def _ring_slots(positions: torch.Tensor, rows: torch.Tensor, ring: int, row_pages: int) -> torch.Tensor:
    slot = positions.clamp_min(0).remainder(ring)
    page = rows * row_pages + slot // PAGE_TOKENS
    return torch.where(positions >= 0, page * PAGE_TOKENS + slot % PAGE_TOKENS, -1)


def _rotated_ring(m, ring: int, window: int, row_pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    count = ring // PAGE_TOKENS
    current = (m.starts + m.lengths - 1).clamp_min(0)
    first = (m.starts - window + 1).clamp_min(0) // PAGE_TOKENS
    columns = torch.arange(count, device=current.device)
    pages = m.state_rows[:, None] * row_pages + (first[:, None] + columns).remainder(count)
    lengths = torch.where(m.lengths > 0, current + 1 - first * PAGE_TOKENS, 0)
    return pages.int(), lengths.int()


def _page_slots(m) -> torch.Tensor:
    page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
    return torch.where((m.positions >= 0) & (page >= 0), page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)


@dataclass(frozen=True)
class Sm103LayerCache:
    kv: torch.Tensor
    key_history: torch.Tensor
    value_history: torch.Tensor
    ring_row_pages: int = 0
    kv_rings: torch.Tensor | None = None

    @classmethod
    def of(cls, pool: ContinuationPool, layer: int) -> Sm103LayerCache:
        if pool.text.local(layer):
            return cls(
                pool.ring_pages(layer),
                pool.history(layer, "key_convolution"),
                pool.history(layer, "value_convolution"),
                pool.ring_row_pages,
                pool.ring_rows(layer),
            )
        return cls(
            pool.kv_cache(layer),
            pool.history(layer, "key_convolution"),
            pool.history(layer, "value_convolution"),
        )


class PreparedSm103Attention(torch.nn.Module):
    """Whole-head SM103 Inkling-2 attention: tml-fa4 prefill + Gluon tcgen05 decode/verify."""

    def __init__(
        self,
        layer: int,
        weights: Sm103AttentionWeights,
        text,
        cache: Sm103LayerCache,
        metadata,
        *,
        mode: str,
        tokens: int,
        mm_workspace: torch.Tensor,
        shared_attn_scratch: dict[str, torch.Tensor],
        compute_sms: int | None = None,
    ):
        super().__init__()
        self.layer = layer
        self.mode = mode
        self.text = text
        self.cache = cache
        self.local = text.local(layer)
        self.heads = text.heads
        self.kv_heads = text.kv_heads
        self.dim = text.head_dim
        self.window = text.window
        self.ring = text.window + 2 * PAGE_TOKENS
        self.scale = self.dim ** -0.5
        self.tokens = tokens
        self.requests = metadata.lengths.numel()
        self.max_query_tokens = metadata.max_query_tokens
        self.weights = weights
        self.mm_ws = mm_workspace
        self.columns = Columns.of(self.local, self.heads, self.kv_heads, self.dim, text.convolution_width)
        self.key_convolution = PreparedCausalConvolution(
            weights.key_convolution, cache.key_history, dynamic_heads=0 if self.local else self.kv_heads
        )
        self.value_convolution = PreparedCausalConvolution(
            weights.value_convolution, cache.value_history, dynamic_heads=0 if self.local else self.kv_heads
        )
        device = weights.output.device if isinstance(weights.output, torch.Tensor) else weights.output.weight.values.device
        self.ones_gain = shared_attn_scratch["ones_gain"]
        self.num_sms = (
            int(get_active_sm_count(device))
            if compute_sms is None
            else int(compute_sms)
        )

        # Shared scratch views across all 48 layers for this graph
        self.attn_subchunk = (
            PREFILL_ATTN_SUBCHUNK
            if (mode == "prefill" and self.requests == 1 and tokens > PREFILL_ATTN_SUBCHUNK)
            else 0
        )
        q_cap = self.attn_subchunk if self.attn_subchunk > 0 else tokens
        self.q_buf = shared_attn_scratch["q_buf"][:q_cap]
        self.rel_buf = shared_attn_scratch["rel_buf"][: q_cap + 128]
        self.attn_out = shared_attn_scratch["attn_out"][:tokens]
        self.tau_buf = shared_attn_scratch["tau_buf"][:tokens]
        self.sub_seq_idx = (
            shared_attn_scratch["sub_seq_idx"][:q_cap]
            if (self.attn_subchunk > 0 and "sub_seq_idx" in shared_attn_scratch)
            else (persistent_zeros((q_cap,), torch.int32, device) if self.attn_subchunk > 0 else None)
        )
        self.sub_cu_q = (
            shared_attn_scratch["sub_cu_q"]
            if (self.attn_subchunk > 0 and "sub_cu_q" in shared_attn_scratch)
            else (torch.zeros((2,), dtype=torch.int32, device=device) if self.attn_subchunk > 0 else None)
        )
        self.sub_seq_len = (
            shared_attn_scratch["sub_seq_len"]
            if (self.attn_subchunk > 0 and "sub_seq_len" in shared_attn_scratch)
            else (torch.zeros((1,), dtype=torch.int32, device=device) if self.attn_subchunk > 0 else None)
        )
        self.mxfp8_aq = shared_attn_scratch.get("mxfp8_aq")
        self.mxfp8_asf = shared_attn_scratch.get("mxfp8_asf")
        self.attn_proj_buf = shared_attn_scratch.get("attn_proj_buf") if mode == "prefill" else None
        self.mxfp8_o_out = (
            shared_attn_scratch["mxfp8_o_out"][:tokens]
            if (mode == "prefill" and "mxfp8_o_out" in shared_attn_scratch)
            else None
        )
        self.local_k_buf = (
            shared_attn_scratch["local_k_buf"][:tokens]
            if (mode == "prefill" and self.local and "local_k_buf" in shared_attn_scratch)
            else None
        )
        self.local_v_buf = (
            shared_attn_scratch["local_v_buf"][:tokens]
            if (mode == "prefill" and self.local and "local_v_buf" in shared_attn_scratch)
            else None
        )

        if self.local and mode in ("decode", "verify"):
            ring_cols = self.ring // PAGE_TOKENS
            self.ring_decode_pages = (
                shared_attn_scratch["ring_decode_pages"][: self.requests]
                if "ring_decode_pages" in shared_attn_scratch
                else torch.empty((self.requests, ring_cols), dtype=torch.int32, device=device)
            )
            self.ring_decode_lengths = (
                shared_attn_scratch["ring_decode_lengths"][: self.requests]
                if "ring_decode_lengths" in shared_attn_scratch
                else torch.empty((self.requests,), dtype=torch.int32, device=device)
            )
        else:
            self.ring_decode_pages = self.ring_decode_lengths = None

        if self.local and mode == "prefill":
            self.staged_pages = -(-(self.window - 1 + self.max_query_tokens) // PAGE_TOKENS)
            count = self.requests * self.staged_pages
            self.staged_kv = shared_attn_scratch["staged_kv"][:count]
            self.staged_lengths = shared_attn_scratch["staged_lengths"][: self.requests]
            self.staged_table = persistent_copy(
                torch.arange(count, dtype=torch.int32, device=device).view(self.requests, self.staged_pages)
            )
        else:
            self.staged_pages = 0
            self.staged_kv = self.staged_lengths = self.staged_table = None

        if mode == "prefill":
            if self.local:
                self.prefill_splits = 1
            else:
                self.prefill_splits = 1 if tokens > 1024 else (4 if tokens >= 512 else 8)
            self.fa4_f32 = shared_attn_scratch["fa4_f32"][:q_cap] if self.prefill_splits > 1 else None
            self.fa4_lse = shared_attn_scratch["fa4_lse"][:, :q_cap]
            self.decode_splits = 0
            self.o_part = self.lse_part = None
        else:
            self.prefill_splits = 0
            self.fa4_f32 = self.fa4_lse = None
            pt = getattr(metadata, "page_table", None)
            max_context = None if pt is None else int(pt.shape[1]) * PAGE_TOKENS
            self.decode_splits = plan_decode_splits(
                self.local, self.requests, self.max_query_tokens, self.heads, self.kv_heads,
                self.window, self.num_sms, max_context=max_context,
            )
            self.o_part = shared_attn_scratch["o_part"][: self.decode_splits, :tokens] if self.decode_splits > 1 else None
            self.lse_part = shared_attn_scratch["lse_part"][: self.decode_splits, :tokens] if self.decode_splits > 1 else None

    def attend(self, streams, m, global_lengths=None, local_decode_ring=None):
        t = self.text
        inputs = streams if len(streams) == len(self.weights.projections) else streams * len(self.weights.projections)
        tokens = self.tokens
        proj_outs = []
        proj_off = 0
        for src, w in zip(inputs, self.weights.projections, strict=True):
            out_cols = w.shape[0] if isinstance(w, torch.Tensor) else int(w.out_features)
            need = tokens * out_cols
            p_out = None
            if self.attn_proj_buf is not None and proj_off + need <= self.attn_proj_buf.numel():
                p_out = self.attn_proj_buf[proj_off : proj_off + need].view(tokens, out_cols)
                proj_off += need
            if isinstance(src, tuple):
                aq_src, asf_src = src
                proj_outs.append(_mxfp8_linear_prequant(aq_src, asf_src, w, self.mm_ws, out=p_out))
            else:
                proj_outs.append(
                    _bf16_linear(src, w, self.mm_ws, out=p_out, aq_buf=self.mxfp8_aq, asf_buf=self.mxfp8_asf)
                )
        parts = self.columns.split(proj_outs)
        key_raw, value_raw = parts["key"], parts["value"]
        dyn_shape = (tokens, self.kv_heads, t.convolution_width)
        key_dyn = None if self.local else parts["key_lags"].reshape(dyn_shape)
        val_dyn = None if self.local else parts["value_lags"].reshape(dyn_shape)
        tau = None if self.local else self.tau_buf

        if self.mode in ("decode", "verify"):
            is_decode = self.mode == "decode"
            if not self.local:
                key_prev, val_prev = fused_kv_conv_clip_write(
                    key_raw, value_raw,
                    self.key_convolution.weight, self.value_convolution.weight,
                    self.cache.key_history, self.cache.value_history, m,
                    kv_pool=self.cache.kv, k_dyn=key_dyn, v_dyn=val_dyn,
                    tau_out=self.tau_buf, log_floor=t.log_scaling_floor, log_alpha=t.log_scaling_alpha,
                    k_threshold=t.qk_clip, eps=t.eps, decode=is_decode,
                    token_page_table=m.token_page_table,
                )
                kv_pool = self.cache.kv
                pages = m.page_table
                lengths = global_lengths if global_lengths is not None else torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            else:
                key_prev, val_prev = fused_kv_conv_clip_write(
                    key_raw, value_raw,
                    self.key_convolution.weight, self.value_convolution.weight,
                    self.cache.key_history, self.cache.value_history, m,
                    kv_pool=self.cache.kv,
                    k_threshold=t.qk_clip, eps=t.eps, decode=is_decode,
                    ring_len=self.ring, row_pages=self.cache.ring_row_pages,
                )
                kv_pool = self.cache.kv
                if local_decode_ring is not None:
                    pages, lengths = local_decode_ring
                else:
                    pages, lengths = rotated_ring_table(
                        m.starts, m.lengths, m.state_rows,
                        self.ring_decode_pages, self.ring_decode_lengths,
                        ring_len=self.ring, window=self.window, row_pages=self.cache.ring_row_pages,
                        page_tokens=PAGE_TOKENS,
                    )
        elif not self.local:  # prefill (global)
            key_prev, val_prev = fused_kv_conv_clip_write(
                key_raw, value_raw,
                self.key_convolution.weight, self.value_convolution.weight,
                self.cache.key_history, self.cache.value_history, m,
                kv_pool=self.cache.kv, k_dyn=key_dyn, v_dyn=val_dyn,
                tau_out=self.tau_buf, log_floor=t.log_scaling_floor, log_alpha=t.log_scaling_alpha,
                k_threshold=t.qk_clip, eps=t.eps, decode=False,
                token_page_table=m.token_page_table,
            )
            self.key_convolution.commit(key_prev, key_raw, m)
            self.value_convolution.commit(val_prev, value_raw, m)
            kv_pool = self.cache.kv
            pages = m.page_table
            lengths = global_lengths if global_lengths is not None else torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
        else:  # prefill (local)
            key = (
                self.local_k_buf
                if self.local_k_buf is not None
                else torch.empty((tokens, self.kv_heads * self.dim), dtype=key_raw.dtype, device=key_raw.device)
            )
            value = (
                self.local_v_buf
                if self.local_v_buf is not None
                else torch.empty((tokens, self.kv_heads * self.dim), dtype=value_raw.dtype, device=value_raw.device)
            )
            key_prev, val_prev = fused_kv_conv_clip_write(
                key_raw, value_raw,
                self.key_convolution.weight, self.value_convolution.weight,
                self.cache.key_history, self.cache.value_history, m,
                decode=False, k_out=key, v_out=value,
            )
            self.key_convolution.commit(key_prev, key_raw, m)
            self.value_convolution.commit(val_prev, value_raw, m)
            kv_pool, lengths = stage_local_kv_bf16(
                self.cache.kv_rings, key, value, m.state_rows, m.starts, m.lengths,
                m.query_start_loc, self.staged_kv, self.staged_lengths,
                window=self.window, ring_len=self.ring, k_threshold=t.qk_clip, eps=t.eps,
            )
            retain_local_kv_bf16(
                self.cache.kv_rings, key, value, m.state_rows, m.starts, m.lengths,
                m.query_start_loc, ring_len=self.ring, max_query_tokens=self.max_query_tokens,
                kv_dtype=KV_DTYPE, k_threshold=t.qk_clip, eps=t.eps,
                hkv=self.kv_heads, head_dim=self.dim,
            )
            pages = self.staged_table

        gate = parts["gate"]
        sink = parts["sink"]
        assert gate.stride(-1) == 1 and sink.stride(-1) == 1

        if self.mode == "prefill" and self.attn_subchunk > 0:
            sub = self.attn_subchunk
            for start in range(0, tokens, sub):
                end = min(tokens, start + sub)
                n = end - start
                prepare_prefill_subchunk_meta(
                    m.query_start_loc, lengths, self.sub_cu_q, self.sub_seq_len, start=start, sub_cap=n
                )
                qr_clip_and_shear(
                    parts["query"][start:end], parts["relative"][start:end],
                    self.weights.query_clip_scale, self.weights.relative_clip_scale,
                    self.weights.shifted_rel_proj,
                    self.sub_seq_idx[:n], self.sub_cu_q, self.sub_seq_len,
                    q_out=self.q_buf[:n], rel_out=self.rel_buf[: n + 128],
                    tau=None if tau is None else tau[start:end],
                    q_threshold=t.qk_clip, r_threshold=t.relative_clip, eps=t.eps, rel_extent=self.window,
                )
                sm103_tml_fa4_prefill_attention(
                    self.q_buf[:n], kv_pool, self.rel_buf[: n + 128],
                    gate[start:end], sink[start:end], pages, self.sub_seq_len, self.sub_cu_q,
                    max_seqlen_q=n, softmax_scale=self.scale,
                    is_local=self.local, window=self.window, num_splits=self.prefill_splits,
                    fa4_out_f32=None if self.fa4_f32 is None else self.fa4_f32[:n],
                    fa4_lse=self.fa4_lse[:, :n], out_bf16=self.attn_out[start:end],
                )
            attended = self.attn_out
        else:
            # L2-clip Q & R + compute pre-sheared relative bias in one fused Triton launch
            qr_clip_and_shear(
                parts["query"], parts["relative"],
                self.weights.query_clip_scale, self.weights.relative_clip_scale,
                self.weights.shifted_rel_proj,
                m.requests, m.query_start_loc, lengths,
                q_out=self.q_buf, rel_out=self.rel_buf, tau=tau,
                q_threshold=t.qk_clip, r_threshold=t.relative_clip, eps=t.eps, rel_extent=self.window,
            )
            if self.mode == "prefill":
                attended = sm103_tml_fa4_prefill_attention(
                    self.q_buf, kv_pool, self.rel_buf, gate, sink, pages, lengths, m.query_start_loc,
                    max_seqlen_q=self.max_query_tokens, softmax_scale=self.scale,
                    is_local=self.local, window=self.window, num_splits=self.prefill_splits,
                    fa4_out_f32=self.fa4_f32, fa4_lse=self.fa4_lse, out_bf16=self.attn_out,
                )
            else:
                fuse_o_mxfp8 = (
                    self.decode_splits > 1
                    and not isinstance(self.weights.output, torch.Tensor)
                    and self.dim == 128
                    and self.mxfp8_aq is not None
                    and self.mxfp8_asf is not None
                )
                o_aq = o_asf = None
                if fuse_o_mxfp8:
                    k_o = self.heads * self.dim
                    aq_elems = tokens * k_o
                    sf_size = triton.cdiv(tokens, 128) * triton.cdiv(k_o // 32, 4) * 512
                    if self.mxfp8_aq.numel() >= aq_elems and self.mxfp8_asf.numel() >= sf_size:
                        o_aq = self.mxfp8_aq[:aq_elems].view(torch.float8_e4m3fn).view(tokens, k_o)
                        o_asf = self.mxfp8_asf[:sf_size]
                    else:
                        fuse_o_mxfp8 = False
                attended = sm103_gluon_decode_attention(
                    self.q_buf, kv_pool, pages, lengths, m.query_start_loc, self.attn_out,
                    rel_logits=self.rel_buf, gate=gate, sinks=sink,
                    o_part=self.o_part, lse_part=self.lse_part,
                    softmax_scale=self.scale, window=self.window if self.local else 0,
                    num_splits=self.decode_splits, draft=False,
                    mxfp8_aq=o_aq, mxfp8_asf=o_asf,
                )
                if fuse_o_mxfp8:
                    out = _mxfp8_linear_prequant(o_aq, o_asf, self.weights.output, self.mm_ws, out=self.mxfp8_o_out)
                    records = dict(
                        key_raw=key_raw, value_raw=value_raw,
                        key_previous=key_prev, value_previous=val_prev,
                    )
                    return out, records

        out = _bf16_linear(
            attended,
            self.weights.output,
            self.mm_ws,
            out=self.mxfp8_o_out,
            aq_buf=self.mxfp8_aq,
            asf_buf=self.mxfp8_asf,
        )
        records = dict(
            key_raw=key_raw, value_raw=value_raw,
            key_previous=key_prev, value_previous=val_prev,
        )
        return out, records

    def commit(self, values, counts, metadata):
        self.key_convolution.commit(values["key_previous"], values["key_raw"], metadata, counts=counts)
        self.value_convolution.commit(values["value_previous"], values["value_raw"], metadata, counts=counts)


def allocate_sm103_decoder_scratch(
    max_tokens: int,
    max_requests: int,
    max_query_tokens: int,
    text,
    device: torch.device,
    draft=None,
    decode_tokens: int | None = None,
    decode_width: int = 8,
    compute_sms: int | None = None,
    max_context: int | None = None,
) -> dict[str, torch.Tensor]:
    """Allocate shared attention and DSpark scratch buffers reused across all layers and graph capacities."""
    del decode_width
    H, HKV, D = text.heads, text.kv_heads, text.head_dim
    num_sms = (
        int(get_active_sm_count(device))
        if compute_sms is None
        else int(compute_sms)
    )
    effective_ctx = 32768 if max_context is None else int(max_context)
    max_splits = max(
        plan_decode_splits(False, 1, 1, H, HKV, text.window, num_sms, max_context=effective_ctx),
        plan_decode_splits(True, 1, 1, H, HKV, text.window, num_sms, max_context=effective_ctx),
    )
    dec_tok = max_tokens if decode_tokens is None else int(decode_tokens)
    q_rel_tokens = min(max_tokens, PREFILL_ATTN_SUBCHUNK)
    staged_total = -(-(text.window - 1 + max_query_tokens) // PAGE_TOKENS)
    fa4_f32_tokens = min(q_rel_tokens, 1024 if max_query_tokens >= 2048 else max_query_tokens)
    ring_pages_count = (text.window + 2 * PAGE_TOKENS) // PAGE_TOKENS
    max_k_mxfp8 = max(int(text.hidden), H * D)
    max_sf_bytes = triton.cdiv(max_tokens, 128) * triton.cdiv(max_k_mxfp8 // 32, 4) * 512
    max_proj_cols = max(
        sum(Columns.of(True, H, HKV, D, text.convolution_width).widths()),
        sum(Columns.of(False, H, HKV, D, text.convolution_width).widths()),
    ) + 512
    attn_proj_elems = max(max_tokens * max_proj_cols, 2 * max_tokens * int(text.hidden))
    attn_proj_buf = torch.empty((attn_proj_elems,), dtype=torch.bfloat16, device=device)
    bufs = {
        "ones_gain": persistent_empty((D,), torch.bfloat16, device).fill_(1.0),
        "q_buf": torch.empty((q_rel_tokens, H, D), dtype=KV_DTYPE, device=device),
        "rel_buf": torch.empty((q_rel_tokens + 128, H, text.window + 256), dtype=torch.bfloat16, device=device),
        "sub_seq_idx": persistent_zeros((q_rel_tokens,), torch.int32, device),
        "sub_cu_q": torch.zeros((2,), dtype=torch.int32, device=device),
        "sub_seq_len": torch.zeros((1,), dtype=torch.int32, device=device),
        "attn_out": torch.empty((max_tokens, H * D), dtype=torch.bfloat16, device=device),
        "tau_buf": torch.empty((max_tokens,), dtype=torch.float32, device=device),
        "staged_kv": torch.empty((staged_total, PAGE_TOKENS, HKV, 2, D), dtype=KV_DTYPE, device=device),
        "staged_lengths": torch.empty((max_requests,), dtype=torch.int32, device=device),
        "ring_decode_pages": torch.empty((max_requests, ring_pages_count), dtype=torch.int32, device=device),
        "ring_decode_lengths": torch.empty((max_requests,), dtype=torch.int32, device=device),
        "fa4_f32": torch.empty((fa4_f32_tokens, H, D), dtype=torch.float32, device=device),
        "fa4_lse": torch.empty((H, q_rel_tokens), dtype=torch.float32, device=device),
        "o_part": torch.empty((max_splits, dec_tok, H, D), dtype=torch.float32, device=device),
        "lse_part": torch.empty((max_splits, dec_tok, H), dtype=torch.float32, device=device),
        # Disjoint lifetimes: attn_proj_buf is dead after FA4, so o_proj/mlp_out/example views reuse it.
        "mlp_out": attn_proj_buf[: max_tokens * int(text.hidden)].view(max_tokens, int(text.hidden)),
        "res_source_ex": attn_proj_buf[: max_tokens * int(text.hidden)].view(max_tokens, int(text.hidden)),
        "mm_workspace": torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device),
        "mxfp8_aq": torch.empty((max_tokens * max_k_mxfp8,), dtype=torch.uint8, device=device),
        "mxfp8_asf": torch.zeros((max_sf_bytes,), dtype=torch.uint8, device=device),
        "attn_proj_buf": attn_proj_buf,
        "mxfp8_o_out": attn_proj_buf[: max_tokens * int(text.hidden)].view(max_tokens, int(text.hidden)),
        "local_k_buf": torch.empty((max_tokens, HKV * D), dtype=torch.bfloat16, device=device),
        "local_v_buf": torch.empty((max_tokens, HKV * D), dtype=torch.bfloat16, device=device),
    }
    if draft is not None:
        d_tok = max_requests * draft.block_size
        d_splits = max(
            plan_decode_splits(False, 1, draft.block_size, draft.heads, draft.kv_heads, draft.window, num_sms),
            plan_decode_splits(True, 1, draft.block_size, draft.heads, draft.kv_heads, draft.window + draft.block_size, num_sms),
        )
        global_stages = tuple(i for i in range(int(draft.layers)) if i not in draft.local_layers)
        aux_tail_tokens = min(max_tokens, max(int(draft.window), dec_tok))
        aux_backing = torch.empty((len(draft.taps), aux_tail_tokens, text.hidden), dtype=torch.bfloat16, device=device)
        bufs["auxiliary_backing"] = aux_backing
        bufs["auxiliary"] = aux_backing.transpose(0, 1)
        if max_tokens > aux_tail_tokens and global_stages:
            bufs["auxiliary_global_mix"] = torch.empty(
                (len(global_stages), max_tokens, text.hidden), dtype=torch.float32, device=device
            )
            bufs["auxiliary_tail_slots"] = torch.empty((aux_tail_tokens,), dtype=torch.int64, device=device)
            bufs["auxiliary_tail_pos"] = torch.empty((aux_tail_tokens,), dtype=torch.int32, device=device)
            bufs["auxiliary_tail_qstart"] = persistent_zeros((2,), torch.int32, device)
            bufs["auxiliary_tail_counts"] = torch.empty((1,), dtype=torch.int32, device=device)
        bufs["draft_o_part"] = torch.empty((d_splits, d_tok, draft.heads, draft.head_dim), dtype=torch.float32, device=device)
        bufs["draft_lse_part"] = torch.empty((d_splits, d_tok, draft.heads), dtype=torch.float32, device=device)
        bufs["draft_out_buf"] = torch.empty((d_tok, draft.heads * draft.head_dim), dtype=torch.bfloat16, device=device)
        bufs["draft_lse_buf"] = torch.empty((d_tok, draft.heads), dtype=torch.float32, device=device)
        d_pages_per_row = (draft.window + draft.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        bufs["draft_staged_kv"] = torch.empty(
            (max_requests * d_pages_per_row, PAGE_TOKENS, draft.kv_heads, 2, draft.head_dim),
            dtype=KV_DTYPE, device=device,
        )
    return bufs


@triton.jit
def _stage_draft_window_interleaved_kernel(
    History,
    KIn,
    VIn,
    StateRows,
    Starts,
    Lengths,
    QueryStartLoc,
    OutKV,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    hist_stride_row,
    WINDOW: tl.constexpr,
    CAP: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_J: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j_base = tl.program_id(1).to(tl.int64) * BLOCK_J
    head = tl.program_id(2).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    active = (length > 0) & (srow >= 0)
    prefix = tl.minimum(start, WINDOW)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    for step in range(BLOCK_J):
        j = j_base + step
        if j < CAP:
            out_base = OutKV + ((b * CAP + j) * HKV + head) * (2 * D)
            if (not active) or j >= prefix + length:
                zero_vec = tl.zeros((BLOCK_D,), dtype=tl.float8e4nv if IS_FP8 else tl.bfloat16)
                tl.store(out_base + cols, zero_vec, mask=mask)
                tl.store(out_base + D + cols, zero_vec, mask=mask)
            elif j < prefix:
                pos = start - prefix + j
                slot = pos % WINDOW
                hist_base = History + srow * hist_stride_row + (slot * HKV + head) * (2 * D)
                k = tl.load(hist_base + cols, mask=mask)
                v = tl.load(hist_base + D + cols, mask=mask)
                tl.store(out_base + cols, k, mask=mask)
                tl.store(out_base + D + cols, v, mask=mask)
            else:
                tok_idx = tl.minimum(tl.maximum(qstart + j - prefix, 0), MAX_TOKENS - 1)
                k = tl.load(KIn + tok_idx * k_stride_t + head * k_stride_h + cols, mask=mask, other=0.0)
                v = tl.load(VIn + tok_idx * v_stride_t + head * v_stride_h + cols, mask=mask, other=0.0)
                if IS_FP8:
                    k = tl.minimum(tl.maximum(k.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                    v = tl.minimum(tl.maximum(v.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                tl.store(out_base + cols, k, mask=mask)
                tl.store(out_base + D + cols, v, mask=mask)


def _stage_draft_window_interleaved(
    history: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    m,
    pages: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stage committed local draft ring suffix + current 8-token block into interleaved 64-token pages."""
    _, window, hkv, _, dim = history.shape
    rows = m.starts.numel()
    cap = pages * PAGE_TOKENS
    if out is None:
        out = torch.empty((rows * pages, PAGE_TOKENS, hkv, 2, dim), dtype=history.dtype, device=k.device)
    assert history.stride(4) == 1 and history.stride(3) == dim and history.stride(2) == 2 * dim
    assert history.stride(1) == hkv * 2 * dim
    assert k.stride(-1) == 1 and v.stride(-1) == 1 and out.is_contiguous()
    is_fp8 = history.dtype == torch.float8_e4m3fn
    block_j = 16 if cap >= 64 else 1
    _stage_draft_window_interleaved_kernel[(rows, triton.cdiv(cap, block_j), hkv)](
        history, k, v, m.state_rows, m.starts, m.lengths, m.query_start_loc, out,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1), history.stride(0),
        WINDOW=window, CAP=cap, HKV=hkv, D=dim, MAX_TOKENS=k.shape[0],
        BLOCK_D=triton.next_power_of_2(dim), BLOCK_J=block_j, IS_FP8=is_fp8,
        num_warps=2, enable_fp_fusion=False,
    )
    return out


@triton.jit
def _dspark_block8_merge_kernel(
    Q,
    K,
    V,
    Out,
    Lse,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    out_stride_t,
    out_stride_h,
    lse_stride_t,
    softmax_scale,
    H: tl.constexpr,
    HKV: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
):
    """Compute exact FP32 non-causal WxW candidate block attention and LSE-merge with committed prefix."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    G: tl.constexpr = H // HKV
    kv_h = h // G
    w_offs = tl.arange(0, W)
    d_offs = tl.arange(0, D)
    rows = b * W + w_offs
    tl.extra.cuda.gdc_wait()

    q_blk = tl.load(Q + rows[:, None] * q_stride_t + h * q_stride_h + d_offs[None, :]).to(tl.float32)
    k_blk = tl.load(K + rows[:, None] * k_stride_t + kv_h * k_stride_h + d_offs[None, :]).to(tl.float32)
    scores = tl.sum(q_blk[:, None, :] * k_blk[None, :, :], axis=2) * softmax_scale
    row_max = tl.max(scores, axis=1)
    safe_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    exp_s = tl.exp(scores - safe_max[:, None])
    denom = tl.sum(exp_s, axis=1)
    lse_b = tl.log(denom) + safe_max
    probs = exp_s / denom[:, None]

    v_blk = tl.load(V + rows[:, None] * v_stride_t + kv_h * v_stride_h + d_offs[None, :]).to(tl.float32)
    o_b = tl.sum(probs[:, :, None] * v_blk[None, :, :], axis=1)

    lse_p = tl.load(Lse + rows * lse_stride_t + h).to(tl.float32)
    out_ptrs = Out + rows[:, None] * out_stride_t + h * out_stride_h + d_offs[None, :]
    o_p_raw = tl.load(out_ptrs).to(tl.float32)
    empty_prefix = lse_p == float("-inf")
    lse_diff = tl.where(empty_prefix, 0.0, lse_p - lse_b)
    w_p = tl.where(empty_prefix, 0.0, tl.sigmoid(lse_diff))
    o_p = tl.where(empty_prefix[:, None], 0.0, o_p_raw)
    merged = tl.where(empty_prefix[:, None], o_b, w_p[:, None] * o_p + (1.0 - w_p)[:, None] * o_b)
    tl.store(out_ptrs, merged.to(tl.bfloat16))


@triton.jit
def _dspark_context_slots_kernel(
    Positions,
    Requests,
    Starts,
    Counts,
    StateRows,
    TokenPageTable,
    FullSlots,
    LocalSlots,
    tpt_stride_r,
    M,
    NUM_BLOCKS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    COMPUTE_LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = tok < M
    pos = tl.load(Positions + tok, mask=mask, other=-1).to(tl.int64)
    req = tl.load(Requests + tok, mask=mask, other=0).to(tl.int64)
    start = tl.load(Starts + req, mask=mask, other=0).to(tl.int64)
    cnt = tl.load(Counts + req, mask=mask, other=0).to(tl.int64)
    offset = pos - start
    live = mask & (pos >= 0) & (offset >= 0) & (offset < cnt)

    col = tl.maximum(pos, 0) // PAGE_TOKENS
    safe_col = tl.minimum(col, NUM_BLOCKS - 1)
    page = tl.load(TokenPageTable + tok * tpt_stride_r + safe_col, mask=mask, other=-1).to(tl.int64)
    live_full = live & (page >= 0) & (col < NUM_BLOCKS)
    full_slot = tl.where(live_full, page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
    tl.store(FullSlots + tok, full_slot, mask=mask)

    if COMPUTE_LOCAL:
        srow = tl.load(StateRows + req, mask=mask, other=-1).to(tl.int64)
        live_loc = live & (srow >= 0) & (offset >= tl.maximum(cnt - WINDOW, 0))
        loc_slot = tl.where(live_loc, srow * WINDOW + (pos % WINDOW), -1)
        tl.store(LocalSlots + tok, loc_slot, mask=mask)


@triton.jit
def _dspark_mix_features_rmsnorm_kernel(
    Features,
    Alpha,
    Weight,
    Out,
    QueryStartLoc,
    Counts,
    StateRows,
    f_stride_m,
    f_stride_t,
    out_stride_m,
    eps,
    MAX_ROWS: tl.constexpr,
    TAPS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GATHER_LAST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if GATHER_LAST:
        cnt = tl.load(Counts + row).to(tl.int64)
        srow = tl.load(StateRows + row).to(tl.int64)
        if cnt <= 0 or srow < 0:
            return
        qstart = tl.load(QueryStartLoc + row).to(tl.int64)
        src_row = tl.minimum(tl.maximum(qstart + cnt - 1, 0), MAX_ROWS - 1)
        dst_row = srow
    else:
        src_row = row
        dst_row = row

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    mixed = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = Features + src_row * f_stride_m + cols
    for tap in tl.static_range(TAPS):
        a = tl.load(Alpha + tap).to(tl.float32)
        f = tl.load(base + tap * f_stride_t, mask=mask, other=0.0).to(tl.float32)
        mixed = mixed + f * a
    rrms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * (1.0 / H) + eps)
    w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    out_val = (mixed * rrms * w).to(tl.bfloat16)
    tl.store(Out + dst_row * out_stride_m + cols, out_val, mask=mask)


@triton.jit
def _dspark_ctx_kv_norm_rope_write_kernel(
    KV,
    KeyNorm,
    Positions,
    Inverse,
    KVPool,
    Slots,
    kv_stride_m,
    pool_stride_row,
    pool_stride_tok,
    eps,
    ROW_LEN: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Fused K RMSNorm + half-split RoPE + interleaved BF16/FP8 KV write; skips inactive slots."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + tok).to(tl.int64)
    if slot < 0:
        return
    row = slot // ROW_LEN
    tok_in_row = slot % ROW_LEN
    half_cols = tl.arange(0, HALF)

    k_base = KV + tok * kv_stride_m + head * D
    v_base = KV + tok * kv_stride_m + (HKV + head) * D
    kl = tl.load(k_base + half_cols).to(tl.float32)
    kr = tl.load(k_base + HALF + half_cols).to(tl.float32)
    wl = tl.load(KeyNorm + half_cols).to(tl.float32)
    wr = tl.load(KeyNorm + HALF + half_cols).to(tl.float32)
    rrms = tl.rsqrt((tl.sum(kl * kl, axis=0) + tl.sum(kr * kr, axis=0)) * (1.0 / D) + eps)
    nl = (kl * rrms * wl).to(tl.bfloat16).to(tl.float32)
    nr = (kr * rrms * wr).to(tl.bfloat16).to(tl.float32)

    pos = tl.maximum(tl.load(Positions + tok), 0).to(tl.float32)
    angle = pos * tl.load(Inverse + half_cols).to(tl.float32)
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    ol = (nl * cos - nr * sin).to(tl.bfloat16)
    or_ = (nr * cos + nl * sin).to(tl.bfloat16)

    vl = tl.load(v_base + half_cols)
    vr = tl.load(v_base + HALF + half_cols)
    if IS_FP8:
        ol = tl.minimum(tl.maximum(ol.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        or_ = tl.minimum(tl.maximum(or_.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        vl = tl.minimum(tl.maximum(vl.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        vr = tl.minimum(tl.maximum(vr.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)

    dst = KVPool + row * pool_stride_row + tok_in_row * pool_stride_tok + head * (2 * D)
    tl.store(dst + half_cols, ol)
    tl.store(dst + HALF + half_cols, or_)
    tl.store(dst + D + half_cols, vl)
    tl.store(dst + D + HALF + half_cols, vr)


@triton.jit
def _dspark_qkv_rmsnorm_rope_kernel(
    QKV,
    QNorm,
    KNorm,
    Positions,
    Inverse,
    QOut,
    KOut,
    qkv_stride_m,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
):
    """Fused Q/K per-head RMSNorm + half-split RoPE directly from packed QKV projection."""
    tok = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    is_q = h_idx < HQ
    half_cols = tl.arange(0, HALF)

    src = QKV + tok * qkv_stride_m + h_idx * D
    xl = tl.load(src + half_cols).to(tl.float32)
    xr = tl.load(src + HALF + half_cols).to(tl.float32)
    norm_ptr = QNorm if is_q else KNorm
    wl = tl.load(norm_ptr + half_cols).to(tl.float32)
    wr = tl.load(norm_ptr + HALF + half_cols).to(tl.float32)
    rrms = tl.rsqrt((tl.sum(xl * xl, axis=0) + tl.sum(xr * xr, axis=0)) * (1.0 / D) + eps)
    nl = (xl * rrms * wl).to(tl.bfloat16).to(tl.float32)
    nr = (xr * rrms * wr).to(tl.bfloat16).to(tl.float32)

    pos = tl.maximum(tl.load(Positions + tok), 0).to(tl.float32)
    angle = pos * tl.load(Inverse + half_cols).to(tl.float32)
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    ol = (nl * cos - nr * sin).to(tl.bfloat16)
    or_ = (nr * cos + nl * sin).to(tl.bfloat16)

    if is_q:
        dst = QOut + (tok * HQ + h_idx) * D
    else:
        dst = KOut + (tok * HKV + (h_idx - HQ)) * D
    tl.store(dst + half_cols, ol)
    tl.store(dst + HALF + half_cols, or_)


@triton.jit
def _dspark_add_rmsnorm_kernel(
    A,
    B,
    Weight,
    SumOut,
    NormOut,
    SampleIndices,
    a_stride_m,
    b_stride_m,
    sum_stride_m,
    norm_stride_m,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_B: tl.constexpr,
    WRITE_SUM: tl.constexpr,
    GATHER_SAMPLES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(SampleIndices + row).to(tl.int64) if GATHER_SAMPLES else row
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    a = tl.load(A + src_row * a_stride_m + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_B:
        b = tl.load(B + src_row * b_stride_m + cols, mask=mask, other=0.0).to(tl.float32)
        summed_bf16 = (a + b).to(tl.bfloat16)
    else:
        summed_bf16 = a.to(tl.bfloat16)
    if WRITE_SUM:
        tl.store(SumOut + row * sum_stride_m + cols, summed_bf16, mask=mask)
    s_f32 = summed_bf16.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(s_f32 * s_f32, axis=0) * (1.0 / H) + eps)
    w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (s_f32 * rrms * w).to(tl.bfloat16)
    tl.store(NormOut + row * norm_stride_m + cols, normed, mask=mask)


@triton.jit
def _dspark_embed_norm_mask_kernel(
    TokenIds,
    EmbedW,
    NormW,
    MaskEmb,
    Out,
    embed_stride_v,
    out_stride_m,
    eps,
    VOCAB: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    if (row % BLOCK_SIZE) != 0:
        m_val = tl.load(MaskEmb + cols, mask=mask, other=0.0).to(tl.bfloat16)
        tl.store(Out + row * out_stride_m + cols, m_val, mask=mask)
        return
    tok_id = tl.load(TokenIds + row).to(tl.int64)
    owned = (tok_id >= 0) & (tok_id < VOCAB)
    safe_id = tl.minimum(tl.maximum(tok_id, 0), VOCAB - 1)
    emb = tl.where(
        owned & mask,
        tl.load(EmbedW + safe_id * embed_stride_v + cols, mask=mask, other=0.0).to(tl.float32),
        0.0,
    )
    rrms = tl.rsqrt(tl.sum(emb * emb, axis=0) * (1.0 / H) + eps)
    w = tl.load(NormW + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (emb * rrms * w).to(tl.bfloat16)
    tl.store(Out + row * out_stride_m + cols, normed, mask=mask)


def _use_triton_dspark(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@dataclass(frozen=True)
class SplitPrefillAuxiliary:
    """Compact prefill DSpark tap container: full-length FP32 global mix + window-sized BF16 local tail."""

    global_mix: torch.Tensor      # [num_global_stages, tokens, H] float32
    local_tail: torch.Tensor      # [window, num_taps, H] bfloat16 (transposed view of [num_taps, window, H])
    tokens: int
    num_taps: int
    window: int
    tail_slots: torch.Tensor
    tail_pos: torch.Tensor
    tail_qstart: torch.Tensor
    tail_counts: torch.Tensor

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.tokens, self.num_taps, int(self.global_mix.shape[-1]))

    @property
    def device(self) -> torch.device:
        return self.global_mix.device


@triton.jit
def _accumulate_split_prefill_tap_kernel(
    Src,
    GlobalMix,
    AlphaGlobal,
    LocalTail,
    QueryStartLoc,
    src_stride_m,
    gmix_stride_g,
    gmix_stride_m,
    alpha_stride_g,
    tail_stride_m,
    M,
    TAP_IDX: tl.constexpr,
    NUM_GLOBAL: tl.constexpr,
    WINDOW: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COPY_TAIL: tl.constexpr,
):
    """Accumulate one target tap into FP32 global DSpark mix and optionally copy the trailing window rows."""
    tok = tl.program_id(0).to(tl.int64)
    if tok >= M:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(Src + tok * src_stride_m + cols, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    for g in tl.static_range(NUM_GLOBAL):
        a = tl.load(AlphaGlobal + g * alpha_stride_g + TAP_IDX).to(tl.float32)
        dst = GlobalMix + g * gmix_stride_g + tok * gmix_stride_m + cols
        if TAP_IDX == 0:
            acc = x_f32 * a
        else:
            acc = tl.load(dst, mask=mask, other=0.0) + x_f32 * a
        tl.store(dst, acc, mask=mask)
    if COPY_TAIL:
        q_len = tl.load(QueryStartLoc + 1).to(tl.int64) - tl.load(QueryStartLoc).to(tl.int64)
        tail_start = tl.maximum(q_len - WINDOW, 0)
        tail_idx = tok - tail_start
        if tail_idx >= 0 and tail_idx < WINDOW:
            tl.store(LocalTail + tail_idx * tail_stride_m + cols, x, mask=mask)


def accumulate_split_prefill_tap(
    src: torch.Tensor,
    global_mix: torch.Tensor,
    alpha_global: torch.Tensor,
    local_tail_backing: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    tap_idx: int,
    window: int,
    copy_tail: bool,
) -> None:
    """Fold one target tap ``[M, H]`` into ``global_mix`` and (for terminal prefill) ``local_tail_backing[tap_idx]``."""
    M, H = src.shape
    num_global = int(global_mix.shape[0])
    block_h = triton.next_power_of_2(H)
    if src.is_cuda and _use_triton_dspark(src):
        _accumulate_split_prefill_tap_kernel[(M,)](
            src,
            global_mix,
            alpha_global,
            local_tail_backing[tap_idx],
            query_start_loc,
            src.stride(0),
            global_mix.stride(0),
            global_mix.stride(1),
            alpha_global.stride(0),
            local_tail_backing.stride(1),
            M,
            TAP_IDX=int(tap_idx),
            NUM_GLOBAL=num_global,
            WINDOW=int(window),
            H=H,
            BLOCK_H=block_h,
            COPY_TAIL=bool(copy_tail),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return
    src_f32 = src.float()
    for g in range(num_global):
        term = src_f32 * alpha_global[g, tap_idx].float()
        if tap_idx == 0:
            global_mix[g].copy_(term)
        else:
            global_mix[g].add_(term)
    if copy_tail:
        q_len = int((query_start_loc[1] - query_start_loc[0]).item())
        tail_start = max(0, q_len - int(window))
        take = min(int(window), M - tail_start)
        if take > 0:
            local_tail_backing[tap_idx, :take].copy_(src[tail_start : tail_start + take])


@triton.jit
def _rmsnorm_f32_to_bf16_kernel(
    InF32,
    Weight,
    Out,
    in_stride_m,
    out_stride_m,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Apply RMSNorm to an FP32 pre-mixed DSpark global context tensor and cast to BF16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    mixed = tl.load(InF32 + row * in_stride_m + cols, mask=mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * (1.0 / H) + eps)
    w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + row * out_stride_m + cols, (mixed * rrms * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _gather_tail_slots_pos_kernel(
    LocalSlots,
    Positions,
    QueryStartLoc,
    Counts,
    TailSlots,
    TailPos,
    TailCounts,
    M: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Extract trailing ``WINDOW`` local slots, positions, and remapped tail count for single-request prefill."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < WINDOW
    q_start = tl.load(QueryStartLoc).to(tl.int64)
    q_len = tl.load(QueryStartLoc + 1).to(tl.int64) - q_start
    cnt = tl.load(Counts).to(tl.int64)
    tail_start = tl.maximum(q_len - WINDOW, 0)
    orig = q_start + tail_start + offs.to(tl.int64)
    valid = mask & (orig < q_start + q_len) & (orig < M)
    slot = tl.load(LocalSlots + orig, mask=valid, other=-1)
    pos = tl.load(Positions + orig, mask=valid, other=0)
    tl.store(TailSlots + offs, tl.where(valid, slot, -1), mask=mask)
    tl.store(TailPos + offs, tl.where(valid, pos, 0), mask=mask)
    if pid == 0:
        tail_cnt = tl.minimum(tl.maximum(cnt - tail_start, 0), WINDOW)
        tl.store(TailCounts, tail_cnt.to(tl.int32))


class PreparedSm103DraftContext:
    """Overwrite accepted proposal positions with target-tap projected context (interleaved BF16/FP8 KV)."""

    def __init__(
        self,
        weights,
        auxiliary,
        metadata,
        pool: ContinuationPool,
        *,
        session,
        name,
        workspace=None,
        shared_scratch=None,
        global_only: bool = False,
        **kwargs,
    ):
        del session, name, workspace, kwargs
        d, draft = weights.config.draft, weights.draft
        self.pool = pool
        self.alpha = draft.alpha
        self.window = d.window
        self.eps = d.text["rms_norm_eps"]
        self.recurrent_norm = draft.recurrent.context_norm
        self.inverse = inverse_frequencies(d, auxiliary.device)
        self.key_shape = (auxiliary.shape[0], d.kv_heads, d.head_dim)
        self.global_only = bool(global_only)
        self.mm_ws = (
            shared_scratch["mm_workspace"]
            if shared_scratch is not None and "mm_workspace" in shared_scratch
            else torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=auxiliary.device)
        )
        self.stages = []
        self.global_stage_slot: dict[int, int] = {}
        g_slot = 0
        for idx, layer in enumerate(draft.layers):
            local = idx in d.local_layers
            kv_cache = pool.kv_cache(idx, draft=True)
            self.stages.append((layer.context_kv, layer.context_key_norm, layer.context_norm, kv_cache, local))
            if not local:
                self.global_stage_slot[idx] = g_slot
                g_slot += 1

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if isinstance(auxiliary, SplitPrefillAuxiliary):
            M, taps, H = auxiliary.shape
            block_h = triton.next_power_of_2(H)
            compute_local = not self.global_only
            full_slots = torch.empty((M,), dtype=torch.int64, device=auxiliary.device)
            local_slots = (
                torch.empty((M,), dtype=torch.int64, device=auxiliary.device)
                if compute_local
                else full_slots
            )
            _dspark_context_slots_kernel[(triton.cdiv(M, 256),)](
                m.positions,
                m.requests,
                m.starts,
                counts,
                m.state_rows,
                m.token_page_table,
                full_slots,
                local_slots,
                m.token_page_table.stride(0),
                M,
                NUM_BLOCKS=m.token_page_table.shape[1],
                PAGE_TOKENS=PAGE_TOKENS,
                WINDOW=self.window,
                COMPUTE_LOCAL=compute_local,
                BLOCK=256,
                num_warps=4,
            )
            hkv = self.key_shape[1]
            global_ctx = torch.empty((M, H), dtype=torch.bfloat16, device=auxiliary.device)
            tail_T = int(auxiliary.window)
            tail_ctx = (
                torch.empty((tail_T, H), dtype=torch.bfloat16, device=auxiliary.device)
                if compute_local
                else None
            )
            if compute_local:
                _gather_tail_slots_pos_kernel[(triton.cdiv(tail_T, 256),)](
                    local_slots,
                    m.positions,
                    m.query_start_loc,
                    counts,
                    auxiliary.tail_slots[:tail_T],
                    auxiliary.tail_pos[:tail_T],
                    auxiliary.tail_counts,
                    M=M,
                    WINDOW=tail_T,
                    BLOCK=256,
                    num_warps=4,
                )
            for idx, (context_kv_w, key_norm_w, context_norm_w, kv_cache, local) in enumerate(self.stages):
                if self.global_only and local:
                    continue
                if not local:
                    g_slot = self.global_stage_slot[idx]
                    g_in = auxiliary.global_mix[g_slot, :M]
                    _rmsnorm_f32_to_bf16_kernel[(M,)](
                        g_in,
                        context_norm_w,
                        global_ctx,
                        g_in.stride(0),
                        global_ctx.stride(0),
                        float(self.eps),
                        H=H,
                        BLOCK_H=block_h,
                        num_warps=8,
                        enable_fp_fusion=False,
                    )
                    kv = _bf16_linear(global_ctx, context_kv_w, self.mm_ws)
                    _dspark_ctx_kv_norm_rope_write_kernel[(M, hkv)](
                        kv,
                        key_norm_w,
                        m.positions,
                        self.inverse,
                        kv_cache,
                        full_slots,
                        kv.stride(0),
                        kv_cache.stride(0),
                        kv_cache.stride(1),
                        float(self.eps),
                        ROW_LEN=kv_cache.shape[1],
                        HKV=hkv,
                        D=128,
                        HALF=64,
                        IS_FP8=(kv_cache.dtype == torch.float8_e4m3fn),
                        num_warps=2,
                        enable_fp_fusion=False,
                    )
                else:
                    assert tail_ctx is not None
                    tail_aux = auxiliary.local_tail[:tail_T]
                    _dspark_mix_features_rmsnorm_kernel[(tail_T,)](
                        tail_aux,
                        self.alpha[idx],
                        context_norm_w,
                        tail_ctx,
                        auxiliary.tail_qstart,
                        auxiliary.tail_counts,
                        m.state_rows,
                        tail_aux.stride(0),
                        tail_aux.stride(1),
                        tail_ctx.stride(0),
                        float(self.eps),
                        MAX_ROWS=tail_T,
                        TAPS=taps,
                        H=H,
                        BLOCK_H=block_h,
                        GATHER_LAST=False,
                        num_warps=8,
                        enable_fp_fusion=False,
                    )
                    kv = _bf16_linear(tail_ctx, context_kv_w, self.mm_ws)
                    _dspark_ctx_kv_norm_rope_write_kernel[(tail_T, hkv)](
                        kv,
                        key_norm_w,
                        auxiliary.tail_pos[:tail_T],
                        self.inverse,
                        kv_cache,
                        auxiliary.tail_slots[:tail_T],
                        kv.stride(0),
                        kv_cache.stride(0),
                        kv_cache.stride(1),
                        float(self.eps),
                        ROW_LEN=kv_cache.shape[1],
                        HKV=hkv,
                        D=128,
                        HALF=64,
                        IS_FP8=(kv_cache.dtype == torch.float8_e4m3fn),
                        num_warps=2,
                        enable_fp_fusion=False,
                    )
            if compute_local:
                rnn_region = self.pool.reserved_region("draft.rnn_context")
                tail_aux = auxiliary.local_tail[:tail_T]
                _dspark_mix_features_rmsnorm_kernel[(1,)](
                    tail_aux,
                    self.alpha[-1],
                    self.recurrent_norm,
                    rnn_region,
                    auxiliary.tail_qstart,
                    auxiliary.tail_counts,
                    m.state_rows,
                    tail_aux.stride(0),
                    tail_aux.stride(1),
                    rnn_region.stride(0),
                    float(self.eps),
                    MAX_ROWS=tail_T,
                    TAPS=taps,
                    H=H,
                    BLOCK_H=block_h,
                    GATHER_LAST=True,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            return
        if _use_triton_dspark(auxiliary) and self.key_shape[-1] == 128:
            M, taps, H = auxiliary.shape
            block_h = triton.next_power_of_2(H)
            compute_local = not self.global_only
            full_slots = torch.empty((M,), dtype=torch.int64, device=auxiliary.device)
            local_slots = (
                torch.empty((M,), dtype=torch.int64, device=auxiliary.device)
                if compute_local
                else full_slots
            )
            _dspark_context_slots_kernel[(triton.cdiv(M, 256),)](
                m.positions,
                m.requests,
                m.starts,
                counts,
                m.state_rows,
                m.token_page_table,
                full_slots,
                local_slots,
                m.token_page_table.stride(0),
                M,
                NUM_BLOCKS=m.token_page_table.shape[1],
                PAGE_TOKENS=PAGE_TOKENS,
                WINDOW=self.window,
                COMPUTE_LOCAL=compute_local,
                BLOCK=256,
                num_warps=4,
            )
            context = torch.empty((M, H), dtype=torch.bfloat16, device=auxiliary.device)
            hkv = self.key_shape[1]
            for idx, (context_kv_w, key_norm_w, context_norm_w, kv_cache, local) in enumerate(self.stages):
                if self.global_only and local:
                    continue
                _dspark_mix_features_rmsnorm_kernel[(M,)](
                    auxiliary,
                    self.alpha[idx],
                    context_norm_w,
                    context,
                    m.query_start_loc,
                    counts,
                    m.state_rows,
                    auxiliary.stride(0),
                    auxiliary.stride(1),
                    context.stride(0),
                    float(self.eps),
                    MAX_ROWS=M,
                    TAPS=taps,
                    H=H,
                    BLOCK_H=block_h,
                    GATHER_LAST=False,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
                kv = _bf16_linear(context, context_kv_w, self.mm_ws)
                slots = local_slots if local else full_slots
                _dspark_ctx_kv_norm_rope_write_kernel[(M, hkv)](
                    kv,
                    key_norm_w,
                    m.positions,
                    self.inverse,
                    kv_cache,
                    slots,
                    kv.stride(0),
                    kv_cache.stride(0),
                    kv_cache.stride(1),
                    float(self.eps),
                    ROW_LEN=kv_cache.shape[1],
                    HKV=hkv,
                    D=128,
                    HALF=64,
                    IS_FP8=(kv_cache.dtype == torch.float8_e4m3fn),
                    num_warps=2,
                    enable_fp_fusion=False,
                )
            if not self.global_only:
                rnn_region = self.pool.reserved_region("draft.rnn_context")
                _dspark_mix_features_rmsnorm_kernel[(counts.numel(),)](
                    auxiliary,
                    self.alpha[-1],
                    self.recurrent_norm,
                    rnn_region,
                    m.query_start_loc,
                    counts,
                    m.state_rows,
                    auxiliary.stride(0),
                    auxiliary.stride(1),
                    rnn_region.stride(0),
                    float(self.eps),
                    MAX_ROWS=M,
                    TAPS=taps,
                    H=H,
                    BLOCK_H=block_h,
                    GATHER_LAST=True,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            return

        full_slots = context_slots(m, counts, page_tokens=PAGE_TOKENS)
        local_slots = None if self.global_only else context_slots(m, counts, window=self.window, page_tokens=PAGE_TOKENS)
        for idx, (context_kv_w, key_norm_w, context_norm_w, kv_cache, local) in enumerate(self.stages):
            if self.global_only and local:
                continue
            context = mix_features(auxiliary, self.alpha[idx], context_norm_w, self.eps)
            kv = _bf16_linear(context, context_kv_w, self.mm_ws)
            key, value = kv.chunk(2, -1)
            key = fi_rmsnorm(key.contiguous().view(-1, self.key_shape[-1]), key_norm_w, eps=self.eps).view(self.key_shape)
            key = rotary(key, m.positions, self.inverse)
            value = value.contiguous().view(self.key_shape)
            write_kv_interleaved(key, value, kv_cache, local_slots if local else full_slots)
        if not self.global_only:
            indices = (m.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, auxiliary.shape[0] - 1)
            context = mix_features(auxiliary[indices], self.alpha[-1], self.recurrent_norm, self.eps)
            save_hidden(context, self.pool.reserved_region("draft.rnn_context"), m.state_rows, counts > 0)

    def scratch_tensors(self):
        return ()


class Sm103DraftAttention:
    """SM103 DSpark non-causal block attention via Gluon tcgen05 TMA (local SWA + split global)."""

    def __init__(
        self,
        index: int,
        weights,
        config,
        metadata,
        pool: ContinuationPool,
        *,
        mm_ws: torch.Tensor,
        shared_scratch=None,
        compute_sms: int | None = None,
        kernel_cache: Path | None = None,
    ):
        d = config.draft
        device = weights.qkv.device
        self.heads = d.heads
        self.kv_heads = d.kv_heads
        self.dim = d.head_dim
        self.block = d.block_size
        self.scale = self.dim ** -0.5
        self.window = d.window
        self.local = index in d.local_layers
        self.eps = d.text["rms_norm_eps"]
        self.weights = weights
        self.mm_ws = mm_ws
        self.inverse = inverse_frequencies(d, device)
        self.rows = metadata.lengths.numel()
        self.tokens = self.rows * self.block
        self.kv_cache = pool.kv_cache(index, draft=True)
        num_sms = (
            int(get_active_sm_count(device))
            if compute_sms is None
            else int(compute_sms)
        )
        if self.local:
            self.pages_per_row = (d.window + d.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
            self.pages = persistent_copy(
                torch.arange(self.rows * self.pages_per_row, device=device, dtype=torch.int32).view(self.rows, self.pages_per_row)
            )
            self.splits = plan_decode_splits(True, self.rows, self.block, self.heads, self.kv_heads, self.window + self.block, num_sms)
            self.staged_kv = (
                shared_scratch["draft_staged_kv"][: self.rows * self.pages_per_row]
                if (
                    shared_scratch is not None
                    and "draft_staged_kv" in shared_scratch
                    and shared_scratch["draft_staged_kv"].dtype == self.kv_cache.dtype
                )
                else torch.empty(
                    (self.rows * self.pages_per_row, PAGE_TOKENS, self.kv_heads, 2, self.dim),
                    dtype=self.kv_cache.dtype, device=device,
                )
            )
        else:
            self.pages_per_row = 0
            self.pages = None
            self.staged_kv = None
            self.splits = plan_decode_splits(False, self.rows, self.block, self.heads, self.kv_heads, self.window, num_sms)
        if shared_scratch is not None and "draft_o_part" in shared_scratch:
            self.o_part = shared_scratch["draft_o_part"][: self.splits, : self.tokens]
            self.lse_part = shared_scratch["draft_lse_part"][: self.splits, : self.tokens]
            self.out_buf = shared_scratch["draft_out_buf"][: self.tokens]
            self.lse_buf = None if self.local else shared_scratch["draft_lse_buf"][: self.tokens]
        else:
            self.o_part = torch.empty((self.splits, self.tokens, self.heads, self.dim), dtype=torch.float32, device=device)
            self.lse_part = torch.empty((self.splits, self.tokens, self.heads), dtype=torch.float32, device=device)
            self.out_buf = torch.empty((self.tokens, self.heads * self.dim), dtype=torch.bfloat16, device=device)
            self.lse_buf = None if self.local else torch.empty((self.tokens, self.heads), dtype=torch.float32, device=device)
        self.dspark_ext = (
            sm103_dspark_kernel.prepare(Path(kernel_cache), device=device)
            if (kernel_cache is not None and not self.local and self.block == 8 and self.dim == 128 and device.type == "cuda")
            else None
        )

    def __call__(self, hidden: torch.Tensor, m) -> torch.Tensor:
        q_w = self.heads * self.dim
        kv_w = self.kv_heads * self.dim
        qkv = _bf16_linear(hidden, self.weights.qkv, self.mm_ws)
        if _use_triton_dspark(qkv) and self.dim == 128:
            M = qkv.shape[0]
            q = torch.empty((M, self.heads, self.dim), dtype=torch.bfloat16, device=qkv.device)
            k = torch.empty((M, self.kv_heads, self.dim), dtype=torch.bfloat16, device=qkv.device)
            _dspark_qkv_rmsnorm_rope_kernel[(M, self.heads + self.kv_heads)](
                qkv,
                self.weights.query_norm,
                self.weights.key_norm,
                m.positions,
                self.inverse,
                q,
                k,
                qkv.stride(0),
                float(self.eps),
                HQ=self.heads,
                HKV=self.kv_heads,
                D=128,
                HALF=64,
                num_warps=2,
                enable_fp_fusion=False,
            )
            v = qkv[:, (q_w + kv_w) :].view(M, self.kv_heads, self.dim)
        else:
            q, k, v = qkv.split((q_w, kv_w, kv_w), -1)
            q = fi_rmsnorm(q.contiguous().view(-1, self.dim), self.weights.query_norm, eps=self.eps).view(-1, self.heads, self.dim)
            k = fi_rmsnorm(k.contiguous().view(-1, self.dim), self.weights.key_norm, eps=self.eps).view(-1, self.kv_heads, self.dim)
            q = rotary(q, m.positions, self.inverse)
            k = rotary(k, m.positions, self.inverse)
            v = v.contiguous().view(-1, self.kv_heads, self.dim)

        if self.local:
            staged_kv = _stage_draft_window_interleaved(
                self.kv_cache, k, v, m, self.pages_per_row, out=self.staged_kv
            )
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window).int() + m.lengths, 0)
            attended = sm103_gluon_decode_attention(
                q, staged_kv, self.pages, lengths, m.query_start_loc, self.out_buf,
                o_part=self.o_part, lse_part=self.lse_part,
                softmax_scale=self.scale, window=self.window + self.block,
                num_splits=self.splits, draft=True,
            )
        else:
            # 1) Committed prefix [0 .. starts-1] from global draft KV pages via Gluon TMA
            prefix_lens = torch.where(m.lengths > 0, m.starts.int(), 0)
            sm103_gluon_decode_attention(
                q, self.kv_cache, m.page_table, prefix_lens, m.query_start_loc, self.out_buf,
                o_part=self.o_part, lse_part=self.lse_part, lse_out=self.lse_buf,
                softmax_scale=self.scale, window=0, num_splits=self.splits, draft=True,
            )
            B, W = self.rows, self.block
            if W == 8 and self.dim == 128:
                q_3d = q.view(B * W, self.heads, self.dim)
                k_3d = k.view(B * W, self.kv_heads, self.dim)
                v_3d = v.view(B * W, self.kv_heads, self.dim)
                o_3d = self.out_buf.view(B * W, self.heads, self.dim)
                assert (
                    q_3d.stride(-1) == 1 and k_3d.stride(-1) == 1 and v_3d.stride(-1) == 1
                    and o_3d.stride(-1) == 1 and self.lse_buf.stride(-1) == 1
                )
                if self.dspark_ext is not None and q.is_cuda:
                    self.dspark_ext.launch_dspark_block8_merge(
                        q_3d, k_3d, v_3d, o_3d, self.lse_buf, float(self.scale),
                    )
                else:
                    _dspark_block8_merge_kernel[(B, self.heads)](
                        q_3d, k_3d, v_3d, o_3d, self.lse_buf,
                        q_3d.stride(0), q_3d.stride(1),
                        k_3d.stride(0), k_3d.stride(1),
                        v_3d.stride(0), v_3d.stride(1),
                        o_3d.stride(0), o_3d.stride(1),
                        self.lse_buf.stride(0),
                        self.scale,
                        H=self.heads, HKV=self.kv_heads, W=W, D=self.dim,
                        num_warps=4, enable_fp_fusion=False, launch_pdl=True,
                    )
                attended = self.out_buf
            else:
                q_b = q.contiguous().view(B, W, self.heads, self.dim).float()
                k_b = k.contiguous().view(B, W, self.kv_heads, self.dim).repeat_interleave(self.heads // self.kv_heads, dim=2).float()
                v_b = v.contiguous().view(B, W, self.kv_heads, self.dim).repeat_interleave(self.heads // self.kv_heads, dim=2).float()
                scores = torch.einsum("bqhd,bkhd->bhqk", q_b, k_b) * self.scale
                lse_b = torch.logsumexp(scores, dim=-1).permute(0, 2, 1).reshape(B * W, self.heads)
                probs_b = torch.softmax(scores, dim=-1)
                o_b = torch.einsum("bhqk,bkhd->bqhd", probs_b, v_b).reshape(B * W, self.heads, self.dim)
                lse_p = self.lse_buf
                empty_p = lse_p == float("-inf")
                w_p = torch.where(empty_p, 0.0, torch.sigmoid(torch.where(empty_p, 0.0, lse_p - lse_b)))[:, :, None]
                o_p = torch.where(empty_p[:, :, None], 0.0, self.out_buf.view(B * W, self.heads, self.dim).float())
                merged = torch.where(empty_p[:, :, None], o_b, w_p * o_p + (1.0 - w_p) * o_b).to(torch.bfloat16)
                attended = merged.reshape(B * W, self.heads * self.dim)

        return _bf16_linear(attended, self.weights.output, self.mm_ws)


class Sm103DraftLayer:
    def __init__(
        self,
        index: int,
        weights,
        owner,
        scratch,
        metadata,
        pool: ContinuationPool,
        *,
        session,
        name,
        workspace,
        mm_ws,
        shared_scratch=None,
        compute_sms: int | None = None,
        kernel_cache: Path | None = None,
    ):
        eps = owner.config.draft.text["rms_norm_eps"]
        self.eps = eps
        self.input_norm_w = weights.input_norm
        self.post_norm_w = weights.post_attention_norm
        self.attention = Sm103DraftAttention(
            index, weights, owner.config, metadata, pool,
            mm_ws=mm_ws, shared_scratch=shared_scratch, compute_sms=compute_sms,
            kernel_cache=kernel_cache,
        )
        s = scratch.mlp
        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        self.gate_up = prepare_projection(
            scratch.hidden, weights.mlp.gate_up, s.gate_up,
            session=session, name=name + ".mlp.gate_up", workspace=workspace,
            **proj_kw,
        ).functional(session=session)
        from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

        self.fused_swiglu = (
            sm103_projection.is_sm103(scratch.hidden.device)
            and isinstance(weights.mlp.down, MXFP8LinearWeight)
        )
        if self.fused_swiglu:
            self.down = prepare_projection(
                s.gate_up, weights.mlp.down, s.output,
                session=session, name=name + ".mlp.down", workspace=workspace,
                source_activation="swiglu_bf16",
                **proj_kw,
            ).functional(session=session)
        else:
            self.down = prepare_projection(
                s.intermediate, weights.mlp.down, s.output,
                session=session, name=name + ".mlp.down", workspace=workspace,
                **proj_kw,
            ).functional(session=session)
        self.mid_buf = s.intermediate

    def __call__(self, hidden: torch.Tensor, residual: torch.Tensor | None, metadata):
        if _use_triton_dspark(hidden):
            M, H = hidden.shape
            block_h = triton.next_power_of_2(H)
            normed_in = torch.empty_like(hidden)
            if residual is None:
                residual = hidden
                _dspark_add_rmsnorm_kernel[(M,)](
                    hidden,
                    hidden,
                    self.input_norm_w,
                    hidden,
                    normed_in,
                    metadata.positions,
                    hidden.stride(0),
                    hidden.stride(0),
                    hidden.stride(0),
                    normed_in.stride(0),
                    float(self.eps),
                    H=H,
                    BLOCK_H=block_h,
                    HAS_B=False,
                    WRITE_SUM=False,
                    GATHER_SAMPLES=False,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            else:
                res_next = torch.empty_like(hidden)
                _dspark_add_rmsnorm_kernel[(M,)](
                    hidden,
                    residual,
                    self.input_norm_w,
                    res_next,
                    normed_in,
                    metadata.positions,
                    hidden.stride(0),
                    residual.stride(0),
                    res_next.stride(0),
                    normed_in.stride(0),
                    float(self.eps),
                    H=H,
                    BLOCK_H=block_h,
                    HAS_B=True,
                    WRITE_SUM=True,
                    GATHER_SAMPLES=False,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
                residual = res_next
            attended = self.attention(normed_in, metadata)
            summed = torch.empty_like(attended)
            normed = torch.empty_like(attended)
            _dspark_add_rmsnorm_kernel[(M,)](
                attended,
                residual,
                self.post_norm_w,
                summed,
                normed,
                metadata.positions,
                attended.stride(0),
                residual.stride(0),
                summed.stride(0),
                normed.stride(0),
                float(self.eps),
                H=H,
                BLOCK_H=block_h,
                HAS_B=True,
                WRITE_SUM=True,
                GATHER_SAMPLES=False,
                num_warps=8,
                enable_fp_fusion=False,
            )
            gu = self.gate_up(normed)
            if self.fused_swiglu:
                return self.down(gu), summed
            silu_and_mul(gu, out=self.mid_buf)
            return self.down(self.mid_buf), summed

        if residual is None:
            residual = hidden
        else:
            hidden = (hidden.float() + residual.float()).bfloat16()
            residual = hidden
        attended = self.attention(fi_rmsnorm(hidden, self.input_norm_w, eps=self.eps), metadata)
        summed = (attended.float() + residual.float()).bfloat16()
        normed = fi_rmsnorm(summed, self.post_norm_w, eps=self.eps)
        gu = self.gate_up(normed)
        if self.fused_swiglu:
            return self.down(gu), summed
        silu_and_mul(gu, out=self.mid_buf)
        return self.down(self.mid_buf), summed


@triton.jit
def _pack_state_and_embed_kernel(
    State,
    Previous,
    EmbedW,
    DynIn,
    state_stride,
    prev_stride,
    embed_stride,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < RANK
    tok_id = tl.load(Previous + row * prev_stride).to(tl.int64)
    tok_id = tl.minimum(tl.maximum(tok_id, 0), VOCAB - 1)
    s_vec = tl.load(State + row * state_stride + cols, mask=mask, other=0)
    e_vec = tl.load(EmbedW + tok_id * embed_stride + cols, mask=mask, other=0)
    out_ptr = DynIn + row * (2 * RANK) + cols
    tl.store(out_ptr, s_vec, mask=mask)
    tl.store(out_ptr + RANK, e_vec, mask=mask)


@triton.jit
def _recurrent_gate_sum3_kernel(
    DynProj,
    HidProj,
    CtxProj,
    State,
    StateNext,
    Latent,
    state_stride,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum dynamic, draft-hidden, and target-context projections with exact BF16 gate rounding."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < RANK

    off0 = row * (3 * RANK) + cols
    off1 = off0 + RANK
    off2 = off0 + 2 * RANK
    fixed_g = tl.load(HidProj + off0, mask=mask, other=0.0) + tl.load(CtxProj + off0, mask=mask, other=0.0)
    fixed_c = tl.load(HidProj + off1, mask=mask, other=0.0) + tl.load(CtxProj + off1, mask=mask, other=0.0)
    fixed_o = tl.load(HidProj + off2, mask=mask, other=0.0) + tl.load(CtxProj + off2, mask=mask, other=0.0)

    g_bf16 = (tl.load(DynProj + off0, mask=mask, other=0.0) + fixed_g).to(tl.bfloat16)
    c_bf16 = (tl.load(DynProj + off1, mask=mask, other=0.0) + fixed_c).to(tl.bfloat16)
    o_bf16 = (tl.load(DynProj + off2, mask=mask, other=0.0) + fixed_o).to(tl.bfloat16)

    gate = tl.sigmoid(g_bf16.to(tl.float32)).to(tl.bfloat16)
    cand = tldevice.tanh(c_bf16.to(tl.float32)).to(tl.bfloat16)
    state_in = tl.load(State + row * state_stride + cols, mask=mask, other=0.0).to(tl.bfloat16)
    keep = (gate.to(tl.float32) * state_in.to(tl.float32)).to(tl.bfloat16)
    complement = (1.0 - gate.to(tl.float32)).to(tl.bfloat16)
    update = (complement.to(tl.float32) * cand.to(tl.float32)).to(tl.bfloat16)
    state_out = (keep.to(tl.float32) + update.to(tl.float32)).to(tl.bfloat16)
    latent = tldevice.tanh(o_bf16.to(tl.float32)).to(tl.bfloat16)

    dst_off = row * RANK + cols
    tl.store(StateNext + dst_off, state_out, mask=mask)
    tl.store(Latent + dst_off, latent, mask=mask)


@triton.jit
def _bias_corrected_logits_kernel(
    Corr,
    HeadBias,
    Base,
    Out,
    corr_stride,
    base_stride,
    out_stride,
    softcap,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    corr_val = tl.load(Corr + row * corr_stride + cols, mask=mask, other=0.0).to(tl.float32)
    bias_val = tl.load(HeadBias + cols, mask=mask, other=0.0).to(tl.float32)
    corr_bf16 = (corr_val + bias_val).to(tl.bfloat16)
    base_val = tl.load(Base + row * base_stride + cols, mask=mask, other=0.0).to(tl.float32)
    summed = (base_val + corr_bf16.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    capped = (softcap * tldevice.tanh(tl.div_rn(summed, softcap))).to(tl.bfloat16)
    tl.store(Out + row * out_stride + cols, capped, mask=mask)


@triton.jit
def _softcap_mask_logits_inplace_kernel(
    Logits,
    stride_r,
    softcap,
    valid_vocab,
    TOTAL_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < TOTAL_V
    ptr = Logits + row * stride_r + cols
    raw = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    capped = softcap * tldevice.tanh(tl.div_rn(raw, softcap))
    out = tl.where(cols < valid_vocab, capped, float("-inf"))
    tl.store(ptr, out, mask=mask)


@triton.jit
def _softcap_mask_logits_cast_kernel(
    RawLogits,
    raw_stride_r,
    OutLogits,
    out_stride_r,
    softcap,
    valid_vocab,
    TOTAL_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < TOTAL_V
    raw = tl.load(RawLogits + row * raw_stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    capped = softcap * tldevice.tanh(tl.div_rn(raw, softcap))
    out = tl.where(cols < valid_vocab, capped, float("-inf"))
    tl.store(OutLogits + row * out_stride_r + cols, out, mask=mask)


@triton.jit
def _softcap_slice_logits_kernel(
    RawLogits,
    raw_stride_r,
    OutLogits,
    out_stride_r,
    softcap,
    VALID_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < VALID_V
    raw = tl.load(RawLogits + row * raw_stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    capped = softcap * tldevice.tanh(tl.div_rn(raw, softcap))
    tl.store(OutLogits + row * out_stride_r + cols, capped, mask=mask)


class PreparedSm103RecurrentProposalHead:
    """SM103 RNN Markov correction head with once-per-block target-context projection."""

    def __init__(
        self,
        weights,
        tokens,
        *,
        session,
        name,
        workspace=None,
        mm_workspace=None,
        shared_scratch=None,
        compute_sms: int | None = None,
        kernel_cache: Path | None = None,
    ):
        rows, device = tokens.numel(), tokens.device
        rank = weights.embedding.shape[1]
        if getattr(weights, "hidden_weight", None) is not None:
            self.w_hidden = weights.hidden_weight
            self.w_context = weights.context_weight
            hidden = self.w_hidden.shape[1]
            self.rank, self.hidden, self.rows, self.softcap = rank, hidden, rows, float(weights.softcap)
            self.embedding_w = weights.embedding
            self.state_w = weights.state_weight
        else:
            hidden = weights.context_weight.shape[1] // 2
            self.rank, self.hidden, self.rows, self.softcap = rank, hidden, rows, float(weights.softcap)
            self.embedding_w = weights.embedding
            self.state_w = weights.state_weight
            split_cache = shared_scratch.setdefault("_recurrent_ctx_split", {}) if shared_scratch is not None else None
            split_key = (weights.context_weight.data_ptr(), tuple(weights.context_weight.shape))
            if split_cache is not None and split_key in split_cache:
                self.w_hidden, self.w_context = split_cache[split_key]
            else:
                self.w_hidden = persistent_copy(weights.context_weight[:, :hidden].contiguous())
                self.w_context = persistent_copy(weights.context_weight[:, hidden:].contiguous())
                if split_cache is not None:
                    split_cache[split_key] = (self.w_hidden, self.w_context)
        self.context_bias = weights.bias.contiguous()
        self.head_bias = weights.head_bias.contiguous()
        head_rows = weights.head.shape[0] if isinstance(weights.head, torch.Tensor) else weights.head.out_features
        self.head_rows = head_rows
        self.ctx_proj_buf = torch.empty((rows, 3 * rank), dtype=torch.float32, device=device)
        self.hid_proj_buf = torch.empty((rows, 3 * rank), dtype=torch.float32, device=device)
        self.dyn_in_buf = torch.empty((rows, 2 * rank), dtype=torch.bfloat16, device=device)
        self.dyn_proj_buf = torch.empty((rows, 3 * rank), dtype=torch.float32, device=device)
        self.state_next_buf = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
        self.state_alt_buf = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
        self.latent_buf = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
        self.logits_out_buf = torch.empty((rows, head_rows), dtype=torch.bfloat16, device=device)
        if mm_workspace is not None:
            self.mm_ws = mm_workspace
        elif shared_scratch is not None and "mm_workspace" in shared_scratch:
            self.mm_ws = shared_scratch["mm_workspace"]
        else:
            self.mm_ws = torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device)
        self._cached_ctx_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self._cached_ctx_ptr: int | None = None
        self._cached_ctx_ver: int | None = None
        self._cached_ctx_rows: int = 0
        self._cached_ctx_proj: torch.Tensor | None = None
        correction = torch.empty((rows, head_rows), dtype=torch.bfloat16, device=device)
        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        self.output = prepare_projection(
            self.latent_buf, weights.head, correction,
            bias=None, session=session, name=name + ".output", workspace=workspace,
            **proj_kw,
        ).functional(session=session)
        self.dspark_ext = (
            sm103_dspark_kernel.prepare(Path(kernel_cache), device=device)
            if (kernel_cache is not None and device.type == "cuda")
            else None
        )

    def _clear_ctx_cache(self) -> None:
        self._cached_ctx_ref = None
        self._cached_ctx_ptr = None
        self._cached_ctx_ver = None
        self._cached_ctx_rows = 0
        self._cached_ctx_proj = None

    def _compute_ctx_proj(self, context: torch.Tensor) -> torch.Tensor:
        B = context.shape[0]
        ctx_in = context if context.is_contiguous() else context.contiguous()
        ctx_proj = (
            self.ctx_proj_buf[:B]
            if B <= self.rows
            else torch.empty((B, 3 * self.rank), dtype=torch.float32, device=context.device)
        )
        mm_bf16(
            ctx_in,
            self.w_context.T,
            out=ctx_proj,
            out_dtype=torch.float32,
            backend="cublaslt",
            workspace_buffer=self.mm_ws,
        )
        ctx_proj.add_(self.context_bias)
        self._cached_ctx_ref = weakref.ref(context)
        self._cached_ctx_ptr = context.data_ptr()
        self._cached_ctx_ver = context._version
        self._cached_ctx_rows = B
        self._cached_ctx_proj = ctx_proj
        return ctx_proj

    def begin(self, hidden: torch.Tensor) -> torch.Tensor:
        B = hidden.shape[0]
        if hidden.ndim == 2 and hidden.shape[1] == self.hidden:
            self._compute_ctx_proj(hidden)
        else:
            self._clear_ctx_cache()
        if B <= self.rows:
            return self.state_alt_buf[:B].zero_()
        return torch.zeros((B, self.rank), dtype=torch.bfloat16, device=hidden.device)

    def precompute_hidden(self, hidden_seq: torch.Tensor) -> torch.Tensor:
        """Project all draft depths ``[depth, B, hidden]`` through ``w_hidden`` once before the step loop."""
        depth, batch, hidden = hidden_seq.shape
        flat_in = hidden_seq.reshape(depth * batch, hidden)
        if not flat_in.is_contiguous():
            flat_in = flat_in.contiguous()
        flat_out = torch.empty((depth * batch, 3 * self.rank), dtype=torch.float32, device=hidden_seq.device)
        if flat_in.numel() > 0:
            mm_bf16(
                flat_in,
                self.w_hidden.T,
                out=flat_out,
                out_dtype=torch.float32,
                backend="cublaslt",
                workspace_buffer=self.mm_ws,
            )
        return flat_out.view(depth, batch, 3 * self.rank)

    def step(self, state, previous, hidden, context, base, *, hid_proj: torch.Tensor | None = None,
             out: torch.Tensor | None = None):
        B = hidden.shape[0]
        if (
            self._cached_ctx_ref is not None
            and self._cached_ctx_ref() is context
            and self._cached_ctx_ptr == context.data_ptr()
            and self._cached_ctx_ver == context._version
            and self._cached_ctx_rows == B
            and self._cached_ctx_proj is not None
        ):
            ctx_proj = self._cached_ctx_proj
        else:
            ctx_proj = self._compute_ctx_proj(context)

        if B <= self.rows:
            hid_buf = self.hid_proj_buf[:B]
            dyn_in = self.dyn_in_buf[:B]
            dyn_proj = self.dyn_proj_buf[:B]
            latent = self.latent_buf[:B]
            logits_out = self.logits_out_buf[:B] if out is None else out
            state_next = (
                self.state_alt_buf[:B]
                if state.data_ptr() == self.state_next_buf.data_ptr()
                else self.state_next_buf[:B]
            )
        else:
            hid_buf = torch.empty((B, 3 * self.rank), dtype=torch.float32, device=hidden.device)
            dyn_in = torch.empty((B, 2 * self.rank), dtype=torch.bfloat16, device=hidden.device)
            dyn_proj = torch.empty((B, 3 * self.rank), dtype=torch.float32, device=hidden.device)
            latent = torch.empty((B, self.rank), dtype=torch.bfloat16, device=hidden.device)
            logits_out = (
                torch.empty((B, self.head_rows), dtype=torch.bfloat16, device=hidden.device)
                if out is None
                else out
            )
            state_next = torch.empty((B, self.rank), dtype=torch.bfloat16, device=hidden.device)

        if hid_proj is None:
            hid_in = hidden if hidden.is_contiguous() else hidden.contiguous()
            mm_bf16(
                hid_in,
                self.w_hidden.T,
                out=hid_buf,
                out_dtype=torch.float32,
                backend="cublaslt",
                workspace_buffer=self.mm_ws,
            )
            hid_proj = hid_buf
        elif not hid_proj.is_contiguous():
            hid_proj = hid_proj.contiguous()

        assert state.stride(-1) == 1 and self.embedding_w.stride(-1) == 1
        use_cuda_dspark = self.dspark_ext is not None and latent.is_cuda
        use_fused_step = (
            use_cuda_dspark
            and self.rank == 256
            and self.state_w.is_contiguous()
            and self.state_w.dtype == torch.bfloat16
            and self.state_w.shape == (768, 512)
            and hasattr(self.dspark_ext, "launch_fused_recurrent_step")
        )
        if use_fused_step:
            self.dspark_ext.launch_fused_recurrent_step(
                state,
                previous,
                self.embedding_w,
                self.state_w,
                hid_proj,
                ctx_proj,
                state_next,
                latent,
                self.embedding_w.shape[0],
            )
        else:
            if use_cuda_dspark:
                self.dspark_ext.launch_pack_state_and_embed(
                    state, previous, self.embedding_w, dyn_in, self.embedding_w.shape[0],
                )
            else:
                block_r = 256
                _pack_state_and_embed_kernel[(B, triton.cdiv(self.rank, block_r))](
                    state, previous, self.embedding_w, dyn_in,
                    state.stride(0), previous.stride(0), self.embedding_w.stride(0),
                    VOCAB=self.embedding_w.shape[0], RANK=self.rank, BLOCK=block_r,
                    num_warps=4,
                )

            mm_bf16(
                dyn_in,
                self.state_w.T,
                out=dyn_proj,
                out_dtype=torch.float32,
                backend="cublaslt",
                workspace_buffer=self.mm_ws,
            )

            if use_cuda_dspark:
                self.dspark_ext.launch_recurrent_gate_sum3(
                    dyn_proj, hid_proj, ctx_proj, state, state_next, latent,
                )
            else:
                gate_block = 128
                _recurrent_gate_sum3_kernel[(B, triton.cdiv(self.rank, gate_block))](
                    dyn_proj, hid_proj, ctx_proj, state, state_next, latent,
                    state.stride(0),
                    RANK=self.rank, BLOCK=gate_block,
                    num_warps=4, enable_fp_fusion=False,
                )

        corr = self.output(latent)
        assert corr.stride(-1) == 1 and base.stride(-1) == 1 and self.head_bias.stride(0) == 1
        if use_cuda_dspark and logits_out.stride(-1) == 1:
            self.dspark_ext.launch_bias_corrected_logits(
                corr, self.head_bias, base, logits_out, self.softcap,
            )
        else:
            vocab_block = 1024
            _bias_corrected_logits_kernel[(B, triton.cdiv(self.head_rows, vocab_block))](
                corr, self.head_bias, base, logits_out,
                corr.stride(0), base.stride(0), logits_out.stride(0),
                self.softcap,
                V=self.head_rows, BLOCK=vocab_block,
                num_warps=4, enable_fp_fusion=False,
            )
        return state_next, logits_out


class PreparedSm103Draft:
    """SM103 DSpark 5-layer parallel block drafter with RNN Markov proposal head."""

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool: ContinuationPool,
        *,
        session,
        name,
        workspace,
        shared_scratch=None,
        compute_sms: int | None = None,
        kernel_cache: Path | None = None,
        **kwargs,
    ):
        del kwargs
        d = weights.config.draft
        device = scratch.hidden.device
        self.pool = pool
        self.block = d.block_size
        self.eps = d.text["rms_norm_eps"]
        self.recurrent_context = pool.reserved_region("draft.rnn_context")
        self.mask = weights.draft.mask_embedding
        self.norm_w = weights.draft.norm
        self.embed_norm_w = weights.embedding_norm
        self.local_logit_shape = self.logit_shape = tuple(scratch.local_logits.shape)
        self.local_logit_dtype = self.logit_dtype = torch.bfloat16
        self.embedding_weight = weights.embedding
        self.mm_ws = (
            shared_scratch["mm_workspace"]
            if shared_scratch is not None and "mm_workspace" in shared_scratch
            else torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device)
        )
        self.layers = [
            Sm103DraftLayer(
                i, layer, weights, scratch, metadata, pool,
                session=session, name=f"{name}.{i}", workspace=workspace, mm_ws=self.mm_ws,
                shared_scratch=shared_scratch, compute_sms=compute_sms,
                kernel_cache=kernel_cache,
            )
            for i, layer in enumerate(weights.draft.layers)
        ]
        draft_head = getattr(weights.draft, "draft_head", None)
        head_weight = draft_head if draft_head is not None else weights.head
        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        self.head = prepare_projection(
            scratch.hidden, head_weight, scratch.local_logits,
            session=session, name=name + ".head", workspace=workspace,
            **proj_kw,
        ).functional(session=session)
        self.recurrent = PreparedSm103RecurrentProposalHead(
            weights.draft.recurrent,
            torch.zeros(metadata.lengths.numel(), dtype=torch.int64, device=device),
            session=session, name=name + ".recurrent", workspace=workspace,
            mm_workspace=self.mm_ws, shared_scratch=shared_scratch,
            compute_sms=compute_sms, kernel_cache=kernel_cache,
        )

    def release_outputs(self):
        self.recurrent._clear_ctx_cache()
        return self

    def __call__(self, metadata):
        ids = metadata.token_ids
        if _use_triton_dspark(ids):
            M = ids.numel()
            H = self.embedding_weight.shape[1]
            block_h = triton.next_power_of_2(H)
            hidden = torch.empty((M, H), dtype=torch.bfloat16, device=ids.device)
            _dspark_embed_norm_mask_kernel[(M,)](
                ids,
                self.embedding_weight,
                self.embed_norm_w,
                self.mask,
                hidden,
                self.embedding_weight.stride(0),
                hidden.stride(0),
                float(self.eps),
                VOCAB=self.embedding_weight.shape[0],
                BLOCK_SIZE=self.block,
                H=H,
                BLOCK_H=block_h,
                num_warps=8,
                enable_fp_fusion=False,
            )
            residual = None
            for layer in self.layers:
                hidden, residual = layer(hidden, residual, metadata)
            S = metadata.sample_indices.numel()
            sampled_hidden = torch.empty((S, H), dtype=torch.bfloat16, device=ids.device)
            _dspark_add_rmsnorm_kernel[(S,)](
                hidden,
                residual,
                self.norm_w,
                sampled_hidden,
                sampled_hidden,
                metadata.sample_indices,
                hidden.stride(0),
                residual.stride(0),
                sampled_hidden.stride(0),
                sampled_hidden.stride(0),
                float(self.eps),
                H=H,
                BLOCK_H=block_h,
                HAS_B=True,
                WRITE_SUM=False,
                GATHER_SAMPLES=True,
                num_warps=8,
                enable_fp_fusion=False,
            )
            hidden = sampled_hidden
        else:
            owned = (ids >= 0) & (ids < self.embedding_weight.shape[0])
            local = F.embedding(ids.clamp(0, self.embedding_weight.shape[0] - 1), self.embedding_weight)
            hidden = fi_rmsnorm(torch.where(owned[:, None], local, 0), self.embed_norm_w, eps=self.eps)
            positions = torch.arange(hidden.shape[0], device=hidden.device) % self.block
            hidden = torch.where((positions == 0)[:, None], hidden, self.mask)
            residual = None
            for layer in self.layers:
                hidden, residual = layer(hidden, residual, metadata)
            hidden = fi_rmsnorm((hidden.float() + residual.float()).bfloat16(), self.norm_w, eps=self.eps)[metadata.sample_indices]
        logits = self.head(hidden)
        context = torch.empty(
            (metadata.state_rows.numel(), self.recurrent_context.shape[1]),
            dtype=self.recurrent_context.dtype, device=hidden.device,
        )
        gather_rows(self.recurrent_context, metadata.state_rows, context)
        return logits, None, {"hidden": hidden, "recurrent_context": context}


class Sm103SpeculativePreparation:
    def __init__(
        self, weights, pool, requests, inputs, scratch, *, decoder, completion, frame, sequence,
        session, workspace, collectives, draft_tokens=7,
    ):
        from functools import partial
        from hyperflare_recipes.recipes.inkling2.dspark import DraftScratch

        self.weights, self.pool, self.requests, self.inputs, self.scratch = weights, pool, requests, inputs, scratch
        self.tables, self.page_tokens = None, PAGE_TOKENS
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace, self.collectives = session, workspace, collectives
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        shared_s = collectives.get("shared_scratch") if isinstance(collectives, dict) else None
        compute_sms = collectives.get("compute_sms") if isinstance(collectives, dict) else None
        kernel_cache = collectives.get("kernel_cache") if isinstance(collectives, dict) else None
        ctx_ctor = partial(PreparedSm103DraftContext, shared_scratch=shared_s) if shared_s is not None else PreparedSm103DraftContext
        draft_kw = {
            k: v for k, v in (
                ("shared_scratch", shared_s),
                ("compute_sms", compute_sms),
                ("kernel_cache", kernel_cache),
            )
            if v is not None
        }
        draft_ctor = partial(PreparedSm103Draft, **draft_kw) if draft_kw else PreparedSm103Draft
        self.forwards = DraftForwards(decoder, ctx_ctor, draft_ctor)
        self.vocabulary_parallel_sampling = True
        self.markov_runtime = self.sampling_runtime = self.logprob_runtime = None
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = (
            persistent_zeros(requests.generation.shape, requests.generation.dtype, requests.generation.device)
            for _ in range(2)
        )
        self.draft_scratch = DraftScratch.allocate(
            weights.config, weights.shard, requests.capacity * self.block_size, self.block_size, pool.backing.device
        )

    def release_examples(self):
        self.scratch = self.draft_scratch = None
