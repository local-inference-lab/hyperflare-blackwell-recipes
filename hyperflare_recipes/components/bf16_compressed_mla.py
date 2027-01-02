# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared all-BF16 sliding-window and indexed compressed MLA attention (SM120 optimized).

Key SM120 optimizations (preserving 100% BF16 storage & FP32 online softmax accumulation):
  - **Branchless Pipelineable Online Softmax:** removes inner-loop ``tl.sum(slot_valid) > 0``
    and dynamic ``if has_any:`` barriers via NaN-free ``m_new_safe`` guards, unlocking
    3-stage software pipelining (``num_stages=3``) across SWA and indexed KV loops.
  - **Split-D (256+256) Prefill Kernel (``BLOCK_N=64, num_warps=8, num_stages=3``):**
    splits ``D=512`` into two 256-dim halves accumulated in FP32, reducing register
    pressure, keeping SWA tiles L2-resident (``EVICT_SWA=False``) while streaming global
    indexed KV (``EVICT_IDX=True``), and running fused inverse-RoPE only on the upper 256 dims.
    Gated on 16B cache pointer + 16-BF16 (32B) row stride alignment so SM120 shared memory
    stays at 85,504 B (<= 101,376 B hardware limit), falling back cleanly to ``BLOCK_N=32``
    fused MLA (<= 82,432 B) on unaligned cache slices.
  - **Decode Split-KV + Vectorized 2D Merge + Atomic Race-Free SM120 PDL:** tuned split/tile
    schedules (``16/8/4`` splits, ``num_warps=4, num_stages=3``), vectorized 2D merge load
    for ``NUM_SPLITS <= 16``, and a single atomic custom op launching producer split
    (``launch_pdl=False`` + ``gdc_launch_dependents``) immediately followed by consumer merge
    (``launch_pdl=use_pdl`` + ``gdc_wait`` before any global load/store).
  - Standard SM120 hardware ``tl.math.exp2`` (``ex2.approx.ftz.f32``) / ``tl.math.log2``
    softmax using ``sm_scale * log2(e)`` with exact IEEE-754 ``tl.math.div_rn``
    (``div.rn.f32``, zero ``div.full.f32``) normalization and optional fused Inverse-RoPE +
    grouped output layout.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import attach_programs, load_programs, register_native_triton_jit
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x.preparation import MemoryRequirements, PreparedCall, custom_plan
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence.ple_hash import CompilePointer

from hyperflare_recipes.components._cuda_device import (
    concrete_data_ptr,
    cuda_device_context,
    same_operand_device,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, declare, register_finalizer

from .native_operator import native_contract

BF16_MLA_HEAD_DIM = 512
BF16_MLA_RECORD_BYTES = BF16_MLA_HEAD_DIM * 2  # 1024 bytes per token/record
_LOG2E = 1.4426950408889634


def _bf16_cache_16elem_aligned_runtime(cache_bf16: torch.Tensor) -> bool:
    """Runtime concrete check for Triton tt.divisibility=16 on base pointer & stride(0).

    Called strictly on concrete CUDA tensors inside ``flare::bf16_mla_prefill_fused``
    (never guessed on FakeTensors during AOT tracing), so both ``functional(window=None)``
    aligned runtime caches and ``rebase_view`` 2B-shifted overrides dispatch accurately:
    Split-D (85,504 B SMEM <= 101,376 B) iff 16B base + 16-BF16 stride, else BN32 fallback
    (<= 82,432 B <= 101,376 B).
    """
    return int(cache_bf16.stride(0)) % 16 == 0 and (cache_bf16.data_ptr() % 16) == 0


def _select_mla_schedule(*, mode: str, rows: int, has_indexed: bool) -> tuple[int, bool, int]:
    """Return ``(num_splits, use_split_d, block_n)`` tuned for SM120 TP=4 BF16 MLA."""
    if mode == "extend" or rows > 32:
        use_split_d = bool(has_indexed)
        return 1, use_split_d, (64 if use_split_d else 32)
    if has_indexed:
        if rows <= 8:
            return 16, False, 32
        if rows <= 16:
            return 8, False, 32
        return 4, False, 32
    if rows <= 8:
        return 8, False, 16
    return 4, False, 32


def _validate_out_non_overlapping(out: torch.Tensor, *, rows: int, heads: int, out_groups: int) -> None:
    if out_groups > 0:
        heads_per_group = heads // out_groups
        expected = (out_groups, rows, heads_per_group * BF16_MLA_HEAD_DIM)
        label = "BF16 MLA grouped output"
    else:
        expected = (rows, heads, BF16_MLA_HEAD_DIM)
        label = "BF16 MLA output"
    if out.ndim != 3 or tuple(out.shape) != expected or out.dtype != torch.bfloat16:
        raise ValueError(f"{label} must be bfloat16 {expected}, got {tuple(out.shape)} {out.dtype}")
    strides = tuple(int(s) for s in out.stride())
    if strides[-1] != 1:
        raise ValueError(f"{label} must have unit inner stride, got {strides}")
    # Verify non-overlapping storage across all dimensions with size > 1 (rejects 0, negative,
    # and overlapping positive strides such as shape=(2, 16, 512), stride=(512, 512, 1)).
    active_dims = [(strides[i], expected[i]) for i in range(3) if expected[i] > 1]
    if any(s <= 0 for s, _ in active_dims):
        raise ValueError(f"{label} cannot broadcast or use non-positive strides: stride={strides}")
    active_dims.sort(key=lambda item: item[0])
    covered_end = 0
    for stride_i, size_i in active_dims:
        if stride_i <= covered_end:
            raise ValueError(
                f"{label} has overlapping strides for shape={expected}: stride={strides}"
            )
        covered_end += (size_i - 1) * stride_i


def _view_bf16_cache(cache: torch.Tensor, *, page_size: int) -> torch.Tensor:
    if page_size <= 0:
        raise ValueError(f"BF16 MLA page_size must be positive, got {page_size}")
    if not isinstance(cache, torch.Tensor):
        raise ValueError(
            f"BF16 MLA cache must be a rank-2 uint8 Tensor, got {type(cache).__name__}"
        )
    if cache.ndim != 2 or cache.dtype != torch.uint8:
        raise ValueError(f"BF16 MLA cache must be rank-2 uint8, got {tuple(cache.shape)} {cache.dtype}")
    expected_bytes = page_size * BF16_MLA_RECORD_BYTES
    if cache.shape[1] != expected_bytes:
        raise ValueError(
            f"BF16 MLA cache width must be {expected_bytes} for page_size={page_size}, got {cache.shape[1]}"
        )
    if cache.stride(1) != 1 or cache.stride(0) % 2 != 0:
        raise ValueError(
            f"BF16 MLA cache must have unit inner stride and even row stride, got {cache.stride()}"
        )
    return cache.view(torch.bfloat16)


def _apply_inv_rope_reference(
    x: torch.Tensor,
    angles: torch.Tensor,
    *,
    split_angles: bool = True,
) -> torch.Tensor:
    """Reference inverse RoPE on the last 64 dims (32 interleaved pairs)."""
    out = x.clone()
    tail = out[..., -64:].float()
    a = tail[..., 0::2]
    b = tail[..., 1::2]
    if split_angles:
        cos = angles[:, :32].float()
        sin = angles[:, 32:64].float()
    else:
        a_view = angles.reshape(angles.shape[0], 32, 2)
        cos = a_view[:, :, 0].float()
        sin = a_view[:, :, 1].float()
    if out.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    # inverse RoPE: SIGN = -1 -> a*cos - b*(-sin) = a*cos + b*sin; a*(-sin) + b*cos = -a*sin + b*cos
    out_a = a * cos + b * sin
    out_b = -a * sin + b * cos
    rot = torch.stack((out_a, out_b), dim=-1).reshape(*out.shape[:-1], 64).to(out.dtype)
    out[..., -64:] = rot
    return out


def bf16_mla_cache_write_reference(
    values: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
    history: torch.Tensor | None = None,
    history_rows: torch.Tensor | None = None,
    snapshot_tokens: int = 0,
) -> None:
    """Reference BF16 SWA / global compressed KV cache writer (CPU and CUDA)."""
    cache_bf16 = _view_bf16_cache(cache, page_size=page_size)
    if snapshot_tokens:
        if history is None or history_rows is None:
            raise ValueError("snapshot cache write requires history and history_rows")
        hist_bf16 = _view_bf16_cache(history, page_size=snapshot_tokens)
        rows = history_rows.to(torch.int64)
        valid = (rows >= 0) & (rows < hist_bf16.shape[0])
        safe_rows = rows.clamp(0, max(hist_bf16.shape[0] - 1, 0))
        copied = torch.where(
            valid[:, None],
            hist_bf16.index_select(0, safe_rows),
            torch.zeros(
                (rows.numel(), snapshot_tokens * BF16_MLA_HEAD_DIM),
                dtype=torch.bfloat16,
                device=cache.device,
            ),
        )
        cache_bf16[: rows.numel(), : snapshot_tokens * BF16_MLA_HEAD_DIM].copy_(copied)
    slots_i64 = slots.to(torch.int64)
    pages = torch.div(slots_i64, page_size, rounding_mode="floor")
    toks = slots_i64 - pages * page_size
    valid = (slots_i64 >= 0) & (pages < cache_bf16.shape[0])
    if bool(valid.any()):
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        p_idx = pages[v_idx]
        t_idx = toks[v_idx]
        vals = values[v_idx].to(torch.bfloat16)
        cache_view = cache_bf16.as_strided(
            (cache_bf16.shape[0], page_size, BF16_MLA_HEAD_DIM),
            (cache_bf16.stride(0), BF16_MLA_HEAD_DIM, 1),
        )
        cache_view[p_idx, t_idx] = vals


def bf16_compressed_sparse_mla_reference(
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    *,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    indexed_k_cache: torch.Tensor | None = None,
    indexed_indices: torch.Tensor | None = None,
    indexed_lengths: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    swa_page_size: int = 128,
    indexed_page_size: int = 64,
    inv_rope_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    out_groups: int = 0,
) -> torch.Tensor:
    """Reference all-BF16 compressed sparse MLA attention with FP32 online softmax."""
    if q.ndim != 3 or q.shape[2] != BF16_MLA_HEAD_DIM:
        raise ValueError(f"q must have shape [rows, heads, {BF16_MLA_HEAD_DIM}], got {tuple(q.shape)}")
    rows, heads, _ = q.shape
    swa_bf16 = _view_bf16_cache(swa_k_cache, page_size=swa_page_size)
    swa_view = swa_bf16.as_strided(
        (swa_bf16.shape[0], swa_page_size, BF16_MLA_HEAD_DIM),
        (swa_bf16.stride(0), BF16_MLA_HEAD_DIM, 1),
    )
    has_indexed = indexed_k_cache is not None
    if has_indexed:
        if indexed_indices is None or indexed_lengths is None or page_table is None:
            raise ValueError("indexed BF16 MLA requires indexed_indices, indexed_lengths, and page_table")
        idx_bf16 = _view_bf16_cache(indexed_k_cache, page_size=indexed_page_size)
        idx_view = idx_bf16.as_strided(
            (idx_bf16.shape[0], indexed_page_size, BF16_MLA_HEAD_DIM),
            (idx_bf16.stride(0), BF16_MLA_HEAD_DIM, 1),
        )
    else:
        idx_view = None

    q_f32 = q.float()
    out = torch.zeros((rows, heads, BF16_MLA_HEAD_DIM), dtype=torch.float32, device=q.device)
    swa_max_slots = swa_bf16.shape[0] * swa_page_size

    for r in range(rows):
        kv_parts = []
        s_lim = max(0, min(int(swa_lengths[r].item()), swa_indices.shape[1]))
        if s_lim > 0:
            s_slots = swa_indices[r, :s_lim].to(torch.int64)
            s_ok = (s_slots >= 0) & (s_slots < swa_max_slots)
            if bool(s_ok.any()):
                valid_s = s_slots[s_ok]
                kv_parts.append(
                    swa_view[
                        torch.div(valid_s, swa_page_size, rounding_mode="floor"),
                        valid_s % swa_page_size,
                    ].float()
                )
        if has_indexed:
            i_lim = max(0, min(int(indexed_lengths[r].item()), indexed_indices.shape[1]))
            if i_lim > 0:
                logical = indexed_indices[r, :i_lim].to(torch.int64)
                l_ok = logical >= 0
                if bool(l_ok.any()):
                    valid_l = logical[l_ok]
                    l_pages = torch.div(valid_l, indexed_page_size, rounding_mode="floor")
                    l_toks = valid_l - l_pages * indexed_page_size
                    in_pt = l_pages < page_table.shape[1]
                    if bool(in_pt.any()):
                        l_pages = l_pages[in_pt]
                        l_toks = l_toks[in_pt]
                        phys_pages = page_table[r, l_pages].to(torch.int64)
                        p_ok = (phys_pages >= 0) & (phys_pages < idx_view.shape[0])
                        if bool(p_ok.any()):
                            kv_parts.append(idx_view[phys_pages[p_ok], l_toks[p_ok]].float())
        if not kv_parts:
            continue
        kv = kv_parts[0] if len(kv_parts) == 1 else torch.cat(kv_parts, dim=0)
        scores = torch.matmul(q_f32[r], kv.t()) * float(sm_scale)
        if attn_sink is None:
            row_m = scores.max(dim=-1).values
            weights = torch.exp(scores - row_m[:, None])
            denom = weights.sum(dim=-1)
        else:
            sink = attn_sink.float()
            kv_max = scores.max(dim=-1).values
            row_m = torch.maximum(kv_max, sink)
            weights = torch.exp(scores - row_m[:, None])
            denom = weights.sum(dim=-1) + torch.exp(sink - row_m)
            row_out = torch.matmul(weights, kv) / denom[:, None]
            # Consistent with CUDA kernels: sink == +inf dominates finite KV logits -> 0.0
            # (while still returning NaN if KV itself produced +inf/NaN).
            sink_pos_inf = torch.isposinf(sink) & torch.isfinite(kv_max) & (~torch.isnan(scores).any(dim=-1))
            out[r] = torch.where(sink_pos_inf[:, None], torch.zeros_like(row_out), row_out)
            continue
        out[r] = torch.matmul(weights, kv) / denom[:, None]
    if inv_rope_angles is not None:
        out = _apply_inv_rope_reference(out, inv_rope_angles, split_angles=split_angles)
    out_bf16 = out.to(q.dtype)
    if out_groups > 0:
        return out_bf16.reshape(rows, out_groups, -1).transpose(0, 1).contiguous()
    return out_bf16


@triton.jit
def _bf16_snapshot_copy_kernel(
    History,
    HistoryRows,
    Cache,
    hist_row_stride,
    hist_row_id_stride,
    cache_row_stride,
    hist_max_rows,
    D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1).to(tl.int64)
    h_row = tl.load(HistoryRows + req * hist_row_id_stride).to(tl.int64)
    valid = (h_row >= 0) & (h_row < hist_max_rows)
    cols = tl.arange(0, D)
    val = tl.load(
        History + h_row * hist_row_stride + tok * D + cols,
        mask=valid,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(Cache + req * cache_row_stride + tok * D + cols, val, eviction_policy="evict_first")


@triton.jit
def _bf16_scatter_write_kernel(
    Values,
    Slots,
    Cache,
    val_row_stride,
    slot_stride,
    cache_page_stride,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row * slot_stride).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE_SIZE
    if page >= num_pages:
        return
    tok = slot - page * PAGE_SIZE
    cols = tl.arange(0, D)
    val = tl.load(Values + row * val_row_stride + cols, eviction_policy="evict_first")
    tl.store(
        Cache + page * cache_page_stride + tok * D + cols,
        val,
        eviction_policy="evict_first",
    )


class PreparedBF16CacheWriter:
    """Drop-in all-BF16 replacement for PreparedCompressedCacheWriter (1024 B/record)."""

    def __init__(
        self,
        values,
        cache,
        slots,
        *,
        page_size,
        kind,
        session,
        name,
        cache_format="bf16",
        history=None,
        history_rows=None,
        snapshot_tokens=0,
    ):
        del session, name
        if cache_format != "bf16":
            raise ValueError(
                f"PreparedBF16CacheWriter requires cache_format='bf16', got {cache_format!r}"
            )
        if kind not in ("swa", "indexed"):
            raise ValueError(f"BF16 cache writer kind must be 'swa' or 'indexed', got {kind!r}")
        if (
            values.ndim != 2
            or values.shape[1] != BF16_MLA_HEAD_DIM
            or values.dtype != torch.bfloat16
            or values.stride(1) != 1
        ):
            raise ValueError(
                f"BF16 cache writer requires [rows, {BF16_MLA_HEAD_DIM}] bfloat16 values with unit inner stride, "
                f"got shape={tuple(values.shape)} dtype={values.dtype} stride={values.stride()}"
            )
        if (
            slots is None
            or slots.ndim != 1
            or int(slots.shape[0]) != int(values.shape[0])
            or slots.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                f"BF16 cache writer requires 1D int32/int64 slots matching rows={values.shape[0]}, "
                f"got {None if slots is None else (tuple(slots.shape), slots.dtype)}"
            )
        snapshot_tokens = int(snapshot_tokens)
        if snapshot_tokens < 0:
            raise ValueError(f"BF16 cache writer snapshot_tokens must be non-negative, got {snapshot_tokens}")
        if bool(snapshot_tokens) != (history is not None and history_rows is not None):
            raise ValueError("snapshot cache writers require history, row IDs, and a prefix extent")
        if (history is None) != (history_rows is None):
            raise ValueError("history and history_rows must be supplied together")
        page_size = int(page_size)
        if snapshot_tokens > page_size:
            raise ValueError(
                f"BF16 cache writer snapshot_tokens ({snapshot_tokens}) cannot exceed page_size ({page_size})"
            )
        _view_bf16_cache(cache, page_size=page_size)
        if history is not None:
            _view_bf16_cache(history, page_size=snapshot_tokens)
            if history_rows.ndim != 1 or history_rows.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"BF16 cache writer requires 1D int32/int64 history_rows, "
                    f"got shape={tuple(history_rows.shape)} dtype={history_rows.dtype}"
                )
        self.plan = None
        self.page_size = page_size
        self.kind = kind
        self.snapshot_tokens = snapshot_tokens
        self.cache, self.slots = cache, slots
        self.history, self.history_rows = history, history_rows

    def functional(self, *, session, cache=...):
        if cache is not ...:
            if cache is not None:
                _view_bf16_cache(cache, page_size=self.page_size)
            self.cache = cache
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.slots = self.history_rows = None

    def __call__(self, values, slots=None, *, history_rows=None, cache=None):
        target_cache = self.cache if cache is None else cache
        target_slots = self.slots if slots is None else slots
        target_hist_rows = self.history_rows if history_rows is None else history_rows
        if (
            values.ndim != 2
            or values.shape[1] != BF16_MLA_HEAD_DIM
            or values.dtype != torch.bfloat16
            or values.stride(1) != 1
        ):
            raise ValueError(
                f"BF16 cache writer requires [rows, {BF16_MLA_HEAD_DIM}] bfloat16 values with unit inner stride, "
                f"got shape={tuple(values.shape)} dtype={values.dtype} stride={values.stride()}"
            )
        if (
            target_slots is None
            or target_slots.ndim != 1
            or int(target_slots.shape[0]) != int(values.shape[0])
            or target_slots.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                f"BF16 cache writer requires 1D int32/int64 slots matching rows={values.shape[0]}, "
                f"got {None if target_slots is None else (tuple(target_slots.shape), target_slots.dtype)}"
            )
        if self.snapshot_tokens:
            if self.snapshot_tokens > self.page_size:
                raise ValueError(
                    f"BF16 cache writer snapshot_tokens ({self.snapshot_tokens}) cannot exceed page_size ({self.page_size})"
                )
            if (
                self.history is None
                or target_hist_rows is None
                or target_hist_rows.ndim != 1
                or target_hist_rows.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("BF16 snapshot cache writer requires history and 1D int32/int64 history_rows")
        cache_bf16 = _view_bf16_cache(target_cache, page_size=self.page_size)
        if self.snapshot_tokens:
            hist_bf16 = _view_bf16_cache(self.history, page_size=self.snapshot_tokens)
            if target_hist_rows.numel() > cache_bf16.shape[0]:
                raise ValueError(
                    f"BF16 snapshot cache writer target_hist_rows ({target_hist_rows.numel()}) exceeds "
                    f"cache pages ({cache_bf16.shape[0]})"
                )
        else:
            hist_bf16 = None
        same_operand_device(
            target_cache,
            values,
            target_slots,
            self.history if self.snapshot_tokens else None,
            target_hist_rows if self.snapshot_tokens else None,
            op_name="PreparedBF16CacheWriter",
        )
        if target_cache.device.type != "cuda":
            bf16_mla_cache_write_reference(
                values,
                target_cache,
                target_slots,
                page_size=self.page_size,
                history=self.history,
                history_rows=target_hist_rows,
                snapshot_tokens=self.snapshot_tokens,
            )
            return
        cache_ptr = concrete_data_ptr(cache_bf16)
        if cache_ptr is not None and (cache_ptr % 2) != 0:
            raise ValueError(
                f"PreparedBF16CacheWriter requires 2-byte aligned cache pointer, got ptr={cache_ptr:#x}"
            )
        if hist_bf16 is not None:
            hist_ptr = concrete_data_ptr(hist_bf16)
            if hist_ptr is not None and (hist_ptr % 2) != 0:
                raise ValueError(
                    f"PreparedBF16CacheWriter requires 2-byte aligned history pointer, got ptr={hist_ptr:#x}"
                )
        with cuda_device_context(target_cache.device, tensor=cache_bf16):
            if self.snapshot_tokens and target_hist_rows.numel() > 0:
                torch.library.wrap_triton(_bf16_snapshot_copy_kernel)[
                    (target_hist_rows.numel(), self.snapshot_tokens)
                ](
                    hist_bf16,
                    target_hist_rows,
                    cache_bf16,
                    hist_bf16.stride(0),
                    target_hist_rows.stride(0),
                    cache_bf16.stride(0),
                    hist_bf16.shape[0],
                    D=BF16_MLA_HEAD_DIM,
                    num_warps=4,
                )
            if values.shape[0] > 0:
                torch.library.wrap_triton(_bf16_scatter_write_kernel)[(values.shape[0],)](
                    values,
                    target_slots,
                    cache_bf16,
                    values.stride(0),
                    target_slots.stride(0),
                    cache_bf16.stride(0),
                    cache_bf16.shape[0],
                    PAGE_SIZE=self.page_size,
                    D=BF16_MLA_HEAD_DIM,
                    num_warps=4,
                )


@triton.jit
def _apply_inv_rope_block_f32(vec_f32, Angles, row, SPLIT_ANGLES: tl.constexpr, BLOCK_H: tl.constexpr, D: tl.constexpr):
    """Apply exact inverse RoPE on the last 64 dims of [BLOCK_H, 512] in FP32 registers."""
    pairs: tl.constexpr = D // 2
    rope_start_pair: tl.constexpr = pairs - 32
    p_offs = tl.arange(0, pairs)
    is_rope = p_offs >= rope_start_pair
    r_idx = tl.where(is_rope, p_offs - rope_start_pair, 0)
    if SPLIT_ANGLES:
        cos = tl.load(Angles + row * 64 + r_idx, mask=is_rope, other=1.0).to(tl.float32)
        sin = tl.load(Angles + row * 64 + 32 + r_idx, mask=is_rope, other=0.0).to(tl.float32)
    else:
        cos = tl.load(Angles + row * 64 + 2 * r_idx, mask=is_rope, other=1.0).to(tl.float32)
        sin = tl.load(Angles + row * 64 + 2 * r_idx + 1, mask=is_rope, other=0.0).to(tl.float32)
    evens, odds = tl.split(tl.reshape(vec_f32, (BLOCK_H, pairs, 2)))
    rot_e = tl.where(is_rope[None, :], evens * cos[None, :] + odds * sin[None, :], evens)
    rot_o = tl.where(is_rope[None, :], -evens * sin[None, :] + odds * cos[None, :], odds)
    return tl.reshape(tl.join(rot_e, rot_o), (BLOCK_H, D))


@triton.jit
def _apply_inv_rope_vec_f32(vec_f32, Angles, row, SPLIT_ANGLES: tl.constexpr, D: tl.constexpr):
    """Apply exact inverse RoPE on the last 64 dims of [512] in FP32 registers."""
    pairs: tl.constexpr = D // 2
    rope_start_pair: tl.constexpr = pairs - 32
    p_offs = tl.arange(0, pairs)
    is_rope = p_offs >= rope_start_pair
    r_idx = tl.where(is_rope, p_offs - rope_start_pair, 0)
    if SPLIT_ANGLES:
        cos = tl.load(Angles + row * 64 + r_idx, mask=is_rope, other=1.0).to(tl.float32)
        sin = tl.load(Angles + row * 64 + 32 + r_idx, mask=is_rope, other=0.0).to(tl.float32)
    else:
        cos = tl.load(Angles + row * 64 + 2 * r_idx, mask=is_rope, other=1.0).to(tl.float32)
        sin = tl.load(Angles + row * 64 + 2 * r_idx + 1, mask=is_rope, other=0.0).to(tl.float32)
    evens, odds = tl.split(tl.reshape(vec_f32, (pairs, 2)))
    rot_e = tl.where(is_rope, evens * cos + odds * sin, evens)
    rot_o = tl.where(is_rope, -evens * sin + odds * cos, odds)
    return tl.reshape(tl.join(rot_e, rot_o), (D,))


@triton.jit(
    do_not_specialize=(
        "q_s0",
        "q_s1",
        "swa_page_stride",
        "swa_max_slots",
        "si_s0",
        "si_s1",
        "sl_s0",
        "idx_page_stride",
        "idx_num_pages",
        "ii_s0",
        "ii_s1",
        "il_s0",
        "pt_s0",
        "pt_s1",
        "pt_width",
        "sink_s0",
        "out_s0",
        "out_s1",
        "num_heads",
        "sm_scale_log2",
    )
)
def _bf16_mla_fused_kernel(
    Q,
    SwaCache,
    SwaIndices,
    SwaLengths,
    IdxCache,
    IdxIndices,
    IdxLengths,
    PageTable,
    Sink,
    Angles,
    Out,
    q_s0,
    q_s1,
    swa_page_stride,
    swa_max_slots,
    si_s0,
    si_s1,
    sl_s0,
    idx_page_stride,
    idx_num_pages,
    ii_s0,
    ii_s1,
    il_s0,
    pt_s0,
    pt_s1,
    pt_width,
    sink_s0,
    out_s0,
    out_s1,
    num_heads,
    sm_scale_log2,
    SWA_WIDTH: tl.constexpr,
    SWA_PAGE_SIZE: tl.constexpr,
    HAS_INDEXED: tl.constexpr,
    IDX_WIDTH: tl.constexpr,
    IDX_PAGE_SIZE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr,
    OUT_GROUPED: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    EVICT_SWA: tl.constexpr = True,
    EVICT_IDX: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < num_heads
    d_offs = tl.arange(0, D)
    n_offs = tl.arange(0, BLOCK_N)

    q_ptrs = Q + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)

    # 1. Sliding-window attention stream (branchless for Triton 3-stage pipelining)
    swa_len = tl.load(SwaLengths + row * sl_s0).to(tl.int64)
    swa_len = tl.minimum(tl.maximum(swa_len, 0), SWA_WIDTH)
    for block_start in range(0, swa_len, BLOCK_N):
        cols = block_start + n_offs
        n_valid = cols < swa_len
        raw_slots = tl.load(SwaIndices + row * si_s0 + cols * si_s1, mask=n_valid, other=-1).to(tl.int64)
        slot_valid = n_valid & (raw_slots >= 0) & (raw_slots < swa_max_slots)
        safe_slot = tl.where(slot_valid, raw_slots, 0)
        page = safe_slot // SWA_PAGE_SIZE
        tok = safe_slot - page * SWA_PAGE_SIZE
        kv_ptrs = SwaCache + (page * swa_page_stride + tok * D)[:, None] + d_offs[None, :]
        if EVICT_SWA:
            kv = tl.load(
                kv_ptrs, mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.bfloat16)
        else:
            kv = tl.load(kv_ptrs, mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * sm_scale_log2
        qk = tl.where(slot_valid[None, :], qk, float("-inf"))
        m_tile = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
        p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.bfloat16), kv, acc=acc * alpha[:, None], out_dtype=tl.float32)
        m_i = m_new

    # 2. Global indexed sparse compressed KV stream (branchless for Triton 3-stage pipelining)
    if HAS_INDEXED:
        idx_len = tl.load(IdxLengths + row * il_s0).to(tl.int64)
        idx_len = tl.minimum(tl.maximum(idx_len, 0), IDX_WIDTH)
        for block_start in range(0, idx_len, BLOCK_N):
            cols = block_start + n_offs
            n_valid = cols < idx_len
            raw_log = tl.load(IdxIndices + row * ii_s0 + cols * ii_s1, mask=n_valid, other=-1).to(tl.int64)
            log_ok = n_valid & (raw_log >= 0)
            safe_log = tl.where(log_ok, raw_log, 0)
            l_page = safe_log // IDX_PAGE_SIZE
            l_tok = safe_log - l_page * IDX_PAGE_SIZE
            pt_ok = log_ok & (l_page < pt_width)
            phys_page = tl.load(
                PageTable + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
                mask=pt_ok,
                other=-1,
            ).to(tl.int64)
            slot_valid = pt_ok & (phys_page >= 0) & (phys_page < idx_num_pages)
            safe_page = tl.where(slot_valid, phys_page, 0)
            safe_tok = tl.where(slot_valid, l_tok, 0)
            kv_ptrs = IdxCache + (safe_page * idx_page_stride + safe_tok * D)[:, None] + d_offs[None, :]
            if EVICT_IDX:
                kv = tl.load(
                    kv_ptrs, mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first"
                ).to(tl.bfloat16)
            else:
                kv = tl.load(kv_ptrs, mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(slot_valid[None, :], qk, float("-inf"))
            m_tile = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = tl.dot(p.to(tl.bfloat16), kv, acc=acc * alpha[:, None], out_dtype=tl.float32)
            m_i = m_new

    # 3. Attention sink + normalization + optional fused inverse RoPE & grouped layout store
    has_kv = l_i > 0.0
    is_nan_l = l_i != l_i
    if HAS_SINK:
        sink_v = tl.load(Sink + h_offs * sink_s0, mask=h_mask, other=float("-inf")).to(tl.float32) * 1.4426950408889634
        m_safe = tl.where(has_kv, m_i, sink_v)
        m_fin = tl.maximum(m_safe, sink_v)
        m_fin_safe = tl.where((m_fin - m_fin) == 0.0, m_fin, 0.0)
        scale_acc = tl.where(has_kv, tl.math.exp2(m_safe - m_fin_safe), 0.0)
        denom = l_i * scale_acc + tl.math.exp2(sink_v - m_fin_safe)
        inv_d = tl.where(has_kv & (denom > 0.0) & (sink_v < float("inf")), tl.math.div_rn(scale_acc, denom), 0.0)
    else:
        inv_d = tl.where(has_kv, tl.math.div_rn(1.0, tl.where(has_kv, l_i, 1.0)), 0.0)
    inv_d = tl.where(is_nan_l, float("nan"), inv_d)

    out_f32 = acc * inv_d[:, None]
    if FUSE_INV_ROPE:
        out_f32 = _apply_inv_rope_block_f32(out_f32, Angles, row, SPLIT_ANGLES, BLOCK_H, D)
    out_val = out_f32.to(tl.bfloat16)

    if OUT_GROUPED:
        # Out has layout [groups, rows, HEADS_PER_GROUP * D] with strides (out_s0, out_s1, 1)
        g_idx = h_offs // HEADS_PER_GROUP
        lh_idx = h_offs - g_idx * HEADS_PER_GROUP
        out_ptrs = Out + g_idx[:, None] * out_s0 + row * out_s1 + (lh_idx * D)[:, None] + d_offs[None, :]
    else:
        out_ptrs = Out + row * out_s0 + h_offs[:, None] * out_s1 + d_offs[None, :]
    tl.store(out_ptrs, out_val, mask=h_mask[:, None])


@triton.jit(
    do_not_specialize=(
        "q_s0",
        "q_s1",
        "swa_max_slots",
        "si_s0",
        "si_s1",
        "sl_s0",
        "idx_num_pages",
        "ii_s0",
        "ii_s1",
        "il_s0",
        "pt_s0",
        "pt_s1",
        "pt_width",
        "sink_s0",
        "out_s0",
        "out_s1",
        "num_heads",
        "sm_scale_log2",
    )
)
def _bf16_mla_fused_splitd_kernel(
    Q,
    SwaCache,
    SwaIndices,
    SwaLengths,
    IdxCache,
    IdxIndices,
    IdxLengths,
    PageTable,
    Sink,
    Angles,
    Out,
    q_s0,
    q_s1,
    swa_page_stride,
    swa_max_slots,
    si_s0,
    si_s1,
    sl_s0,
    idx_page_stride,
    idx_num_pages,
    ii_s0,
    ii_s1,
    il_s0,
    pt_s0,
    pt_s1,
    pt_width,
    sink_s0,
    out_s0,
    out_s1,
    num_heads,
    sm_scale_log2,
    SWA_WIDTH: tl.constexpr,
    SWA_PAGE_SIZE: tl.constexpr,
    HAS_INDEXED: tl.constexpr,
    IDX_WIDTH: tl.constexpr,
    IDX_PAGE_SIZE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr,
    OUT_GROUPED: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVICT_SWA: tl.constexpr = False,
    EVICT_IDX: tl.constexpr = True,
):
    """Split-D (256+256) BF16 MLA fused kernel for Prefill (BLOCK_N=64, 3-stage pipeline).

    Accumulates both 256-dim halves in exact IEEE FP32 and runs fused inverse-RoPE only on
    the upper 256-dim half (last 64 dims), keeping SWA L2-warm while streaming global KV.
    """
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < num_heads
    d0 = tl.arange(0, 256)
    d1 = 256 + tl.arange(0, 256)
    n_offs = tl.arange(0, BLOCK_N)

    q0 = tl.load(Q + row * q_s0 + h_offs[:, None] * q_s1 + d0[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(Q + row * q_s0 + h_offs[:, None] * q_s1 + d1[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)

    swa_len = tl.load(SwaLengths + row * sl_s0).to(tl.int64)
    swa_len = tl.minimum(tl.maximum(swa_len, 0), SWA_WIDTH)
    for block_start in range(0, swa_len, BLOCK_N):
        cols = block_start + n_offs
        n_valid = cols < swa_len
        raw_slots = tl.load(SwaIndices + row * si_s0 + cols * si_s1, mask=n_valid, other=-1).to(tl.int64)
        slot_valid = n_valid & (raw_slots >= 0) & (raw_slots < swa_max_slots)
        safe_slot = tl.where(slot_valid, raw_slots, 0)
        page = safe_slot // SWA_PAGE_SIZE
        tok = safe_slot - page * SWA_PAGE_SIZE
        base = SwaCache + (page * swa_page_stride + tok * 512)[:, None]
        if EVICT_SWA:
            k0 = tl.load(base + d0[None, :], mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
            k1 = tl.load(base + d1[None, :], mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        else:
            k0 = tl.load(base + d0[None, :], mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)
            k1 = tl.load(base + d1[None, :], mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)
        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32) * sm_scale_log2
        qk = tl.where(slot_valid[None, :], qk, float("-inf"))
        m_tile = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
        p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
        p_bf16 = p.to(tl.bfloat16)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 = tl.dot(p_bf16, k0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(p_bf16, k1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        m_i = m_new

    if HAS_INDEXED:
        idx_len = tl.load(IdxLengths + row * il_s0).to(tl.int64)
        idx_len = tl.minimum(tl.maximum(idx_len, 0), IDX_WIDTH)
        for block_start in range(0, idx_len, BLOCK_N):
            cols = block_start + n_offs
            n_valid = cols < idx_len
            raw_log = tl.load(IdxIndices + row * ii_s0 + cols * ii_s1, mask=n_valid, other=-1).to(tl.int64)
            log_ok = n_valid & (raw_log >= 0)
            safe_log = tl.where(log_ok, raw_log, 0)
            l_page = safe_log // IDX_PAGE_SIZE
            l_tok = safe_log - l_page * IDX_PAGE_SIZE
            pt_ok = log_ok & (l_page < pt_width)
            phys_page = tl.load(
                PageTable + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
                mask=pt_ok,
                other=-1,
            ).to(tl.int64)
            slot_valid = pt_ok & (phys_page >= 0) & (phys_page < idx_num_pages)
            safe_page = tl.where(slot_valid, phys_page, 0)
            safe_tok = tl.where(slot_valid, l_tok, 0)
            base = IdxCache + (safe_page * idx_page_stride + safe_tok * 512)[:, None]
            if EVICT_IDX:
                k0 = tl.load(base + d0[None, :], mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
                k1 = tl.load(base + d1[None, :], mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
            else:
                k0 = tl.load(base + d0[None, :], mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)
                k1 = tl.load(base + d1[None, :], mask=slot_valid[:, None], other=0.0).to(tl.bfloat16)
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(slot_valid[None, :], qk, float("-inf"))
            m_tile = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
            p_bf16 = p.to(tl.bfloat16)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = tl.dot(p_bf16, k0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
            acc1 = tl.dot(p_bf16, k1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
            m_i = m_new

    has_kv = l_i > 0.0
    is_nan_l = l_i != l_i
    if HAS_SINK:
        sink_v = tl.load(Sink + h_offs * sink_s0, mask=h_mask, other=float("-inf")).to(tl.float32) * 1.4426950408889634
        m_safe = tl.where(has_kv, m_i, sink_v)
        m_fin = tl.maximum(m_safe, sink_v)
        m_fin_safe = tl.where((m_fin - m_fin) == 0.0, m_fin, 0.0)
        scale_acc = tl.where(has_kv, tl.math.exp2(m_safe - m_fin_safe), 0.0)
        denom = l_i * scale_acc + tl.math.exp2(sink_v - m_fin_safe)
        inv_d = tl.where(has_kv & (denom > 0.0) & (sink_v < float("inf")), tl.math.div_rn(scale_acc, denom), 0.0)
    else:
        inv_d = tl.where(has_kv, tl.math.div_rn(1.0, tl.where(has_kv, l_i, 1.0)), 0.0)
    inv_d = tl.where(is_nan_l, float("nan"), inv_d)

    out0 = (acc0 * inv_d[:, None]).to(tl.bfloat16)
    out1_f32 = acc1 * inv_d[:, None]
    if FUSE_INV_ROPE:
        out1_f32 = _apply_inv_rope_block_f32(out1_f32, Angles, row, SPLIT_ANGLES, BLOCK_H, 256)
    out1 = out1_f32.to(tl.bfloat16)

    if OUT_GROUPED:
        g_idx = h_offs // HEADS_PER_GROUP
        lh_idx = h_offs - g_idx * HEADS_PER_GROUP
        ob = Out + g_idx[:, None] * out_s0 + row * out_s1 + (lh_idx * 512)[:, None]
    else:
        ob = Out + row * out_s0 + h_offs[:, None] * out_s1
    tl.store(ob + d0[None, :], out0, mask=h_mask[:, None])
    tl.store(ob + d1[None, :], out1, mask=h_mask[:, None])


@triton.jit(
    do_not_specialize=(
        "q_s0",
        "q_s1",
        "swa_page_stride",
        "swa_max_slots",
        "si_s0",
        "si_s1",
        "sl_s0",
        "idx_page_stride",
        "idx_num_pages",
        "ii_s0",
        "ii_s1",
        "il_s0",
        "pt_s0",
        "pt_s1",
        "pt_width",
        "po_s0",
        "po_s1",
        "po_s2",
        "pl_s0",
        "pl_s1",
        "num_heads",
        "sm_scale_log2",
    )
)
def _bf16_mla_split_kernel(
    Q,
    SwaCache,
    SwaIndices,
    SwaLengths,
    IdxCache,
    IdxIndices,
    IdxLengths,
    PageTable,
    PartialOut,
    PartialLse,
    q_s0,
    q_s1,
    swa_page_stride,
    swa_max_slots,
    si_s0,
    si_s1,
    sl_s0,
    idx_page_stride,
    idx_num_pages,
    ii_s0,
    ii_s1,
    il_s0,
    pt_s0,
    pt_s1,
    pt_width,
    po_s0,
    po_s1,
    po_s2,
    pl_s0,
    pl_s1,
    num_heads,
    sm_scale_log2,
    NUM_SPLITS: tl.constexpr,
    SWA_WIDTH: tl.constexpr,
    SWA_PAGE_SIZE: tl.constexpr,
    HAS_INDEXED: tl.constexpr,
    IDX_WIDTH: tl.constexpr,
    IDX_PAGE_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < num_heads
    d_offs = tl.arange(0, D)
    n_offs = tl.arange(0, BLOCK_N)

    q_ptrs = Q + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)

    swa_len = tl.load(SwaLengths + row * sl_s0).to(tl.int64)
    swa_len = tl.minimum(tl.maximum(swa_len, 0), SWA_WIDTH)
    swa_blocks = (swa_len + BLOCK_N - 1) // BLOCK_N
    for b in range(split_id, swa_blocks, NUM_SPLITS):
        block_start = b * BLOCK_N
        cols = block_start + n_offs
        n_valid = cols < swa_len
        raw_slots = tl.load(SwaIndices + row * si_s0 + cols * si_s1, mask=n_valid, other=-1).to(tl.int64)
        slot_valid = n_valid & (raw_slots >= 0) & (raw_slots < swa_max_slots)
        safe_slot = tl.where(slot_valid, raw_slots, 0)
        page = safe_slot // SWA_PAGE_SIZE
        tok = safe_slot - page * SWA_PAGE_SIZE
        kv_ptrs = SwaCache + (page * swa_page_stride + tok * D)[:, None] + d_offs[None, :]
        kv = tl.load(
            kv_ptrs, mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first"
        ).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * sm_scale_log2
        qk = tl.where(slot_valid[None, :], qk, float("-inf"))
        m_tile = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
        p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.bfloat16), kv, acc=acc * alpha[:, None], out_dtype=tl.float32)
        m_i = m_new

    if HAS_INDEXED:
        idx_len = tl.load(IdxLengths + row * il_s0).to(tl.int64)
        idx_len = tl.minimum(tl.maximum(idx_len, 0), IDX_WIDTH)
        idx_blocks = (idx_len + BLOCK_N - 1) // BLOCK_N
        for b in range(split_id, idx_blocks, NUM_SPLITS):
            block_start = b * BLOCK_N
            cols = block_start + n_offs
            n_valid = cols < idx_len
            raw_log = tl.load(IdxIndices + row * ii_s0 + cols * ii_s1, mask=n_valid, other=-1).to(tl.int64)
            log_ok = n_valid & (raw_log >= 0)
            safe_log = tl.where(log_ok, raw_log, 0)
            l_page = safe_log // IDX_PAGE_SIZE
            l_tok = safe_log - l_page * IDX_PAGE_SIZE
            pt_ok = log_ok & (l_page < pt_width)
            phys_page = tl.load(
                PageTable + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
                mask=pt_ok,
                other=-1,
            ).to(tl.int64)
            slot_valid = pt_ok & (phys_page >= 0) & (phys_page < idx_num_pages)
            safe_page = tl.where(slot_valid, phys_page, 0)
            safe_tok = tl.where(slot_valid, l_tok, 0)
            kv_ptrs = IdxCache + (safe_page * idx_page_stride + safe_tok * D)[:, None] + d_offs[None, :]
            kv = tl.load(
                kv_ptrs, mask=slot_valid[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(slot_valid[None, :], qk, float("-inf"))
            m_tile = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(slot_valid[None, :], tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = tl.dot(p.to(tl.bfloat16), kv, acc=acc * alpha[:, None], out_dtype=tl.float32)
            m_i = m_new

    has_kv = l_i > 0.0
    is_nan_l = l_i != l_i
    safe_l_i = tl.where(has_kv, l_i, 1.0)
    lse_log2 = tl.where(
        is_nan_l,
        float("nan"),
        tl.where(has_kv, m_i + tl.math.log2(safe_l_i), float("-inf")),
    )
    inv_l = tl.where(is_nan_l, float("nan"), tl.where(has_kv, tl.math.div_rn(1.0, safe_l_i), 0.0))
    norm_acc = acc * inv_l[:, None]

    tl.store(PartialLse + row * pl_s0 + split_id * pl_s1 + h_offs, lse_log2, mask=h_mask)
    po_ptrs = PartialOut + row * po_s0 + split_id * po_s1 + h_offs[:, None] * po_s2 + d_offs[None, :]
    tl.store(po_ptrs, norm_acc, mask=h_mask[:, None])
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=(
        "po_s0",
        "po_s1",
        "po_s2",
        "pl_s0",
        "pl_s1",
        "sink_s0",
        "out_s0",
        "out_s1",
    )
)
def _bf16_mla_merge_kernel(
    PartialOut,
    PartialLse,
    Sink,
    Angles,
    Out,
    po_s0,
    po_s1,
    po_s2,
    pl_s0,
    pl_s1,
    sink_s0,
    out_s0,
    out_s1,
    NUM_SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr,
    OUT_GROUPED: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d_offs = tl.arange(0, D)
    s_offs = tl.arange(0, NUM_SPLITS).to(tl.int64)

    if OUT_GROUPED:
        g_idx = head // HEADS_PER_GROUP
        lh_idx = head - g_idx * HEADS_PER_GROUP
        out_base = Out + g_idx * out_s0 + row * out_s1 + lh_idx * D
    else:
        out_base = Out + row * out_s0 + head * out_s1

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    lses = tl.load(PartialLse + row * pl_s0 + s_offs * pl_s1 + head)
    has_nan = tl.sum((lses != lses).to(tl.int32), axis=0) > 0
    if has_nan:
        tl.store(out_base + d_offs, tl.full((D,), float("nan"), dtype=tl.bfloat16))
        return
    m_kv = tl.max(lses, axis=0)
    has_kv = m_kv > float("-inf")

    if not has_kv:
        tl.store(out_base + d_offs, tl.zeros((D,), dtype=tl.bfloat16))
        return

    if HAS_SINK:
        sink_v = tl.load(Sink + head * sink_s0).to(tl.float32) * 1.4426950408889634
        if (sink_v == float("inf")) & (m_kv < float("inf")):
            tl.store(out_base + d_offs, tl.zeros((D,), dtype=tl.bfloat16))
            return
        m_fin = tl.maximum(m_kv, sink_v)
        m_fin_safe = tl.where((m_fin - m_fin) == 0.0, m_fin, 0.0)
        sink_w = tl.math.exp2(sink_v - m_fin_safe)
    else:
        m_fin_safe = tl.where((m_kv - m_kv) == 0.0, m_kv, 0.0)
        sink_w = 0.0

    weights = tl.where(lses > float("-inf"), tl.math.exp2(lses - m_fin_safe), 0.0)
    denom = tl.sum(weights, axis=0) + sink_w
    inv_denom = tl.where(denom > 0.0, tl.math.div_rn(1.0, denom), 0.0)

    if NUM_SPLITS <= 16:
        norm_w = weights * inv_denom
        po_all = tl.load(
            PartialOut + row * po_s0 + s_offs[:, None] * po_s1 + head * po_s2 + d_offs[None, :],
            mask=(lses > float("-inf"))[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.sum(po_all * norm_w[:, None], axis=0)
    else:
        acc = tl.zeros((D,), dtype=tl.float32)
        for s in tl.static_range(0, NUM_SPLITS):
            lse_s = tl.load(PartialLse + row * pl_s0 + s * pl_s1 + head)
            if lse_s > float("-inf"):
                w_s = tl.math.exp2(lse_s - m_fin_safe) * inv_denom
                po_s = tl.load(
                    PartialOut + row * po_s0 + s * po_s1 + head * po_s2 + d_offs,
                    eviction_policy="evict_first",
                )
                acc += w_s * po_s

    if FUSE_INV_ROPE:
        acc = _apply_inv_rope_vec_f32(acc, Angles, row, SPLIT_ANGLES, D)

    tl.store(out_base + d_offs, acc.to(tl.bfloat16))


register_native_triton_jit(_bf16_mla_fused_kernel)
register_native_triton_jit(_bf16_mla_fused_splitd_kernel)
register_native_triton_jit(_bf16_mla_split_kernel)
register_native_triton_jit(_bf16_mla_merge_kernel)

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}
_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}


def _dtype_name(dtype: torch.dtype) -> str:
    name = _NAME_BY_DTYPE.get(dtype)
    if name is None:
        raise ValueError(f"Unsupported BF16 MLA operand dtype: {dtype}")
    return name


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = _DTYPE_BY_NAME.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported BF16 MLA operand dtype name: {name!r}")
    return dtype


@dataclass(frozen=True)
class BF16MLAQuery:
    num_splits: int
    swa_width: int
    swa_page_size: int
    has_indexed: bool
    idx_width: int
    idx_page_size: int
    has_sink: bool
    fuse_inv_rope: bool
    split_angles: bool
    out_grouped: bool
    heads_per_group: int
    block_h: int
    block_n: int
    use_split_d: bool
    evict_swa: bool
    use_pdl: bool
    swa_indices_dtype: str = "int32"
    swa_lengths_dtype: str = "int32"
    idx_indices_dtype: str = "int32"
    idx_lengths_dtype: str = "int32"
    page_table_dtype: str = "int32"
    sink_dtype: str = "float32"
    angles_dtype: str = "float32"


BF16_MLA_CONTRACT = native_contract(
    component_id="flare.bf16_compressed_mla",
    query_type=BF16MLAQuery,
    tactics=lambda q: ("sm120_triton",),
    semantic_version=1,
)

_STANDALONE_MLA_LOCK = threading.RLock()
_STANDALONE_MLA_CACHE: dict[tuple[Any, ...], Any] = {}
register_program_cache(_STANDALONE_MLA_CACHE, lock=_STANDALONE_MLA_LOCK)


@program_cache(scope="preparation")
def compile_bf16_mla(payload, tactic, ordinal):
    """Pre-compile every reachable Triton specialization for a prepared BF16 MLA query."""
    del tactic
    q = BF16MLAQuery(**dict(payload))
    p_bf16_2 = CompilePointer(torch.bfloat16, 2)
    p_bf16_16 = CompilePointer(torch.bfloat16, 16)
    p_f32_4 = CompilePointer(torch.float32, 4)
    p_si = CompilePointer(_dtype_from_name(q.swa_indices_dtype), 4)
    p_sl = CompilePointer(_dtype_from_name(q.swa_lengths_dtype), 4)
    p_ii = CompilePointer(_dtype_from_name(q.idx_indices_dtype), 4)
    p_il = CompilePointer(_dtype_from_name(q.idx_lengths_dtype), 4)
    p_pt = CompilePointer(_dtype_from_name(q.page_table_dtype), 4)
    p_sink = CompilePointer(_dtype_from_name(q.sink_dtype), 4)
    p_ang = CompilePointer(_dtype_from_name(q.angles_dtype), 4)
    i64_div16 = 1 << 32
    i64_unaligned = (1 << 32) + 3
    i32_sample = 16
    programs: dict[str, object] = {}

    with torch.cuda.device(ordinal):
        if q.num_splits == 1:
            programs["fused_bn32"] = _bf16_mla_fused_kernel.warmup(
                p_bf16_2,
                p_bf16_2,
                p_si,
                p_sl,
                p_bf16_2,
                p_ii,
                p_il,
                p_pt,
                p_sink,
                p_ang,
                p_bf16_2,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                1.0,
                SWA_WIDTH=q.swa_width,
                SWA_PAGE_SIZE=q.swa_page_size,
                HAS_INDEXED=q.has_indexed,
                IDX_WIDTH=q.idx_width,
                IDX_PAGE_SIZE=q.idx_page_size,
                HAS_SINK=q.has_sink,
                FUSE_INV_ROPE=q.fuse_inv_rope,
                SPLIT_ANGLES=q.split_angles,
                OUT_GROUPED=q.out_grouped,
                HEADS_PER_GROUP=q.heads_per_group,
                BLOCK_H=q.block_h,
                BLOCK_N=min(q.block_n, 32),
                D=BF16_MLA_HEAD_DIM,
                EVICT_SWA=q.evict_swa,
                EVICT_IDX=True,
                grid=(1, 1, 1),
                num_warps=4,
                num_stages=3,
            )
            if q.use_split_d and q.has_indexed:
                programs["fused_splitd"] = _bf16_mla_fused_splitd_kernel.warmup(
                    p_bf16_16,
                    p_bf16_16,
                    p_si,
                    p_sl,
                    p_bf16_16,
                    p_ii,
                    p_il,
                    p_pt,
                    p_sink,
                    p_ang,
                    p_bf16_16,
                    i64_unaligned,
                    i64_unaligned,
                    i64_div16,
                    i32_sample,
                    i64_unaligned,
                    i64_unaligned,
                    i64_unaligned,
                    i64_div16,
                    i32_sample,
                    i64_unaligned,
                    i64_unaligned,
                    i64_unaligned,
                    i64_unaligned,
                    i64_unaligned,
                    i32_sample,
                    i64_unaligned,
                    i64_unaligned,
                    i64_unaligned,
                    i32_sample,
                    1.0,
                    SWA_WIDTH=q.swa_width,
                    SWA_PAGE_SIZE=q.swa_page_size,
                    HAS_INDEXED=q.has_indexed,
                    IDX_WIDTH=q.idx_width,
                    IDX_PAGE_SIZE=q.idx_page_size,
                    HAS_SINK=q.has_sink,
                    FUSE_INV_ROPE=q.fuse_inv_rope,
                    SPLIT_ANGLES=q.split_angles,
                    OUT_GROUPED=q.out_grouped,
                    HEADS_PER_GROUP=q.heads_per_group,
                    BLOCK_H=q.block_h,
                    BLOCK_N=q.block_n,
                    EVICT_SWA=q.evict_swa,
                    EVICT_IDX=True,
                    grid=(1, 1, 1),
                    num_warps=8,
                    num_stages=3,
                )
        else:
            programs["split"] = _bf16_mla_split_kernel.warmup(
                p_bf16_2,
                p_bf16_2,
                p_si,
                p_sl,
                p_bf16_2,
                p_ii,
                p_il,
                p_pt,
                p_f32_4,
                p_f32_4,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i32_sample,
                1.0,
                NUM_SPLITS=q.num_splits,
                SWA_WIDTH=q.swa_width,
                SWA_PAGE_SIZE=q.swa_page_size,
                HAS_INDEXED=q.has_indexed,
                IDX_WIDTH=q.idx_width,
                IDX_PAGE_SIZE=q.idx_page_size,
                BLOCK_H=q.block_h,
                BLOCK_N=q.block_n,
                D=BF16_MLA_HEAD_DIM,
                USE_PDL=q.use_pdl,
                grid=(1, 1, 1),
                num_warps=4,
                num_stages=3,
                launch_pdl=False,
            )
            programs["merge"] = _bf16_mla_merge_kernel.warmup(
                p_f32_4,
                p_f32_4,
                p_sink,
                p_ang,
                p_bf16_2,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                i64_unaligned,
                NUM_SPLITS=q.num_splits,
                HAS_SINK=q.has_sink,
                FUSE_INV_ROPE=q.fuse_inv_rope,
                SPLIT_ANGLES=q.split_angles,
                OUT_GROUPED=q.out_grouped,
                HEADS_PER_GROUP=q.heads_per_group,
                D=BF16_MLA_HEAD_DIM,
                USE_PDL=q.use_pdl,
                grid=(1, 1, 1),
                num_warps=4,
                launch_pdl=q.use_pdl,
            )
    return programs


@dataclass(frozen=True)
class BF16MLAState:
    query: BF16MLAQuery
    programs: dict[str, object]


def get_standalone_mla_state(query: BF16MLAQuery, device: torch.device) -> BF16MLAState:
    resolved = torch.device(device)
    ordinal = torch.cuda.current_device() if resolved.index is None else int(resolved.index)
    key = (query, ordinal)
    with _STANDALONE_MLA_LOCK:
        state = _STANDALONE_MLA_CACHE.get(key)
        if state is None:
            raise_if_kernel_resolution_frozen(
                "triton.warmup", target=compile_bf16_mla, cache_key=key
            )
            payload = BF16_MLA_CONTRACT.encode_query(query)
            with torch.cuda.device(ordinal):
                programs = compile_bf16_mla(payload, "sm120_triton", ordinal)
                load_programs(programs)
            state = attach_programs(BF16MLAState(query, programs), *programs.values())
            _STANDALONE_MLA_CACHE[key] = state
        return state


def _resolve_mla_state(handle: int, device: torch.device, expected: BF16MLAQuery) -> BF16MLAState:
    if handle >= 0:
        plan = plan_from_handle(handle)
        state = require_prepared(plan, BF16_MLA_CONTRACT.component_id, device)
        if state.query != expected:
            raise ValueError(
                f"BF16 MLA plan query mismatch: prepared {state.query}, requested {expected}"
            )
        return state
    return get_standalone_mla_state(expected, device)


def create_bf16_mla_plan(
    query: BF16MLAQuery,
    *,
    device: torch.device,
    session,
    name: str,
):
    """Create and declare a prepared ``custom_plan`` warming all reachable BF16 MLA Triton kernels."""
    if session is None or not (
        isinstance(session, RecordedPreparationSession)
        or callable(getattr(session, "prepare", None))
    ):
        return None
    resolved = torch.device(device)
    ordinal = torch.cuda.current_device() if resolved.index is None else int(resolved.index)
    payload = BF16_MLA_CONTRACT.encode_query(query)

    def materialize(selection, detected):
        with torch.cuda.device(detected.ordinal):
            programs = compile_bf16_mla(payload, selection.config.tactic, detected.ordinal)
            load_programs(programs)
        return attach_programs(BF16MLAState(query, programs), *programs.values())

    plan = custom_plan(
        contract=BF16_MLA_CONTRACT,
        query=query,
        compile_jobs=lambda config, detected: (
            CompileJob.create(
                "hyperflare_recipes.components.bf16_compressed_mla:compile_bf16_mla",
                payload,
                config.tactic,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        memory_requirements=lambda config, detected: MemoryRequirements(),
        materialize=materialize,
        device=torch.device("cuda", ordinal),
    )
    declare(
        session,
        (
            plan.request(
                name=name,
                prepare_call=lambda state: PreparedCall(run=lambda: None, owners=()),
            ),
        ),
    )
    return plan


@torch.library.custom_op(
    "flare::bf16_mla_decode_split_merge",
    mutates_args=("partial_out", "partial_lse", "out"),
)
def _op_bf16_mla_decode_split_merge(
    q: torch.Tensor,
    swa_bf16: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    idx_bf16: torch.Tensor,
    idx_indices: torch.Tensor,
    idx_lengths: torch.Tensor,
    page_table: torch.Tensor,
    sink_t: torch.Tensor,
    angles_t: torch.Tensor,
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    out: torch.Tensor,
    swa_max_slots: int,
    idx_num_pages: int,
    pt_width: int,
    heads: int,
    scale_log2: float,
    num_splits: int,
    swa_width: int,
    swa_page_size: int,
    has_indexed: bool,
    idx_width: int,
    idx_page_size: int,
    has_sink: bool,
    fuse_inv_rope: bool,
    split_angles: bool,
    out_grouped: bool,
    heads_per_group: int,
    block_h: int,
    block_n: int,
    use_pdl: bool,
    handle: int,
) -> None:
    """Atomic decode Split-KV + Merge custom op guaranteeing stream-adjacent SM120 PDL.

    Keeping ``partial_out`` / ``partial_lse`` allocated by the caller preserves Inductor
    ``AllocationPool`` buffer reuse while binding producer split (``launch_pdl=False``)
    and consumer merge (``launch_pdl=use_pdl``) back-to-back with zero intervening kernels.
    """
    if num_splits <= 0 or (num_splits & (num_splits - 1)) != 0:
        raise ValueError(f"bf16_mla_decode_split_merge requires power-of-2 num_splits > 0, got {num_splits}")
    if partial_out.stride(-1) != 1 or partial_lse.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("bf16_mla_decode_split_merge requires unit inner stride on partial_out, partial_lse, out")
    if (swa_bf16.data_ptr() % 2) != 0 or (idx_bf16.data_ptr() % 2) != 0:
        raise ValueError(
            "bf16_mla_decode_split_merge requires 2-byte aligned BF16 KV cache pointers "
            f"(got swa_ptr%2={swa_bf16.data_ptr() % 2}, idx_ptr%2={idx_bf16.data_ptr() % 2})"
        )
    rows = int(q.shape[0])
    if rows == 0:
        return
    expected = BF16MLAQuery(
        num_splits=num_splits,
        swa_width=swa_width,
        swa_page_size=swa_page_size,
        has_indexed=has_indexed,
        idx_width=idx_width,
        idx_page_size=idx_page_size,
        has_sink=has_sink,
        fuse_inv_rope=fuse_inv_rope,
        split_angles=split_angles,
        out_grouped=out_grouped,
        heads_per_group=heads_per_group,
        block_h=block_h,
        block_n=block_n,
        use_split_d=False,
        evict_swa=False,
        use_pdl=use_pdl,
        swa_indices_dtype=_dtype_name(swa_indices.dtype),
        swa_lengths_dtype=_dtype_name(swa_lengths.dtype),
        idx_indices_dtype=_dtype_name(idx_indices.dtype),
        idx_lengths_dtype=_dtype_name(idx_lengths.dtype),
        page_table_dtype=_dtype_name(page_table.dtype),
        sink_dtype=_dtype_name(sink_t.dtype),
        angles_dtype=_dtype_name(angles_t.dtype),
    )
    state = _resolve_mla_state(handle, q.device, expected)
    h_blocks = triton.cdiv(heads, block_h)
    with cuda_device_context(q.device, tensor=q):
        state.programs["split"][(rows, h_blocks, num_splits)](
            q,
            swa_bf16,
            swa_indices,
            swa_lengths,
            idx_bf16,
            idx_indices,
            idx_lengths,
            page_table,
            partial_out,
            partial_lse,
            q.stride(0),
            q.stride(1),
            swa_bf16.stride(0),
            swa_max_slots,
            swa_indices.stride(0),
            swa_indices.stride(1),
            swa_lengths.stride(0),
            idx_bf16.stride(0),
            idx_num_pages,
            idx_indices.stride(0),
            idx_indices.stride(1),
            idx_lengths.stride(0),
            page_table.stride(0),
            page_table.stride(1),
            pt_width,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            heads,
            scale_log2,
        )
        state.programs["merge"][(rows, heads, 1)](
            partial_out,
            partial_lse,
            sink_t,
            angles_t,
            out,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            sink_t.stride(0),
            out.stride(0),
            out.stride(1),
        )


@_op_bf16_mla_decode_split_merge.register_fake
def _fake_bf16_mla_decode_split_merge(
    q, swa_bf16, swa_indices, swa_lengths, idx_bf16, idx_indices, idx_lengths,
    page_table, sink_t, angles_t, partial_out, partial_lse, out,
    swa_max_slots, idx_num_pages, pt_width, heads, scale_log2, num_splits,
    swa_width, swa_page_size, has_indexed, idx_width, idx_page_size,
    has_sink, fuse_inv_rope, split_angles, out_grouped, heads_per_group,
    block_h, block_n, use_pdl, handle,
) -> None:
    return None


@torch.library.custom_op(
    "flare::bf16_mla_prefill_fused",
    mutates_args=("out",),
)
def _op_bf16_mla_prefill_fused(
    q: torch.Tensor,
    swa_bf16: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    idx_bf16: torch.Tensor,
    idx_indices: torch.Tensor,
    idx_lengths: torch.Tensor,
    page_table: torch.Tensor,
    sink_t: torch.Tensor,
    angles_t: torch.Tensor,
    out: torch.Tensor,
    swa_max_slots: int,
    idx_num_pages: int,
    pt_width: int,
    heads: int,
    scale_log2: float,
    swa_width: int,
    swa_page_size: int,
    has_indexed: bool,
    idx_width: int,
    idx_page_size: int,
    has_sink: bool,
    fuse_inv_rope: bool,
    split_angles: bool,
    out_grouped: bool,
    heads_per_group: int,
    block_h: int,
    block_n: int,
    use_split_d: bool,
    evict_swa: bool,
    handle: int,
) -> None:
    """Prefill / single-split fused MLA custom op with exact runtime alignment dispatch.

    Deciding Split-D (BLOCK_N=64, 85,504 B SMEM) vs BN32 fallback (<=82,432 B SMEM)
    inside the custom op inspects concrete runtime ``data_ptr() % 16`` and ``stride(0) % 16``
    after AOT tracing, guaranteeing:
      1. Production ``functional(session=..., window=None)`` + aligned runtime ``window``
         always executes Split-D BN64 at full speed;
      2. Unaligned / ``rebase_view`` 2B-shifted overrides ALWAYS fall back to safe BN32
         with zero SM120 ``OutOfResources`` risk.
    """
    if q.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("bf16_mla_prefill_fused requires unit inner stride on q and out")
    if (swa_bf16.data_ptr() % 2) != 0 or (idx_bf16.data_ptr() % 2) != 0:
        raise ValueError(
            "bf16_mla_prefill_fused requires 2-byte aligned BF16 KV cache pointers "
            f"(got swa_ptr%2={swa_bf16.data_ptr() % 2}, idx_ptr%2={idx_bf16.data_ptr() % 2})"
        )
    rows = int(q.shape[0])
    if rows == 0:
        return
    expected = BF16MLAQuery(
        num_splits=1,
        swa_width=swa_width,
        swa_page_size=swa_page_size,
        has_indexed=has_indexed,
        idx_width=idx_width,
        idx_page_size=idx_page_size,
        has_sink=has_sink,
        fuse_inv_rope=fuse_inv_rope,
        split_angles=split_angles,
        out_grouped=out_grouped,
        heads_per_group=heads_per_group,
        block_h=block_h,
        block_n=block_n,
        use_split_d=use_split_d,
        evict_swa=evict_swa,
        use_pdl=False,
        swa_indices_dtype=_dtype_name(swa_indices.dtype),
        swa_lengths_dtype=_dtype_name(swa_lengths.dtype),
        idx_indices_dtype=_dtype_name(idx_indices.dtype),
        idx_lengths_dtype=_dtype_name(idx_lengths.dtype),
        page_table_dtype=_dtype_name(page_table.dtype),
        sink_dtype=_dtype_name(sink_t.dtype),
        angles_dtype=_dtype_name(angles_t.dtype),
    )
    state = _resolve_mla_state(handle, q.device, expected)
    h_blocks = triton.cdiv(heads, block_h)
    can_split_d = bool(
        use_split_d
        and has_indexed
        and "fused_splitd" in state.programs
        and (q.data_ptr() % 16) == 0
        and (out.data_ptr() % 16) == 0
        and _bf16_cache_16elem_aligned_runtime(swa_bf16)
        and _bf16_cache_16elem_aligned_runtime(idx_bf16)
    )
    program = state.programs["fused_splitd"] if can_split_d else state.programs["fused_bn32"]
    with cuda_device_context(q.device, tensor=q):
        program[(rows, h_blocks, 1)](
            q,
            swa_bf16,
            swa_indices,
            swa_lengths,
            idx_bf16,
            idx_indices,
            idx_lengths,
            page_table,
            sink_t,
            angles_t,
            out,
            q.stride(0),
            q.stride(1),
            swa_bf16.stride(0),
            swa_max_slots,
            swa_indices.stride(0),
            swa_indices.stride(1),
            swa_lengths.stride(0),
            idx_bf16.stride(0),
            idx_num_pages,
            idx_indices.stride(0),
            idx_indices.stride(1),
            idx_lengths.stride(0),
            page_table.stride(0),
            page_table.stride(1),
            pt_width,
            sink_t.stride(0),
            out.stride(0),
            out.stride(1),
            heads,
            scale_log2,
        )


@_op_bf16_mla_prefill_fused.register_fake
def _fake_bf16_mla_prefill_fused(
    q, swa_bf16, swa_indices, swa_lengths, idx_bf16, idx_indices, idx_lengths,
    page_table, sink_t, angles_t, out,
    swa_max_slots, idx_num_pages, pt_width, heads, scale_log2,
    swa_width, swa_page_size, has_indexed, idx_width, idx_page_size,
    has_sink, fuse_inv_rope, split_angles, out_grouped, heads_per_group,
    block_h, block_n, use_split_d, evict_swa, handle,
) -> None:
    return None


class PreparedBF16CompressedMLA:
    """Drop-in SM120-optimized all-BF16 replacement for PreparedCompressedMLA."""

    fused_mxfp8_wo = False

    def __init__(
        self,
        query,
        window,
        indices,
        lengths,
        sink,
        output,
        *,
        indexed=None,
        indexed_indices=None,
        indexed_lengths=None,
        page_table=None,
        window_page_size=128,
        indexed_page_size=64,
        mode="decode",
        session,
        name,
        workspace,
        cache_format="bf16",
        decode_row_capacity=None,
        compute_mode="bf16",
        mxfp8_wo_bases=None,
        positions=None,
        cos_sin_cache=None,
        mxfp8_heads_per_group=None,
        fuse_inv_rope: bool = False,
        split_angles: bool = True,
        out_groups: int = 0,
    ):
        del workspace, decode_row_capacity
        if cache_format != "bf16":
            raise ValueError(
                f"PreparedBF16CompressedMLA requires cache_format='bf16', got {cache_format!r}"
            )
        if compute_mode != "bf16":
            raise ValueError(
                f"PreparedBF16CompressedMLA requires compute_mode='bf16', got {compute_mode!r}"
            )
        if mxfp8_wo_bases is not None or mxfp8_heads_per_group is not None:
            raise ValueError("BF16 compressed MLA does not support fused MXFP8 WO epilogue")
        if positions is not None or cos_sin_cache is not None:
            raise ValueError(
                "PreparedBF16CompressedMLA does not accept positions or cos_sin_cache at init time "
                "(pass cos_sin_cache to __call__ with fuse_inv_rope=True)"
            )
        if query.ndim != 3 or query.shape[2] != BF16_MLA_HEAD_DIM or query.dtype != torch.bfloat16:
            raise ValueError(
                f"BF16 compressed MLA requires [rows, heads, {BF16_MLA_HEAD_DIM}] bfloat16 query, "
                f"got {tuple(query.shape)} {query.dtype}"
            )
        rows, heads, _ = query.shape
        self.num_heads = int(heads)
        self._prepared_rows = int(rows)
        self.out_groups = int(out_groups)
        self.heads_per_group = heads // self.out_groups if self.out_groups > 0 else heads
        if self.out_groups > 0:
            if heads % self.out_groups != 0:
                raise ValueError(f"heads ({heads}) must be divisible by out_groups ({self.out_groups})")
            expected_out_shape = (self.out_groups, rows, self.heads_per_group * BF16_MLA_HEAD_DIM)
        else:
            expected_out_shape = tuple(query.shape)
        if output is None or tuple(output.shape) != expected_out_shape or output.dtype != torch.bfloat16:
            raise ValueError(
                f"BF16 compressed MLA requires bfloat16 output of shape {expected_out_shape}, "
                f"got {None if output is None else (tuple(output.shape), output.dtype)}"
            )
        _validate_out_non_overlapping(output, rows=rows, heads=heads, out_groups=self.out_groups)
        if window_page_size <= 0:
            raise ValueError(f"window_page_size must be positive, got {window_page_size}")
        if indexed is not None and indexed_page_size <= 0:
            raise ValueError(f"indexed_page_size must be positive when indexed cache is set, got {indexed_page_size}")
        _view_bf16_cache(window, page_size=window_page_size)
        if indexed is not None:
            _view_bf16_cache(indexed, page_size=indexed_page_size)
        if sink is not None:
            if sink.ndim != 1 or int(sink.shape[0]) != self.num_heads:
                raise ValueError(
                    f"BF16 compressed MLA sink must have shape ({self.num_heads},), got {tuple(sink.shape)}"
                )
            record_numeric_tensor(sink)

        self.plan = None
        self._mla_query = None
        self.mode = mode
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.split_angles = bool(split_angles)
        self.window_page_size = int(window_page_size)
        self.indexed_page_size = int(indexed_page_size)
        self.swa_width = int(indices.shape[1])
        self.indexed_width = 0 if indexed_indices is None else int(indexed_indices.shape[1])
        self.has_indexed = indexed is not None
        self.output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)
        self.query, self.window, self.indexed, self.output = query, window, indexed, output
        self.inputs = dict(
            q=query,
            swa_indices=indices,
            swa_lengths=lengths,
            indexed_indices=indexed_indices,
            indexed_lengths=indexed_lengths,
            indexed_page_table=page_table,
        )
        self.sink = sink
        self.scale = float(query.shape[-1] ** -0.5)
        self.scale_log2 = self.scale * _LOG2E
        # Resolve SM120 consumer PDL once at preparation time (constant bool for fullgraph export).
        if query.device.type == "cuda":
            from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
            self.use_pdl = bool(sm120_consumer_pdl_enabled(query.device, default=True))
        else:
            self.use_pdl = False
        # Adaptive split-KV, tile, & kernel schedule tuned for TP=4 (16 heads/rank on 188-SM SM120):
        self.num_splits, self.use_split_d, self.block_n = _select_mla_schedule(
            mode=mode, rows=rows, has_indexed=self.has_indexed
        )
        if query.device.type == "cuda":
            sink_dtype = _dtype_name(sink.dtype) if sink is not None else "float32"
            angles_dtype = "float32" if self.fuse_inv_rope else sink_dtype
            self._mla_query = BF16MLAQuery(
                num_splits=self.num_splits,
                swa_width=self.swa_width,
                swa_page_size=self.window_page_size,
                has_indexed=self.has_indexed,
                idx_width=self.indexed_width if self.has_indexed else 1,
                idx_page_size=self.indexed_page_size,
                has_sink=sink is not None,
                fuse_inv_rope=self.fuse_inv_rope,
                split_angles=self.split_angles,
                out_grouped=self.out_groups > 0,
                heads_per_group=self.heads_per_group,
                block_h=16,
                block_n=self.block_n,
                use_split_d=self.use_split_d if self.num_splits == 1 else False,
                evict_swa=(self.mode != "extend") if self.num_splits == 1 else False,
                use_pdl=self.use_pdl if self.num_splits > 1 else False,
                swa_indices_dtype=_dtype_name(indices.dtype),
                swa_lengths_dtype=_dtype_name(lengths.dtype),
                idx_indices_dtype=_dtype_name(indexed_indices.dtype) if self.has_indexed else _dtype_name(indices.dtype),
                idx_lengths_dtype=_dtype_name(indexed_lengths.dtype) if self.has_indexed else _dtype_name(lengths.dtype),
                page_table_dtype=_dtype_name(page_table.dtype) if self.has_indexed else _dtype_name(indices.dtype),
                sink_dtype=sink_dtype,
                angles_dtype=angles_dtype,
            )
            self.plan = create_bf16_mla_plan(
                self._mla_query,
                device=query.device,
                session=session,
                name=f"{name}.mla",
            )

    def uses_inv_rope_out(self) -> bool:
        return self.fuse_inv_rope

    def uses_grouped_out(self) -> bool:
        return self.out_groups > 0

    def functional(self, *, session, window=...):
        if window is not ...:
            if window is not None:
                _view_bf16_cache(window, page_size=self.window_page_size)
            self.window = window
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.query = self.output = self.inputs = None

    def __call__(
        self,
        q=None,
        swa_indices=None,
        swa_lengths=None,
        *,
        indexed=None,
        indexed_indices=None,
        indexed_lengths=None,
        page_table=None,
        window=None,
        positions=None,
        cos_sin_cache=None,
        request_ids=None,
    ):
        if positions is not None:
            raise ValueError(
                "PreparedBF16CompressedMLA does not support positions (pass cos_sin_cache with fuse_inv_rope=True)"
            )
        if indexed is not None:
            raise ValueError("PreparedBF16CompressedMLA binds its indexed cache at preparation time (expected indexed=None)")
        if self.fuse_inv_rope and cos_sin_cache is None:
            raise ValueError(
                "PreparedBF16CompressedMLA(fuse_inv_rope=True) requires cos_sin_cache (fail-closed)"
            )
        out_groups = int(getattr(self, "out_groups", 0))
        expected_heads = getattr(self, "num_heads", None)
        if expected_heads is None:
            shape0 = self.output_layout[0]
            expected_heads = (
                out_groups * (int(shape0[2]) // BF16_MLA_HEAD_DIM)
                if out_groups > 0
                else int(shape0[1])
            )
        if q is None:
            a = self.inputs
            q = a["q"]
            if swa_indices is None:
                swa_indices = a["swa_indices"]
            if swa_lengths is None:
                swa_lengths = a["swa_lengths"]
            if indexed_indices is None:
                indexed_indices = a["indexed_indices"]
            if indexed_lengths is None:
                indexed_lengths = a["indexed_lengths"]
            if page_table is None:
                page_table = a["indexed_page_table"]
            out = self.output
        else:
            if (
                q.ndim != 3
                or int(q.shape[1]) != expected_heads
                or int(q.shape[2]) != BF16_MLA_HEAD_DIM
                or q.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"BF16 MLA query must be bfloat16 [rows, {expected_heads}, {BF16_MLA_HEAD_DIM}], "
                    f"got {tuple(q.shape)} {q.dtype}"
                )
            shape, stride, dtype = self.output_layout
            rows_q = int(q.shape[0])
            if out_groups > 0 and int(shape[1]) != rows_q:
                out = torch.empty((out_groups, rows_q, shape[2]), dtype=dtype, device=q.device)
            elif out_groups == 0 and int(shape[0]) != rows_q:
                out = torch.empty((rows_q, shape[1], shape[2]), dtype=dtype, device=q.device)
            else:
                out = torch.empty_strided(shape, stride, dtype=dtype, device=q.device)

        rows, heads, _ = q.shape
        if heads != expected_heads or int(q.shape[2]) != BF16_MLA_HEAD_DIM or q.dtype != torch.bfloat16:
            raise ValueError(
                f"BF16 MLA query must be bfloat16 [rows, {expected_heads}, {BF16_MLA_HEAD_DIM}], "
                f"got {tuple(q.shape)} {q.dtype}"
            )
        _validate_out_non_overlapping(out, rows=rows, heads=heads, out_groups=out_groups)
        swa_cache = self.window if window is None else window
        swa_bf16 = _view_bf16_cache(swa_cache, page_size=self.window_page_size)
        if swa_indices is None or swa_indices.ndim != 2 or int(swa_indices.shape[0]) != rows:
            raise ValueError(
                f"BF16 MLA swa_indices must have shape [{rows}, W], got {None if swa_indices is None else tuple(swa_indices.shape)}"
            )
        if swa_lengths is None or swa_lengths.ndim != 1 or int(swa_lengths.shape[0]) != rows:
            raise ValueError(
                f"BF16 MLA swa_lengths must have shape [{rows}], got {None if swa_lengths is None else tuple(swa_lengths.shape)}"
            )
        has_indexed = bool(getattr(self, "has_indexed", getattr(self, "indexed", None) is not None))
        if has_indexed:
            if (
                indexed_indices is None
                or indexed_lengths is None
                or page_table is None
                or indexed_indices.ndim != 2
                or int(indexed_indices.shape[0]) != rows
                or indexed_lengths.ndim != 1
                or int(indexed_lengths.shape[0]) != rows
                or page_table.ndim != 2
            ):
                raise ValueError(
                    f"indexed BF16 MLA requires indexed_indices, indexed_lengths, and page_table matching rows={rows}"
                )
            if request_ids is not None:
                if request_ids.ndim != 1 or int(request_ids.shape[0]) != rows:
                    raise ValueError(
                        f"BF16 MLA request_ids must have shape [{rows}], got {tuple(request_ids.shape)}"
                    )
                pt_rows = int(page_table.shape[0])
                if rows == 0:
                    page_table = page_table[:0]
                elif pt_rows == 1:
                    page_table = page_table.expand(rows, -1)
                elif pt_rows <= 0:
                    raise ValueError("BF16 MLA page_table must have at least 1 row when request_ids is set")
                else:
                    req_idx = request_ids.to(torch.int64).clamp(0, pt_rows - 1)
                    page_table = page_table.index_select(0, req_idx)
            elif int(page_table.shape[0]) != rows:
                raise ValueError(
                    f"indexed BF16 MLA requires page_table rows={rows} (or request_ids), got {tuple(page_table.shape)}"
                )
        elif indexed_indices is not None or indexed_lengths is not None or page_table is not None:
            raise ValueError("SWA-only BF16 MLA does not accept indexed_indices/indexed_lengths/page_table")

        fuse_inv_rope = bool(self.fuse_inv_rope)
        if fuse_inv_rope:
            if not self.split_angles and cos_sin_cache.ndim == 3 and tuple(cos_sin_cache.shape) == (rows, 32, 2):
                angles_c = cos_sin_cache.reshape(rows, 64).to(torch.float32).contiguous()
            elif cos_sin_cache.ndim == 2 and tuple(cos_sin_cache.shape) == (rows, 64):
                angles_c = (
                    cos_sin_cache
                    if cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
                    else cos_sin_cache.to(torch.float32).contiguous()
                )
            else:
                expected_ang = f"({rows}, 64)" if self.split_angles else f"({rows}, 64) or ({rows}, 32, 2)"
                raise ValueError(
                    f"BF16 MLA cos_sin_cache must have shape {expected_ang}, got {tuple(cos_sin_cache.shape)}"
                )
        else:
            angles_c = None

        same_operand_device(
            q,
            swa_cache,
            swa_indices,
            swa_lengths,
            self.indexed if has_indexed else None,
            indexed_indices,
            indexed_lengths,
            page_table,
            request_ids,
            self.sink,
            angles_c,
            out,
            op_name="PreparedBF16CompressedMLA",
        )

        out_grouped = self.out_groups > 0
        if rows == 0:
            return out

        if q.device.type != "cuda":
            ref = bf16_compressed_sparse_mla_reference(
                q,
                swa_cache,
                swa_indices,
                swa_lengths,
                sm_scale=self.scale,
                attn_sink=self.sink,
                indexed_k_cache=self.indexed,
                indexed_indices=indexed_indices,
                indexed_lengths=indexed_lengths,
                page_table=page_table,
                swa_page_size=self.window_page_size,
                indexed_page_size=self.indexed_page_size,
                inv_rope_angles=angles_c if fuse_inv_rope else None,
                split_angles=self.split_angles,
                out_groups=self.out_groups,
            )
            out.copy_(ref)
            return out

        if q.stride(2) != 1:
            q = q.contiguous()
        swa_max_slots = swa_bf16.shape[0] * self.window_page_size
        if has_indexed:
            idx_bf16 = _view_bf16_cache(self.indexed, page_size=self.indexed_page_size)
            idx_num_pages = idx_bf16.shape[0]
            ii = indexed_indices
            il = indexed_lengths
            pt = page_table
            idx_width = int(indexed_indices.shape[1])
            pt_width = int(page_table.shape[1])
        else:
            idx_bf16 = swa_bf16
            idx_num_pages = swa_bf16.shape[0]
            ii = swa_indices
            il = swa_lengths
            pt = swa_indices
            idx_width = 1
            pt_width = 1

        has_sink = self.sink is not None
        sink_t = self.sink if has_sink else torch.empty((1,), dtype=torch.float32, device=q.device)
        angles_t = angles_c if fuse_inv_rope else sink_t
        block_h = 16
        if self.plan is not None or rows == self._prepared_rows:
            num_splits, use_split_d, block_n = self.num_splits, self.use_split_d, self.block_n
        else:
            num_splits, use_split_d, block_n = _select_mla_schedule(
                mode=self.mode, rows=rows, has_indexed=has_indexed
            )

        plan_handle = -1
        if self.plan is not None and self._mla_query is not None:
            runtime_q = BF16MLAQuery(
                num_splits=num_splits,
                swa_width=int(swa_indices.shape[1]),
                swa_page_size=self.window_page_size,
                has_indexed=has_indexed,
                idx_width=idx_width,
                idx_page_size=self.indexed_page_size,
                has_sink=has_sink,
                fuse_inv_rope=fuse_inv_rope,
                split_angles=self.split_angles,
                out_grouped=out_grouped,
                heads_per_group=self.heads_per_group,
                block_h=block_h,
                block_n=block_n,
                use_split_d=use_split_d if num_splits == 1 else False,
                evict_swa=(self.mode != "extend") if num_splits == 1 else False,
                use_pdl=bool(getattr(self, "use_pdl", False)) if num_splits > 1 else False,
                swa_indices_dtype=_dtype_name(swa_indices.dtype),
                swa_lengths_dtype=_dtype_name(swa_lengths.dtype),
                idx_indices_dtype=_dtype_name(ii.dtype),
                idx_lengths_dtype=_dtype_name(il.dtype),
                page_table_dtype=_dtype_name(pt.dtype),
                sink_dtype=_dtype_name(sink_t.dtype),
                angles_dtype=_dtype_name(angles_t.dtype),
            )
            if runtime_q == self._mla_query:
                plan_handle = self.plan.handle

        if num_splits == 1:
            _op_bf16_mla_prefill_fused(
                q,
                swa_bf16,
                swa_indices,
                swa_lengths,
                idx_bf16,
                ii,
                il,
                pt,
                sink_t,
                angles_t,
                out,
                swa_max_slots,
                idx_num_pages,
                pt_width,
                heads,
                self.scale_log2,
                int(swa_indices.shape[1]),
                self.window_page_size,
                has_indexed,
                idx_width,
                self.indexed_page_size,
                has_sink,
                fuse_inv_rope,
                self.split_angles,
                out_grouped,
                self.heads_per_group,
                block_h,
                block_n,
                use_split_d,
                self.mode != "extend",
                plan_handle,
            )
            return out

        use_pdl = bool(getattr(self, "use_pdl", False))
        partial_out = torch.empty((rows, num_splits, heads, BF16_MLA_HEAD_DIM), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((rows, num_splits, heads), dtype=torch.float32, device=q.device)
        # Single atomic custom_op guarantees Inductor cannot insert intervening kernels
        # between producer split (launch_pdl=False) and consumer merge (launch_pdl=use_pdl)
        # while keeping partial_out/partial_lse eligible for AllocationPool reuse.
        _op_bf16_mla_decode_split_merge(
            q,
            swa_bf16,
            swa_indices,
            swa_lengths,
            idx_bf16,
            ii,
            il,
            pt,
            sink_t,
            angles_t,
            partial_out,
            partial_lse,
            out,
            swa_max_slots,
            idx_num_pages,
            pt_width,
            heads,
            self.scale_log2,
            num_splits,
            int(swa_indices.shape[1]),
            self.window_page_size,
            has_indexed,
            idx_width,
            self.indexed_page_size,
            has_sink,
            fuse_inv_rope,
            self.split_angles,
            out_grouped,
            self.heads_per_group,
            block_h,
            block_n,
            use_pdl,
            plan_handle,
        )
        return out
