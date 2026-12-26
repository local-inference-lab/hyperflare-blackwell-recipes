# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vectorized 16-byte host-table embedding gather for decode, verification, draft, and row-sharded prefill.

When ``embed_host`` parks the 1.23 GiB BF16 embedding table in device-visible mapped host memory,
``HostRowGather`` issues coalesced 16-byte loads per row through pure GPU Triton kernels (zero
runtime ABI extensions and zero host-to-device graph memcpy nodes) and reads the DSpark noise
token from a 10 KiB persistent GPU copy instead of serializing concurrent reads of the same host
row over PCIe.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .batched_embedding import gather_batched_rows

DEFAULT_HOST_EMBED_MAX_CTAS = 128
DEFAULT_HOST_EMBED_OVERLAP_MAX_CTAS = 48


def sharded_gather_grid_size(shard_tokens: int, *, max_ctas: int = DEFAULT_HOST_EMBED_MAX_CTAS) -> int:
    """Return the bounded persistent grid size for ``_gather_host_rows_sharded``."""
    total_rows = 2 * int(shard_tokens)
    cap = int(max_ctas)
    return total_rows if cap <= 0 else min(total_rows, cap)


def half_gather_grid_size(shard_tokens: int, *, max_ctas: int = DEFAULT_HOST_EMBED_MAX_CTAS) -> int:
    """Return the bounded persistent grid size for ``_gather_host_rows_half``."""
    rows = int(shard_tokens)
    cap = int(max_ctas)
    return rows if cap <= 0 else min(rows, cap)


@triton.jit
def _gather_host_rows(
    table,
    ids,
    count,
    noise_row,
    out,
    capacity,
    table_rows,
    noise_token,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    HAS_NOISE: tl.constexpr,
):
    row = tl.program_id(0)
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    active = row < live
    token = tl.load(ids + row).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), table_rows - 1)
    cols = tl.arange(0, BLOCK)
    inside = cols < WIDTH
    if HAS_NOISE:
        noise = token == noise_token
        real = token != noise_token
        values = tl.load(table + token * STRIDE + cols, mask=inside & active & real, other=0.0)
        copies = tl.load(noise_row + cols, mask=inside & active & noise, other=0.0)
        values = tl.where(noise, copies, values)
    else:
        values = tl.load(table + token * STRIDE + cols, mask=inside & active, other=0.0)
    tl.store(out + row.to(tl.int64) * WIDTH + cols, values, mask=inside)


@triton.jit
def _gather_host_rows_sharded(
    table,
    ids,
    count,
    offset_a,
    offset_b,
    out_a,
    out_b,
    capacity,
    table_rows,
    SHARD_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    STREAMS: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    """Bounded persistent 16-byte streaming (.cs) host embedding gather for one rank's (Half A, Half B) shard rows."""
    pid = tl.program_id(0)
    total_rows = 2 * SHARD_ROWS
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    off_a_val = tl.load(offset_a)
    off_b_val = tl.load(offset_b)
    for row_idx in range(pid, total_rows, GRID_SIZE):
        is_b = row_idx >= SHARD_ROWS
        local_row = tl.where(is_b, row_idx - SHARD_ROWS, row_idx)
        off = tl.where(is_b, off_b_val, off_a_val)
        global_row = off + local_row
        active = (global_row >= 0) & (global_row < live)
        safe_row = tl.minimum(tl.maximum(global_row, 0), capacity - 1)
        token = tl.load(ids + safe_row).to(tl.int64)
        token = tl.minimum(tl.maximum(token, 0), table_rows - 1)
        out_ptr = tl.where(is_b, out_b, out_a)
        row_out_base = local_row.to(tl.int64) * (STREAMS * WIDTH)
        src_base = token * STRIDE
        if WIDTH == 5 * BLOCK:
            c0 = tl.arange(0, BLOCK)
            c1 = BLOCK + c0
            c2 = 2 * BLOCK + c0
            c3 = 3 * BLOCK + c0
            c4 = 4 * BLOCK + c0
            m_load = (c0 < BLOCK) & active
            v0 = tl.load(table + src_base + c0, mask=m_load, other=0.0, eviction_policy="evict_first")
            v1 = tl.load(table + src_base + c1, mask=m_load, other=0.0, eviction_policy="evict_first")
            v2 = tl.load(table + src_base + c2, mask=m_load, other=0.0, eviction_policy="evict_first")
            v3 = tl.load(table + src_base + c3, mask=m_load, other=0.0, eviction_policy="evict_first")
            v4 = tl.load(table + src_base + c4, mask=m_load, other=0.0, eviction_policy="evict_first")
            for s in tl.static_range(STREAMS):
                s_base = row_out_base + s * WIDTH
                tl.store(out_ptr + s_base + c0, v0, eviction_policy="evict_first")
                tl.store(out_ptr + s_base + c1, v1, eviction_policy="evict_first")
                tl.store(out_ptr + s_base + c2, v2, eviction_policy="evict_first")
                tl.store(out_ptr + s_base + c3, v3, eviction_policy="evict_first")
                tl.store(out_ptr + s_base + c4, v4, eviction_policy="evict_first")
        else:
            for col0 in tl.static_range(0, WIDTH, BLOCK):
                cols = col0 + tl.arange(0, BLOCK)
                inside = cols < WIDTH
                values = tl.load(
                    table + src_base + cols,
                    mask=inside & active,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                for s in tl.static_range(STREAMS):
                    tl.store(
                        out_ptr + row_out_base + s * WIDTH + cols,
                        values,
                        mask=inside,
                        eviction_policy="evict_first",
                    )


@triton.jit
def _gather_host_rows_half(
    table,
    ids,
    count,
    offset,
    out,
    capacity,
    table_rows,
    SHARD_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    STREAMS: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    """Pipelined 16-byte streaming (.cs) host embedding gather for a single microbatch half."""
    pid = tl.program_id(0)
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    off_val = tl.load(offset)
    for local_row in range(pid, SHARD_ROWS, GRID_SIZE):
        global_row = off_val + local_row
        active = (global_row >= 0) & (global_row < live)
        safe_row = tl.minimum(tl.maximum(global_row, 0), capacity - 1)
        token = tl.load(ids + safe_row).to(tl.int64)
        token = tl.minimum(tl.maximum(token, 0), table_rows - 1)
        row_out_base = local_row.to(tl.int64) * (STREAMS * WIDTH)
        src_base = token * STRIDE
        if WIDTH == 5 * BLOCK:
            c0 = tl.arange(0, BLOCK)
            c1 = BLOCK + c0
            c2 = 2 * BLOCK + c0
            c3 = 3 * BLOCK + c0
            c4 = 4 * BLOCK + c0
            m_load = (c0 < BLOCK) & active
            v0 = tl.load(table + src_base + c0, mask=m_load, other=0.0, eviction_policy="evict_first")
            v1 = tl.load(table + src_base + c1, mask=m_load, other=0.0, eviction_policy="evict_first")
            v2 = tl.load(table + src_base + c2, mask=m_load, other=0.0, eviction_policy="evict_first")
            v3 = tl.load(table + src_base + c3, mask=m_load, other=0.0, eviction_policy="evict_first")
            v4 = tl.load(table + src_base + c4, mask=m_load, other=0.0, eviction_policy="evict_first")
            for s in tl.static_range(STREAMS):
                s_base = row_out_base + s * WIDTH
                tl.store(out + s_base + c0, v0, eviction_policy="evict_first")
                tl.store(out + s_base + c1, v1, eviction_policy="evict_first")
                tl.store(out + s_base + c2, v2, eviction_policy="evict_first")
                tl.store(out + s_base + c3, v3, eviction_policy="evict_first")
                tl.store(out + s_base + c4, v4, eviction_policy="evict_first")
        else:
            for col0 in tl.static_range(0, WIDTH, BLOCK):
                cols = col0 + tl.arange(0, BLOCK)
                inside = cols < WIDTH
                values = tl.load(
                    table + src_base + cols,
                    mask=inside & active,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                for s in tl.static_range(STREAMS):
                    tl.store(
                        out + row_out_base + s * WIDTH + cols,
                        values,
                        mask=inside,
                        eviction_policy="evict_first",
                    )


def device_noise_row(table: torch.Tensor, token: int) -> torch.Tensor:
    """Allocate a persistent device copy of ``table[token]`` (10 KiB at hidden=5120)."""
    row = persistent_copy(table[token : token + 1].contiguous())
    record_numeric_tensor(row)
    return row


class HostRowGather:
    """Gather ``table`` rows into a contiguous ``(rows, width)`` tensor inside a traced forward."""

    NUM_WARPS = 4

    def __init__(
        self,
        table: torch.Tensor,
        *,
        rows: int,
        noise_token: int | None = None,
        batch_loads: bool = False,
        max_ctas: int = DEFAULT_HOST_EMBED_MAX_CTAS,
        overlap_max_ctas: int = DEFAULT_HOST_EMBED_OVERLAP_MAX_CTAS,
    ):
        if type(batch_loads) is not bool:
            raise TypeError("batch_loads must be a boolean")
        if table.ndim != 2 or table.stride(1) != 1 or table.stride(0) < table.shape[1]:
            raise ValueError("host row gather needs a [table_rows, width] table with contiguous rows")
        if table.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("host row gather copies BF16 or FP32 rows")
        if type(rows) is not int or rows <= 0:
            raise ValueError("host row gather needs a positive row capacity")
        if noise_token is not None and not 0 <= noise_token < table.shape[0]:
            raise ValueError("noise token outside the embedding table")
        self.table = table
        self.rows = rows
        self.noise_token = noise_token
        self.batch_loads = batch_loads and table.dtype == torch.bfloat16 and table.shape[1] == 5120
        self.max_ctas = int(max_ctas)
        self.overlap_max_ctas = int(overlap_max_ctas)
        self.noise_row = None if noise_token is None else device_noise_row(table, int(noise_token))

    def run_into(self, ids: torch.Tensor, num_rows: torch.Tensor | None, out: torch.Tensor) -> torch.Tensor:
        """Run host row gather into a caller-allocated ``(rows, width)`` buffer (safe on a side stream)."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        table = self.table
        width = table.shape[1]
        if out.shape != (self.rows, width) or out.dtype != table.dtype or not out.is_contiguous():
            raise ValueError(f"host row gather output must be contiguous ({self.rows}, {width}) {table.dtype}")
        if out.is_cuda:
            noise = table if self.noise_row is None else self.noise_row
            count = ids if num_rows is None else num_rows
            kernel = gather_batched_rows if self.batch_loads else _gather_host_rows
            kernel[(self.rows,)](
                table,
                ids,
                count,
                noise,
                out,
                self.rows,
                table.shape[0],
                -1 if self.noise_token is None else self.noise_token,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=1024 if self.batch_loads else triton.next_power_of_2(width),
                HAS_COUNT=num_rows is not None,
                HAS_NOISE=self.noise_row is not None,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        tokens = ids.long().clamp(0, table.shape[0] - 1)
        out.zero_()
        values = table[tokens[:live]]
        if self.noise_row is not None:
            values = torch.where((tokens[:live] == self.noise_token)[:, None], self.noise_row, values)
        out[:live] = values
        return out

    def __call__(self, ids: torch.Tensor, num_rows: torch.Tensor | None = None) -> torch.Tensor:
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        table = self.table
        width = table.shape[1]
        out = torch.empty((self.rows, width), dtype=table.dtype, device=ids.device)
        if out.is_cuda:
            noise = table if self.noise_row is None else self.noise_row
            count = ids if num_rows is None else num_rows
            kernel = gather_batched_rows if self.batch_loads else _gather_host_rows
            torch.library.wrap_triton(kernel)[(self.rows,)](
                table,
                ids,
                count,
                noise,
                out,
                self.rows,
                table.shape[0],
                -1 if self.noise_token is None else self.noise_token,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=1024 if self.batch_loads else triton.next_power_of_2(width),
                HAS_COUNT=num_rows is not None,
                HAS_NOISE=self.noise_row is not None,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        tokens = ids.long().clamp(0, table.shape[0] - 1)
        out.zero_()
        values = table[tokens[:live]]
        if self.noise_row is not None:
            values = torch.where((tokens[:live] == self.noise_token)[:, None], self.noise_row, values)
        out[:live] = values
        return out

    def gather_sharded(
        self,
        ids: torch.Tensor,
        num_rows: torch.Tensor | None,
        offset_a: torch.Tensor,
        offset_b: torch.Tensor,
        shard_tokens: int,
        *,
        streams: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather only this rank's ``(Half A, Half B)`` shard rows directly over PCIe (16B vectorized)."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        if streams not in (1, 4):
            raise ValueError(f"sharded host row gather supports streams in (1, 4), got {streams}")
        table = self.table
        width = table.shape[1]
        out_shape = (shard_tokens, width) if streams == 1 else (shard_tokens, streams, width)
        out_a = torch.empty(out_shape, dtype=table.dtype, device=ids.device)
        out_b = torch.empty(out_shape, dtype=table.dtype, device=ids.device)
        if out_a.is_cuda:
            count = ids if num_rows is None else num_rows
            block = 1024 if width >= 1024 else triton.next_power_of_2(width)
            grid_size = sharded_gather_grid_size(shard_tokens, max_ctas=self.max_ctas)
            torch.library.wrap_triton(_gather_host_rows_sharded)[(grid_size,)](
                table,
                ids,
                count,
                offset_a,
                offset_b,
                out_a,
                out_b,
                self.rows,
                table.shape[0],
                SHARD_ROWS=shard_tokens,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=block,
                STREAMS=streams,
                HAS_COUNT=num_rows is not None,
                GRID_SIZE=grid_size,
                num_warps=self.NUM_WARPS,
            )
            return out_a, out_b
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        for off_t, out_t in ((offset_a, out_a), (offset_b, out_b)):
            off = int(off_t.reshape(-1)[0].item())
            rows_idx = torch.arange(off, off + shard_tokens, dtype=torch.int64, device=ids.device)
            active = (rows_idx >= 0) & (rows_idx < live)
            safe_idx = rows_idx.clamp(0, self.rows - 1)
            toks = ids[safe_idx].long().clamp(0, table.shape[0] - 1)
            vals = table[toks]
            vals = torch.where(active[:, None], vals, torch.zeros_like(vals))
            if streams == 1:
                out_t.copy_(vals)
            else:
                out_t.copy_(vals[:, None, :].expand(-1, streams, -1))
        return out_a, out_b

    def gather_half(
        self,
        ids: torch.Tensor,
        num_rows: torch.Tensor | None,
        offset: torch.Tensor,
        shard_tokens: int,
        *,
        streams: int = 1,
        max_ctas: int | None = None,
    ) -> torch.Tensor:
        """Gather a single microbatch half directly over PCIe with pipelined 16B loads."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        if streams not in (1, 4):
            raise ValueError(f"sharded host row gather supports streams in (1, 4), got {streams}")
        table = self.table
        width = table.shape[1]
        out_shape = (shard_tokens, width) if streams == 1 else (shard_tokens, streams, width)
        out = torch.empty(out_shape, dtype=table.dtype, device=ids.device)
        eff_ctas = self.max_ctas if max_ctas is None else int(max_ctas)
        if out.is_cuda:
            count = ids if num_rows is None else num_rows
            block = 1024 if width >= 1024 else triton.next_power_of_2(width)
            grid_size = half_gather_grid_size(shard_tokens, max_ctas=eff_ctas)
            torch.library.wrap_triton(_gather_host_rows_half)[(grid_size,)](
                table,
                ids,
                count,
                offset,
                out,
                self.rows,
                table.shape[0],
                SHARD_ROWS=shard_tokens,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=block,
                STREAMS=streams,
                HAS_COUNT=num_rows is not None,
                GRID_SIZE=grid_size,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        off = int(offset.reshape(-1)[0].item())
        rows_idx = torch.arange(off, off + shard_tokens, dtype=torch.int64, device=ids.device)
        active = (rows_idx >= 0) & (rows_idx < live)
        safe_idx = rows_idx.clamp(0, self.rows - 1)
        toks = ids[safe_idx].long().clamp(0, table.shape[0] - 1)
        vals = table[toks]
        vals = torch.where(active[:, None], vals, torch.zeros_like(vals))
        if streams == 1:
            out.copy_(vals)
        else:
            out.copy_(vals[:, None, :].expand(-1, streams, -1))
        return out

    def run_half_into(
        self,
        ids: torch.Tensor,
        num_rows: torch.Tensor | None,
        offset: torch.Tensor,
        out: torch.Tensor,
        *,
        streams: int = 1,
        max_ctas: int | None = None,
    ) -> torch.Tensor:
        """Run single-half host row gather into a caller-allocated buffer (safe on a side stream)."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        if streams not in (1, 4):
            raise ValueError(f"sharded host row gather supports streams in (1, 4), got {streams}")
        table = self.table
        width = table.shape[1]
        shard_tokens = int(out.shape[0])
        expected_shape = (shard_tokens, width) if streams == 1 else (shard_tokens, streams, width)
        if tuple(out.shape) != expected_shape or out.dtype != table.dtype or not out.is_contiguous():
            raise ValueError(f"host row gather output must be contiguous {expected_shape} {table.dtype}")
        eff_ctas = self.overlap_max_ctas if max_ctas is None else int(max_ctas)
        if out.is_cuda:
            count = ids if num_rows is None else num_rows
            block = 1024 if width >= 1024 else triton.next_power_of_2(width)
            grid_size = half_gather_grid_size(shard_tokens, max_ctas=eff_ctas)
            _gather_host_rows_half[(grid_size,)](
                table,
                ids,
                count,
                offset,
                out,
                self.rows,
                table.shape[0],
                SHARD_ROWS=shard_tokens,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=block,
                STREAMS=streams,
                HAS_COUNT=num_rows is not None,
                GRID_SIZE=grid_size,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        off = int(offset.reshape(-1)[0].item())
        rows_idx = torch.arange(off, off + shard_tokens, dtype=torch.int64, device=ids.device)
        active = (rows_idx >= 0) & (rows_idx < live)
        safe_idx = rows_idx.clamp(0, self.rows - 1)
        toks = ids[safe_idx].long().clamp(0, table.shape[0] - 1)
        vals = table[toks]
        vals = torch.where(active[:, None], vals, torch.zeros_like(vals))
        if streams == 1:
            out.copy_(vals)
        else:
            out.copy_(vals[:, None, :].expand(-1, streams, -1))
        return out
