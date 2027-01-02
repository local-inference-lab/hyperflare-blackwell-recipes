# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton KV staging kernels for Ergo local sliding-window verify and DSpark paged tails."""

import contextlib

import torch
import triton
import triton.language as tl

from ._cuda_device import _has_cuda_device, unwrap_functional_tensor


_BLOCK_T = 4


def _launch_device_context(tensor: torch.Tensor):
    from torch._guards import detect_fake_mode
    from torch._subclasses.fake_tensor import is_fake
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    device = tensor.device
    if device.type != "cuda" or not _has_cuda_device(device.index):
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    inner = unwrap_functional_tensor(tensor)
    if (
        get_proxy_mode() is not None
        or detect_fake_mode((inner,)) is not None
        or is_fake(inner)
        or getattr(inner, "is_meta", False)
    ):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _check_kv_pair(k, v, device):
    if v.shape != k.shape or k.dtype != v.dtype:
        raise ValueError("K and V must have matching shapes and dtypes")
    if device.type != "cuda" or k.device != device or v.device != device:
        raise ValueError("K and V must share the same CUDA device")
    for tensor in (k, v):
        if (tensor.shape[-1] > 1 and tensor.stride(-1) != 1) or (
            tensor.shape[-2] > 1 and tensor.stride(-2) != tensor.shape[-1]
        ):
            raise ValueError("K and V must have contiguous head and head_dim dimensions")


def _check_index(tensor, device):
    if tensor.device != device or tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError("KV indices must be int32 or int64 on the KV device")


def _check_grid(x, y):
    if x > 65535 or y > 65535 or x * y >= 2**31:
        raise ValueError(f"Triton launch grid ({x}, {y}) exceeds the supported limits")


def _block_width(kv_width, block_t=1):
    if kv_width <= 0:
        raise ValueError("KV width must be positive")
    block_w = max(16, triton.next_power_of_2(kv_width))
    if block_t * block_w > 1_048_576:
        raise ValueError("Triton block exceeds 1048576 elements")
    return block_w


def _stage_sizes(history_k, cur_k, metadata):
    rows = metadata.starts.numel()
    if rows == 0 or history_k.ndim != 4 or cur_k.ndim != 3 or history_k.shape[1] == 0:
        raise ValueError("KV staging requires requests, 4-D history with a positive token extent and 3-D candidates")
    return rows, history_k.shape[1], cur_k.shape[1] * cur_k.shape[2]


def _stage_grid(history_k, history_v, cur_k, cur_v, metadata, rows, capacity, history_dtype):
    _check_kv_pair(history_k, history_v, cur_k.device)
    _check_kv_pair(cur_k, cur_v, cur_k.device)
    if not cur_k.is_floating_point():
        raise ValueError("KV candidates must have a floating-point dtype")
    if history_k.dtype != history_dtype or history_k.shape[2:] != cur_k.shape[1:]:
        raise ValueError(f"KV history must have dtype {history_dtype} and match the candidate head dimensions")
    for indices in (metadata.starts, metadata.lengths, metadata.query_start_loc):
        _check_index(indices, cur_k.device)
        if indices.ndim != 1 or indices.numel() < rows:
            raise ValueError("KV staging metadata must be vectors covering every request")
    grid = (rows, triton.cdiv(capacity, _BLOCK_T))
    _check_grid(*grid)
    return grid


@triton.jit
def _stage_local_kv_verify_kernel(
    hist_k_ptr,
    hist_v_ptr,
    hist_k_row_stride,
    hist_k_tok_stride,
    hist_v_row_stride,
    hist_v_tok_stride,
    cur_k_ptr,
    cur_v_ptr,
    cur_k_tok_stride,
    cur_v_tok_stride,
    state_rows_ptr,
    state_rows_stride,
    starts_ptr,
    starts_stride,
    lengths_ptr,
    lengths_stride,
    q_start_ptr,
    q_start_stride,
    out_k_ptr,
    out_v_ptr,
    max_cur_tokens,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    req = tl.program_id(0)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < CAPACITY
    state_row = tl.load(state_rows_ptr + req * state_rows_stride).to(tl.int64)
    start = tl.load(starts_ptr + req * starts_stride).to(tl.int64)
    length = tl.load(lengths_ptr + req * lengths_stride).to(tl.int64)
    q_start = tl.load(q_start_ptr + req * q_start_stride).to(tl.int64)

    t64 = t_off.to(tl.int64)
    first = tl.maximum(start - WINDOW, 0)
    pos = first + t64
    valid = t_mask & (length > 0) & (pos < start + length)
    from_hist = valid & (pos < start) & (state_row >= 0)
    cur_off = q_start + pos - start
    from_cur = valid & (pos >= start) & (cur_off >= 0) & (cur_off < max_cur_tokens)

    cols = tl.arange(0, BLOCK_W)[None, :]
    col_mask = cols < KV_WIDTH
    hist_mask = from_hist[:, None] & col_mask
    cur_mask = from_cur[:, None] & col_mask
    hist_slot = pos % WINDOW
    hk_idx = state_row * hist_k_row_stride + hist_slot[:, None] * hist_k_tok_stride + cols
    hv_idx = state_row * hist_v_row_stride + hist_slot[:, None] * hist_v_tok_stride + cols
    ck_idx = cur_off[:, None] * cur_k_tok_stride + cols
    cv_idx = cur_off[:, None] * cur_v_tok_stride + cols

    # Preserve all FP8 history bits. Only the candidate rows need conversion.
    hk = tl.load(hist_k_ptr.to(tl.pointer_type(tl.uint8)) + hk_idx, mask=hist_mask, other=0, eviction_policy="evict_first")
    hv = tl.load(hist_v_ptr.to(tl.pointer_type(tl.uint8)) + hv_idx, mask=hist_mask, other=0, eviction_policy="evict_first")
    ck = tl.load(cur_k_ptr + ck_idx, mask=cur_mask, other=0.0).to(tl.float32)
    cv = tl.load(cur_v_ptr + cv_idx, mask=cur_mask, other=0.0).to(tl.float32)
    ck_fp8 = tl.minimum(tl.maximum(ck, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    cv_fp8 = tl.minimum(tl.maximum(cv, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    out_idx = (req.to(tl.int64) * CAPACITY + t64[:, None]) * KV_WIDTH + cols
    out_mask = t_mask[:, None] & col_mask
    tl.store(out_k_ptr.to(tl.pointer_type(tl.uint8)) + out_idx, tl.where(from_hist[:, None], hk, ck_fp8), mask=out_mask)
    tl.store(out_v_ptr.to(tl.pointer_type(tl.uint8)) + out_idx, tl.where(from_hist[:, None], hv, cv_fp8), mask=out_mask)


def stage_local_kv_verify(
    history_k: torch.Tensor,
    history_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    metadata,
    out_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearize circular FP8 local KV prefixes and append BF16 verify candidates in one kernel."""
    rows, window, kv_width = _stage_sizes(history_k, cur_k, metadata)
    if (len(out_shape) != 4 or out_shape[2:] != cur_k.shape[1:]
            or any(type(size) is not int or size < 0 for size in out_shape)):
        raise ValueError("stage_local_kv_verify requires a 4-D output matching the candidate head dimensions")
    if (out_shape[0] * out_shape[1]) % rows:
        raise ValueError("stage_local_kv_verify output token count must be divisible by the request count")
    capacity = out_shape[0] * out_shape[1] // rows
    if capacity < window:
        raise ValueError(f"stage_local_kv_verify capacity ({capacity}) must be at least window ({window})")

    grid = _stage_grid(history_k, history_v, cur_k, cur_v, metadata, rows, capacity, torch.float8_e4m3fn)
    _check_index(metadata.state_rows, cur_k.device)
    if metadata.state_rows.shape != (rows,) or metadata.lengths.numel() != rows:
        raise ValueError("stage_local_kv_verify requires one state row and length per request")
    block_w = _block_width(kv_width, _BLOCK_T)
    out_k = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=cur_k.device)
    out_v = torch.empty_like(out_k)
    with _launch_device_context(cur_k):
        torch.library.wrap_triton(_stage_local_kv_verify_kernel)[grid](
            history_k, history_v,
            history_k.stride(0), history_k.stride(1), history_v.stride(0), history_v.stride(1),
            cur_k, cur_v, cur_k.stride(0), cur_v.stride(0),
            metadata.state_rows, metadata.state_rows.stride(0),
            metadata.starts, metadata.starts.stride(0),
            metadata.lengths, metadata.lengths.stride(0),
            metadata.query_start_loc, metadata.query_start_loc.stride(0),
            out_k, out_v, cur_k.shape[0],
            WINDOW=window, CAPACITY=capacity, KV_WIDTH=kv_width,
            BLOCK_T=_BLOCK_T, BLOCK_W=block_w, num_warps=4,
        )
    return out_k, out_v


@triton.jit
def _stage_paged_tail_bf16_kernel(
    hist_k_ptr,
    hist_v_ptr,
    hist_k_row_stride,
    hist_k_tok_stride,
    hist_v_row_stride,
    hist_v_tok_stride,
    cur_k_ptr,
    cur_v_ptr,
    cur_k_tok_stride,
    cur_v_tok_stride,
    page_table_ptr,
    pt_row_stride,
    pt_col_stride,
    starts_ptr,
    starts_stride,
    lengths_ptr,
    lengths_stride,
    q_start_ptr,
    q_start_stride,
    out_k_ptr,
    out_v_ptr,
    max_cur_tokens,
    PAGE_TOKENS: tl.constexpr,
    CAPACITY: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    req = tl.program_id(0)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < CAPACITY
    start = tl.load(starts_ptr + req * starts_stride).to(tl.int64)
    length = tl.load(lengths_ptr + req * lengths_stride).to(tl.int64)
    q_start = tl.load(q_start_ptr + req * q_start_stride).to(tl.int64)

    prefix = start % PAGE_TOKENS
    page_col = start // PAGE_TOKENS
    pt_idx = req.to(tl.int64) * pt_row_stride + page_col * pt_col_stride
    raw_page = tl.load(page_table_ptr + pt_idx, mask=(length > 0) & (prefix > 0), other=-1).to(tl.int64)

    t64 = t_off.to(tl.int64)
    valid = t_mask & (length > 0) & (t64 < prefix + length)
    from_hist = valid & (t64 < prefix) & (raw_page >= 0)
    cur_off = q_start + t64 - prefix
    from_cur = valid & (t64 >= prefix) & (cur_off >= 0) & (cur_off < max_cur_tokens)

    cols = tl.arange(0, BLOCK_W)[None, :]
    col_mask = cols < KV_WIDTH
    hist_mask = from_hist[:, None] & col_mask
    cur_mask = from_cur[:, None] & col_mask
    hk_idx = raw_page * hist_k_row_stride + t64[:, None] * hist_k_tok_stride + cols
    hv_idx = raw_page * hist_v_row_stride + t64[:, None] * hist_v_tok_stride + cols
    ck_idx = cur_off[:, None] * cur_k_tok_stride + cols
    cv_idx = cur_off[:, None] * cur_v_tok_stride + cols
    hk = tl.load(hist_k_ptr + hk_idx, mask=hist_mask, other=0.0, eviction_policy="evict_first")
    hv = tl.load(hist_v_ptr + hv_idx, mask=hist_mask, other=0.0, eviction_policy="evict_first")
    ck = tl.load(cur_k_ptr + ck_idx, mask=cur_mask, other=0.0).to(tl.bfloat16)
    cv = tl.load(cur_v_ptr + cv_idx, mask=cur_mask, other=0.0).to(tl.bfloat16)
    out_idx = (req.to(tl.int64) * CAPACITY + t64[:, None]) * KV_WIDTH + cols
    out_mask = t_mask[:, None] & col_mask
    tl.store(out_k_ptr + out_idx, tl.where(from_hist[:, None], hk, ck), mask=out_mask)
    tl.store(out_v_ptr + out_idx, tl.where(from_hist[:, None], hv, cv), mask=out_mask)


def stage_paged_tail_kv(
    history_k: torch.Tensor,
    history_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    metadata,
    pages: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the committed trailing partial page and draft block rows for both K and V in one kernel."""
    rows, page_tokens, kv_width = _stage_sizes(history_k, cur_k, metadata)
    if type(pages) is not int:
        raise ValueError("stage_paged_tail_kv pages must be an integer")
    capacity = pages * page_tokens
    if capacity < page_tokens:
        raise ValueError(f"stage_paged_tail_kv capacity ({capacity}) must be at least page_tokens ({page_tokens})")

    grid = _stage_grid(history_k, history_v, cur_k, cur_v, metadata, rows, capacity, torch.bfloat16)
    page_table = metadata.page_table
    _check_index(page_table, cur_k.device)
    if page_table.ndim != 2 or page_table.shape[0] < rows:
        raise ValueError("stage_paged_tail_kv requires a 2-D page table covering every request")
    block_w = _block_width(kv_width, _BLOCK_T)
    out_shape = (rows * pages, page_tokens, cur_k.shape[1], cur_k.shape[2])
    out_k = torch.empty(out_shape, dtype=torch.bfloat16, device=cur_k.device)
    out_v = torch.empty_like(out_k)
    with _launch_device_context(cur_k):
        torch.library.wrap_triton(_stage_paged_tail_bf16_kernel)[grid](
            history_k, history_v,
            history_k.stride(0), history_k.stride(1), history_v.stride(0), history_v.stride(1),
            cur_k, cur_v, cur_k.stride(0), cur_v.stride(0),
            page_table, page_table.stride(0), page_table.stride(1),
            metadata.starts, metadata.starts.stride(0),
            metadata.lengths, metadata.lengths.stride(0),
            metadata.query_start_loc, metadata.query_start_loc.stride(0),
            out_k, out_v, cur_k.shape[0],
            PAGE_TOKENS=page_tokens, CAPACITY=capacity, KV_WIDTH=kv_width,
            BLOCK_T=_BLOCK_T, BLOCK_W=block_w, num_warps=4,
        )
    return out_k, out_v


@triton.jit
def _commit_local_kv_batched_kernel(
    k_ptr,
    v_ptr,
    k_layer_stride,
    k_tok_stride,
    v_layer_stride,
    v_tok_stride,
    backing_ptr,
    backing_row_stride,
    slots_ptr,
    slots_stride,
    first_offset,
    layer_stride,
    value_offset,
    WINDOW: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    layer = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + tok * slots_stride).to(tl.int64)
    if slot < 0:
        return
    state_row = slot // WINDOW
    pos = slot % WINDOW
    cols = tl.arange(0, BLOCK_W)
    col_mask = cols < KV_WIDTH
    k_idx = layer * k_layer_stride + tok * k_tok_stride + cols
    v_idx = layer * v_layer_stride + tok * v_tok_stride + cols
    kv_k = tl.load(k_ptr + k_idx, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    kv_v = tl.load(v_ptr + v_idx, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    k_fp8 = tl.minimum(tl.maximum(kv_k, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    v_fp8 = tl.minimum(tl.maximum(kv_v, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    dst = state_row * backing_row_stride + first_offset + layer * layer_stride + pos * KV_WIDTH + cols
    tl.store(backing_ptr + dst, k_fp8, mask=col_mask, eviction_policy="evict_first")
    tl.store(backing_ptr + dst + value_offset, v_fp8, mask=col_mask, eviction_policy="evict_first")


def commit_local_kv_batched(
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    backing: torch.Tensor,
    slots: torch.Tensor,
    *,
    first_offset: int,
    row_bytes: int,
    layer_stride: int,
    value_offset: int,
    window: int,
) -> None:
    """Commit all local sliding-window verify K/V layers into continuation storage in one kernel launch."""
    if k_all.ndim != 4:
        raise ValueError("commit_local_kv_batched requires 4-D K and V tensors")
    _check_kv_pair(k_all, v_all, backing.device)
    if not k_all.is_floating_point():
        raise ValueError("commit_local_kv_batched requires floating-point K and V tensors")
    num_layers, num_tokens, heads, head_dim = k_all.shape
    kv_width = heads * head_dim
    _check_index(slots, backing.device)
    if slots.ndim != 1 or slots.shape[0] != num_tokens:
        raise ValueError("slots must contain one index per token")
    if backing.dtype != torch.uint8 or backing.ndim not in (1, 2) or backing.stride(-1) != 1:
        raise ValueError("backing must be a 1-D or 2-D uint8 tensor with unit byte stride")
    for size in (first_offset, row_bytes, layer_stride, value_offset, window):
        if type(size) is not int or not 0 <= size < 2**63:
            raise ValueError("KV byte geometry and window must be nonnegative int64 values")
    if row_bytes == 0 or window == 0:
        raise ValueError("row_bytes and window must be positive")
    if backing.ndim == 2:
        backing_row_stride = backing.stride(0)
        if backing.shape[1] < row_bytes or backing_row_stride < row_bytes:
            raise ValueError("backing row width and stride must cover row_bytes")
    else:
        backing_row_stride = row_bytes

    _check_grid(num_layers, num_tokens)
    block_w = _block_width(kv_width)
    # Nonnegative strides and offsets put the last value window at the high end of both spans.
    window_bytes = window * kv_width
    if num_layers > 0:
        if first_offset + (num_layers - 1) * layer_stride + value_offset + window_bytes > row_bytes:
            raise ValueError("K and V windows must fit within row_bytes")
        if value_offset < window_bytes or (num_layers > 1 and layer_stride < window_bytes):
            raise ValueError("K and V windows must not overlap")
        if num_layers > 1 and layer_stride < value_offset + window_bytes and value_offset < num_layers * layer_stride:
            starts = sorted(
                offset
                for layer in range(num_layers)
                for offset in (first_offset + layer * layer_stride, first_offset + layer * layer_stride + value_offset)
            )
            if any(b - a < window_bytes for a, b in zip(starts, starts[1:])):
                raise ValueError("K and V windows must not overlap")
    if num_layers == 0 or num_tokens == 0:
        return

    # Inductor must see the pool itself as the mutation target, not a flattened alias.
    with _launch_device_context(backing):
        torch.library.wrap_triton(_commit_local_kv_batched_kernel)[(num_layers, num_tokens)](
            k_all, v_all,
            k_all.stride(0), k_all.stride(1), v_all.stride(0), v_all.stride(1),
            backing, backing_row_stride,
            slots, slots.stride(0), first_offset, layer_stride, value_offset,
            WINDOW=window, KV_WIDTH=kv_width, BLOCK_W=block_w, num_warps=4,
        )
