"""Prepared paired circular KV staging into caller-owned FP8 or BF16 buffers."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.attention import paged_kv_write
from b12x.preparation import PreparedCall

from ignition.preparation.tuning import declare

from .native_operator import native_contract, native_plan


@dataclass(frozen=True)
class Query:
    heads: int
    dim: int
    capacity: int
    window: int
    history_dtype: str
    first_position: int
    zero_pad: bool = True
    output_dtype: str = "float8_e4m3fn"
    short_capacity: int | None = None


CONTRACT = native_contract(
    component_id="flare.window_stage", query_type=Query, tactics=lambda q: (0,), semantic_version=4
)


@triton.jit
def _load_history_u8(ptrs, mask, HIST_IS_FP8: tl.constexpr):
    if HIST_IS_FP8:
        # Canonicalize negative FP8 E4M3 NaN (0xFF) to positive NaN (0x7F) to match window_attention.stage_windows.
        raw = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.uint8, bitcast=True)
        return tl.where(raw == 255, 127, raw)
    return (
        tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        .to(tl.float32)
        .to(tl.float8e4nv)
        .to(tl.uint8, bitcast=True)
    )


@triton.jit
def mixed_window_tile(PromptRow, ROWS: tl.constexpr, LONG: tl.constexpr, SHORT: tl.constexpr):
    """Map the prompt-first grid to a request, a tile within it and a decode slot."""
    pid = tl.program_id(0)
    pr = tl.minimum(tl.maximum(tl.load(PromptRow), 0), ROWS - 1).to(tl.int32)
    rem = tl.maximum(pid - LONG, 0)
    slot = rem // SHORT
    decode_row = tl.where(slot < pr, slot, slot + 1)
    return tl.where(pid < LONG, pr, decode_row), tl.where(pid < LONG, pid, rem % SHORT), slot


@triton.jit
def _window_stage_kernel(
    HK, HV, Key, Value, OK, OV,
    Starts, States, Offsets, Lengths, Counts,
    HK_SR, HK_SP, HK_SH, HV_SR, HV_SP, HV_SH,
    K_ST, K_SH, V_ST, V_SH,
    OK_SR, OK_SP, OK_SH, OV_SR, OV_SP, OV_SH,
    HIST_ROWS, KEY_ROWS,
    CAPACITY: tl.constexpr, WINDOW: tl.constexpr, FIRST_POS: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, DIM_BLOCK: tl.constexpr,
    BLOCK_P: tl.constexpr, HIST_IS_FP8: tl.constexpr, ZERO_PAD: tl.constexpr,
    OUT_IS_FP8: tl.constexpr = True,
    PromptRow=None, ROWS: tl.constexpr = 1, SHORT_CAPACITY: tl.constexpr = 0,
):
    """Copy circular history and append candidates into linear FP8 or BF16 staged windows.

    Mixed batches pack the prompt tiles first, followed by one short region per decode
    request. Uniform batches fold the request into the head axis. Without zero padding,
    paged attention masks unwritten slots beyond each live length.
    """
    is_value = tl.program_id(2)
    if SHORT_CAPACITY:
        long_tiles: tl.constexpr = tl.cdiv(CAPACITY, BLOCK_P)
        short_tiles: tl.constexpr = tl.cdiv(SHORT_CAPACITY, BLOCK_P)
        row, tile_p, slot = mixed_window_tile(PromptRow, ROWS, long_tiles, short_tiles)
        is_prompt = tl.program_id(0) < long_tiles
        base_tok = tl.where(is_prompt, 0, CAPACITY + slot * SHORT_CAPACITY)
        row_cap = tl.where(is_prompt, CAPACITY, SHORT_CAPACITY)
        head = tl.program_id(1)
    else:
        tile_p = tl.program_id(0)
        row_head = tl.program_id(1)
        row = row_head // HEADS
        head = row_head % HEADS
        row_cap = CAPACITY
    p0 = tile_p * BLOCK_P

    length = tl.load(Lengths + row)
    start = tl.load(Starts + row).to(tl.int64)
    count = tl.load(Counts + row).to(tl.int64)
    first = tl.maximum(start - WINDOW, FIRST_POS)
    live_len = tl.where(length > 0, tl.minimum(tl.maximum(start + count - first, 0), row_cap), 0)

    if not ZERO_PAD:
        if p0 >= live_len:
            return

    ps = p0 + tl.arange(0, BLOCK_P)
    cols = tl.arange(0, DIM_BLOCK)
    p_in_cap = ps < row_cap
    col_valid = cols < DIM
    tile_mask = p_in_cap[:, None] & col_valid[None, :]

    head_i64 = head.to(tl.int64)
    if is_value == 0:
        hist_ptr, hist_sr, hist_sp, hist_sh = HK, HK_SR, HK_SP, HK_SH
        cand_ptr, cand_st, cand_sh = Key, K_ST, K_SH
        out_ptr, out_sr, out_sp, out_sh = OK, OK_SR, OK_SP, OK_SH
    else:
        hist_ptr, hist_sr, hist_sp, hist_sh = HV, HV_SR, HV_SP, HV_SH
        cand_ptr, cand_st, cand_sh = Value, V_ST, V_SH
        out_ptr, out_sr, out_sp, out_sh = OV, OV_SR, OV_SP, OV_SH

    if SHORT_CAPACITY:
        out_base = base_tok.to(tl.int64) * out_sp
    else:
        out_base = row.to(tl.int64) * out_sr
    out_ptrs = out_ptr + out_base + ps[:, None].to(tl.int64) * out_sp + head_i64 * out_sh + cols[None, :]

    if p0 >= live_len:
        zero_dtype = tl.float8e4nv if OUT_IS_FP8 else tl.bfloat16
        tl.store(
            out_ptrs,
            tl.zeros((BLOCK_P, DIM_BLOCK), dtype=zero_dtype),
            mask=tile_mask,
            eviction_policy="evict_first",
        )
        return

    state = tl.load(States + row).to(tl.int64)
    state = tl.where(state < 0, state + HIST_ROWS, state)
    state_valid = (state >= 0) & (state < HIST_ROWS)
    hist_len = tl.minimum(tl.maximum(start - first, 0), live_len)

    if p0 + BLOCK_P <= hist_len:
        # Pure history tile: copy history without candidate blending (direct FP8 byte copy when HIST_IS_FP8).
        ring0 = (first + p0) % WINDOW
        ring0 = tl.where(ring0 < 0, ring0 + WINDOW, ring0)
        if ring0 + BLOCK_P <= WINDOW:
            ring = ring0 + tl.arange(0, BLOCK_P).to(tl.int64)
        else:
            ring = (first + ps.to(tl.int64)) % WINDOW
            ring = tl.where(ring < 0, ring + WINDOW, ring)
        hist_ptrs = hist_ptr + state * hist_sr + ring[:, None] * hist_sp + head_i64 * hist_sh + cols[None, :]
        if OUT_IS_FP8:
            h_u8 = _load_history_u8(hist_ptrs, tile_mask & state_valid, HIST_IS_FP8)
            tl.store(out_ptrs, h_u8.to(tl.float8e4nv, bitcast=True), mask=tile_mask)
        else:
            h_bf16 = tl.load(
                hist_ptrs, mask=tile_mask & state_valid, other=0.0, eviction_policy="evict_first"
            ).to(tl.bfloat16)
            tl.store(out_ptrs, h_bf16, mask=tile_mask)
        return

    # Boundary tile mixing history suffix, newly projected BF16 candidates, and optional zero tail.
    abs_p = first + ps.to(tl.int64)
    is_live = p_in_cap & (ps < live_len)
    is_hist = is_live & (abs_p < start)
    is_cand = is_live & (abs_p >= start)

    ring = abs_p % WINDOW
    ring = tl.where(ring < 0, ring + WINDOW, ring)
    hist_ptrs = hist_ptr + state * hist_sr + ring[:, None] * hist_sp + head_i64 * hist_sh + cols[None, :]

    q_offset = tl.load(Offsets + row).to(tl.int64)
    cand_row = tl.minimum(tl.maximum(q_offset + abs_p - start, 0), KEY_ROWS - 1)
    cand_ptrs = cand_ptr + cand_row[:, None] * cand_st + head_i64 * cand_sh + cols[None, :]
    cand_mask = is_cand[:, None] & col_valid[None, :]
    store_mask = tile_mask if ZERO_PAD else (is_live[:, None] & col_valid[None, :])

    if OUT_IS_FP8:
        h_u8 = _load_history_u8(hist_ptrs, is_hist[:, None] & col_valid[None, :] & state_valid, HIST_IS_FP8)
        c_u8 = (
            tl.load(cand_ptrs, mask=cand_mask, other=0.0, eviction_policy="evict_first")
            .to(tl.float32)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
        )
        out_u8 = tl.where(is_hist[:, None], h_u8, tl.where(is_cand[:, None], c_u8, 0))
        tl.store(out_ptrs, out_u8.to(tl.float8e4nv, bitcast=True), mask=store_mask)
    else:
        h_bf16 = tl.load(
            hist_ptrs,
            mask=is_hist[:, None] & col_valid[None, :] & state_valid,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        c_bf16 = tl.load(cand_ptrs, mask=cand_mask, other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        out_bf16 = tl.where(
            is_hist[:, None],
            h_bf16,
            tl.where(is_cand[:, None], c_bf16, tl.zeros((BLOCK_P, DIM_BLOCK), dtype=tl.bfloat16)),
        )
        tl.store(out_ptrs, out_bf16, mask=store_mask)


def _stage_config(rows: int, heads: int, capacity: int, dim: int) -> tuple[int, int, int]:
    dim_block = max(16, triton.next_power_of_2(dim))
    if dim_block <= 128:
        if rows * heads >= 32 and capacity >= 64:
            return dim_block, 64, 8
        return dim_block, 32, 4
    return dim_block, max(8, 4096 // dim_block), 4


def _launch_window_stage(
    history_key, history_value, key, value, output_key, output_value,
    starts, states, offsets, lengths, counts, prompt_row,
    *, rows: int, capacity: int, short_capacity: int | None, window: int, first_position: int, zero_pad: bool,
    ok_strides: tuple[int, int, int], ov_strides: tuple[int, int, int],
) -> None:
    heads, dim = key.shape[1], key.shape[2]
    dim_block, block_p, num_warps = _stage_config(rows, heads, capacity, dim)
    ok_sr, ok_sp, ok_sh = ok_strides
    ov_sr, ov_sp, ov_sh = ov_strides
    tiles = triton.cdiv(capacity, block_p)
    if short_capacity is None:
        grid = (tiles, rows * heads, 2)
    else:
        grid = (tiles + (rows - 1) * triton.cdiv(short_capacity, block_p), heads, 2)
    torch.library.wrap_triton(_window_stage_kernel)[grid](
        history_key, history_value, key, value, output_key, output_value,
        starts, states, offsets, lengths, counts,
        history_key.stride(0), history_key.stride(1), history_key.stride(2),
        history_value.stride(0), history_value.stride(1), history_value.stride(2),
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        ok_sr, ok_sp, ok_sh, ov_sr, ov_sp, ov_sh,
        history_key.shape[0], key.shape[0],
        capacity, window, first_position, heads, dim, dim_block, block_p,
        history_key.dtype == torch.float8_e4m3fn, zero_pad, output_key.dtype == torch.float8_e4m3fn,
        prompt_row, rows if short_capacity is not None else 1, short_capacity or 0,
        num_warps=num_warps,
    )


def _row_spans(tensor):
    inner = tensor.element_size() * (1 + sum((n - 1) * s for n, s in zip(tensor.shape[1:], tensor.stride()[1:])))
    base, step = tensor.data_ptr(), tensor.stride(0) * tensor.element_size()
    return tuple((base + i * step, base + i * step + inner) for i in range(tensor.shape[0]))


def _overlap(left, right):
    a, b = sorted(_row_spans(left)), sorted(_row_spans(right))
    if a[-1][1] <= b[0][0] or b[-1][1] <= a[0][0]:
        return False
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i][0] < b[j][1] and b[j][0] < a[i][1]:
            return True
        if a[i][1] <= b[j][0]:
            i += 1
        else:
            j += 1
    return False


def _staging_prompt_row(metadata, device):
    row = getattr(metadata, "mixed_prompt_row", None)
    if (not isinstance(row, torch.Tensor) or row.ndim != 0 or row.dtype not in (torch.int32, torch.int64)
            or row.device != device):
        raise ValueError("mixed_prompt_row must be a scalar int32 or int64 tensor on the staging device")
    return row


_OPERAND_RANKS = (4, 4, 3, 3, 4, 4, 1, 1, 1, 1, 1)


class PreparedWindowStaging:
    """Gather paired history and candidates into staged FP8 or BF16 windows."""

    def __init__(self, history_key, history_value, key, value, output_key, output_value, metadata, *,
                 counts=None, first_position=0, zero_pad=True, short_capacity: int | None = None, session, name):
        _check_layout = paged_kv_write.check_layout

        m = metadata
        rows = m.starts.numel()
        if (rows <= 0 or key.ndim != 3 or key.shape[0] <= 0 or key.shape != value.shape
                or key.dtype != torch.bfloat16 or value.dtype != key.dtype
                or history_key.ndim != 4 or history_key.shape != history_value.shape
                or history_key.shape[0] <= 0 or history_key.shape[1] <= 0
                or history_key.shape[2:] != key.shape[1:] or min(key.shape[1:]) <= 0 or key.shape[-1] % 4
                or history_key.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
                or history_value.dtype != history_key.dtype or output_key.shape != output_value.shape
                or output_key.ndim != 4 or output_key.shape[2:] != key.shape[1:]
                or output_key.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
                or output_value.dtype != output_key.dtype
                or output_key.numel() == 0 or (rows if short_capacity is None else 1) * key.shape[1] > 65535
                or type(first_position) is not int or first_position < 0 or type(zero_pad) is not bool):
            raise ValueError("window staging requires matching positive BF16 candidates, BF16/FP8 history and output geometry, and non-negative first_position")
        pages, page_tokens = output_key.shape[:2]
        slots = pages * page_tokens
        self.page_shapes = tuple(output_key.shape), tuple(output_value.shape)
        self.short_capacity = short_capacity
        prompt_row = None
        if short_capacity is None:
            if slots % rows:
                raise ValueError("uniform staging requires equal capacity per row")
            capacity = slots // rows
            outputs = tuple(t.view(rows, capacity, *key.shape[1:]) for t in (output_key, output_value))
        else:
            prompt_row = _staging_prompt_row(m, key.device)
            long_tokens = history_key.shape[1] + min(key.shape[0], m.max_query_tokens)
            capacity = triton.cdiv(long_tokens, page_tokens) * page_tokens
            decode_width = getattr(m, "mixed_decode_width", None)
            if (type(short_capacity) is not int or not 0 < short_capacity <= capacity
                    or (decode_width is not None and short_capacity < history_key.shape[1] + min(key.shape[0], decode_width))
                    or short_capacity % page_tokens or slots != capacity + (rows - 1) * short_capacity):
                raise ValueError("mixed staging requires one prompt region and one short region per decode row")
            outputs = output_key, output_value
            if any(t.stride(0) != page_tokens * t.stride(1) for t in outputs):
                raise ValueError("mixed staging requires contiguous pages along the token axis")
        if key.device.type != "cuda":
            raise ValueError("window staging requires CUDA tensors")
        counts = m.lengths if counts is None else counts
        checked = (history_key, history_value, key, value, *outputs,
                   m.starts, m.state_rows, m.query_start_loc, m.lengths, counts)
        for index, (tensor, rank) in enumerate(zip(checked, _OPERAND_RANKS, strict=True)):
            _check_layout(f"window staging operand {index}", tensor, device=key.device, rank=rank, align=4)
        for tensor, dtype, size in ((m.starts, torch.int64, rows), (m.state_rows, torch.int64, rows),
                (m.query_start_loc, torch.int32, rows + 1), (m.lengths, torch.int32, rows), (counts, torch.int32, rows)):
            if tensor.dtype != dtype or tensor.numel() != size:
                raise ValueError("window staging metadata has incompatible dtype or row count")
        sources = (*checked[:4], *checked[6:])
        if prompt_row is not None:
            sources = (*sources, prompt_row.view(1))
        for output in outputs:
            if any(_overlap(output, source) for source in sources):
                raise ValueError("window staging output must not overlap inputs")
        if _overlap(*outputs):
            raise ValueError("window staging outputs must not overlap")
        self.rows = rows
        self.capacity = capacity
        self.window = history_key.shape[1]
        self.first_position = first_position
        self.zero_pad = zero_pad
        self.arguments = (history_key, history_value, key, value, output_key, output_value,
                          m.starts, m.state_rows, m.query_start_loc, m.lengths, counts, prompt_row)
        self.output_views = outputs
        self.output_strides = (tuple(outputs[0].stride()[:3]), tuple(outputs[1].stride()[:3]))
        self._functional = False
        self.plan = None
        if session is not None:
            # RecordedPreparationSession.tune() requires at least one declared request when staging is prepared standalone.
            q = Query(key.shape[1], key.shape[2], capacity, self.window,
                      str(history_key.dtype).removeprefix("torch."), first_position, zero_pad,
                      str(output_key.dtype).removeprefix("torch."), short_capacity)
            self.plan = native_plan(contract=CONTRACT, query=q, device=key.device,
                                    scratch_bytes=lambda t: 0, materialize=lambda t: None)
            declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(run=lambda: None)),))

    def functional(self, *, session):
        """Allocate staged cache windows inside the compiled forward."""
        del session
        if not self._functional:
            a = self.arguments
            output_key, output_value = self.output_views
            self._functional = True
            self.history_key, self.history_value = a[:2]
            self.key_shape, self.key_dtype = tuple(a[2].shape), a[2].dtype
            self.value_shape, self.value_dtype = tuple(a[3].shape), a[3].dtype
            self.output_dtype, self.output_value_dtype = output_key.dtype, output_value.dtype
            self.metadata_shapes = tuple(tuple(t.shape) for t in a[6:10])
            self.arguments = None
            self.output_views = None
        return self

    def __call__(self, key=None, value=None, counts=None, metadata=None):
        if not self._functional:
            _launch_window_stage(
                *self.arguments, rows=self.rows, capacity=self.capacity, short_capacity=self.short_capacity,
                window=self.window,
                first_position=self.first_position, zero_pad=self.zero_pad,
                ok_strides=self.output_strides[0], ov_strides=self.output_strides[1],
            )
            return self.output_views
        device = self.history_key.device
        if (key is None or value is None
                or tuple(key.shape) != self.key_shape or tuple(value.shape) != self.value_shape
                or key.dtype != self.key_dtype or value.dtype != self.value_dtype
                or key.device != device or value.device != device
                or key.stride(-1) != 1 or value.stride(-1) != 1
                or key.stride(0) < 0 or key.stride(1) < 0 or value.stride(0) < 0 or value.stride(1) < 0):
            raise ValueError("functional window staging requires CUDA BF16 candidates with prepared geometry and unit inner stride")
        if metadata is None:
            raise ValueError("functional window staging requires runtime metadata")
        starts, states, offsets, lengths = (metadata.starts, metadata.state_rows,
                                            metadata.query_start_loc, metadata.lengths)
        if tuple(tuple(t.shape) for t in (starts, states, offsets, lengths)) != self.metadata_shapes:
            raise ValueError("functional window staging metadata differs from prepared geometry")
        for tensor, dtype in ((starts, torch.int64), (states, torch.int64),
                              (offsets, torch.int32), (lengths, torch.int32)):
            if tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError("functional window staging metadata must be contiguous on the prepared device with matching dtype")
        selected_counts = lengths if counts is None else counts
        if (selected_counts.device != device or selected_counts.dtype != torch.int32
                or selected_counts.ndim != 1 or selected_counts.numel() != self.rows
                or not selected_counts.is_contiguous()):
            raise ValueError("functional window staging counts must be a contiguous 1D int32 tensor matching prepared row count")
        prompt_row = _staging_prompt_row(metadata, device) if self.short_capacity is not None else None
        output_key = torch.empty(self.page_shapes[0], dtype=self.output_dtype, device=device)
        output_value = torch.empty(self.page_shapes[1], dtype=self.output_value_dtype, device=device)
        heads, dim = key.shape[1], key.shape[2]
        contiguous_strides = (self.capacity * heads * dim, heads * dim, dim)
        _launch_window_stage(
            self.history_key, self.history_value, key, value, output_key, output_value,
            starts, states, offsets, lengths, selected_counts, prompt_row,
            rows=self.rows, capacity=self.capacity, short_capacity=self.short_capacity, window=self.window,
            first_position=self.first_position, zero_pad=self.zero_pad,
            ok_strides=contiguous_strides, ov_strides=contiguous_strides,
        )
        return output_key, output_value
