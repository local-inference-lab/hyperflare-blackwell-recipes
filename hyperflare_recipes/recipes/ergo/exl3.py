# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native Ergo ``ergoq-2`` EXL3 MUL1 checkpoint loading, lossless exponent decoding, and byte accounting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.exl3_mul1 import (
    EXL3_EXPERT_BITS,
    EXL3_MUL1_SENTINEL,
    EXL3_NATIVE_BITS,
    EXL3_SLOT_CHANNELS,
    _exl3_half_bits,
    _normalize_exl3_bits,
    is_exl3_quantization,
    validate_mul1_sentinel,
)
from hyperflare_recipes.components.weights import (
    prepare_experts_weights,
    prepare_trellis_linear_weight,
)
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "ERGO_EXL3_LAYOUTS",
    "EXACT_EXPONENTS_BLOCK",
    "ErgoExl3Bytes",
    "build_exact_exponents_tree",
    "decode_exact_exponents_cpu",
    "decode_exact_exponents_cuda",
    "estimate_ergo_exl3_bytes",
    "load_ergo_exl3_config_dict",
    "ergoq2_shard_names",
    "is_ergoq2_quantization",
    "load_ergo_exl3_embedding",
    "load_ergo_exl3_experts",
    "load_ergo_exl3_head",
    "load_ergo_exl3_kv_from_wqkv",
    "load_ergo_exl3_linear",
    "load_ergo_exl3_wqkv",
    "validate_ergoq2_quantization",
]

ERGO_EXL3_LAYOUTS = ("ergoq-2", "ergoq-w7-1")
EXACT_EXPONENTS_BLOCK = 256
_CUDA_DECODE_CHUNK_ROWS = 4096
_EXPERT_LOAD_BATCH = 64


def is_ergoq2_quantization(quant: object) -> bool:
    """Return True when ``quantization_config`` declares Ergo EXL3 MUL1 (``ergoq-2`` or ``ergoq-w7-1``)."""
    return is_exl3_quantization(quant) and str(quant.get("layout", "")).strip() in ERGO_EXL3_LAYOUTS


def _load_ergoq_w7_widths(
    quant: Mapping[str, Any],
    *,
    snapshot: Path | None,
    layers: int,
    num_dense: int,
    num_experts: int,
) -> dict[str, Any]:
    """Validate and load ``ergoq-w7-1`` widths from ``dense_bits_layer`` and ``widths_file``."""
    import numpy as np

    dense_widths = quant.get("dense_bits_layer")
    if not isinstance(dense_widths, list) or len(dense_widths) != layers:
        raise ValueError(f"Ergo ergoq-w7-1 requires dense_bits_layer of length {layers}")
    norm_dense: list[int | float] = []
    for idx, b in enumerate(dense_widths):
        try:
            norm_dense.append(_normalize_exl3_bits(b, allowed=EXL3_NATIVE_BITS))
        except ValueError as exc:
            raise ValueError(f"Ergo ergoq-w7-1 invalid dense_bits_layer[{idx}]={b!r}") from exc

    widths_file = quant.get("widths_file", "recipe_widths.npz")
    if (
        not isinstance(widths_file, str)
        or not widths_file
        or widths_file in (".", "..")
        or "/" in widths_file
        or "\\" in widths_file
        or Path(widths_file).name != widths_file
    ):
        raise ValueError(f"Ergo ergoq-w7-1 invalid widths_file: {widths_file!r}")
    if snapshot is None:
        raise ValueError(f"Ergo ergoq-w7-1 requires snapshot path to load {widths_file!r}")
    widths_path = Path(snapshot) / widths_file
    if not widths_path.is_file():
        raise ValueError(f"Ergo ergoq-w7-1 missing widths file: {widths_path}")

    moe_layers = layers - num_dense
    with np.load(widths_path, allow_pickle=False) as npz:
        for key in ("u", "d"):
            if key not in npz:
                raise ValueError(f"Ergo ergoq-w7-1 {widths_file} missing required key {key!r}")
        u_arr = npz["u"]
        d_arr = npz["d"]
        if u_arr.ndim != 2 or u_arr.shape != (moe_layers, num_experts) or not np.issubdtype(u_arr.dtype, np.integer):
            raise ValueError(
                f"Ergo ergoq-w7-1 {widths_file} key 'u' must be integer[{moe_layers}, {num_experts}], "
                f"got {u_arr.dtype}{tuple(u_arr.shape)}"
            )
        if d_arr.ndim != 2 or d_arr.shape != (moe_layers, num_experts) or not np.issubdtype(d_arr.dtype, np.integer):
            raise ValueError(
                f"Ergo ergoq-w7-1 {widths_file} key 'd' must be integer[{moe_layers}, {num_experts}], "
                f"got {d_arr.dtype}{tuple(d_arr.shape)}"
            )
        if "dense_bits_layer" in npz:
            file_dense = npz["dense_bits_layer"]
            if file_dense.ndim != 1 or not np.issubdtype(file_dense.dtype, np.integer):
                raise ValueError(
                    f"Ergo ergoq-w7-1 {widths_file} key 'dense_bits_layer' must be 1D integer array"
                )
            if file_dense.tolist() != list(norm_dense):
                raise ValueError(
                    f"Ergo ergoq-w7-1 {widths_file} dense_bits_layer does not match config.json"
                )
        u_rows = u_arr.tolist()
        d_rows = d_arr.tolist()

    expert_up: list[list[int | float] | None] = [None] * num_dense
    expert_down: list[list[int | float] | None] = [None] * num_dense
    for offset in range(moe_layers):
        layer_idx = num_dense + offset
        try:
            expert_up.append(
                [_normalize_exl3_bits(int(b), allowed=EXL3_EXPERT_BITS) for b in u_rows[offset]]
            )
        except ValueError as exc:
            raise ValueError(
                f"Ergo ergoq-w7-1 invalid bitrate in {widths_file} u[{offset}] (layer {layer_idx})"
            ) from exc
        try:
            expert_down.append(
                [_normalize_exl3_bits(int(b), allowed=EXL3_EXPERT_BITS) for b in d_rows[offset]]
            )
        except ValueError as exc:
            raise ValueError(
                f"Ergo ergoq-w7-1 invalid bitrate in {widths_file} d[{offset}] (layer {layer_idx})"
            ) from exc

    return {
        "dense": norm_dense,
        "expert_up": expert_up,
        "expert_down": expert_down,
        "head": 16,
    }


def validate_ergoq2_quantization(
    config: Mapping[str, Any], *, snapshot: Path | None = None
) -> dict[str, Any]:
    """Validate Ergo ``ergoq-2`` / ``ergoq-w7-1`` ``quantization_config`` metadata fail-closed and return normalized widths."""
    quant = config.get("quantization_config")
    if not is_exl3_quantization(quant):
        raise ValueError("Ergo EXL3 requires quantization_config with quant_method='exl3'")
    assert isinstance(quant, Mapping)
    if quant.get("codebook") != "mul1":
        raise ValueError(f"Ergo EXL3 requires codebook='mul1', got {quant.get('codebook')!r}")
    layout = quant.get("layout")
    if layout not in ERGO_EXL3_LAYOUTS:
        raise ValueError(
            f"Ergo EXL3 requires layout in {ERGO_EXL3_LAYOUTS!r}, got {layout!r}"
        )
    if quant.get("head_bits") != 16 or quant.get("head_format") != "bf16_exact":
        raise ValueError(
            f"Ergo {layout} requires head_bits=16 and head_format='bf16_exact', "
            f"got head_bits={quant.get('head_bits')!r}, head_format={quant.get('head_format')!r}"
        )
    if quant.get("top_layout") not in (None, "exact_exponents_v1"):
        raise ValueError(f"unsupported Ergo {layout} top_layout: {quant.get('top_layout')!r}")
    if quant.get("embedding") not in (None, "fp32_exact"):
        raise ValueError(f"unsupported Ergo {layout} embedding: {quant.get('embedding')!r}")

    layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    num_experts = int(config["num_experts"])

    if layout == "ergoq-w7-1":
        return _load_ergoq_w7_widths(
            quant,
            snapshot=snapshot,
            layers=layers,
            num_dense=num_dense,
            num_experts=num_experts,
        )

    widths = quant.get("widths")
    if not isinstance(widths, Mapping):
        raise ValueError("Ergo ergoq-2 requires a quantization_config.widths mapping")
    if widths.get("head") != 16:
        raise ValueError(f"Ergo ergoq-2 requires widths.head=16, got {widths.get('head')!r}")

    dense_widths = widths.get("dense")
    if not isinstance(dense_widths, list) or len(dense_widths) != layers:
        raise ValueError(f"Ergo ergoq-2 requires widths.dense of length {layers}")
    norm_dense: list[int | float] = []
    for idx, b in enumerate(dense_widths):
        try:
            norm_dense.append(_normalize_exl3_bits(b, allowed=EXL3_NATIVE_BITS))
        except ValueError as exc:
            raise ValueError(f"Ergo ergoq-2 invalid widths.dense[{idx}]={b!r}") from exc

    norm_experts: dict[str, list[list[int | float] | None]] = {}
    for side in ("expert_up", "expert_down"):
        raw_side = widths.get(side)
        if not isinstance(raw_side, list) or len(raw_side) != layers:
            raise ValueError(f"Ergo ergoq-2 requires widths.{side} of length {layers}")
        parsed_side: list[list[int | float] | None] = []
        for idx, entry in enumerate(raw_side):
            if idx < num_dense:
                if entry is not None:
                    raise ValueError(
                        f"Ergo ergoq-2 expects widths.{side}[{idx}]=None for dense layer {idx}"
                    )
                parsed_side.append(None)
                continue
            if not isinstance(entry, list) or len(entry) != num_experts:
                raise ValueError(
                    f"Ergo ergoq-2 requires widths.{side}[{idx}] of length {num_experts}"
                )
            try:
                parsed_side.append(
                    [_normalize_exl3_bits(b, allowed=EXL3_EXPERT_BITS) for b in entry]
                )
            except ValueError as exc:
                raise ValueError(
                    f"Ergo ergoq-2 invalid bitrate in widths.{side}[{idx}]"
                ) from exc
        norm_experts[side] = parsed_side

    return {
        "dense": norm_dense,
        "expert_up": norm_experts["expert_up"],
        "expert_down": norm_experts["expert_down"],
        "head": 16,
    }


def build_exact_exponents_tree(
    code: torch.Tensor, length: torch.Tensor
) -> tuple[list[int], list[int]]:
    """Build the 512-node LSB-first binary Huffman tree matching ``exponent.cpp``."""
    if code.dtype != torch.int64 or tuple(code.shape) != (256,) or not code.is_contiguous():
        raise ValueError(f"exact_exponents_v1 code must be contiguous int64[256], got {code.dtype} {tuple(code.shape)}")
    if length.dtype != torch.uint8 or tuple(length.shape) != (256,) or not length.is_contiguous():
        raise ValueError(f"exact_exponents_v1 length must be contiguous uint8[256], got {length.dtype} {tuple(length.shape)}")

    left = [0] * 512
    right = [0] * 512
    next_node = 1
    code_list = code.tolist()
    len_list = length.tolist()
    for value in range(256):
        bit_len = int(len_list[value])
        if bit_len > 55:
            raise ValueError(f"exact_exponents_v1 code length {bit_len} exceeds 55 for symbol {value}")
        if bit_len == 0:
            continue
        c = int(code_list[value]) & ((1 << 64) - 1)
        node = 0
        for j in range(bit_len):
            branch = (c >> j) & 1
            table = left if branch == 0 else right
            step = table[node]
            if j == bit_len - 1:
                if step != 0:
                    raise ValueError(f"exact_exponents_v1 duplicate/prefix collision at symbol {value}")
                table[node] = -1 - value
            else:
                if step == 0:
                    if next_node >= 512:
                        raise ValueError("exact_exponents_v1 Huffman tree exceeds 512 nodes")
                    step = next_node
                    next_node += 1
                    table[node] = step
                elif step < 0 or step >= 512:
                    raise ValueError(f"exact_exponents_v1 invalid internal node at symbol {value}")
                node = step
    return left, right


def _validate_exact_exponents_metadata(
    width: int,
    vocab: int,
    hidden: int,
    code: torch.Tensor,
    length: torch.Tensor,
    offset: torch.Tensor,
    *,
    raw_shape: tuple[int, ...],
    raw_dtype: torch.dtype,
    stream_shape: tuple[int, ...],
    stream_dtype: torch.dtype,
) -> tuple[list[int], list[int], int]:
    if width not in (2, 4):
        raise ValueError(f"exact_exponents_v1 width must be 2 or 4, got {width}")
    if hidden <= 0 or hidden % EXACT_EXPONENTS_BLOCK != 0:
        raise ValueError(
            f"exact_exponents_v1 hidden must be a positive multiple of {EXACT_EXPONENTS_BLOCK}, got {hidden}"
        )
    row_blocks = hidden // EXACT_EXPONENTS_BLOCK
    total_blocks = vocab * row_blocks
    if offset.dtype != torch.int32 or tuple(offset.shape) != (total_blocks + 1,) or not offset.is_contiguous():
        raise ValueError(f"exact_exponents_v1 offset must be contiguous int32[{total_blocks + 1}]")
    if raw_dtype != torch.uint8 or tuple(raw_shape) != (vocab, hidden, width - 1):
        raise ValueError(f"exact_exponents_v1 raw must be uint8[{vocab}, {hidden}, {width - 1}]")
    if stream_dtype != torch.uint8 or len(stream_shape) != 1:
        raise ValueError("exact_exponents_v1 stream must be 1D uint8")
    end_off = int(offset[-1].item())
    if int(offset[0].item()) != 0 or end_off != int(stream_shape[0]):
        raise ValueError("exact_exponents_v1 offset endpoints do not match stream length")
    if bool((offset[1:] < offset[:-1]).any().item()):
        raise ValueError("exact_exponents_v1 offsets are not monotonically non-decreasing")
    left, right = build_exact_exponents_tree(code, length)
    return left, right, row_blocks


def _validate_exact_exponents_tensors(
    width: int,
    vocab: int,
    hidden: int,
    code: torch.Tensor,
    length: torch.Tensor,
    offset: torch.Tensor,
    raw: torch.Tensor,
    stream: torch.Tensor,
) -> tuple[list[int], list[int], int]:
    if raw.dtype != torch.uint8 or not raw.is_contiguous():
        raise ValueError(f"exact_exponents_v1 raw must be a contiguous uint8 tensor, got {raw.dtype} {tuple(raw.shape)}")
    if stream.dtype != torch.uint8 or not stream.is_contiguous():
        raise ValueError("exact_exponents_v1 stream must be contiguous 1D uint8")
    return _validate_exact_exponents_metadata(
        width,
        vocab,
        hidden,
        code,
        length,
        offset,
        raw_shape=tuple(raw.shape),
        raw_dtype=raw.dtype,
        stream_shape=tuple(stream.shape),
        stream_dtype=stream.dtype,
    )


def _exact_exponents_block_range(col_start: int, col_stop: int) -> tuple[int, int, int, int, int, int]:
    b0 = col_start // EXACT_EXPONENTS_BLOCK
    b1 = (col_stop + EXACT_EXPONENTS_BLOCK - 1) // EXACT_EXPONENTS_BLOCK
    row_blocks = b1 - b0
    col_off_in_block = col_start - b0 * EXACT_EXPONENTS_BLOCK
    raw_c0 = b0 * EXACT_EXPONENTS_BLOCK
    raw_c1 = b1 * EXACT_EXPONENTS_BLOCK
    return b0, b1, row_blocks, col_off_in_block, raw_c0, raw_c1


def _launch_exact_exponents_chunk(
    kernel,
    out_slice: torch.Tensor,
    tree_left: torch.Tensor,
    tree_right: torch.Tensor,
    off_chunk: torch.Tensor,
    raw_chunk: torch.Tensor,
    stream_chunk: torch.Tensor,
    bad_flag: torch.Tensor,
    *,
    num_blocks: int,
    row_blocks: int,
    full_row_blocks: int,
    b0: int,
    col_off_in_block: int,
    out_cols: int,
    width: int,
    block_p: int = 128,
) -> None:
    import triton

    grid = (triton.cdiv(num_blocks, block_p),)
    kernel[grid](
        out_slice,
        tree_left,
        tree_right,
        off_chunk,
        raw_chunk,
        stream_chunk,
        bad_flag,
        num_blocks,
        row_blocks,
        full_row_blocks,
        b0,
        col_off_in_block,
        out_cols,
        BYTES=width,
        BLOCK_P=block_p,
        num_warps=4,
    )


def decode_exact_exponents_cpu(
    width: int,
    code: torch.Tensor,
    length: torch.Tensor,
    offset: torch.Tensor,
    raw: torch.Tensor,
    stream: torch.Tensor,
    *,
    start_row: int = 0,
    stop_row: int | None = None,
    col_start: int = 0,
    col_stop: int | None = None,
) -> torch.Tensor:
    """Bit-exact CPU decoder for ``exact_exponents_v1`` matching ``exponent.cpp``."""
    vocab, hidden, _ = (int(x) for x in raw.shape)
    stop_row = vocab if stop_row is None else int(stop_row)
    col_stop = hidden if col_stop is None else int(col_stop)
    if not 0 <= start_row < stop_row <= vocab:
        raise ValueError(f"invalid row range [{start_row}, {stop_row}) for vocab {vocab}")
    if not 0 <= col_start < col_stop <= hidden:
        raise ValueError(f"invalid col range [{col_start}, {col_stop}) for hidden {hidden}")

    left, right, row_blocks = _validate_exact_exponents_tensors(
        width, vocab, hidden, code, length, offset, raw, stream
    )
    out_dtype = torch.float32 if width == 4 else torch.bfloat16
    out_cols = col_stop - col_start
    out_bytes = bytearray((stop_row - start_row) * out_cols * width)
    off_mv = offset.numpy()
    raw_bytes = raw.numpy().tobytes()
    stream_bytes = stream.numpy().tobytes()
    b0 = col_start // EXACT_EXPONENTS_BLOCK
    b1 = (col_stop + EXACT_EXPONENTS_BLOCK - 1) // EXACT_EXPONENTS_BLOCK
    raw_stride_elem = width - 1
    raw_row_stride = hidden * raw_stride_elem
    out_row_stride = out_cols * width

    for local_r, r in enumerate(range(start_row, stop_row)):
        row_raw_base = r * raw_row_stride
        row_out_base = local_r * out_row_stride
        row_blk_base = r * row_blocks
        for blk_in_row in range(b0, b1):
            blk = row_blk_base + blk_in_row
            bit = int(off_mv[blk]) * 8
            end = int(off_mv[blk + 1]) * 8
            col_base = blk_in_row * EXACT_EXPONENTS_BLOCK
            for j in range(EXACT_EXPONENTS_BLOCK):
                node = 0
                while True:
                    if bit >= end:
                        raise ValueError(f"exact_exponents_v1 stream underrun at block {blk}")
                    branch = (stream_bytes[bit >> 3] >> (bit & 7)) & 1
                    bit += 1
                    node = left[node] if branch == 0 else right[node]
                    if node == 0:
                        raise ValueError(f"exact_exponents_v1 invalid Huffman code at block {blk}")
                    if node < 0:
                        break
                e = -1 - node
                col = col_base + j
                if col_start <= col < col_stop:
                    rb = row_raw_base + col * raw_stride_elem
                    ob = row_out_base + (col - col_start) * width
                    if width == 4:
                        out_bytes[ob] = raw_bytes[rb]
                        out_bytes[ob + 1] = raw_bytes[rb + 1]
                        r2 = raw_bytes[rb + 2]
                        out_bytes[ob + 2] = (r2 & 0x7F) | ((e & 1) << 7)
                        out_bytes[ob + 3] = (r2 & 0x80) | (e >> 1)
                    else:
                        r0 = raw_bytes[rb]
                        out_bytes[ob] = (r0 & 0x7F) | ((e & 1) << 7)
                        out_bytes[ob + 1] = (r0 & 0x80) | (e >> 1)
            if bit > end or end - bit > 7:
                raise ValueError(f"exact_exponents_v1 trailing bit mismatch at block {blk}")

    return torch.frombuffer(out_bytes, dtype=torch.uint8).clone().view(out_dtype).view(
        stop_row - start_row, out_cols
    )


@cache
def _get_triton_decode_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_exact_exponents_kernel(
        out_ptr,
        tree_left_ptr,
        tree_right_ptr,
        offsets_ptr,
        raw_ptr,
        stream_ptr,
        bad_ptr,
        num_blocks,
        row_blocks,
        full_row_blocks,
        block_col_start,
        col_off_in_block,
        out_cols,
        BYTES: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        blk = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
        active = blk < num_blocks
        blk64 = blk.to(tl.int64)
        row = blk // row_blocks
        blk_in_row = blk - row * row_blocks
        full_blk = row * full_row_blocks + (block_col_start + blk_in_row)
        bit = tl.load(offsets_ptr + full_blk, mask=active, other=0).to(tl.int64) * 8
        end_bit = tl.load(offsets_ptr + full_blk + 1, mask=active, other=0).to(tl.int64) * 8
        raw_byte_off = blk64 * (256 * (BYTES - 1))
        out_base = row.to(tl.int64) * out_cols + blk_in_row.to(tl.int64) * 256 - col_off_in_block
        bad = tl.zeros((BLOCK_P,), dtype=tl.int32)
        for j in range(256):
            col = blk_in_row * 256 + j - col_off_in_block
            in_out = active & (col >= 0) & (col < out_cols)
            node = tl.zeros((BLOCK_P,), dtype=tl.int32)
            alive = active
            while tl.sum(alive.to(tl.int32)) > 0:
                underrun = alive & (bit >= end_bit)
                bad = bad | underrun.to(tl.int32)
                step_mask = alive & (bit < end_bit)
                byte_val = tl.load(stream_ptr + (bit >> 3), mask=step_mask, other=0).to(tl.int32)
                branch = (byte_val >> (bit & 7).to(tl.int32)) & 1
                nxt_l = tl.load(tree_left_ptr + node, mask=step_mask, other=-1)
                nxt_r = tl.load(tree_right_ptr + node, mask=step_mask, other=-1)
                nxt = tl.where(branch == 0, nxt_l, nxt_r)
                bad_code = step_mask & (nxt == 0)
                bad = bad | bad_code.to(tl.int32)
                node = tl.where(step_mask, tl.where(nxt == 0, -1, nxt), node)
                node = tl.where(underrun, -1, node)
                bit = tl.where(step_mask, bit + 1, bit)
                alive = step_mask & (node >= 0)
            e = (-1 - node).to(tl.uint32)
            rb = raw_byte_off + j * (BYTES - 1)
            if BYTES == 4:
                b0 = tl.load(raw_ptr + rb, mask=in_out, other=0).to(tl.uint32)
                b1 = tl.load(raw_ptr + rb + 1, mask=in_out, other=0).to(tl.uint32)
                b2 = tl.load(raw_ptr + rb + 2, mask=in_out, other=0).to(tl.uint32)
                o2 = (b2 & 0x7F) | ((e & 1) << 7)
                o3 = (b2 & 0x80) | (e >> 1)
                word = b0 | (b1 << 8) | (o2 << 16) | (o3 << 24)
                tl.store(out_ptr + out_base + j, word, mask=in_out)
            else:
                b0 = tl.load(raw_ptr + rb, mask=in_out, other=0).to(tl.uint32)
                o0 = (b0 & 0x7F) | ((e & 1) << 7)
                o1 = (b0 & 0x80) | (e >> 1)
                word = (o0 | (o1 << 8)).to(tl.uint16)
                tl.store(out_ptr + out_base + j, word, mask=in_out)
        tail_bad = active & ((bit > end_bit) | ((end_bit - bit) > 7))
        bad = bad | tail_bad.to(tl.int32)
        if tl.sum(bad) > 0:
            tl.store(bad_ptr, 1)

    return _decode_exact_exponents_kernel


def decode_exact_exponents_cuda(
    width: int,
    code: torch.Tensor,
    length: torch.Tensor,
    offset: torch.Tensor,
    raw: torch.Tensor,
    stream: torch.Tensor,
    out: torch.Tensor,
    *,
    start_row: int = 0,
    stop_row: int | None = None,
    col_start: int = 0,
    col_stop: int | None = None,
    chunk_rows: int = _CUDA_DECODE_CHUNK_ROWS,
) -> torch.Tensor:
    """Decode ``exact_exponents_v1`` into preallocated CUDA tensor ``out`` in row chunks."""
    vocab, hidden, _ = (int(x) for x in raw.shape)
    stop_row = vocab if stop_row is None else int(stop_row)
    col_stop = hidden if col_stop is None else int(col_stop)
    if not 0 <= start_row < stop_row <= vocab:
        raise ValueError(f"invalid row range [{start_row}, {stop_row}) for vocab {vocab}")
    if not 0 <= col_start < col_stop <= hidden:
        raise ValueError(f"invalid col range [{col_start}, {col_stop}) for hidden {hidden}")
    out_dtype = torch.float32 if width == 4 else torch.bfloat16
    out_rows = stop_row - start_row
    out_cols = col_stop - col_start
    if out.dtype != out_dtype or tuple(out.shape) != (out_rows, out_cols) or not out.is_cuda or not out.is_contiguous():
        raise ValueError(
            f"exact_exponents_v1 CUDA output must be contiguous {out_dtype}[{out_rows}, {out_cols}]"
        )

    left, right, full_row_blocks = _validate_exact_exponents_tensors(
        width, vocab, hidden, code, length, offset, raw, stream
    )
    device = out.device
    tree_left = torch.tensor(left, dtype=torch.int32, device=device)
    tree_right = torch.tensor(right, dtype=torch.int32, device=device)
    bad_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    out_words = out.view(torch.uint32 if width == 4 else torch.uint16)

    b0, _, row_blocks, col_off_in_block, raw_c0, raw_c1 = _exact_exponents_block_range(col_start, col_stop)
    kernel = _get_triton_decode_kernel()

    for r0 in range(start_row, stop_row, chunk_rows):
        r1 = min(r0 + chunk_rows, stop_row)
        num_blocks = (r1 - r0) * row_blocks
        raw_chunk = raw[r0:r1, raw_c0:raw_c1].contiguous().view(-1).to(device)
        off_slice = offset[r0 * full_row_blocks : r1 * full_row_blocks + 1]
        s_start = int(off_slice[0].item())
        s_end = int(off_slice[-1].item())
        off_chunk = (off_slice - s_start).contiguous().to(device)
        stream_chunk = stream[s_start:s_end].contiguous().to(device)
        _launch_exact_exponents_chunk(
            kernel,
            out_words[r0 - start_row : r1 - start_row],
            tree_left,
            tree_right,
            off_chunk,
            raw_chunk,
            stream_chunk,
            bad_flag,
            num_blocks=num_blocks,
            row_blocks=row_blocks,
            full_row_blocks=full_row_blocks,
            b0=b0,
            col_off_in_block=col_off_in_block,
            out_cols=out_cols,
            width=width,
        )
        del raw_chunk, off_chunk, stream_chunk

    if int(bad_flag.item()) != 0:
        raise ValueError("exact_exponents_v1 CUDA decoder detected a corrupt stream or codebook")
    return out


def _load_top_table(
    loader,
    name: str,
    device: torch.device,
    *,
    start_row: int,
    stop_row: int,
    col_start: int,
    col_stop: int,
    pad_rows: int | None = None,
) -> torch.Tensor:
    width = 4 if name == "embedding" else 2
    out_dtype = torch.float32 if width == 4 else torch.bfloat16
    vocab = int(loader.config.vocabulary)
    hidden = int(loader.config.hidden)
    if not 0 <= start_row <= stop_row <= vocab:
        raise ValueError(f"{name}: invalid row range [{start_row}, {stop_row}) for vocab {vocab}")
    if not 0 <= col_start < col_stop <= hidden:
        raise ValueError(f"{name}: invalid col range [{col_start}, {col_stop}) for hidden {hidden}")
    rows = stop_row - start_row
    cols = col_stop - col_start
    total_rows = rows if pad_rows is None else int(pad_rows)
    if total_rows < rows:
        raise ValueError(f"{name}: padded rows {total_rows} < active rows {rows}")
    if rows == 0:
        out = persistent_zeros((total_rows, cols), dtype=out_dtype, device=device)
        record_numeric_tensor(out)
        return out
    out = persistent_empty((total_rows, cols), dtype=out_dtype, device=device)
    if total_rows > rows:
        out[rows:].zero_()
    target = out[:rows]
    code, length, offset = (
        tensor.cpu()
        for tensor in loader.load_tensors(
            (f"{name}.code", f"{name}.length", f"{name}.offset"), temporary=True
        )
    )
    if device.type == "cuda":
        raw_src = loader._sources[f"{name}.raw"]
        stream_src = loader._sources[f"{name}.stream"]
        vocab, hidden = int(raw_src.shape[0]), int(raw_src.shape[1])
        if not 0 <= start_row <= stop_row <= vocab:
            raise ValueError(f"{name}: invalid row range [{start_row}, {stop_row}) for vocab {vocab}")
        if not 0 <= col_start < col_stop <= hidden:
            raise ValueError(f"{name}: invalid col range [{col_start}, {col_stop}) for hidden {hidden}")
        left, right, full_row_blocks = _validate_exact_exponents_metadata(
            width,
            vocab,
            hidden,
            code,
            length,
            offset,
            raw_shape=tuple(raw_src.shape),
            raw_dtype=raw_src.dtype,
            stream_shape=tuple(stream_src.shape),
            stream_dtype=stream_src.dtype,
        )
        tree_left = torch.tensor(left, dtype=torch.int32, device=device)
        tree_right = torch.tensor(right, dtype=torch.int32, device=device)
        bad_flag = torch.zeros((1,), dtype=torch.int32, device=device)
        out_words = target.view(torch.uint32 if width == 4 else torch.uint16)

        b0, _, row_blocks, col_off_in_block, raw_c0, raw_c1 = _exact_exponents_block_range(
            col_start, col_stop
        )
        kernel = _get_triton_decode_kernel()

        for r0 in range(start_row, stop_row, _CUDA_DECODE_CHUNK_ROWS):
            r1 = min(r0 + _CUDA_DECODE_CHUNK_ROWS, stop_row)
            num_blocks = (r1 - r0) * row_blocks
            off_slice = offset[r0 * full_row_blocks : r1 * full_row_blocks + 1]
            s_start = int(off_slice[0].item())
            s_end = int(off_slice[-1].item())
            raw_chunk, stream_chunk = loader.load_tensors(
                (f"{name}.raw", f"{name}.stream"),
                extents=(
                    (slice(r0, r1), slice(raw_c0, raw_c1), slice(None)),
                    (slice(s_start, s_end),),
                ),
                temporary=True,
            )
            raw_chunk = raw_chunk.reshape(-1)
            off_chunk = (off_slice - s_start).contiguous().to(device)
            _launch_exact_exponents_chunk(
                kernel,
                out_words[r0 - start_row : r1 - start_row],
                tree_left,
                tree_right,
                off_chunk,
                raw_chunk,
                stream_chunk,
                bad_flag,
                num_blocks=num_blocks,
                row_blocks=row_blocks,
                full_row_blocks=full_row_blocks,
                b0=b0,
                col_off_in_block=col_off_in_block,
                out_cols=cols,
                width=width,
            )
            del raw_chunk, off_chunk, stream_chunk

        if int(bad_flag.item()) != 0:
            raise ValueError("exact_exponents_v1 CUDA decoder detected a corrupt stream or codebook")
    else:
        raw, stream = loader.load_tensors(
            (f"{name}.raw", f"{name}.stream"), temporary=True
        )
        decoded = decode_exact_exponents_cpu(
            width,
            code,
            length,
            offset,
            raw.cpu(),
            stream.cpu(),
            start_row=start_row,
            stop_row=stop_row,
            col_start=col_start,
            col_stop=col_stop,
        )
        target.copy_(decoded)
    record_numeric_tensor(out)
    return out


def load_ergo_exl3_embedding(loader, device: torch.device, *, h0: int, h1: int) -> torch.Tensor:
    """Load col-sharded FP32 Ergo embedding from ``exact_exponents_v1`` or pre-expanded fallback."""
    if "embedding.raw" in loader._sources:
        return _load_top_table(
            loader,
            "embedding",
            device,
            start_row=0,
            stop_row=loader.config.vocabulary,
            col_start=h0,
            col_stop=h1,
        )
    embedding = loader.load_tensor("tok_embeddings.weight", extent=(slice(None), slice(h0, h1)))
    if embedding.dtype != torch.float32:
        raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {embedding.dtype}")
    return embedding


def load_ergo_exl3_head(loader, device: torch.device, *, v0: int, v1: int, width: int) -> torch.Tensor:
    """Load row-sharded BF16 Ergo LM head from ``exact_exponents_v1`` or pre-expanded fallback."""
    if width <= 0 or v0 < 0:
        raise ValueError(f"head: invalid padded geometry width={width}, v0={v0}")
    if v1 <= v0:
        head = persistent_zeros((width, loader.config.hidden), dtype=torch.bfloat16, device=device)
        record_numeric_tensor(head)
        return head
    if "head.raw" in loader._sources:
        return _load_top_table(
            loader,
            "head",
            device,
            start_row=v0,
            stop_row=v1,
            col_start=0,
            col_stop=loader.config.hidden,
            pad_rows=width,
        )
    from .weights import _load_bf16_head_rows

    return _load_bf16_head_rows(loader, device, v0=v0, v1=v1, width=width)


def _validate_exl3_matrix_meta(loader, prefix: str, *, bits: int | float, in_features: int, out_features: int) -> int:
    half_bits = _exl3_half_bits(bits, allowed=EXL3_NATIVE_BITS)
    tile_words = 8 * half_bits
    trellis_src = loader._sources[f"{prefix}.trellis"]
    suh_src = loader._sources[f"{prefix}.suh"]
    svh_src = loader._sources[f"{prefix}.svh"]
    expected_shape = (in_features // 16, out_features // 16, tile_words)
    if trellis_src.dtype != torch.int16 or tuple(trellis_src.shape) != expected_shape:
        raise ValueError(
            f"{prefix}.trellis: expected int16{expected_shape}, got {trellis_src.dtype}{tuple(trellis_src.shape)}"
        )
    if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != (in_features,):
        raise ValueError(f"{prefix}.suh: expected fp16({in_features},), got {suh_src.dtype}{tuple(suh_src.shape)}")
    if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != (out_features,):
        raise ValueError(f"{prefix}.svh: expected fp16({out_features},), got {svh_src.dtype}{tuple(svh_src.shape)}")
    return tile_words


def _load_wqkv_shared_inputs(
    loader,
    prefix: str,
    *,
    bits: int | float,
    hidden: int,
    total_n: int,
    validated_tile_words: int | None = None,
    suh: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor]:
    """Validate packed QKV trellis metadata once and load its shared ``suh``/sentinel."""
    if validated_tile_words is None:
        validated_tile_words = _validate_exl3_matrix_meta(
            loader, prefix, bits=bits, in_features=hidden, out_features=total_n
        )
    if suh is None:
        suh, mul1 = loader.load_tensors((f"{prefix}.suh", f"{prefix}.mul1"), temporary=(False, True))
        validate_mul1_sentinel(mul1, name=f"{prefix}.mul1")
    return validated_tile_words, suh


def load_ergo_exl3_wqkv(
    loader,
    prefix: str,
    *,
    bits: int | float,
    hidden: int,
    q_total: int,
    kv_total: int,
    q0: int,
    q1: int,
    k0: int,
    k1: int,
    dim: int,
    validated_tile_words: int | None = None,
    suh: torch.Tensor | None = None,
):
    """Load TP-sliced QKV EXL3 matrix natively with zero transpose or dequantization."""
    total_n = q_total + 2 * kv_total
    tile_words, suh = _load_wqkv_shared_inputs(
        loader,
        prefix,
        bits=bits,
        hidden=hidden,
        total_n=total_n,
        validated_tile_words=validated_tile_words,
        suh=suh,
    )
    local_q = (q1 - q0) * dim
    local_kv = (k1 - k0) * dim
    local_n = local_q + 2 * local_kv
    if local_q % 128 or local_kv % 128:
        raise ValueError(f"{prefix}: TP Q/K/V slices must align to 128 channels")

    trellis_src = loader._sources[f"{prefix}.trellis"]
    svh_src = loader._sources[f"{prefix}.svh"]
    trellis = persistent_empty((hidden // 16, local_n // 16, tile_words), dtype=torch.int16, device=loader.device)
    svh = persistent_empty((local_n,), dtype=torch.float16, device=loader.device)

    q_t0, q_t1 = (q0 * dim) // 16, (q1 * dim) // 16
    k_t0, k_t1 = (q_total + k0 * dim) // 16, (q_total + k1 * dim) // 16
    v_t0, v_t1 = (q_total + kv_total + k0 * dim) // 16, (q_total + kv_total + k1 * dim) // 16
    lq_t, lkv_t = local_q // 16, local_kv // 16

    loader._copy(trellis[:, :lq_t, :], trellis_src[:, q_t0:q_t1, :])
    loader._copy(trellis[:, lq_t : lq_t + lkv_t, :], trellis_src[:, k_t0:k_t1, :])
    loader._copy(trellis[:, lq_t + lkv_t :, :], trellis_src[:, v_t0:v_t1, :])
    loader._copy(svh[:local_q], svh_src[q0 * dim : q1 * dim])
    loader._copy(svh[local_q : local_q + local_kv], svh_src[q_total + k0 * dim : q_total + k1 * dim])
    loader._copy(svh[local_q + local_kv :], svh_src[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim])
    loader._session.flush()
    return prepare_trellis_linear_weight(trellis, suh, svh, codebook="mul1", params_dtype=torch.float16)


def load_ergo_exl3_kv_from_wqkv(
    loader,
    prefix: str,
    *,
    bits: int | float,
    hidden: int,
    q_total: int,
    kv_total: int,
    k0: int,
    k1: int,
    dim: int,
    validated_tile_words: int | None = None,
    suh: torch.Tensor | None = None,
):
    """Extract TP-sliced K+V rows from a packed EXL3 QKV matrix into a TrellisLinearWeight."""
    total_n = q_total + 2 * kv_total
    tile_words, suh = _load_wqkv_shared_inputs(
        loader,
        prefix,
        bits=bits,
        hidden=hidden,
        total_n=total_n,
        validated_tile_words=validated_tile_words,
        suh=suh,
    )
    local_kv = (k1 - k0) * dim
    local_n = 2 * local_kv
    if local_kv % 128:
        raise ValueError(f"{prefix}: TP K/V slice ({local_kv}) must align to 128 channels")

    trellis_src = loader._sources[f"{prefix}.trellis"]
    svh_src = loader._sources[f"{prefix}.svh"]
    trellis = persistent_empty((hidden // 16, local_n // 16, tile_words), dtype=torch.int16, device=loader.device)
    svh = persistent_empty((local_n,), dtype=torch.float16, device=loader.device)

    k_t0, k_t1 = (q_total + k0 * dim) // 16, (q_total + k1 * dim) // 16
    v_t0, v_t1 = (q_total + kv_total + k0 * dim) // 16, (q_total + kv_total + k1 * dim) // 16
    lkv_t = local_kv // 16

    loader._copy(trellis[:, :lkv_t, :], trellis_src[:, k_t0:k_t1, :])
    loader._copy(trellis[:, lkv_t:, :], trellis_src[:, v_t0:v_t1, :])
    loader._copy(svh[:local_kv], svh_src[q_total + k0 * dim : q_total + k1 * dim])
    loader._copy(svh[local_kv:], svh_src[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim])
    loader._session.flush()
    return prepare_trellis_linear_weight(trellis, suh, svh, codebook="mul1", params_dtype=torch.float16)


def load_ergo_exl3_linear(
    loader,
    prefix: str,
    *,
    bits: int | float,
    in_features: int,
    out_features: int,
    in_slice: tuple[int, int] | None = None,
    out_slice: tuple[int, int] | None = None,
):
    """Load an optionally TP-sliced dense EXL3 linear natively with zero transpose or dequantization."""
    _validate_exl3_matrix_meta(
        loader, prefix, bits=bits, in_features=in_features, out_features=out_features
    )
    k_extent = None
    n_extent = None
    if in_slice is not None:
        k0, k1 = in_slice
        if k0 % 128 or k1 % 128 or not 0 <= k0 < k1 <= in_features:
            raise ValueError(f"{prefix}: unaligned input slice ({k0}, {k1}) for K={in_features}")
        k_extent = (slice(k0, k1),)
    if out_slice is not None:
        n0, n1 = out_slice
        if n0 % 128 or n1 % 128 or not 0 <= n0 < n1 <= out_features:
            raise ValueError(f"{prefix}: unaligned output slice ({n0}, {n1}) for N={out_features}")
        n_extent = (slice(n0, n1),)
    trellis_extent = (
        None
        if k_extent is None and n_extent is None
        else (
            slice(None) if in_slice is None else slice(in_slice[0] // 16, in_slice[1] // 16),
            slice(None) if out_slice is None else slice(out_slice[0] // 16, out_slice[1] // 16),
            slice(None),
        )
    )
    suh, svh, trellis, mul1 = loader.load_tensors(
        (f"{prefix}.suh", f"{prefix}.svh", f"{prefix}.trellis", f"{prefix}.mul1"),
        extents=(k_extent, n_extent, trellis_extent, None),
        temporary=(False, False, False, True),
    )
    validate_mul1_sentinel(mul1, name=f"{prefix}.mul1")
    return prepare_trellis_linear_weight(trellis, suh, svh, codebook="mul1", params_dtype=torch.float16)


def load_ergo_exl3_experts(
    loader,
    layer: int,
    *,
    hidden: int,
    inter: int,
    num_experts: int,
    first: int,
    last: int,
    up_bits_list: list[int | float],
    down_bits_list: list[int | float],
):
    """Load routed Ergo ``ergoq-2`` EXL3 MUL1 experts natively into ``b12x`` ``TrellisWeights``."""
    from b12x.moe import fused_moe
    from b12x.moe._shared.trellis_codebooks import trellis_uniform_rate_byte
    from b12x.moe.fused_moe import (
        ActivationMode,
        ActivationSpec,
        MoEGeometry,
        ScaleFactors,
        TrellisConfig,
        TrellisExtent,
        TrellisSource,
        TrellisWeights,
    )

    if len(up_bits_list) != num_experts or len(down_bits_list) != num_experts:
        raise ValueError(f"layer {layer}: expert bitrate list length must equal {num_experts}")
    local_inter = last - first
    if first % EXL3_SLOT_CHANNELS or last % EXL3_SLOT_CHANNELS or local_inter % 128:
        raise ValueError(
            f"layer {layer}: local intermediate [{first}, {last}) must align to 128 channels"
        )
    if hidden % 128:
        raise ValueError(f"layer {layer}: hidden_size={hidden} must align to 128 channels")

    up_bits = [_normalize_exl3_bits(b, allowed=EXL3_EXPERT_BITS) for b in up_bits_list]
    down_bits = [_normalize_exl3_bits(b, allowed=EXL3_EXPERT_BITS) for b in down_bits_list]
    tier_bits = tuple(sorted(set(up_bits) | set(down_bits)))
    uniform = len(tier_bits) == 1

    slots = local_inter // EXL3_SLOT_CHANNELS
    h_tiles = hidden // 16
    i0_tile, i1_tile = first // 16, last // 16

    def _section_bytes(bits: int | float) -> int:
        return h_tiles * 32 * _exl3_half_bits(bits, allowed=EXL3_EXPERT_BITS)

    row_bytes = sum(
        _section_bytes(up_bits[e]) + _section_bytes(down_bits[e]) for e in range(num_experts)
    )
    codes = torch.empty((slots, row_bytes), dtype=torch.uint8, device="cpu")
    input_scales = torch.empty((num_experts, hidden), dtype=torch.float16, device=loader.device)
    inter_scales = torch.empty((num_experts, 2, local_inter), dtype=torch.float16, device=loader.device)
    output_scales = torch.empty((num_experts, hidden), dtype=torch.float16, device=loader.device)

    prefix = f"layers.{layer}.feed_forward"
    section_bytes: list[tuple[int, int]] = []
    for e in range(num_experts):
        ub = up_bits[e]
        db = down_bits[e]
        u_tile_w = 8 * _exl3_half_bits(ub, allowed=EXL3_EXPERT_BITS)
        d_tile_w = 8 * _exl3_half_bits(db, allowed=EXL3_EXPERT_BITS)
        u_name = f"{prefix}.up_proj.{e}"
        d_name = f"{prefix}.down_proj.{e}"
        u_src = loader._sources[f"{u_name}.trellis"]
        d_src = loader._sources[f"{d_name}.trellis"]
        if u_src.dtype != torch.int16 or tuple(u_src.shape) != (h_tiles, inter // 16, u_tile_w):
            raise ValueError(f"{u_name}.trellis: unexpected dtype/shape {u_src.dtype}{tuple(u_src.shape)}")
        if d_src.dtype != torch.int16 or tuple(d_src.shape) != (inter // 16, h_tiles, d_tile_w):
            raise ValueError(f"{d_name}.trellis: unexpected dtype/shape {d_src.dtype}{tuple(d_src.shape)}")
        u_suh_src = loader._sources[f"{u_name}.suh"]
        u_svh_src = loader._sources[f"{u_name}.svh"]
        d_suh_src = loader._sources[f"{d_name}.suh"]
        d_svh_src = loader._sources[f"{d_name}.svh"]
        if u_suh_src.dtype != torch.float16 or tuple(u_suh_src.shape) != (hidden,):
            raise ValueError(f"{u_name}.suh: expected fp16({hidden},)")
        if u_svh_src.dtype != torch.float16 or tuple(u_svh_src.shape) != (inter,):
            raise ValueError(f"{u_name}.svh: expected fp16({inter},)")
        if d_suh_src.dtype != torch.float16 or tuple(d_suh_src.shape) != (inter,):
            raise ValueError(f"{d_name}.suh: expected fp16({inter},)")
        if d_svh_src.dtype != torch.float16 or tuple(d_svh_src.shape) != (hidden,):
            raise ValueError(f"{d_name}.svh: expected fp16({hidden},)")
        section_bytes.append((_section_bytes(ub), _section_bytes(db)))

    cursor = 0
    for start_e in range(0, num_experts, _EXPERT_LOAD_BATCH):
        count = min(_EXPERT_LOAD_BATCH, num_experts - start_e)
        up_bufs: list[torch.Tensor] = []
        dn_bufs: list[torch.Tensor] = []
        mul1_dtype = loader._sources[f"{prefix}.up_proj.{start_e}.mul1"].dtype
        if mul1_dtype not in (torch.int32, torch.uint32, torch.int64):
            raise ValueError(
                f"{prefix}.up_proj.{start_e}.mul1: unsupported sentinel dtype {mul1_dtype}"
            )
        sent_buf = torch.empty((count, 2), dtype=mul1_dtype, device=loader.device)

        for off in range(count):
            e = start_e + off
            u_tile_w = 8 * _exl3_half_bits(up_bits[e], allowed=EXL3_EXPERT_BITS)
            d_tile_w = 8 * _exl3_half_bits(down_bits[e], allowed=EXL3_EXPERT_BITS)
            u_name = f"{prefix}.up_proj.{e}"
            d_name = f"{prefix}.down_proj.{e}"
            b_up = torch.empty((h_tiles, 2 * slots, u_tile_w), dtype=torch.int16, device=loader.device)
            b_dn = torch.empty((2 * slots, h_tiles, d_tile_w), dtype=torch.int16, device=loader.device)
            loader._copy(b_up, loader._sources[f"{u_name}.trellis"][:, i0_tile:i1_tile, :], numeric=False)
            loader._copy(b_dn, loader._sources[f"{d_name}.trellis"][i0_tile:i1_tile, :, :], numeric=False)
            mu_src = loader._sources[f"{u_name}.mul1"]
            md_src = loader._sources[f"{d_name}.mul1"]
            for s_name, s_src in ((f"{u_name}.mul1", mu_src), (f"{d_name}.mul1", md_src)):
                if s_src.dtype != mul1_dtype:
                    raise ValueError(f"{s_name}: expected sentinel dtype {mul1_dtype}, got {s_src.dtype}")
                if s_src.numel() != 1:
                    raise ValueError(f"{s_name}: expected scalar sentinel (numel==1), got shape {tuple(s_src.shape)}")
            loader._copy(sent_buf[off, 0:1].reshape(mu_src.shape), mu_src, numeric=False)
            loader._copy(sent_buf[off, 1:2].reshape(md_src.shape), md_src, numeric=False)
            loader._copy(input_scales[e], loader._sources[f"{u_name}.suh"], numeric=False)
            loader._copy(inter_scales[e, 0], loader._sources[f"{u_name}.svh"][first:last], numeric=False)
            loader._copy(inter_scales[e, 1], loader._sources[f"{d_name}.suh"][first:last], numeric=False)
            loader._copy(output_scales[e], loader._sources[f"{d_name}.svh"], numeric=False)
            up_bufs.append(b_up)
            dn_bufs.append(b_dn)
        loader._session.flush()

        sent_masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
        if not bool(torch.all(sent_masked == EXL3_MUL1_SENTINEL)):
            bad_pos = torch.nonzero(sent_masked != EXL3_MUL1_SENTINEL, as_tuple=False)[0]
            bad_off, bad_proj_idx = int(bad_pos[0].item()), int(bad_pos[1].item())
            bad_proj = ("up_proj", "down_proj")[bad_proj_idx]
            bad_val = int(sent_masked[bad_off, bad_proj_idx].item())
            raise ValueError(
                f"{prefix}.{bad_proj}.{start_e + bad_off}.mul1: expected EXL3 MUL1 "
                f"sentinel {EXL3_MUL1_SENTINEL:#010x}, got {bad_val:#010x}"
            )

        batch_bytes = sum(
            section_bytes[start_e + off][0] + section_bytes[start_e + off][1]
            for off in range(count)
        )
        slot_stage = torch.empty((slots, batch_bytes), dtype=torch.uint8, device=loader.device)
        batch_col = 0
        for off in range(count):
            e = start_e + off
            u_sec, d_sec = section_bytes[e]
            u_slot = (
                up_bufs[off]
                .reshape(h_tiles, slots, 2, -1)
                .permute(1, 2, 0, 3)
                .contiguous()
                .view(torch.uint8)
                .reshape(slots, u_sec)
            )
            d_slot = (
                dn_bufs[off]
                .reshape(slots, 2, h_tiles, -1)
                .contiguous()
                .view(torch.uint8)
                .reshape(slots, d_sec)
            )
            slot_stage[:, batch_col : batch_col + u_sec].copy_(u_slot)
            batch_col += u_sec
            slot_stage[:, batch_col : batch_col + d_sec].copy_(d_slot)
            batch_col += d_sec
        codes[:, cursor : cursor + batch_bytes].copy_(slot_stage)
        cursor += batch_bytes
        del up_bufs, dn_bufs, sent_buf, slot_stage

    assert cursor == row_bytes

    if uniform:
        rate = torch.tensor([trellis_uniform_rate_byte(tier_bits[0])], dtype=torch.uint8)
    else:
        rate = torch.tensor(
            [
                [trellis_uniform_rate_byte(up_bits[e]), trellis_uniform_rate_byte(down_bits[e])]
                for e in range(num_experts)
            ],
            dtype=torch.uint8,
        )

    cfg = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": "uniform" if uniform else "per_expert_projection"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    src = TrellisSource(
        config=cfg,
        uniform_bits=tier_bits[0] if uniform else None,
        tier_bits=None if uniform else tier_bits,
        extent=TrellisExtent(
            global_intermediate_size=inter,
            first_slot=first // EXL3_SLOT_CHANNELS,
            slot_count=slots,
        ),
    )
    wp = fused_moe.plan_weights(
        source=src,
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=local_inter,
        ),
    )
    prepared = prepare_experts_weights(
        plan=wp,
        weights=TrellisWeights(
            codes=codes,
            rate=rate,
            input_scales=ScaleFactors(vectors=input_scales),
            intermediate_scales=ScaleFactors(vectors=inter_scales),
            output_scales=ScaleFactors(vectors=output_scales),
        ),
        device=loader.device,
        allocate=persistent_empty,
    )
    return prepared


@dataclass(frozen=True)
class ErgoExl3Bytes:
    """Device weight estimate for an Ergo ``ergoq-2`` checkpoint."""

    routed_bytes: int
    dense_bytes: int
    embedding_bytes: int
    head_bytes: int
    native_bytes: int
    draft_bytes: int

    @property
    def device_bytes(self) -> int:
        return (
            self.routed_bytes
            + self.dense_bytes
            + self.embedding_bytes
            + self.head_bytes
            + self.native_bytes
            + self.draft_bytes
        )


def estimate_ergo_exl3_bytes(
    config: Mapping[str, Any], *, snapshot: Path | None = None, draft_bytes: int = 0
) -> ErgoExl3Bytes:
    """Estimate total GPU-resident weight bytes across all TP ranks for ``ergoq-2`` / ``ergoq-w7-1``."""
    widths = validate_ergoq2_quantization(config, snapshot=snapshot)
    layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    hidden = int(config["hidden_size"])
    vocab = int(config["vocab_size"])
    q_total = int(config["num_attention_heads"]) * int(config["head_dim"])
    kv_total = int(config["num_key_value_heads"]) * int(config["head_dim"])
    first_inter = int(config.get("first_dense_intermediate_size") or 0)
    moe_inter = int(config["moe_intermediate_size"])
    shared_inter = int(config["shared_intermediate_size"])
    num_experts = int(config["num_experts"])

    def _mat_bytes(k: int, n: int, bits: int | float) -> int:
        # [K/16, N/16, 16*b] int16 == K*N*b/8 bytes, plus FP16 suh/svh scales.
        hb = _exl3_half_bits(bits, allowed=EXL3_NATIVE_BITS)
        return (k * n * hb) // 16 + (k + n) * 2

    routed = 0
    dense = 0
    native = 0
    for i in range(layers):
        db = widths["dense"][i]
        dense += _mat_bytes(hidden, q_total + 2 * kv_total, db)
        dense += _mat_bytes(q_total, hidden, db)
        # Layer norms, QK norms, residual scales (4 norms + 2 branch/residual pairs).
        native += (8 * hidden + 2 * int(config["head_dim"])) * 4
        if i < num_dense:
            dense += _mat_bytes(hidden, first_inter, db)
            dense += _mat_bytes(first_inter, hidden, db)
        else:
            dense += _mat_bytes(hidden, shared_inter, db)
            dense += _mat_bytes(shared_inter, hidden, db)
            # Router BF16 + router_bias FP32 + shared_output_norm FP32 + expert_output_norm FP32.
            native += hidden * num_experts * 2 + (num_experts + hidden + num_experts * hidden) * 4
            for e in range(num_experts):
                routed += _mat_bytes(hidden, moe_inter, widths["expert_up"][i][e])
                routed += _mat_bytes(moe_inter, hidden, widths["expert_down"][i][e])

    embedding = vocab * hidden * 4
    head = vocab * hidden * 2
    native += hidden * 4  # final norm.weight
    return ErgoExl3Bytes(
        routed_bytes=routed,
        dense_bytes=dense,
        embedding_bytes=embedding,
        head_bytes=head,
        native_bytes=native,
        draft_bytes=int(draft_bytes),
    )


def load_ergo_exl3_config_dict(metadata: Path) -> dict[str, Any] | None:
    path = metadata / "config.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not is_ergoq2_quantization(raw.get("quantization_config")):
        return None
    return raw


def ergoq2_shard_names(snapshot: Path) -> tuple[str, ...] | None:
    """Return canonical unindexed safetensors shards for an Ergo EXL3 checkpoint directory."""
    raw = load_ergo_exl3_config_dict(snapshot)
    if raw is None:
        return None
    layers = raw.get("num_hidden_layers")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0 or layers > 4095:
        raise ValueError(
            f"Ergo EXL3 checkpoint requires integer num_hidden_layers in 1..4095, got {layers!r}"
        )
    return ("top.safetensors", *(f"layer-{idx:03d}.safetensors" for idx in range(layers)))
