# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for sentinel (-1) and out-of-bounds guards in recipe Triton kernels."""

from __future__ import annotations

import os

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on a CUDA device",
)


def _launch_triton(kernel, grid, args, device: str | torch.device):
    if torch.device(device).type == "cpu":
        InterpretedFunction(kernel.fn)[grid](*args)
    else:
        kernel[grid](*args, num_warps=4)


def _run_qwen38_draft_sentinel_case(device: str | torch.device, *, compiled: bool = False):
    from hyperflare_recipes.recipes.qwen38.draft_state import DraftMetadata

    dev = torch.device(device)
    rows, capacity, context = 4, 2, 128  # 2 pages per row (positions 0..127)
    tokens = rows * capacity
    # Row 0: valid slot 1, position 63 -> sentinel page -1; position 64 -> valid page 5.
    # Row 1: valid slot 0, position 128 -> OOB page index (128 // 64 == 2 >= PAGES=2).
    # Row 2: invalid sentinel slot -1 with active length 1 -> must invalidate slot & raw slot.
    # Row 3: valid slot 2, negative start -5 -> logical < 0 -> must invalidate slot.
    slots = torch.tensor([1, 0, -1, 2], dtype=torch.int32, device=dev)
    lengths = torch.tensor([2, 1, 1, 1], dtype=torch.int64, device=dev)
    starts = torch.tensor([63, 128, 0, -5], dtype=torch.int64, device=dev)
    token_ids = torch.arange(tokens, dtype=torch.int64, device=dev).reshape(rows, capacity)
    hidden = torch.ones((rows, capacity, 128), dtype=torch.bfloat16, device=dev)
    rope = torch.zeros((rows, capacity, 3), dtype=torch.int64, device=dev)
    tables = torch.tensor(
        [
            [3, 4],
            [-1, 5],
            [7, 8],
        ],
        dtype=torch.int32,
        device=dev,
    )

    def run_pack():
        meta = DraftMetadata(tokens=tokens, rows=rows, context=context, device=dev, residual_width=128)
        meta.set(slots, lengths, starts, token_ids, hidden, rope, tables, capacity=capacity)
        return meta

    meta = torch.compile(run_pack, fullgraph=True)() if compiled else run_pack()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # Active packed tokens:
    # 0: row 0 local 0 (logical=63, page=-1) -> -1 (must NOT emit -1*64 + 63 == -1 or -64..-1)
    # 1: row 0 local 1 (logical=64, page=5)  -> 5 * 64 + 0 == 320
    # 2: row 1 local 0 (logical=128, OOB col 2 >= 2) -> -1 (must NOT clamp to col 1)
    # 3: row 2 local 0 (slot=-1) -> -1 (must NOT clamp to slot 0)
    # 4: row 3 local 0 (logical=-5) -> -1 (must NOT clamp to col 0)
    # 5..7: inactive tail -> -1
    assert meta.qsa.slot_mapping.tolist() == [-1, 320, -1, -1, -1, -1, -1, -1]
    assert meta.qsa.raw_state_slot_ids.tolist() == [2, 1, -1, 3]
    assert meta.qsa.main_block_table[2].tolist() == [-1, -1]
    assert meta.qsa.compressed_block_table[2].tolist() == [-1, -1]

    # Also test offset=0 on sentinel page -1 to ensure -1*64 + 0 == -64 is NOT emitted.
    starts_zero = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=dev)
    meta2 = DraftMetadata(tokens=tokens, rows=rows, context=context, device=dev, residual_width=128)
    meta2.set(slots, lengths, starts_zero, token_ids, hidden, rope, tables, capacity=capacity)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    assert meta2.qsa.slot_mapping[0].item() == -1
    assert meta2.qsa.slot_mapping[1].item() == -1
    assert meta2.qsa.slot_mapping[2].item() == 3 * 64
    assert meta2.qsa.slot_mapping[3].item() == -1
    assert meta2.qsa.slot_mapping[4].item() == 7 * 64


def test_qwen38_draft_state_sentinel_and_oob_cpu():
    _run_qwen38_draft_sentinel_case("cpu")


@CUDA
@pytest.mark.parametrize("compiled", [False, True])
def test_qwen38_draft_state_sentinel_and_oob_cuda(compiled: bool):
    _run_qwen38_draft_sentinel_case("cuda", compiled=compiled)


def _run_qwen38_checkpoint_guards_case(device: str | torch.device):
    from hyperflare_recipes.recipes.qwen38 import state as state_mod

    dev = torch.device(device)
    page_bytes, row_bytes, offset, live_slots, table_width = 1024, 4096, 256, 4, 3
    cache = torch.full((4, page_bytes), 0x33, dtype=torch.uint8, device=dev)
    backing = torch.full((6, row_bytes), 0x77, dtype=torch.uint8, device=dev)
    tables = torch.full((live_slots, table_width), 1, dtype=torch.int32, device=dev)
    tables[2, 0] = -1  # sentinel page entry
    pointers = torch.tensor([[cache.data_ptr(), offset]], dtype=torch.int64, device=dev)

    # Snapshot cases that must ALL be ignored without OOB access or mutation:
    # 0: destination == 0 (reserved row)
    # 1: destination == -1 (negative sentinel)
    # 2: request == -1 (inactive slot sentinel -> negative Tables offset before fix)
    # 3: request == live_slots (OOB slot)
    # 4: endpoint == table_width * 64 + 5 (logical == table_width -> OOB column)
    # 5: sentinel page == -1 in Tables[2, 0]
    sources = torch.tensor([3, 3, 3, 3, 3, 3], dtype=torch.int64, device=dev)
    destinations = torch.tensor([0, -1, 5, 5, 5, 5], dtype=torch.int64, device=dev)
    operations = torch.zeros(6, dtype=torch.int32, device=dev)
    expected = torch.tensor([5, 5, 5, 5, table_width * 64 + 5, 5], dtype=torch.int64, device=dev)
    count = torch.tensor([6], dtype=torch.int32, device=dev)
    errors = torch.zeros(6, dtype=torch.int32, device=dev)
    requests = torch.tensor([0, 0, -1, live_slots, 0, 2], dtype=torch.int64, device=dev)
    raw_slots = torch.full((6,), -1, dtype=torch.int64, device=dev)

    args = (
        pointers, backing, tables, sources, destinations, operations, expected, count, errors,
        requests, raw_slots, row_bytes, page_bytes, table_width, -1, 1024, live_slots,
    )
    _launch_triton(state_mod._checkpoint_pages, (6, 1, 1), args, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    assert backing.eq(0x77).all()
    assert cache.eq(0x33).all()

    # Restore cases that must ALL be ignored without OOB access or mutation:
    # 0: source == 0 (reserved row)
    # 1: source == -1 (negative sentinel)
    # 2: request == -1 (inactive slot sentinel)
    # 3: request == live_slots (OOB slot)
    # 4: endpoint == table_width * 64 + 5 (OOB column)
    # 5: sentinel page == -1
    sources_r = torch.tensor([0, -1, 5, 5, 5, 5], dtype=torch.int64, device=dev)
    destinations_r = torch.tensor([2, 2, 2, 2, 2, 2], dtype=torch.int64, device=dev)
    raw_slots_r = torch.zeros(6, dtype=torch.int64, device=dev)
    args_r = (
        pointers, backing, tables, sources_r, destinations_r, operations, expected, count, errors,
        requests, raw_slots_r, row_bytes, page_bytes, table_width, -1, 1024, live_slots,
    )
    _launch_triton(state_mod._checkpoint_pages, (6, 1, 1), args_r, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    assert backing.eq(0x77).all()
    assert cache.eq(0x33).all()

    # Also verify _checkpoint_raw ignores request=-1, request=LIVE, and restore with source<=0.
    ring = 16
    raw_vals = torch.full((live_slots + 1, ring), 11, dtype=torch.int64, device=dev)
    raw_tags = torch.zeros((live_slots + 1, ring), dtype=torch.int64, device=dev)
    raw_ptrs = torch.tensor([[raw_vals.data_ptr(), offset, raw_tags.data_ptr()]], dtype=torch.int64, device=dev)
    raw_sources = torch.tensor([0, -1, 5, 5], dtype=torch.int64, device=dev)
    raw_dests = torch.tensor([2, 2, 2, 2], dtype=torch.int64, device=dev)
    raw_ops = torch.zeros(4, dtype=torch.int32, device=dev)
    raw_exp = torch.tensor([5, 5, 5, 5], dtype=torch.int64, device=dev)
    raw_cnt = torch.tensor([4], dtype=torch.int32, device=dev)
    raw_err = torch.zeros(4, dtype=torch.int32, device=dev)
    raw_reqs = torch.tensor([0, 0, -1, live_slots], dtype=torch.int64, device=dev)
    raw_rs = torch.zeros(4, dtype=torch.int64, device=dev)
    raw_args = (
        raw_ptrs, backing, raw_sources, raw_dests, raw_ops, raw_exp, raw_cnt, raw_err,
        raw_reqs, raw_rs, row_bytes, ring, ring, 1, False, 16, live_slots,
    )
    _launch_triton(state_mod._checkpoint_raw, (4, 1, 1), raw_args, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    assert raw_vals.eq(11).all()


def test_qwen38_checkpoint_pages_sentinel_and_oob_cpu():
    _run_qwen38_checkpoint_guards_case("cpu")


@CUDA
def test_qwen38_checkpoint_pages_sentinel_and_oob_cuda():
    _run_qwen38_checkpoint_guards_case("cuda")


def _run_nemotron_h_litetree_bounds_case(device: str | torch.device):
    from hyperflare_recipes.recipes.nemotron_h import litetree

    dev = torch.device(device)
    num_pages, page_tokens, bytes_per_tok, width, pt_cols = 3, 4, 8, 4, 2
    cache = torch.arange(num_pages * page_tokens * bytes_per_tok, dtype=torch.uint8, device=dev).view(
        num_pages, page_tokens, bytes_per_tok
    )
    initial = cache.clone()

    # Batch of 4 rows exercising every boundary guard:
    # row 0: count=99 (> W=4) with valid compaction node 2->1 and OOB node 20 -> clamps count to W, skips OOB col
    # row 1: sentinel page -1 and OOB page 99 -> skips both without fault or corruption
    # row 2: negative start -2 -> returns early without fault or corruption
    # row 3: negative tree_path node -1 -> skips without fault or corruption
    page_table = torch.tensor(
        [
            [0, 1],
            [-1, 99],
            [0, 1],
            [0, 1],
        ],
        dtype=torch.int32,
        device=dev,
    )
    starts = torch.tensor([0, 0, -2, 0], dtype=torch.int32, device=dev)
    counts = torch.tensor([99, 4, 4, 4], dtype=torch.int32, device=dev)
    tree_path = torch.tensor(
        [
            [0, 2, 20, 3],
            [0, 2, 5, 6],
            [0, 2, 3, 4],
            [0, -1, 2, 3],
        ],
        dtype=torch.int32,
        device=dev,
    )

    if dev.type == "cpu":
        args = (
            cache, page_table, starts, counts, tree_path,
            cache.stride(0), cache.stride(1), page_table.stride(0),
            bytes_per_tok, page_tokens, num_pages, pt_cols, width, 64,
        )
        _launch_triton(litetree._compact_paged_kv_bytes_kernel, (4, 1), args, dev)
    else:
        litetree.compact_paged_kv_layer(cache, page_table, starts, counts, tree_path, page_tokens=page_tokens)
        torch.cuda.synchronize(dev)

    # Only row 0 r=1 (node=2 -> slot 1) should have copied cache[0, 2] -> cache[0, 1].
    expected = initial.clone()
    expected[0, 1] = initial[0, 2]
    assert torch.equal(cache, expected)

    # Verify _commit_tree_convolution_kernel clamps count > W cleanly without OOB TreePath read.
    channels, columns, conv_w = 4, 6, 3
    backing = torch.arange(2 * channels * columns, dtype=torch.bfloat16, device=dev)
    offsets = torch.tensor([0], dtype=torch.int64, device=dev)
    rows = torch.tensor([1], dtype=torch.int64, device=dev)
    conv_counts = torch.tensor([99], dtype=torch.int32, device=dev)
    conv_path = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)
    _launch_triton(
        litetree._commit_tree_convolution_kernel,
        (1, 1, 1),
        (backing, offsets, rows, conv_counts, conv_path, channels * columns, channels, columns, conv_w, 16),
        dev,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def test_nemotron_h_litetree_bounds_cpu():
    _run_nemotron_h_litetree_bounds_case("cpu")


@CUDA
def test_nemotron_h_litetree_bounds_cuda():
    _run_nemotron_h_litetree_bounds_case("cuda")


def test_nemotron_h_compact_paged_kv_rejects_bad_page_table():
    from hyperflare_recipes.recipes.nemotron_h.litetree import compact_paged_kv_layer

    cache = torch.zeros((2, 4, 8), dtype=torch.uint8)
    bad_pt = torch.zeros((2, 4), dtype=torch.int32).transpose(0, 1)  # stride(1) != 1
    starts = torch.zeros(2, dtype=torch.int32)
    counts = torch.full((2,), 2, dtype=torch.int32)
    tree_path = torch.zeros((2, 3), dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous columns"):
        compact_paged_kv_layer(cache, bad_pt, starts, counts, tree_path, page_tokens=4)


def _run_glm53_draft_oob_case(device: str | torch.device, world: int):
    from hyperflare_recipes.recipes.glm53.dcp import ContextShards
    from hyperflare_recipes.recipes.glm53.mtp import DraftMetadata

    dev = torch.device(device)
    requests, capacity, blocks, table_rows = 4, 2, 2, 3
    shards = ContextShards.on(0, world, dev) if world > 1 else ContextShards()
    # Row 0: valid slot 0, starts = blocks * 256 * world - 1 -> local=0 in bounds, local=1 OOB column == blocks.
    # Row 1: valid slot 1, starts = 0 -> table[1, 0] == -1 (sentinel page).
    # Row 2: invalid sentinel slot -1 with active length 1 -> must NOT clamp to slot 0.
    # Row 3: OOB slot table_rows (3) with active length 1 -> must NOT clamp to slot 2.
    slots = torch.tensor([0, 1, -1, table_rows], dtype=torch.int64, device=dev)
    lengths = torch.tensor([2, 1, 1, 1], dtype=torch.int64, device=dev)
    last_in_bounds = blocks * 256 * world - 1
    starts = torch.tensor([last_in_bounds, 0, 0, 0], dtype=torch.int64, device=dev)
    tokens = torch.arange(requests * capacity, dtype=torch.int64, device=dev).reshape(requests, capacity)
    hidden = torch.ones((requests, capacity, 4096), dtype=torch.bfloat16, device=dev)
    tables = torch.tensor(
        [
            [10, 11],
            [-1, 12],
            [13, 14],
        ],
        dtype=torch.int32,
        device=dev,
    )
    state_rows = torch.tensor([[100], [200], [300]], dtype=torch.int64, device=dev)

    meta = DraftMetadata(requests * capacity, requests, blocks, dev, shards=shards)
    meta.set(slots, lengths, starts, tokens, hidden, tables, capacity=capacity, state_rows=state_rows)
    ref = DraftMetadata(requests * capacity, requests, blocks, dev, shards=shards)
    ref.set_reference(slots, lengths, starts, tokens, hidden, tables, capacity=capacity, state_rows=state_rows)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    assert torch.equal(meta.indexed.token_slots, ref.indexed.token_slots)
    assert torch.equal(meta.indexed.state_slots, ref.indexed.state_slots)
    assert torch.equal(meta.indexed.block_table, ref.indexed.block_table)

    # Packed row 1 is position blocks * 256 * world (column == blocks, OOB) -> MUST be -1, never clamped to page 11.
    assert meta.indexed.token_slots[1].item() == -1
    # Packed row 2 has sentinel page -1 -> MUST be -1.
    assert meta.indexed.token_slots[2].item() == -1
    # Packed rows 3 & 4 have invalid slots (-1 and table_rows) -> MUST be -1.
    assert meta.indexed.token_slots[3].item() == -1
    assert meta.indexed.token_slots[4].item() == -1
    assert meta.indexed.state_slots.tolist() == [100, 200, -1, -1]
    assert meta.indexed.block_table[2].tolist() == [-1, -1]
    assert meta.indexed.block_table[3].tolist() == [-1, -1]
    if world == 1:
        # Packed row 0 is position 511 -> page 11, offset 255.
        assert meta.indexed.token_slots[0].item() == 11 * 256 + 255
    else:
        # For world=2, rank=0 owns groups where (pos // 4) % 2 == 0; pos=1023 has (1023 // 4) % 2 == 1 -> -1.
        assert meta.indexed.token_slots[0].item() == -1


@pytest.mark.parametrize("world", [1, 2])
def test_glm53_draft_metadata_oob_columns_and_sentinel_slots_cpu(world: int):
    _run_glm53_draft_oob_case("cpu", world)


@CUDA
@pytest.mark.parametrize("world", [1, 2])
def test_glm53_draft_metadata_oob_columns_and_sentinel_slots_cuda(world: int):
    _run_glm53_draft_oob_case("cuda", world)
