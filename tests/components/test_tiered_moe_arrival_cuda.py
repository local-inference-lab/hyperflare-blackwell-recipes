# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the directory and completion ABI seen by the single-pass projection."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_tiered_moe_offload_cuda as harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


def i32(data):
    return torch.tensor(data, device="cuda:0", dtype=torch.int32)


@pytest.mark.parametrize("device_words", [False, True])
def test_arrival_table(kernel_mod, device_words):
    # AsyncTransfer v1: 256-byte header, eight 64-byte commands, seven completions.
    control = torch.zeros(256 + 8 * 64 + 7 * 8, dtype=torch.uint8, device="cuda:0")
    control.view(torch.int32)[:4] = i32([1, int(device_words), 8, 7])
    completions = i32([0] * 7).long()
    meta = i32([1, 384, 0, 4] + [0] * 9).long()
    table = torch.empty((384, 8), dtype=torch.int64, device=control.device)
    w13, w2 = table.new_empty((384, 2)), table.new_empty((384,))
    start = 1 << 35
    offsets = start + i32([0, 1, 2, 3]).long() * 24576
    pool = offsets[-1:] + 24576
    unpack = i32([0, 0, 0, 1]).byte()

    def snapshot():
        kernel_mod.tiered_moe_arrivals(
            meta, control, completions, i32([4]), i32([383, 15, 2, 10]), i32([0, 1, 2, 3]),
            i32([-1, 2, 6, 0]), i32([0, 11, 12, 13]).long(), i32([0, 2, 3, 1]).byte(),
            unpack, offsets, i32([0] * 383 + [1]), i32([12288, 24576]).long(), pool,
            w13, w2, table, 0,
        )

    snapshot()
    kind = 2 if device_words else 3
    words = completions.data_ptr() if device_words else control.data_ptr() + 256 + 8 * 64
    worker = control.data_ptr() + 136
    assert table[383].tolist() == [1] + [0] * 7
    assert table[15].tolist() == [kind, words, 11, 2, 2, 0, 3, worker]
    assert table[2].tolist() == [kind, words, 12, 6, 3, 3, 7, worker]
    assert (table[:, 0] == -1).sum().item() == 381
    assert w13[10].tolist() == [0, 0] and w2[10].item() == 0
    for slot, e in enumerate((383, 15, 2)):
        base = start // 4 + slot * 6144
        span = 2048 if slot == 0 else 1024
        assert w13[e].tolist() == [base, base + span] and w2[e].item() == base + 2 * span

    pool.fill_(start)
    snapshot()
    assert torch.all(table[:, 0] == -1) and not w13.any() and not w2.any()
    meta.zero_()
    snapshot()
    assert torch.all(table[:, 0] == 1) and not w13.any() and not w2.any()


@pytest.mark.parametrize("rows", [9, 12, 16])
def test_wide_arrival_replay(kernel_mod, rows):
    n = rows * 6
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        control = torch.zeros(256 + 16 * 64 + 256 * 8, dtype=torch.uint8, device="cuda:0")
        control.view(torch.int32)[:4] = i32([1, 1, 16, 256])
        completions = i32([60] * 256).long()
        meta = i32([1, 384, 0, n] + [0] * 9).long()
        slots = i32(range(n))
        active = slots.clone()
        active[-1] = 383
        first = slots.clone()
        cookies = i32([61] * n).long()
        offsets = (1 << 35) + slots.long() * 24576
        table = meta.new_empty((384, 8))
        w13, w2 = meta.new_empty((384, 2)), meta.new_empty((384,))
        args = (meta, control, completions, i32([n]), active, slots, first, cookies, i32([1] * n).byte(),
                i32([0] * n).byte(), offsets, i32([0] * 384), i32([24576]).long(), offsets[-1:] + 24576,
                w13, w2, table, 0)
        kernel_mod.tiered_moe_arrivals(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            kernel_mod.tiered_moe_arrivals(*args)
        graph.replay()
        first.fill_(-1)
        cookies.zero_()
        slots.copy_(slots.flip(0))
        assert (table[:, 0] == 2).sum().item() == n
        assert table[383].tolist() == [2, completions.data_ptr(), 61, n - 1, 1, 0, 128, control.data_ptr() + 136]
        assert torch.equal(w13[active, 0], offsets // 4)
        assert torch.equal(w2[active], offsets // 4 + 4096)
        graph.replay()
        assert table[383].tolist() == [1] + [0] * 7
        assert torch.equal(w13[active, 1], offsets.flip(0) // 4 + 2048)
        assert torch.equal(w2[active], offsets.flip(0) // 4 + 4096)


def test_startup_backing(kernel_mod):
    meta = i32([1, 384, 0, 384, 384] + [0] * 8).long()
    ram = i32(list(range(384)))
    vram = i32([-1] * 384)
    unpack = i32([0] * 384).byte()
    fmt = i32([1] * 384).byte()

    def status(initial=0):
        out = i32([initial])
        kernel_mod.tiered_moe_check_backing(meta, vram, ram, unpack, fmt, out)
        return out.item()

    assert status() == 0
    fmt[383] = 0
    assert status() == 13 and status(5) == 5
    meta[12] = 1
    assert status() == 13
    vram.copy_(ram)
    assert status() == 0
    unpack[127] = 1
    assert status() == 13
