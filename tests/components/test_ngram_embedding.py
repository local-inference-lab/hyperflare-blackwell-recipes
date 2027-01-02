# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""K=4 MUL1 n-gram table lookup parity and hash geometry, under the Triton CPU interpreter."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.ngram_embedding import (
    NGRAM_HEAD_DIM,
    NGRAM_HEADS,
    PreparedNgramTable,
    build_ngram_windows,
    lookup_rows,
)


def _mul1_codebook() -> torch.Tensor:
    states = torch.arange(65536, dtype=torch.int64)
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = ((prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)).float()
    h = 1024.0 + bsum
    k_inv = torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).item()
    k_bias = torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).item()
    return (h * k_inv + k_bias).to(torch.float16)


def _pack_rows(states: torch.Tensor, scales: torch.Tensor, k: int = 4) -> torch.Tensor:
    rows, dim = states.shape
    bits = (states.to(torch.int64) & ((1 << k) - 1)).unsqueeze(-1) >> torch.arange(k)
    bits = (bits & 1).reshape(rows, dim * k // 16, 16)
    words = (bits << torch.arange(16)).sum(-1)
    words = (words & 0xFFFF).to(torch.uint16).view(torch.int16)
    scale_words = scales.to(torch.float16).view(torch.int16).unsqueeze(1)
    return torch.cat((scale_words, words), dim=1).contiguous()


def _reference_rows(table: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    rows = table.shape[0]
    dim = 96
    scales = table[:, 0].contiguous().view(torch.float16).float()
    stream = table[:, 1:].contiguous().view(torch.uint16).to(torch.int64)
    states = torch.zeros((rows, dim), dtype=torch.int64)
    for m in range(16):
        i = torch.arange(dim)
        pos = (i - m // 4) % dim
        sb = pos * 4 + (m % 4)
        word = stream[:, sb // 16]
        bit = (word >> (sb % 16)) & 1
        states |= bit << m
    return codebook[states].float() * scales[:, None]


def _case():
    gen = torch.Generator().manual_seed(1)
    rows = 512
    states = torch.randint(0, 16, (rows, 96), generator=gen)
    state = torch.zeros((rows, 96), dtype=torch.int64)
    for j in range(4):
        state |= torch.roll(states, j, dims=1) << (j * 4)
    scales = (torch.rand(rows, generator=gen) * 0.1 + 0.01).to(torch.float16)
    table = _pack_rows(state, scales)
    bias = (torch.randn(16, 96, generator=gen) * 0.1).to(torch.float16)
    multipliers = torch.tensor([81853575799317, 39690085502883, 24229915018165], dtype=torch.int64)
    sizes = torch.tensor([10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
                          10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259], dtype=torch.int64)
    offsets = torch.tensor([0, 10312007, 20624028, 30936067, 41248136, 51560227, 61872348, 72184471,
                            82496618, 92808795, 103120982, 113433189, 123745402, 134057631, 144369872, 154682121], dtype=torch.int64)
    prepared = PreparedNgramTable(table, bias, multipliers, offsets, sizes, row_start=0, row_end=rows)
    ids = torch.tensor([5, 7, 9, 120002, 0], dtype=torch.int64)
    hashes = prepared.hashes(ids)
    # Reference hashes for bigram (heads 0-7) and trigram (heads 8-15) over shifted windows.
    for t, position in enumerate(range(len(ids))):
        a = ids[t].item()
        b = ids[t - 1].item() if t >= 1 else 120002
        c = ids[t - 2].item() if t >= 2 else 120002
        # The kernel (and the reference vLLM kernel) multiply in int64, so the
        # products wrap two's-complement for large ids (e.g. pad_id 120002 ->
        # 120002 * m0 exceeds int64 max). Mirror that wraparound here.
        i64 = torch.int64
        m2 = (torch.tensor(a, dtype=i64) * multipliers[0]) ^ (torch.tensor(b, dtype=i64) * multipliers[1])
        m3 = m2 ^ (torch.tensor(c, dtype=i64) * multipliers[2])
        for h in range(8):
            assert hashes[t, h].item() == int(m2 % sizes[h]) + offsets[h].item()
            assert hashes[t, 8 + h].item() == int(m3 % sizes[8 + h]) + offsets[8 + h].item()
    # Lookup with local rows (row_start=0, offsets collapsed to local table).
    local_offsets = torch.arange(16, dtype=torch.int64) * 32
    local_sizes = torch.full((16,), 32, dtype=torch.int64)
    local = PreparedNgramTable(table, bias, multipliers, local_offsets, local_sizes, row_start=0, row_end=rows)
    out = local.lookup(ids)
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (len(ids), NGRAM_HEADS * NGRAM_HEAD_DIM)
    codebook = _mul1_codebook()
    reference = _reference_rows(table, codebook)
    local_hashes = local.hashes(ids)
    for t in range(len(ids)):
        for h in range(16):
            expected = (reference[local_hashes[t, h]] + bias[h].float()).to(torch.bfloat16)
            got = out[t, h * 96:(h + 1) * 96]
            assert (got.float() - expected.float()).abs().max().item() <= 0.02
    # Explicit row ids decode identically through lookup_rows and respect shard bounds.
    explicit = torch.randint(0, rows, (2, 16), generator=gen, dtype=torch.int64)
    decoded = lookup_rows(local, explicit)
    for t in range(2):
        for h in range(16):
            expected = (reference[explicit[t, h]] + bias[h].float()).to(torch.bfloat16)
            assert (decoded[t, h * 96:(h + 1) * 96].float() - expected.float()).abs().max().item() <= 0.02
    sharded = PreparedNgramTable(table, bias, multipliers, local_offsets, local_sizes, row_start=100, row_end=200)
    outside = lookup_rows(sharded, explicit)
    for t in range(2):
        for h in range(16):
            if not 100 <= explicit[t, h] < 200:
                assert torch.count_nonzero(outside[t, h * 96:(h + 1) * 96]) == 0


def test_ngram_windows_and_table_validation():
    ids = torch.tensor([5, 7, 9], dtype=torch.int64)
    windows = build_ngram_windows(ids, 120002)
    assert windows.tolist() == [[5, 120002, 120002], [7, 5, 120002], [9, 7, 5]]
    table = torch.zeros((8, 25), dtype=torch.int16)
    bias = torch.zeros((16, 96), dtype=torch.float16)
    mult = torch.ones(3, dtype=torch.int64)
    offs = torch.arange(16, dtype=torch.int64)
    sizes = torch.ones(16, dtype=torch.int64)
    prepared = PreparedNgramTable(table, bias, mult, offs, sizes)
    assert prepared.row_end == 8
    with pytest.raises(ValueError, match="table must be"):
        PreparedNgramTable(torch.zeros((8, 24), dtype=torch.int16), bias, mult, offs, sizes)
    with pytest.raises(ValueError, match="bias"):
        PreparedNgramTable(table, torch.zeros((8, 96), dtype=torch.float16), mult, offs, sizes)
    with pytest.raises(ValueError, match="row shard"):
        PreparedNgramTable(table, bias, mult, offs, sizes, row_start=4, row_end=16)
    # Lookup table remapping clamps ids to the pad row (hash geometry only).
    remap = torch.arange(100, dtype=torch.int32)
    local = torch.randint(0, 8, (4, 25), generator=torch.Generator().manual_seed(2), dtype=torch.int16)
    mapped = PreparedNgramTable(local, bias, mult, offs * 0, sizes * 8, lookup_table=remap)
    assert mapped.lookup_table.shape == (100,)


def test_ngram_lookup_parity_cpu_interpreter():
    pytest.importorskip(
        "b12x.sequence.engram._ngram",
        reason="requires local-inference-lab/flashinfer@main (b12x Engram kernels)",
        exc_type=ImportError,
    )
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case"], env=env,
                            text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HY41_CASE_OK" in result.stdout, "subprocess case did not execute: " + result.stdout + result.stderr


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--case":
    _case()
    print("HY41_CASE_OK", flush=True)


def test_ngram_token_map_maps_pad_and_out_of_range_ids():
    table = torch.zeros((8, 25), dtype=torch.int16)
    bias = torch.zeros((16, 96), dtype=torch.float16)
    mult = torch.ones(3, dtype=torch.int64)
    offs = torch.zeros(16, dtype=torch.int64)
    sizes = torch.full((16,), 4, dtype=torch.int64)
    lookup = torch.arange(20, dtype=torch.int32) + 100
    prepared = PreparedNgramTable(table, bias, mult, offs, sizes, lookup_table=lookup, pad_id=3)
    # The raw pad token id (3) is mapped through the checkpoint token map once at build time.
    assert prepared.pad_id == 103 and prepared.raw_pad_id == 3
    mapped, pad_value = prepared.map_ids(torch.tensor([1, 150, -1], dtype=torch.int64))
    assert pad_value == 103
    assert mapped.tolist() == [101, 103, 103]
    # Without a lookup table the ids and pad pass through unchanged.
    plain = PreparedNgramTable(table, bias, mult, offs, sizes, pad_id=9)
    mapped_plain, pad_plain = plain.map_ids(torch.tensor([1, 150], dtype=torch.int64))
    assert pad_plain == 9 and mapped_plain.tolist() == [1, 150]


def test_engram_default_history_uses_raw_pad_id_and_maps_once():
    """A non-identity lookup_table must leave the history default as the RAW pad id,
    so the history path maps it exactly once (old bug mapped it twice)."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41 import decoder_layer as L

    table = torch.zeros((8, 25), dtype=torch.int16)
    bias = torch.zeros((16, 96), dtype=torch.float16)
    mult = torch.ones(3, dtype=torch.int64)
    offs = torch.zeros(16, dtype=torch.int64)
    sizes = torch.full((16,), 4, dtype=torch.int64)
    # Non-identity map with lookup[103] != 103 so a double map is observable.
    lookup = torch.arange(200, dtype=torch.int32) + 1000
    lookup[3] = 103
    lookup[103] = 7
    prepared = PreparedNgramTable(table, bias, mult, offs, sizes,
                                  lookup_table=lookup, pad_id=3)
    assert prepared.raw_pad_id == 3 and prepared.pad_id == 103

    eng = SimpleNamespace(tokens=4, weights=SimpleNamespace(table=prepared))
    history = L.PreparedHy41Engram.default_history(eng, 2, torch.device("cpu"))
    # History defaults are raw pad ids (not the mapped 103).
    assert history.tolist() == [[3, 3], [3, 3]]

    ids = torch.tensor([5, 6], dtype=torch.int64)
    windows = torch.cat((ids.view(-1, 1), history[:, 1:2], history[:, 0:1]), dim=1)
    mapped, pad_value = prepared.map_ids(windows.reshape(-1))
    # The raw pad id maps once to lookup[3] == 103 (not lookup[103] == 7).
    assert pad_value == 103
    assert [mapped[i].item() for i in (1, 2, 4, 5)] == [103, 103, 103, 103]
    # Parity: the default history is raw pad (3), so the prepended raw stream maps
    # 3 -> 103 exactly once, matching the explicit [history, ids] reference stream.
    padded = torch.full_like(ids, 3)
    explicit_windows = torch.stack((ids, padded, padded), dim=1)
    assert torch.equal(prepared.map_ids(explicit_windows.reshape(-1))[0], mapped)
