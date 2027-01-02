# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and Triton-interpreter parity tests for Mistral 5 DCP merge and 2-stream pipeline teardown."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.recipes.mistral5 import dcp as dcp_mod
from hyperflare_recipes.recipes.mistral5.attention import (
    DCP_COMM_STREAM_PURPOSE,
    DSAIndexerScratch,
    PreparedSparseMQA,
    SparseMQAScratch,
)
from hyperflare_recipes.recipes.mistral5.config import DSAConfig
from hyperflare_recipes.recipes.mistral5.dcp import (
    GROUP_TOKENS,
    ContextShards,
    compute_merge_gate,
    merge_owned_topk,
    pack_scores,
    prepare_merge_owned_topk,
    prepare_pack_scores,
)
from hyperflare_recipes.recipes.mistral5.decoder import PreparedMistral5Decoder
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS


def _mini_mqa_config() -> SimpleNamespace:
    return SimpleNamespace(
        dim=256,
        n_heads=16,
        n_kv_heads=1,
        head_dim=256,
        dsa=DSAConfig(
            topk=2048,
            n_heads=4,
            head_dim=128,
            rope_head_dim=0,
            match_nope=True,
            ssmax_scaling=False,
            norm_eps=1e-5,
            sharing="none",
            fp8_indexer=True,
            fp8_kv_cache=True,
        ),
    )


def test_dcp_double_buffered_scratch_cpu() -> None:
    """DCP scratch allocates double-buffered score-only indexer buffers and query slices with clean .rows() views."""
    cfg = _mini_mqa_config()
    idx_scratch = DSAIndexerScratch.allocate(512, cfg.dim, cfg.dsa, "cpu", context_world=2)
    assert idx_scratch.packed_scores is not None
    assert idx_scratch.packed_scores.shape == (2, 256, cfg.dsa.topk)
    assert idx_scratch.packed_scores.dtype == torch.float32
    assert idx_scratch.gathered_scores is not None
    assert idx_scratch.gathered_scores.shape == (2, 256, 2 * cfg.dsa.topk)
    assert idx_scratch.gathered_scores.dtype == torch.float32
    assert idx_scratch.merge_gate is not None
    assert idx_scratch.merge_gate.shape == (1,)
    assert idx_scratch.merge_gate.dtype == torch.int32

    idx_sub = idx_scratch.rows(64)
    assert idx_sub.packed_scores is not None and idx_sub.packed_scores.shape == (2, 64, cfg.dsa.topk)
    assert idx_sub.gathered_scores is not None and idx_sub.gathered_scores.shape == (2, 64, 2 * cfg.dsa.topk)
    assert idx_sub.merge_gate is idx_scratch.merge_gate

    mqa_scratch = SparseMQAScratch.allocate(512, cfg, "cpu", world_size=2, context_parallel=True)
    assert mqa_scratch.query_slice is not None
    assert mqa_scratch.query_slice.shape == (2, 256, cfg.n_heads // 2, cfg.head_dim)
    assert mqa_scratch.gathered_query is not None
    assert mqa_scratch.gathered_query.shape == (2, 256, cfg.n_heads, cfg.head_dim)
    assert mqa_scratch.partial_attn_out is not None
    assert mqa_scratch.partial_attn_out.shape == (2, 256, cfg.n_heads, cfg.head_dim)
    assert mqa_scratch.partial_lse is not None
    assert mqa_scratch.partial_lse.shape == (2, 256, cfg.n_heads)

    mqa_sub = mqa_scratch.rows(128)
    assert mqa_sub.query_slice is not None and mqa_sub.query_slice.shape == (2, 128, cfg.n_heads // 2, cfg.head_dim)
    assert mqa_sub.query_slice[0].is_contiguous() and mqa_sub.query_slice[1].is_contiguous()
    assert mqa_sub.gathered_query is not None and mqa_sub.gathered_query.shape == (2, 128, cfg.n_heads, cfg.head_dim)


def test_dcp_pipeline_close_releases_side_stream_tasks_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedMistral5Decoder.close() closes PreparedSparseMQA DCP comm tasks and clears side_streams._TASKS."""
    monkeypatch.setattr(
        side_streams,
        "side_stream",
        lambda device, purpose, *, low_priority=False, high_priority=False: SimpleNamespace(cuda_stream=99),
    )

    t_in = side_streams.register(lambda _i, _o: None, DCP_COMM_STREAM_PURPOSE, "cpu", high_priority=True)
    t_out = side_streams.register(lambda _i, _o: None, DCP_COMM_STREAM_PURPOSE, "cpu", high_priority=True)
    assert t_in.handle in side_streams._TASKS and t_out.handle in side_streams._TASKS

    mixer = PreparedSparseMQA.__new__(PreparedSparseMQA)
    mixer._dcp_pipeline_tasks = ((t_in, t_out),)
    mixer._dcp_pipelined = True

    decoder = PreparedMistral5Decoder.__new__(PreparedMistral5Decoder)
    decoder.blocks = (SimpleNamespace(routed_task=None, mixer=mixer),)

    decoder.close()
    assert t_in.handle not in side_streams._TASKS
    assert t_out.handle not in side_streams._TASKS
    assert mixer._dcp_pipeline_tasks == ()
    assert mixer._dcp_pipelined is False
    # Second close is idempotent.
    decoder.close()


def _merge_owned_topk_oracle(
    gathered_scores: torch.Tensor,
    own_indices_per_rank: list[torch.Tensor],
    local_lens_per_rank: list[torch.Tensor],
    *,
    world: int,
    topk: int,
) -> list[list[list[int]]]:
    """Full global-sort oracle under deterministic total order ``(score, -rank, -local_idx)``."""
    rows = int(gathered_scores.shape[0])
    expected = [[[] for _ in range(rows)] for _ in range(world)]
    for row in range(rows):
        cands: list[tuple[float, int, int, int, int]] = []
        for r in range(world):
            ll = int(local_lens_per_rank[r][row].item())
            idxs = own_indices_per_rank[r][row].tolist()
            scrs = gathered_scores[row, r * topk : (r + 1) * topk].tolist()
            for li, sc in zip(idxs, scrs):
                if 0 <= li < ll and sc == sc and sc > -float("inf"):
                    # Canonicalize -0.0 to +0.0 to match IEEE numerical comparison.
                    sc_norm = 0.0 if sc == 0.0 else sc
                    cands.append((sc_norm, -r, -li, r, li))
        cands.sort(reverse=True)
        for _sc, _nr, _nli, r, li in cands[:topk]:
            expected[r][row].append(li)
    return expected


def _check_merge_kernels_interpreter() -> None:
    """Drive the production Triton DCP kernels under TRITON_INTERPRET=1 across world=2,4,8."""
    flt_max = float(torch.finfo(torch.float32).max)
    subnormal = float(torch.tensor(1, dtype=torch.int32).view(torch.float32).item())

    for world in (2, 4, 8):
        for topk in (8, 64):
            gen = torch.Generator(device="cpu").manual_seed(9001 + world * 100 + topk)
            # 0: local_len == 0 on all peers (num_own_valid == 0)
            # 1: total valid < topk
            # 2: total valid == topk
            # 3: total valid == topk + 1
            # 4: all ranks full with +0.0 (rank 0 takes lo == topk; peers take lo == 0)
            # 5: all ranks full with -0.0 / +0.0 mix
            # 6: heavy intra-rank and cross-rank integer ties
            # 7: extreme floats (-FLT_MAX, +FLT_MAX, +inf, +/-subnormal, -inf, NaN, out-of-range)
            # 8: rank (world - 1) takes topk - 1 entries, rank 0 takes 1 (lo == topk - 1 boundary)
            # 9: random mixed negative and positive scores, all ranks full
            # 10: -FLT_MAX pivot on highest rank vs -inf / NaN on lower ranks
            num_rows = 11
            own_indices_per_rank = [torch.full((num_rows, topk), -1, dtype=torch.int32) for _ in range(world)]
            raw_scores_per_rank = [torch.full((num_rows, topk), -float("inf"), dtype=torch.float32) for _ in range(world)]
            local_lens_per_rank = [torch.zeros((num_rows,), dtype=torch.int32) for _ in range(world)]

            def fill_row(row: int, r: int, ll: int, idxs: list[int], scrs: list[float]) -> None:
                local_lens_per_rank[r][row] = ll
                n = len(idxs)
                if n > 0:
                    own_indices_per_rank[r][row, :n] = torch.tensor(idxs, dtype=torch.int32)
                    raw_scores_per_rank[r][row, :n] = torch.tensor(scrs, dtype=torch.float32)

            fill_row(0, 0, 1, [0], [3.5])
            for r in range(1, world):
                own_indices_per_rank[r][0, 0] = 0
                raw_scores_per_rank[r][0, 0] = 1e20

            for row, glen in [(1, max(1, topk // 2)), (2, topk), (3, topk + 1)]:
                for r in range(world):
                    ll = glen // world + int(glen % world > r)
                    n = min(ll, topk)
                    perm = torch.randperm(ll, generator=gen)[:n].tolist() if n > 0 else []
                    scrs = (torch.randn(n, generator=gen) * 5.0).tolist() if n > 0 else []
                    fill_row(row, r, ll, perm, scrs)

            for r in range(world):
                fill_row(4, r, topk, torch.randperm(topk, generator=gen).tolist(), [0.0] * topk)

            for r in range(world):
                perm = torch.randperm(topk, generator=gen).tolist()
                scrs = [-0.0 if (i + r) % 2 == 0 else 0.0 for i in range(topk)]
                fill_row(5, r, topk, perm, scrs)

            for r in range(world):
                ll = topk + 3
                perm = torch.randperm(ll, generator=gen)[:topk].tolist()
                scrs = torch.randint(-2, 3, (topk,), generator=gen).to(torch.float32).tolist()
                fill_row(6, r, ll, perm, scrs)

            specials = [-flt_max, -subnormal, -0.0, 0.0, subnormal, flt_max, float("inf"), -float("inf"), float("nan")]
            for r in range(world):
                ll = max(topk - 1, 1)
                idxs = list(range(min(ll, topk)))
                scrs = [specials[(i + r) % len(specials)] for i in range(len(idxs))]
                fill_row(7, r, ll, idxs, scrs)
                if len(idxs) < topk:
                    own_indices_per_rank[r][7, len(idxs)] = ll + 10
                    raw_scores_per_rank[r][7, len(idxs)] = float("inf")

            for r in range(world):
                perm = list(range(topk))
                if r == world - 1:
                    scrs = [100.0] * (topk - 1) + [-50.0]
                elif r == 0:
                    scrs = [200.0] + [-100.0] * (topk - 1)
                else:
                    scrs = [-200.0] * topk
                fill_row(8, r, topk, perm, scrs)

            for r in range(world):
                ll = topk * 2
                perm = torch.randperm(ll, generator=gen)[:topk].tolist()
                scrs = (
                    -torch.rand(topk, generator=gen) * 100.0 - 0.01
                    if r % 2 == 0
                    else torch.randn(topk, generator=gen)
                ).tolist()
                fill_row(9, r, ll, perm, scrs)

            for r in range(world):
                if r == world - 1:
                    fill_row(10, r, topk, list(range(topk)), [-flt_max] * topk)
                else:
                    scrs = [-float("inf") if i % 2 == 0 else float("nan") for i in range(topk)]
                    fill_row(10, r, topk, list(range(topk)), scrs)

            gate_on = torch.full((1,), -1, dtype=torch.int32)
            compute_merge_gate(torch.tensor([0, topk, -1], dtype=torch.int64), gate_on, topk=topk)
            assert int(gate_on.item()) == 1

            packed = []
            for r in range(world):
                p_r = torch.full((num_rows, topk), 123.0, dtype=torch.float32)
                pack_scores(own_indices_per_rank[r], raw_scores_per_rank[r], local_lens_per_rank[r], p_r, gate=gate_on)
                packed.append(p_r)
            gathered = torch.cat(packed, dim=1).contiguous()
            expected = _merge_owned_topk_oracle(
                gathered, own_indices_per_rank, local_lens_per_rank, world=world, topk=topk
            )

            total_owned = [0] * num_rows
            for r in range(world):
                shards = ContextShards.on(r, world, "cpu")
                # Exercise in-place aliasing on rank 0 (matching production attention.py) and separate out on peers.
                if r == 0:
                    out = own_indices_per_rank[r].clone()
                    merge_owned_topk(gathered, out, local_lens_per_rank[r], out, shards, gate=gate_on)
                else:
                    out = torch.full((num_rows, topk), -99, dtype=torch.int32)
                    merge_owned_topk(
                        gathered, own_indices_per_rank[r], local_lens_per_rank[r], out, shards, gate=gate_on
                    )
                for row in range(num_rows):
                    vals = out[row].tolist()
                    got = [x for x in vals if x >= 0]
                    pad = vals[len(got) :]
                    assert all(x == -1 for x in pad), f"world={world} topk={topk} rank={r} row={row} non--1 padding"
                    assert len(got) == len(expected[r][row]) and sorted(got) == sorted(expected[r][row]), (
                        f"world={world} topk={topk} rank={r} row={row} mismatch: got {got[:8]} (len={len(got)}) "
                        f"vs expected {expected[r][row][:8]} (len={len(expected[r][row])})"
                    )
                    total_owned[row] += len(got)

            assert len(expected[0][4]) == topk and all(len(expected[r][4]) == 0 for r in range(1, world))
            assert len(expected[world - 1][8]) == topk - 1 and len(expected[0][8]) == 1
            assert len(expected[world - 1][10]) == topk and all(len(expected[r][10]) == 0 for r in range(world - 1))
            for row in range(num_rows):
                expected_total = sum(len(expected[r][row]) for r in range(world))
                assert total_owned[row] == expected_total <= topk

            gate_off = torch.full((1,), -1, dtype=torch.int32)
            compute_merge_gate(torch.tensor([0, topk - 1, -1], dtype=torch.int64), gate_off, topk=topk)
            assert int(gate_off.item()) == 0

            sentinel_pack = torch.full((num_rows, topk), 7.5, dtype=torch.float32)
            pack_scores(
                own_indices_per_rank[0],
                raw_scores_per_rank[0],
                local_lens_per_rank[0],
                sentinel_pack,
                gate=gate_off,
            )
            assert torch.all(sentinel_pack == 7.5)

            sentinel_out = torch.full((num_rows, topk), 77, dtype=torch.int32)
            merge_owned_topk(
                gathered,
                own_indices_per_rank[0],
                local_lens_per_rank[0],
                sentinel_out,
                ContextShards.on(0, world, "cpu"),
                gate=gate_off,
            )
            assert torch.all(sentinel_out == 77)


def test_dcp_merge_kernels_interpreter_cpu() -> None:
    """Production DCP Triton kernels match the global-sort oracle across world=2,4,8 under TRITON_INTERPRET=1."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("world", [2, 4, 8])
def test_dcp_context_shards_and_merge_validation_accepts_supported_worlds_cpu(
    world: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ContextShards, prepare_merge_owned_topk, and merge_owned_topk accept world sizes 2, 4, and 8."""
    tables = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35]], dtype=torch.int32)
    positions = torch.tensor([-1, 0, 1, 7, 8, 63, 64, 511, 512, 513], dtype=torch.int64)
    all_slots = []
    for r in range(world):
        shards = ContextShards.on(r, world, "cpu")
        assert shards.page_tokens == PAGE_TOKENS * world
        slots = shards.token_slots(positions, tables)
        all_slots.append(slots.tolist())
        lengths = torch.where(positions >= 0, positions + 1, 0).to(torch.int32)
        local_lens = shards.local_tokens(lengths).tolist()
        for pos, ll in zip(positions.tolist(), local_lens):
            expected_ll = 0 if pos < 0 else sum(1 for t in range(pos + 1) if (t // GROUP_TOKENS) % world == r)
            assert ll == expected_ll

    for i, pos in enumerate(positions.tolist()):
        owners = [r for r in range(world) if all_slots[r][i] >= 0]
        if pos < 0:
            assert owners == []
        else:
            group = pos // GROUP_TOKENS
            owner = group % world
            assert owners == [owner]
            local = (group // world) * GROUP_TOKENS + (pos % GROUP_TOKENS)
            expected_slot = int(tables[0, local // PAGE_TOKENS].item()) * PAGE_TOKENS + (local % PAGE_TOKENS)
            assert all_slots[owner][i] == expected_slot

    launched: list[dict] = []
    prepared: list[dict] = []
    monkeypatch.setattr(dcp_mod, "_launch", lambda _k, _g, _a, **meta: launched.append(meta))
    monkeypatch.setattr(
        dcp_mod,
        "prepare_triton",
        lambda _k, _a, _g, **meta: (prepared.append(meta), SimpleNamespace(compiled=object()))[1],
    )

    topk = 2048
    rows = 4
    gathered = torch.empty((rows, world * topk), dtype=torch.float32)
    own_idx = torch.empty((rows, topk), dtype=torch.int32)
    local_lens = torch.zeros((rows,), dtype=torch.int32)
    out_idx = torch.empty((rows, topk), dtype=torch.int32)
    shards = ContextShards.on(world - 1, world, "cpu")

    compiled, opts = prepare_merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)
    assert compiled is not None
    assert opts == {"WORLD": world, "TOPK": topk, "ITERS": 12, "HAS_GATE": False, "num_warps": 8}
    assert prepared == [opts]

    merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)
    assert launched == [opts]

    cfg = _mini_mqa_config()
    idx_scratch = DSAIndexerScratch.allocate(512, cfg.dim, cfg.dsa, "cpu", context_world=world)
    assert idx_scratch.gathered_scores is not None
    assert idx_scratch.gathered_scores.shape == (2, 256, world * cfg.dsa.topk)


@pytest.mark.parametrize("bad_world", [1, 3, 5, 16])
def test_dcp_merge_rejects_unsupported_world_cpu(bad_world: int) -> None:
    """prepare_merge_owned_topk and merge_owned_topk reject unsupported world sizes with ValueError."""
    topk = 64
    rows = 2
    gathered = torch.empty((rows, bad_world * topk), dtype=torch.float32)
    own_idx = torch.empty((rows, topk), dtype=torch.int32)
    local_lens = torch.zeros((rows,), dtype=torch.int32)
    out_idx = torch.empty((rows, topk), dtype=torch.int32)
    shards = ContextShards(rank=0, world=1) if bad_world == 1 else ContextShards.on(0, bad_world, "cpu")

    with pytest.raises(ValueError, match="world sizes 2, 4, and 8"):
        prepare_merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)
    with pytest.raises(ValueError, match="world sizes 2, 4, and 8"):
        merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)


@pytest.mark.parametrize("bad_topk", [0, 3, 1000, 3000])
def test_dcp_merge_rejects_non_power_of_two_topk_cpu(bad_topk: int) -> None:
    """pack_scores and merge_owned_topk preparation and launch reject non-power-of-two topk widths."""
    rows = 2
    shards = ContextShards.on(0, 2, "cpu")
    gathered = torch.empty((rows, 2 * max(bad_topk, 1)), dtype=torch.float32)
    own_idx = torch.empty((rows, bad_topk), dtype=torch.int32)
    scores = torch.empty((rows, bad_topk), dtype=torch.float32)
    packed = torch.empty((rows, bad_topk), dtype=torch.float32)
    local_lens = torch.zeros((rows,), dtype=torch.int32)
    out_idx = torch.empty((rows, bad_topk), dtype=torch.int32)

    with pytest.raises(ValueError, match="power-of-two topk"):
        prepare_pack_scores(own_idx, scores, local_lens, packed)
    with pytest.raises(ValueError, match="power-of-two topk"):
        pack_scores(own_idx, scores, local_lens, packed)
    with pytest.raises(ValueError, match="power-of-two topk"):
        prepare_merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)
    with pytest.raises(ValueError, match="power-of-two topk"):
        merge_owned_topk(gathered, own_idx, local_lens, out_idx, shards)


if __name__ == "__main__":
    _check_merge_kernels_interpreter()
