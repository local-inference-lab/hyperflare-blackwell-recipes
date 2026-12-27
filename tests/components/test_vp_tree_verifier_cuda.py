# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for PreparedVPTreeVerifier across layouts, EOS slots, and filters."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.vp_tree_verifier import (
    DEFAULT_CARRY_BLOCK,
    PreparedVPTreeVerifier,
    _run_tree_walk_accept,
    sample_and_match_tree_verify,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def _pack_ranks(rank_pkts: list[torch.Tensor], *, rank_major: bool) -> torch.Tensor:
    if rank_major:
        return torch.stack(rank_pkts, dim=0).contiguous()
    return torch.cat(rank_pkts, dim=-1).contiguous()


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
@pytest.mark.parametrize("temperature", [0.0, 1.0, 0.7])
@pytest.mark.parametrize("rank_major", [False, True])
def test_vp_tree_verifier_tp4_parity_and_raw_lse(
    batch: int, temperature: float, rank_major: bool
):
    """PreparedVPTreeVerifier matches single-rank reference across TP4 shards in batch-major and rank-major layouts."""
    torch.manual_seed(42 + batch)
    device = torch.device("cuda:0")
    nodes, world, local_vocab = 8, 4, 2048
    vocab = world * local_vocab

    tokens = torch.randint(0, vocab, (batch, nodes), dtype=torch.int64, device=device)
    parents = (
        torch.tensor([[-1, 0, 0, 1, 1, 2, 2, 3]], dtype=torch.int32, device=device)
        .expand(batch, -1)
        .contiguous()
    )
    depths = (
        torch.tensor([[0, 1, 1, 2, 2, 2, 2, 3]], dtype=torch.int32, device=device)
        .expand(batch, -1)
        .contiguous()
    )
    valid_nodes = torch.full((batch,), nodes, dtype=torch.int32, device=device)
    tree = SimpleNamespace(
        tokens=tokens,
        parents=parents,
        depths=depths,
        valid_nodes=valid_nodes,
        budget=nodes,
    )

    full_logits = torch.randn((batch, nodes, vocab), dtype=torch.float32, device=device)
    seeds = torch.arange(100, 100 + batch, dtype=torch.int64, device=device)
    root_pos = torch.full((batch,), 37, dtype=torch.int64, device=device)
    active = torch.ones((batch,), dtype=torch.bool, device=device)

    ref = sample_and_match_tree_verify(
        tree,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        target_logits=full_logits,
        temperature=temperature,
        compute_carry_top8=False,
    )
    expected_raw_lse = torch.logsumexp(full_logits.float(), dim=-1)

    shards = [
        full_logits[:, :, r * local_vocab : (r + 1) * local_vocab].contiguous()
        for r in range(world)
    ]
    gathered_holder: dict[str, list[torch.Tensor]] = {"pkts": []}

    verifiers = [
        PreparedVPTreeVerifier(
            batch=batch,
            nodes=nodes,
            local_vocab=local_vocab,
            vocab_size=vocab,
            start=r * local_vocab,
            world_size=world,
            device=device,
            apply_filters=False,
            gather_fn=lambda _pkt: _pack_ranks(
                gathered_holder["pkts"], rank_major=rank_major
            ),
        )
        for r in range(world)
    ]

    rank_pkts = []
    for r, vf in enumerate(verifiers):
        captured = []

        def _cap(pkt, out=captured):
            out.append(pkt.clone())
            return _pack_ranks([pkt] * world, rank_major=rank_major)

        vf._gather_fn = _cap
        vf(
            tree,
            shards[r],
            seeds=seeds,
            root_positions=root_pos,
            active=active,
            temperature=temperature,
        )
        rank_pkts.append(captured[0])

    gathered_holder["pkts"] = rank_pkts
    verifiers[0]._gather_fn = lambda _pkt: _pack_ranks(
        gathered_holder["pkts"], rank_major=rank_major
    )
    got = verifiers[0](
        tree,
        shards[0],
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        temperature=temperature,
    )

    assert torch.equal(got.path_len, ref.path_len)
    assert torch.equal(got.path_nodes, ref.path_nodes)
    assert torch.equal(got.emitted_tokens, ref.emitted_tokens)
    assert torch.equal(got.bonus_tokens, ref.bonus_tokens)
    assert got.carry_src_rows.shape == (batch, DEFAULT_CARRY_BLOCK)
    assert torch.equal(got.carry_src_rows, ref.carry_src_rows)
    assert got.raw_lse is not None
    assert got.path_raw_lse is not None
    torch.testing.assert_close(got.raw_lse, expected_raw_lse, rtol=1e-5, atol=2e-5)
    expected_path_lse = expected_raw_lse.gather(
        1, got.path_nodes.clamp(0, nodes - 1).to(torch.int64)
    )
    torch.testing.assert_close(
        got.path_raw_lse, expected_path_lse, rtol=1e-5, atol=2e-5
    )


@pytest.mark.parametrize("rank_major", [False, True])
def test_vp_tree_verifier_eos_uses_caller_slots_and_masks_trailing_path_raw_lse(
    rank_major: bool,
):
    """PreparedVPTreeVerifier with requests=None looks up EOS via caller slots (not tree.depths) and masks trailing path_raw_lse."""
    device = torch.device("cuda:0")
    batch, nodes, world, local_vocab = 2, 4, 4, 256
    vocab = world * local_vocab

    tokens = torch.tensor(
        [[10, 20, 30, 40], [10, 20, 30, 40]], dtype=torch.int64, device=device
    )
    parents = torch.tensor(
        [[-1, 0, 0, 2], [-1, 0, 0, 2]], dtype=torch.int32, device=device
    )
    depths = torch.tensor(
        [[0, 1, 1, 2], [0, 1, 1, 2]], dtype=torch.int32, device=device
    )
    valid_nodes = torch.tensor([4, 4], dtype=torch.int32, device=device)
    tree = SimpleNamespace(
        tokens=tokens,
        parents=parents,
        depths=depths,
        valid_nodes=valid_nodes,
        budget=nodes,
    )

    full_logits = torch.full(
        (batch, nodes, vocab), -10.0, dtype=torch.float32, device=device
    )
    for b in range(batch):
        full_logits[b, 0, 30] = 8.0 + b
        full_logits[b, 2, 40] = 9.0 + b
        full_logits[b, 3, 55] = 10.0 + b

    # Slot 5 has EOS token 40; slot 7 has no EOS; depths_flat[0..1] = [0, 1] have sentinel EOS 30 to catch wrong-slot indexing.
    slots = torch.tensor([5, 7], dtype=torch.int32, device=device)
    eos_ids = torch.full((10, 2), -1, dtype=torch.int64, device=device)
    eos_ids[0, 0] = 30
    eos_ids[1, 0] = 30
    eos_ids[5, 0] = 40
    eos_counts = torch.tensor(
        [1, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.int32, device=device
    )

    seeds = torch.tensor([1, 2], dtype=torch.int64, device=device)
    root_pos = torch.tensor([5, 5], dtype=torch.int64, device=device)
    active = torch.tensor([True, True], device=device)

    ref = sample_and_match_tree_verify(
        tree,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        target_logits=full_logits,
        temperature=0.0,
        row_slot_ids=slots,
        eos_ids=eos_ids,
        eos_counts=eos_counts,
        compute_carry_top8=False,
    )
    shards = [
        full_logits[:, :, r * local_vocab : (r + 1) * local_vocab].contiguous()
        for r in range(world)
    ]
    rank_pkts = []
    verifiers = [
        PreparedVPTreeVerifier(
            batch=batch,
            nodes=nodes,
            local_vocab=local_vocab,
            vocab_size=vocab,
            start=r * local_vocab,
            world_size=world,
            device=device,
            apply_filters=False,
            gather_fn=lambda pkt: _pack_ranks([pkt] * world, rank_major=rank_major),
        )
        for r in range(world)
    ]
    for r, vf in enumerate(verifiers):
        captured = []

        def _cap(pkt, out=captured):
            out.append(pkt.clone())
            return _pack_ranks([pkt] * world, rank_major=rank_major)

        vf._gather_fn = _cap
        vf(
            tree,
            shards[r],
            seeds=seeds,
            root_positions=root_pos,
            active=active,
            slots=slots,
            temperature=0.0,
            eos_ids=eos_ids,
            eos_counts=eos_counts,
        )
        rank_pkts.append(captured[0])

    verifiers[0]._gather_fn = lambda _pkt: _pack_ranks(rank_pkts, rank_major=rank_major)
    got = verifiers[0](
        tree,
        shards[0],
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        slots=slots,
        temperature=0.0,
        eos_ids=eos_ids,
        eos_counts=eos_counts,
    )
    assert got.path_len.tolist() == [2, 3]
    assert torch.equal(got.path_len, ref.path_len)
    assert torch.equal(got.path_nodes, ref.path_nodes)
    assert torch.equal(got.emitted_tokens, ref.emitted_tokens)
    assert got.raw_lse is not None and got.path_raw_lse is not None
    expected_path_lse = got.raw_lse.gather(
        1, got.path_nodes.clamp(0, nodes - 1).to(torch.int64)
    )
    torch.testing.assert_close(
        got.path_raw_lse, expected_path_lse, rtol=1e-5, atol=2e-5
    )


def test_vp_tree_verifier_apply_filters_single_rank_cuda():
    """PreparedVPTreeVerifier with requests and apply_filters=True enforces top-k filtering on CUDA."""
    torch.manual_seed(9)
    device = torch.device("cuda:0")
    batch, nodes, vocab, capacity = 2, 4, 1024, 4
    tokens = torch.tensor(
        [[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int64, device=device
    )
    parents = torch.tensor(
        [[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int32, device=device
    )
    depths = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device
    )
    tree = SimpleNamespace(
        tokens=tokens,
        parents=parents,
        depths=depths,
        valid_nodes=torch.tensor([4, 4], dtype=torch.int32, device=device),
        budget=nodes,
    )
    # Place exact argmax tokens at [2, 3, 4, 5] and enforce top_k=1 so sampled path is deterministic even at T=1.0.
    logits = torch.full((batch, nodes, vocab), -5.0, dtype=torch.float32, device=device)
    logits[:, 0, 2] = 5.0
    logits[:, 1, 3] = 5.0
    logits[:, 2, 4] = 5.0
    logits[:, 3, 5] = 5.0

    params = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    params[:, 0] = 1.0  # temperature
    params[:, 1] = 1.0  # top_p
    params[:, 2] = 0.0  # min_p
    params[:, 3] = 1.0  # repetition
    top_k = torch.ones((capacity,), dtype=torch.int32, device=device)
    requests = SimpleNamespace(
        parameters=params,
        top_k=top_k,
        histogram=torch.zeros((capacity, vocab), dtype=torch.int32, device=device),
        grammar_mask=torch.zeros(
            (capacity, vocab // 32), dtype=torch.int32, device=device
        ),
        grammar_enabled=torch.zeros((capacity,), dtype=torch.int32, device=device),
        capacity=capacity,
    )
    verifier = PreparedVPTreeVerifier(
        batch=batch,
        nodes=nodes,
        local_vocab=vocab,
        vocab_size=vocab,
        start=0,
        world_size=1,
        device=device,
        requests=requests,
        apply_filters=True,
    )
    got = verifier(
        tree,
        logits,
        seeds=torch.tensor([11, 22], dtype=torch.int64, device=device),
        root_positions=torch.tensor([3, 7], dtype=torch.int64, device=device),
        active=torch.tensor([True, True], device=device),
        slots=torch.tensor([0, 2], dtype=torch.int32, device=device),
    )
    assert got.path_len.tolist() == [4, 4]
    assert got.emitted_tokens[0].tolist() == [2, 3, 4, 5]
    assert got.emitted_tokens[1].tolist() == [2, 3, 4, 5]


@pytest.mark.parametrize("temperature", [1.0, 0.0])
def test_vp_tree_verifier_apply_filters_inactive_gate_single_rank_cuda(
    temperature: float,
):
    """apply_filters=True with default inactive filters (active_gate == 0) matches unfiltered reference."""
    torch.manual_seed(13 + int(temperature * 10))
    device = torch.device("cuda:0")
    batch, nodes, vocab, capacity = 2, 4, 1024, 4
    tokens = torch.tensor(
        [[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int64, device=device
    )
    parents = torch.tensor(
        [[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int32, device=device
    )
    depths = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device
    )
    tree = SimpleNamespace(
        tokens=tokens,
        parents=parents,
        depths=depths,
        valid_nodes=torch.tensor([4, 4], dtype=torch.int32, device=device),
        budget=nodes,
    )
    logits = torch.randn((batch, nodes, vocab), dtype=torch.float32, device=device)
    params = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    params[:, 0] = temperature
    params[:, 1] = 1.0  # top_p disabled
    params[:, 2] = 0.0  # min_p disabled
    params[:, 3] = 1.0  # repetition disabled
    top_k = torch.zeros((capacity,), dtype=torch.int32, device=device)  # top_k disabled
    requests = SimpleNamespace(
        parameters=params,
        top_k=top_k,
        histogram=torch.zeros((capacity, vocab), dtype=torch.int32, device=device),
        grammar_mask=torch.zeros(
            (capacity, vocab // 32), dtype=torch.int32, device=device
        ),
        grammar_enabled=torch.zeros((capacity,), dtype=torch.int32, device=device),
        capacity=capacity,
    )
    verifier = PreparedVPTreeVerifier(
        batch=batch,
        nodes=nodes,
        local_vocab=vocab,
        vocab_size=vocab,
        start=0,
        world_size=1,
        device=device,
        requests=requests,
        apply_filters=True,
    )
    seeds = torch.tensor([11, 22], dtype=torch.int64, device=device)
    root_pos = torch.tensor([3, 7], dtype=torch.int64, device=device)
    active = torch.tensor([True, True], device=device)
    slots = torch.tensor([0, 2], dtype=torch.int32, device=device)
    got = verifier(
        tree,
        logits,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        slots=slots,
    )
    ref = sample_and_match_tree_verify(
        tree,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        target_logits=logits,
        temperature=temperature,
        compute_carry_top8=False,
    )
    assert torch.equal(got.path_len, ref.path_len)
    assert torch.equal(got.path_nodes, ref.path_nodes)
    assert torch.equal(got.emitted_tokens, ref.emitted_tokens)
    assert torch.equal(got.bonus_tokens, ref.bonus_tokens)
    assert got.raw_lse is not None
    torch.testing.assert_close(
        got.raw_lse, torch.logsumexp(logits.float(), dim=-1), rtol=1e-5, atol=2e-5
    )


@pytest.mark.parametrize("rank_major", [False, True])
@pytest.mark.parametrize("filter_active", [False, True])
def test_vp_tree_verifier_apply_filters_multirank_cuda(
    rank_major: bool, filter_active: bool
):
    """Multi-rank apply_filters=True transmits defined summary2 and never reads Gathered2 when gate==0."""
    torch.manual_seed(31 + int(filter_active) * 7 + int(rank_major))
    device = torch.device("cuda:0")
    batch, nodes, world, local_vocab, capacity = 2, 4, 4, 256, 4
    vocab = world * local_vocab
    tokens = torch.tensor(
        [[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int64, device=device
    )
    parents = torch.tensor(
        [[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int32, device=device
    )
    depths = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device
    )
    tree = SimpleNamespace(
        tokens=tokens,
        parents=parents,
        depths=depths,
        valid_nodes=torch.tensor([4, 4], dtype=torch.int32, device=device),
        budget=nodes,
    )
    logits = torch.full((batch, nodes, vocab), -5.0, dtype=torch.float32, device=device)
    logits[:, 0, 2] = 5.0
    logits[:, 1, 3 + local_vocab] = 5.0
    logits[:, 2, 4 + 2 * local_vocab] = 5.0
    logits[:, 3, 5 + 3 * local_vocab] = 5.0
    if not filter_active:
        logits = torch.randn((batch, nodes, vocab), dtype=torch.float32, device=device)

    params = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    params[:, 0] = 1.0
    params[:, 1] = 1.0
    params[:, 2] = 0.0
    params[:, 3] = 1.0
    top_k = torch.full(
        (capacity,), 1 if filter_active else 0, dtype=torch.int32, device=device
    )
    requests = SimpleNamespace(
        parameters=params,
        top_k=top_k,
        histogram=torch.zeros((capacity, vocab), dtype=torch.int32, device=device),
        grammar_mask=torch.zeros(
            (capacity, vocab // 32), dtype=torch.int32, device=device
        ),
        grammar_enabled=torch.zeros((capacity,), dtype=torch.int32, device=device),
        capacity=capacity,
    )
    seeds = torch.tensor([11, 22], dtype=torch.int64, device=device)
    root_pos = torch.tensor([3, 7], dtype=torch.int64, device=device)
    active = torch.tensor([True, True], device=device)
    slots = torch.tensor([0, 2], dtype=torch.int32, device=device)
    shards = [
        logits[:, :, r * local_vocab : (r + 1) * local_vocab].contiguous()
        for r in range(world)
    ]

    # Collect per-rank gather packets cleanly across synchronized filter rounds.
    stage1_pkts: list[torch.Tensor] = []
    stage2_pkts: list[torch.Tensor] = []
    observed_gates: list[int] = []

    def _run_all_ranks(known_rounds: list[list[torch.Tensor]]):
        next_round: list[torch.Tensor] = []
        outputs = []
        for r in range(world):
            call_idx = {"n": 0}

            def _g(pkt, call_idx=call_idx):
                idx = call_idx["n"]
                call_idx["n"] += 1
                if idx < len(known_rounds):
                    return _pack_ranks(known_rounds[idx], rank_major=rank_major)
                if idx == len(known_rounds):
                    next_round.append(pkt.clone())
                return _pack_ranks([pkt] * world, rank_major=rank_major)

            def _fg(pkt, output=None, gate=None, call_idx=call_idx):
                idx = call_idx["n"]
                call_idx["n"] += 1
                if gate is not None:
                    observed_gates.append(int(gate.item()))
                if idx < len(known_rounds):
                    res = _pack_ranks(known_rounds[idx], rank_major=rank_major)
                else:
                    if idx == len(known_rounds):
                        next_round.append(pkt.clone())
                    res = _pack_ranks([pkt] * world, rank_major=rank_major)
                if (
                    not filter_active
                    and idx == 17
                    and gate is not None
                    and int(gate.item()) == 0
                ):
                    # Poison gathered2 on the final gated gather when gate==0 to prove
                    # _vp_tree_pick_and_walk_kernel masks Gathered2 loads.
                    res = torch.full_like(res, float("nan"))
                if output is not None:
                    output.copy_(res)
                    return output
                return res

            vf = PreparedVPTreeVerifier(
                batch=batch,
                nodes=nodes,
                local_vocab=local_vocab,
                vocab_size=vocab,
                start=r * local_vocab,
                world_size=world,
                device=device,
                requests=requests,
                apply_filters=True,
                gather_fn=_g,
                filter_gather_fn=_fg,
            )
            outputs.append(
                vf(
                    tree,
                    shards[r],
                    seeds=seeds,
                    root_positions=root_pos,
                    active=active,
                    slots=slots,
                )
            )
        return next_round, outputs

    # 1 stage1 gather + 16 radix filter gathers + 1 post-filter summary2 gather = 18 rounds.
    rounds: list[list[torch.Tensor]] = []
    for _ in range(18):
        pkts, _ = _run_all_ranks(rounds)
        assert len(pkts) == world
        rounds.append(pkts)
    stage1_pkts = rounds[0]
    stage2_pkts = rounds[-1]
    _, outputs = _run_all_ranks(rounds)
    got = outputs[0]

    # Post-filter summary2 must ALWAYS hold defined (non-NaN) records, with finite global max
    # across ranks, and match stage 1 when inactive.
    for r in range(world):
        assert not torch.isnan(stage2_pkts[r][:, 2]).any()
        assert torch.equal(stage2_pkts[r][:, 4], torch.zeros_like(stage2_pkts[r][:, 4]))
        if not filter_active:
            assert torch.isfinite(stage2_pkts[r][:, 2]).all()
            assert torch.equal(stage2_pkts[r][:, 2:5], stage1_pkts[r][:, 2:5])
    assert torch.isfinite(
        torch.stack([p[:, 2] for p in stage2_pkts], dim=0).amax(dim=0)
    ).all()
    if not filter_active:
        assert observed_gates[-1] == 0
        ref = sample_and_match_tree_verify(
            tree,
            seeds=seeds,
            root_positions=root_pos,
            active=active,
            target_logits=logits,
            temperature=1.0,
            compute_carry_top8=False,
        )
        assert torch.equal(got.path_len, ref.path_len)
        assert torch.equal(got.path_nodes, ref.path_nodes)
        assert torch.equal(got.emitted_tokens, ref.emitted_tokens)
        assert torch.equal(got.bonus_tokens, ref.bonus_tokens)
    else:
        assert observed_gates[-1] == 1
        assert got.emitted_tokens[0, 0].item() == 2
        assert got.emitted_tokens[1, 0].item() == 2
    assert got.raw_lse is not None
    torch.testing.assert_close(
        got.raw_lse, torch.logsumexp(logits.float(), dim=-1), rtol=1e-5, atol=2e-5
    )


def test_run_tree_walk_accept_torch_compile_fullgraph_cuda():
    """_run_tree_walk_accept compiles cleanly with torch.compile(fullgraph=True) with and without optional args."""
    from dataclasses import dataclass

    @dataclass
    class _CompileTree:
        tokens: torch.Tensor
        parents: torch.Tensor
        depths: torch.Tensor
        valid_nodes: torch.Tensor
        budget: int

    device = torch.device("cuda:0")
    for nodes in (1, 4):
        tokens = torch.tensor(
            [[10, 20, 30, 40][:nodes], [10, 20, 30, 40][:nodes]],
            dtype=torch.int64,
            device=device,
        )
        parents = torch.tensor(
            [[-1, 0, 0, 2][:nodes], [-1, 0, 0, 2][:nodes]],
            dtype=torch.int32,
            device=device,
        )
        depths = torch.tensor(
            [[0, 1, 1, 2][:nodes], [0, 1, 1, 2][:nodes]],
            dtype=torch.int32,
            device=device,
        )
        valid_nodes = torch.full((2,), nodes, dtype=torch.int32, device=device)
        sampled = torch.tensor(
            [[30, 0, 40, 55][:nodes], [5, 5, 5, 5][:nodes]],
            dtype=torch.int64,
            device=device,
        )
        active = torch.tensor([True, True], device=device)

        def _fn_minimal(tok, par, dep, vn, smp, act):
            tree = _CompileTree(
                tokens=tok, parents=par, depths=dep, valid_nodes=vn, budget=nodes
            )
            res = _run_tree_walk_accept(tree, sampled_tokens=smp, active=act)
            return (
                res.path_len,
                res.path_nodes,
                res.emitted_tokens,
                res.acceptance.survival,
            )

        compiled_min = torch.compile(_fn_minimal, fullgraph=True)
        got_min = compiled_min(tokens, parents, depths, valid_nodes, sampled, active)
        ref_min = _fn_minimal(tokens, parents, depths, valid_nodes, sampled, active)
        for g, r in zip(got_min, ref_min):
            assert torch.equal(g, r)

        limits = torch.full((2,), nodes, dtype=torch.int32, device=device)
        slots = torch.tensor([1, 0], dtype=torch.int32, device=device)
        eos_ids = torch.tensor([[99], [40]], dtype=torch.int64, device=device)
        eos_counts = torch.tensor([1, 1], dtype=torch.int32, device=device)
        dist_ok = torch.ones((2, nodes), dtype=torch.bool, device=device)
        raw_lse = torch.arange(
            1, 1 + 2 * nodes, dtype=torch.float32, device=device
        ).reshape(2, nodes)

        def _fn_full(tok, par, dep, vn, smp, act, lim, sl, eid, ec, dok, lse):
            tree = _CompileTree(
                tokens=tok, parents=par, depths=dep, valid_nodes=vn, budget=nodes
            )
            res = _run_tree_walk_accept(
                tree,
                sampled_tokens=smp,
                active=act,
                token_limits=lim,
                row_slot_ids=sl,
                eos_ids=eid,
                eos_counts=ec,
                dist_ok_per_node=dok,
                raw_lse=lse,
            )
            return res.path_len, res.emitted_tokens, res.path_raw_lse

        compiled_full = torch.compile(_fn_full, fullgraph=True)
        got_full = compiled_full(
            tokens,
            parents,
            depths,
            valid_nodes,
            sampled,
            active,
            limits,
            slots,
            eos_ids,
            eos_counts,
            dist_ok,
            raw_lse,
        )
        ref_full = _fn_full(
            tokens,
            parents,
            depths,
            valid_nodes,
            sampled,
            active,
            limits,
            slots,
            eos_ids,
            eos_counts,
            dist_ok,
            raw_lse,
        )
        for g, r in zip(got_full, ref_full):
            assert torch.equal(g, r)
