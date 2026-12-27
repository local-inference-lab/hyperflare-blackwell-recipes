# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for L2-pinned PreparedVPMarkovShortlists across single-rank and multi-rank layouts."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def _pack_ranks(rank_pkts: list[torch.Tensor], *, rank_major: bool) -> torch.Tensor:
    if rank_major:
        return torch.stack(rank_pkts, dim=0).contiguous()
    return torch.cat(rank_pkts, dim=-1).contiguous()


def _run_simulated_tp_shortlists(
    *,
    base_logits: torch.Tensor,
    root_tokens: torch.Tensor,
    mk_embed: torch.Tensor,
    head_full: torch.Tensor,
    world: int,
    top_k: int,
    parent_mix_k: int,
    exact_two_pass: bool,
    rank_major: bool,
    temperature: float,
    precompute_d0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, depth, vocab = base_logits.shape
    local_vocab = vocab // world
    device = base_logits.device
    shards = [
        base_logits[:, :, r * local_vocab : (r + 1) * local_vocab].contiguous()
        for r in range(world)
    ]
    head_shards = [
        head_full[r * local_vocab : (r + 1) * local_vocab].contiguous()
        for r in range(world)
    ]

    # Run depth by depth across all simulated ranks so every AllGather exchanges real per-rank packets.
    vps = [
        PreparedVPMarkovShortlists(
            batch=batch,
            depth=depth,
            local_vocab=local_vocab,
            vocab_size=vocab,
            top_k=top_k,
            start=r * local_vocab,
            world_size=world,
            device=device,
            markov_embed=mk_embed,
            markov_head=head_shards[r],
            parent_mix_k=parent_mix_k,
            exact_two_pass=exact_two_pass,
            gather_fn=lambda pkt: _pack_ranks([pkt] * world, rank_major=rank_major),
        )
        for r in range(world)
    ]

    states = [vp._allocate_state(depth, device) for vp in vps]
    precomp = [
        vp.precompute_markov_d0(root_tokens) if precompute_d0 else None for vp in vps
    ]
    roots64 = (
        root_tokens.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
    )

    for d in range(depth):
        # Capture per-rank gather packets on pass 1 (and pass 2 for exact two-pass mixM).
        call_packets: list[list[torch.Tensor]] = []

        def _capture_round(step_idx: int, prev_pkts: list[list[torch.Tensor]]):
            cur_pkts: list[torch.Tensor] = []
            for r, vp in enumerate(vps):
                seen = {"count": 0}
                st = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else None)
                    for k, v in states[r].items()
                }

                def _g(pkt, seen=seen, prev_pkts=prev_pkts, cur_pkts=cur_pkts):
                    idx = seen["count"]
                    seen["count"] += 1
                    if idx < len(prev_pkts):
                        return _pack_ranks(prev_pkts[idx], rank_major=rank_major)
                    if idx == len(prev_pkts):
                        cur_pkts.append(pkt.clone())
                    return _pack_ranks([pkt] * world, rank_major=rank_major)

                vp._gather_fn = _g
                vp._run_depth(
                    d,
                    depth,
                    shards[r],
                    roots64,
                    state=st,
                    has_temps=False,
                    temps_t=roots64,
                    fixed_temp=temperature,
                    precomputed_markov_d0=precomp[r],
                )
            return cur_pkts

        # Determine number of gathers for this depth (1 for single-parent / mix2 single-gather; 2 for exact mixM).
        num_gathers = (
            1 if (d == 0 or parent_mix_k == 1 or vps[0]._use_mix2_single_gather) else 2
        )
        for g_idx in range(num_gathers):
            call_packets.append(_capture_round(g_idx, call_packets))

        # Replay this depth cleanly on every rank with exact gathered packets from all ranks.
        for r, vp in enumerate(vps):
            seen = {"count": 0}

            def _replay_g(_pkt, seen=seen, call_packets=call_packets):
                idx = seen["count"]
                seen["count"] += 1
                return _pack_ranks(call_packets[idx], rank_major=rank_major)

            vp._gather_fn = _replay_g
            vp._run_depth(
                d,
                depth,
                shards[r],
                roots64,
                state=states[r],
                has_temps=False,
                temps_t=roots64,
                fixed_temp=temperature,
                precomputed_markov_d0=precomp[r],
            )

    out_lp = states[0]["out_lp"]
    out_ids = states[0]["out_ids"]
    assert out_lp is not None and out_ids is not None
    return out_lp, out_ids


@pytest.mark.parametrize("parent_mix_k", [1, 2, 4])
@pytest.mark.parametrize("fp8", [False, True])
def test_vp_markov_shortlists_cuda_matches_exact_reference(
    parent_mix_k: int, fp8: bool
):
    """PreparedVPMarkovShortlists matches exact marginal parent mixture reference on CUDA."""
    torch.manual_seed(17 + parent_mix_k)
    device = torch.device("cuda:0")
    batch, depth, vocab, rank, top_k = 2, 4, 1024, 64, 16

    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    raw_head = torch.randn((vocab, rank), dtype=torch.float32, device=device) * 0.25
    if fp8:
        scale = raw_head.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        vals = (raw_head / scale[:, None]).to(torch.float8_e4m3fn).contiguous()
        head = RowScaledFP8MarkovWeight(values=vals, scale=scale.contiguous())
    else:
        head = raw_head.to(torch.bfloat16).contiguous()

    base_logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    root_tokens = torch.tensor([5, 42], dtype=torch.int64, device=device)

    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=depth,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=top_k,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=head,
        parent_mix_k=parent_mix_k,
    )
    precomp_d0 = vp.precompute_markov_d0(root_tokens)
    got_lp, got_ids = vp(
        base_logits, root_tokens, temperatures=0.9, precomputed_markov_d0=precomp_d0
    )
    if isinstance(head, torch.Tensor):

        def ref_fn(toks: torch.Tensor) -> torch.Tensor:
            return F.linear(
                F.embedding(toks.to(torch.int64), mk_embed).float(), head.float()
            )
    else:
        ref_fn = make_markov_logits_fn(mk_embed, head)
    ref_lp, ref_ids = build_markov_coupled_shortlists(
        base_logits,
        root_tokens,
        top_k=top_k,
        markov_root_fn=ref_fn,
        parent_mix_k=parent_mix_k,
        temperatures=0.9,
    )
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_lp, ref_lp, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("rank_major", [False, True])
@pytest.mark.parametrize(
    ("parent_mix_k", "exact_two_pass"),
    [(1, False), (2, True), (4, False)],
)
def test_vp_markov_shortlists_tp4_exact_parity_batch_and_rank_major(
    rank_major: bool,
    parent_mix_k: int,
    exact_two_pass: bool,
):
    """Multi-rank TP4 PreparedVPMarkovShortlists matches exact reference for batch > 1 in both layouts and tree_reduce."""
    torch.manual_seed(101 + parent_mix_k)
    device = torch.device("cuda:0")
    batch, depth, world, local_vocab, rank, top_k = 2, 3, 4, 5120, 64, 16
    vocab = world * local_vocab

    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    head = (
        torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    base_logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    root_tokens = torch.tensor([11, 777], dtype=torch.int64, device=device)

    got_lp, got_ids = _run_simulated_tp_shortlists(
        base_logits=base_logits,
        root_tokens=root_tokens,
        mk_embed=mk_embed,
        head_full=head,
        world=world,
        top_k=top_k,
        parent_mix_k=parent_mix_k,
        exact_two_pass=exact_two_pass,
        rank_major=rank_major,
        temperature=0.9,
        precompute_d0=(parent_mix_k == 1),
    )

    def ref_fn(toks: torch.Tensor) -> torch.Tensor:
        return F.linear(
            F.embedding(toks.to(torch.int64), mk_embed).float(), head.float()
        )

    ref_lp, ref_ids = build_markov_coupled_shortlists(
        base_logits,
        root_tokens,
        top_k=top_k,
        markov_root_fn=ref_fn,
        parent_mix_k=parent_mix_k,
        temperatures=0.9,
    )
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_lp, ref_lp, rtol=1e-4, atol=1e-4)


def test_vp_markov_shortlists_tp4_mix2_single_gather_rank_major_matches_batch_major():
    """Single-gather mix2 heuristic produces bit-identical results across batch-major and rank-major TP4 layouts."""
    torch.manual_seed(202)
    device = torch.device("cuda:0")
    batch, depth, world, local_vocab, rank, top_k = 2, 3, 4, 5120, 64, 16
    vocab = world * local_vocab

    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    head = (
        torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    base_logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    root_tokens = torch.tensor([13, 999], dtype=torch.int64, device=device)

    lp_bm, ids_bm = _run_simulated_tp_shortlists(
        base_logits=base_logits,
        root_tokens=root_tokens,
        mk_embed=mk_embed,
        head_full=head,
        world=world,
        top_k=top_k,
        parent_mix_k=2,
        exact_two_pass=False,
        rank_major=False,
        temperature=0.9,
    )
    lp_rm, ids_rm = _run_simulated_tp_shortlists(
        base_logits=base_logits,
        root_tokens=root_tokens,
        mk_embed=mk_embed,
        head_full=head,
        world=world,
        top_k=top_k,
        parent_mix_k=2,
        exact_two_pass=False,
        rank_major=True,
        temperature=0.9,
    )
    assert torch.equal(ids_rm, ids_bm)
    torch.testing.assert_close(lp_rm, lp_bm, rtol=0, atol=0)


@pytest.mark.parametrize("fp8", [False, True])
def test_precompute_markov_d0_torch_compile_fullgraph_cuda(fp8: bool):
    """PreparedVPMarkovShortlists.precompute_markov_d0 compiles cleanly with torch.compile(fullgraph=True)."""
    torch.manual_seed(77 + int(fp8))
    device = torch.device("cuda:0")
    batch, vocab, rank = 2, 1024, 64
    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    raw_head = torch.randn((vocab, rank), dtype=torch.float32, device=device) * 0.25
    if fp8:
        scale = raw_head.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        vals = (raw_head / scale[:, None]).to(torch.float8_e4m3fn).contiguous()
        head = RowScaledFP8MarkovWeight(values=vals, scale=scale.contiguous())
    else:
        head = raw_head.to(torch.bfloat16).contiguous()

    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=2,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=16,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=head,
    )
    roots = torch.tensor([5, 42], dtype=torch.int64, device=device)
    compiled = torch.compile(lambda r: vp.precompute_markov_d0(r), fullgraph=True)
    got = compiled(roots)
    ref = vp.precompute_markov_d0(roots)
    assert got is not None and ref is not None
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
