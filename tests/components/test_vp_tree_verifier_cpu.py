# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and mathematical reference tests for SM120 decode and speculative primitives."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.dual_bf16_gemv import dual_bf16_gemv_supported
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)
from hyperflare_recipes.components.vp_tree_verifier import (
    PreparedVPTreeVerifier,
    gumbel32_cpu,
    map_tree_sample_indices_to_accepted_path,
    murmur3_hash32_cpu,
    sample_and_match_tree_verify,
)


def _dummy_tree(tokens, parents, depths, valid_nodes, budget=None):
    t = torch.tensor(tokens, dtype=torch.int64)
    p = torch.tensor(parents, dtype=torch.int32)
    d = torch.tensor(depths, dtype=torch.int32)
    v = torch.tensor(valid_nodes, dtype=torch.int32)
    return SimpleNamespace(tokens=t, parents=p, depths=d, valid_nodes=v, budget=budget or t.shape[1])


def test_murmur3_and_gumbel32_cpu_determinism_and_finiteness():
    """CPU reference MurmurHash3 + Gumbel(0, 1) draws are deterministic, finite, and coordinate-sensitive."""
    seeds = torch.tensor([[12345], [67890]], dtype=torch.int64)
    pos = torch.tensor([[10], [10]], dtype=torch.int64)
    toks = torch.arange(32, dtype=torch.int64)[None, :]

    h1 = murmur3_hash32_cpu(seeds, pos, toks)
    h2 = murmur3_hash32_cpu(seeds, pos, toks)
    assert torch.equal(h1, h2)
    assert not torch.equal(h1[0], h1[1])

    g1 = gumbel32_cpu(seeds, pos, toks)
    g2 = gumbel32_cpu(seeds, pos, toks)
    assert torch.equal(g1, g2)
    assert torch.isfinite(g1).all()
    assert g1.dtype == torch.float32


def test_sample_and_match_tree_verify_cpu_walk_eos_limits_and_inactive():
    """CPU tree verifier matches deepest valid child, enforces EOS/token_limits, and blanks inactive rows."""
    # Batch 2, 4 nodes:
    # row 0: root=10 -> node 1 (tok=20, parent=0), node 2 (tok=30, parent=0), node 3 (tok=40, parent=2)
    # row 1: inactive
    tree = _dummy_tree(
        tokens=[[10, 20, 30, 40], [10, 20, 30, 40]],
        parents=[[-1, 0, 0, 2], [-1, 0, 0, 2]],
        depths=[[0, 1, 1, 2], [0, 1, 1, 2]],
        valid_nodes=[4, 4],
    )
    vocab = 64
    logits = torch.full((2, 4, vocab), -10.0, dtype=torch.float32)
    # Greedy (T=0.0): node 0 picks 30 (matches node 2), node 2 picks 40 (matches node 3), node 3 picks 55 (bonus).
    logits[0, 0, 30] = 10.0
    logits[0, 2, 40] = 10.0
    logits[0, 3, 55] = 10.0
    logits[1, :, 5] = 10.0

    res = sample_and_match_tree_verify(
        tree,
        seeds=torch.tensor([1, 2], dtype=torch.int64),
        root_positions=torch.tensor([5, 5], dtype=torch.int64),
        active=torch.tensor([True, False]),
        target_logits=logits,
        temperature=0.0,
        compute_carry_top8=True,
    )
    assert res.path_len.tolist() == [3, 0]
    assert res.path_nodes[0, :3].tolist() == [0, 2, 3]
    assert res.emitted_tokens[0, :3].tolist() == [30, 40, 55]
    assert res.path_input_tokens[0, :3].tolist() == [10, 30, 40]
    assert res.terminal_node[0].item() == 3
    assert res.bonus_tokens[0].item() == 55
    assert res.carry_top8_ids is not None and res.carry_top8_ids.shape == (2, 4, 8)
    assert res.carry_top8_probs is not None and res.carry_top8_probs.shape == (2, 4, 8)

    # EOS truncation at token 40 stops after emitting [30, 40] (path_len=2).
    res_eos = sample_and_match_tree_verify(
        tree,
        seeds=torch.tensor([1, 2], dtype=torch.int64),
        root_positions=torch.tensor([5, 5], dtype=torch.int64),
        active=torch.tensor([True, False]),
        target_logits=logits,
        temperature=0.0,
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        eos_ids=torch.tensor([[40], [40]], dtype=torch.int64),
        eos_counts=torch.tensor([1, 1], dtype=torch.int32),
        compute_carry_top8=False,
    )
    assert res_eos.path_len.tolist() == [2, 0]
    assert res_eos.emitted_tokens[0, :2].tolist() == [30, 40]

    # Sample index remapping follows path_nodes along accepted path.
    sample_idx = torch.arange(8, dtype=torch.int64)
    mapped = map_tree_sample_indices_to_accepted_path(sample_idx, res.path_nodes, batch=2, width=4)
    assert mapped[:3].tolist() == [0, 2, 3]


def test_prepared_vp_tree_verifier_cpu_geometry_contract():
    """PreparedVPTreeVerifier chooses 1024/2048 unfiltered fused tiles vs 256 filtered tiles."""
    v_small = PreparedVPTreeVerifier(
        batch=1,
        nodes=8,
        local_vocab=32320,
        vocab_size=129280,
        start=0,
        world_size=1,
        device="cpu",
        apply_filters=False,
    )
    assert v_small.score_block == 1024
    assert v_small.fuse_summary is True
    assert v_small.partial_words == 5
    assert v_small.arrival_counts is not None and v_small.arrival_counts.shape == (8,)

    v_large = PreparedVPTreeVerifier(
        batch=16,
        nodes=8,
        local_vocab=32320,
        vocab_size=129280,
        start=0,
        world_size=1,
        device="cpu",
        apply_filters=False,
    )
    assert v_large.score_block == 2048
    assert v_large.fuse_summary is True
    assert v_large.arrival_counts is not None and v_large.arrival_counts.shape == (128,)

    v_filt = PreparedVPTreeVerifier(
        batch=4,
        nodes=8,
        local_vocab=32320,
        vocab_size=129280,
        start=0,
        world_size=1,
        device="cpu",
        requests=SimpleNamespace(),
        apply_filters=True,
    )
    assert v_filt.score_block == 256
    assert v_filt.fuse_summary is False
    assert v_filt.partial_words == 6
    assert v_filt.arrival_counts is None


def test_vp_markov_shortlists_packet_width_and_cpu_reference_parity(monkeypatch):
    """PreparedVPMarkovShortlists resolves packet widths cleanly via collectives and matches dense/FP8 reference."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    monkeypatch.setattr(collectives, "_roce", lambda rt: False)
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p")
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    # Fixed PCIe channel with shared_gather still resolves exact 256-word channel width.
    shared_dummy = SimpleNamespace()
    vp_dcp = PreparedVPMarkovShortlists(
        batch=1,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=dcp_rt,
        shared_gather=shared_dummy,
    )
    assert vp_dcp.packet_words == 256

    # SmP2PAllGather with shared_gather keeps compact 64-word single-parent packet.
    vp_sm = PreparedVPMarkovShortlists(
        batch=1,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=sm_p2p_rt,
        shared_gather=shared_dummy,
    )
    assert vp_sm.packet_words == 64

    # CPU Markov-coupled shortlist reference parity between dense tensor and RowScaledFP8MarkovWeight.
    torch.manual_seed(0)
    vocab, rank = 128, 64
    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16) * 0.25
    raw_head = torch.randn((vocab, rank), dtype=torch.float32) * 0.25
    row_scale = raw_head.abs().amax(dim=1).clamp_min(1e-6) / 448.0
    fp8_vals = (raw_head / row_scale[:, None]).to(torch.float8_e4m3fn).contiguous()
    fp8_head = RowScaledFP8MarkovWeight(values=fp8_vals, scale=row_scale.contiguous())
    dequant_head = (fp8_vals.float() * row_scale[:, None]).to(torch.float32)

    base_logits = torch.randn((2, 3, vocab), dtype=torch.float32)
    roots = torch.tensor([3, 17], dtype=torch.int64)
    lp_fp8, ids_fp8 = build_markov_coupled_shortlists(
        base_logits,
        roots,
        top_k=8,
        markov_root_fn=make_markov_logits_fn(mk_embed, fp8_head),
        parent_mix_k=2,
        temperatures=0.8,
    )
    lp_ref, ids_ref = build_markov_coupled_shortlists(
        base_logits,
        roots,
        top_k=8,
        markov_root_fn=make_markov_logits_fn(mk_embed, dequant_head),
        parent_mix_k=2,
        temperatures=0.8,
    )
    assert torch.equal(ids_fp8, ids_ref)
    torch.testing.assert_close(lp_fp8, lp_ref, rtol=1e-5, atol=1e-5)


def test_dual_bf16_gemv_supported_cpu_and_shape_guards():
    """dual_bf16_gemv_supported rejects CPU tensors, invalid row caps, and unaligned shapes."""
    wa = torch.zeros((512, 128), dtype=torch.bfloat16)
    wb = torch.zeros((512, 128), dtype=torch.bfloat16)
    assert dual_bf16_gemv_supported("cpu", 8, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 0, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 33, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 8, 96, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 8, 128, wa, wb, source_dtype=torch.float32) is False
