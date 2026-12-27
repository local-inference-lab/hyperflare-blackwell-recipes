# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and reference tests for PreparedVPMarkovShortlists."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from b12x.comm import pcie
from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather

from hyperflare_recipes.components import collectives as col_mod
from hyperflare_recipes.components import vp_markov_shortlists as vp_mod
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.vp_markov_shortlists import (
    DEFAULT_NOISE_TOKEN_ID,
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)
from hyperflare_recipes.components.vp_tree_verifier import DEFAULT_MASK_TOKEN_ID


def _cpu_sm_allgather(rank: int = 0, world_size: int = 4, max_bytes: int = 16384):
    return PCIeSmP2PAllGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_bytes=max_bytes,
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging_ptrs=[0x10000 + i * 0x10000 for i in range(world_size)],
        exchange_group=SimpleNamespace(tag="pg"),
        threads=256,
        blocks=32,
    )


def test_vp_markov_shortlists_real_prepared_allgather_transports(monkeypatch):
    """PreparedVPMarkovShortlists allocates 3D rank-major for SmP2P/DMA and 2D batch-major for Dcp/RoCE."""
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    declared = []
    monkeypatch.setattr(
        col_mod, "declare", lambda sess, reqs, **kw: declared.extend(reqs)
    )

    # 1) Real PCIeSmP2PAllGather: compact 64-word single-parent and 256-word mix2, both rank-major 3D.
    sm_rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=16384)
    vp_sm1 = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=sm_rt,
        session=object(),
        coordinator=None,
        name="vp.sm1",
    )
    assert vp_sm1.packet_words == 64
    assert vp_sm1.rank_major is True
    assert vp_sm1.gather is not None and vp_sm1.gather.sm_p2p is True
    assert vp_sm1.gather.output_layout[0] == (4, 2, 64)

    mk_embed = torch.zeros((512, 64), dtype=torch.bfloat16)
    mk_head = torch.zeros((128, 64), dtype=torch.bfloat16)
    vp_sm2 = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        markov_embed=mk_embed,
        markov_head=mk_head,
        parent_mix_k=2,
        runtime=sm_rt,
        session=object(),
        coordinator=None,
        name="vp.sm2",
    )
    assert vp_sm2.packet_words == 256
    assert vp_sm2.rank_major is True
    assert vp_sm2._use_mix2_single_gather is True
    assert vp_sm2.gather is not None and vp_sm2.gather.output_layout[0] == (4, 2, 256)

    # 2) Mocked DmaAllReduce allocates 3D rank-major [world, batch, packet_words].
    class _FakeDmaRuntime(pcie.DmaAllReduce):
        def __init__(self):
            self.world_size = 4
            self.group = SimpleNamespace(tag="pg")

        def should_all_gather(self, _src):
            return True

    dma_rt = _FakeDmaRuntime()
    monkeypatch.setattr(
        pcie, "dma_query_from_metadata", lambda rt, **kw: SimpleNamespace(**kw)
    )
    monkeypatch.setattr(
        pcie,
        "plan",
        lambda q, *, runtime: SimpleNamespace(
            request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    vp_dma = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=dma_rt,
        session=object(),
        coordinator=None,
        name="vp.dma",
    )
    assert vp_dma.packet_words == 64
    assert vp_dma.rank_major is True
    assert vp_dma.gather is not None and vp_dma.gather.dma is True
    assert vp_dma.gather.output_layout[0] == (4, 2, 64)

    # 3) Fixed-width PCIe DcpAllToAll allocates 2D batch-major [batch, world * 256].
    dcp_rt = SimpleNamespace(
        world_size=4,
        device=torch.device("cpu"),
        max_batch_size=16,
        heads_per_rank=4,
        query_head_dim=128,
        total_heads=16,
        exchange_group=SimpleNamespace(tag="pg"),
    )
    monkeypatch.setattr(
        pcie, "query_from_runtime", lambda rt, **kw: SimpleNamespace(**kw)
    )
    vp_dcp = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=dcp_rt,
        session=object(),
        coordinator=None,
        name="vp.dcp",
    )
    assert vp_dcp.packet_words == 256
    assert vp_dcp.rank_major is False
    assert vp_dcp.gather is not None and vp_dcp.gather.output_layout[0] == (2, 1024)


def test_vp_markov_shortlists_shared_gather_derivation_and_fail_closed(monkeypatch):
    """shared_gather derives packet_words and rank_major from output_layout and fails closed on mismatch."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    monkeypatch.setattr(col_mod, "_roce", lambda rt: False)
    monkeypatch.setattr(
        col_mod, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p"
    )
    monkeypatch.setattr(col_mod, "_dma", lambda rt: False)

    # Reusing a 256-word fixed DcpAllToAll shared_gather derives packet_words=256, rank_major=False.
    sg_dcp = SimpleNamespace(
        output_layout=((2, 4 * 256), (4 * 256, 1), torch.float32), runtime=dcp_rt
    )
    vp_dcp = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=dcp_rt,
        shared_gather=sg_dcp,
    )
    assert vp_dcp.packet_words == 256
    assert vp_dcp.rank_major is False

    # Reusing a 256-word rank-major SmP2PAllGather preserves its 256-word width even at parent_mix_k=1.
    sg_sm_256 = SimpleNamespace(
        output_layout=((4, 2, 256), (512, 256, 1), torch.float32),
        sm_p2p=True,
        runtime=sm_p2p_rt,
    )
    vp_sm_256 = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        parent_mix_k=1,
        runtime=sm_p2p_rt,
        shared_gather=sg_sm_256,
    )
    assert vp_sm_256.packet_words == 256
    assert vp_sm_256.rank_major is True

    # Reusing a 64-word rank-major SmP2PAllGather with parent_mix_k=2, top_k=20 disables single-gather mix2 cleanly.
    mk_embed = torch.zeros((512, 64), dtype=torch.bfloat16)
    mk_head = torch.zeros((128, 64), dtype=torch.bfloat16)
    sg_sm_64 = SimpleNamespace(
        output_layout=((4, 2, 64), (128, 64, 1), torch.float32),
        sm_p2p=True,
        runtime=sm_p2p_rt,
    )
    vp_sm_64_mix2 = PreparedVPMarkovShortlists(
        batch=2,
        depth=4,
        local_vocab=128,
        vocab_size=512,
        top_k=20,
        start=0,
        world_size=4,
        device="cpu",
        markov_embed=mk_embed,
        markov_head=mk_head,
        parent_mix_k=2,
        runtime=sm_p2p_rt,
        shared_gather=sg_sm_64,
    )
    assert vp_sm_64_mix2.packet_words == 64
    assert vp_sm_64_mix2.rank_major is True
    assert vp_sm_64_mix2._use_mix2_single_gather is False

    # Undersized shared_gather (32 < 2 + 2*20 = 42) fails closed.
    sg_small = SimpleNamespace(
        output_layout=((4, 2, 32), (64, 32, 1), torch.float32),
        sm_p2p=True,
        runtime=sm_p2p_rt,
    )
    with pytest.raises(ValueError, match="smaller than required"):
        PreparedVPMarkovShortlists(
            batch=2,
            depth=4,
            local_vocab=128,
            vocab_size=512,
            top_k=20,
            start=0,
            world_size=4,
            device="cpu",
            parent_mix_k=1,
            runtime=sm_p2p_rt,
            shared_gather=sg_small,
        )

    # Layout orientation mismatch (2D shared_gather on SmP2PAllGather runtime) fails closed.
    with pytest.raises(ValueError, match="incompatible with runtime"):
        PreparedVPMarkovShortlists(
            batch=2,
            depth=4,
            local_vocab=128,
            vocab_size=512,
            top_k=20,
            start=0,
            world_size=4,
            device="cpu",
            parent_mix_k=1,
            runtime=sm_p2p_rt,
            shared_gather=SimpleNamespace(
                output_layout=((2, 4 * 64), (4 * 64, 1), torch.float32)
            ),
        )

    # Missing output_layout fails closed.
    with pytest.raises(ValueError, match="output_layout"):
        PreparedVPMarkovShortlists(
            batch=2,
            depth=4,
            local_vocab=128,
            vocab_size=512,
            top_k=20,
            start=0,
            world_size=4,
            device="cpu",
            parent_mix_k=1,
            runtime=sm_p2p_rt,
            shared_gather=SimpleNamespace(),
        )

    # Passing both gather_fn and shared_gather fails closed.
    with pytest.raises(ValueError, match="at most one of gather_fn or shared_gather"):
        PreparedVPMarkovShortlists(
            batch=2,
            depth=4,
            local_vocab=128,
            vocab_size=512,
            top_k=20,
            start=0,
            world_size=4,
            device="cpu",
            parent_mix_k=1,
            gather_fn=lambda pkt: pkt.repeat(1, 4),
            shared_gather=sg_sm_64,
        )


@pytest.mark.parametrize("rank_major", [False, True])
@pytest.mark.parametrize(
    ("parent_mix_k", "exact_two_pass", "expected_kernels"),
    [
        (1, False, {vp_mod._vp_markov_shortlist_merge_global_kernel}),
        (
            2,
            False,
            {
                vp_mod._vp_markov_shortlist_merge_global_kernel,
                vp_mod._vp_markov_shortlist_mix2_merge_global_kernel,
            },
        ),
        (
            2,
            True,
            {
                vp_mod._vp_markov_shortlist_merge_global_kernel,
                vp_mod._vp_markov_shortlist_mixM_lse_global_kernel,
            },
        ),
        (
            4,
            False,
            {
                vp_mod._vp_markov_shortlist_merge_global_kernel,
                vp_mod._vp_markov_shortlist_mixM_lse_global_kernel,
            },
        ),
    ],
)
def test_vp_markov_shortlists_global_merge_kernels_propagate_rank_major_and_batch(
    monkeypatch,
    rank_major: bool,
    parent_mix_k: int,
    exact_two_pass: bool,
    expected_kernels: set,
):
    """All three global merge kernels receive BATCH and matching RANK_MAJOR on both 3D and 2D layouts."""
    captured: list[tuple[object, tuple, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    captured.append((kernel, args, kwargs))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)

    batch, depth, world, packet_words = 2, 2, 4, 256
    out_shape = (
        (world, batch, packet_words) if rank_major else (batch, world * packet_words)
    )
    out_stride = torch.zeros(out_shape, dtype=torch.float32).stride()

    class _FakeSharedGather:
        def __init__(self):
            self.output_layout = (out_shape, out_stride, torch.float32)
            self.sm_p2p = rank_major
            self.roce = not rank_major
            self.calls = 0

        def __call__(self, pkt):
            self.calls += 1
            assert tuple(pkt.shape) == (batch, packet_words)
            return torch.zeros(out_shape, dtype=torch.float32)

    sg = _FakeSharedGather()
    mk_embed = torch.zeros((512, 64), dtype=torch.bfloat16)
    mk_head = torch.zeros((128, 64), dtype=torch.bfloat16)
    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=depth,
        local_vocab=128,
        vocab_size=512,
        top_k=16,
        start=0,
        world_size=world,
        device="cpu",
        markov_embed=mk_embed,
        markov_head=mk_head,
        parent_mix_k=parent_mix_k,
        exact_two_pass=exact_two_pass,
        shared_gather=sg,
    )
    assert vp.rank_major is rank_major
    assert vp.packet_words == packet_words

    base_logits = torch.zeros((batch, depth, 128), dtype=torch.float32)
    roots = torch.tensor([1, 2], dtype=torch.int64)
    vp(base_logits, roots, temperatures=0.9)
    assert sg.calls >= 2

    seen = set()
    for kernel, args, kw in captured:
        if kernel in expected_kernels:
            tensor_ids = [id(a) for a in args if isinstance(a, torch.Tensor)]
            assert len(tensor_ids) == len(set(tensor_ids)), (
                f"{kernel} received duplicate tensor operands"
            )
            seen.add(kernel)
            assert kw["BATCH"] == batch
            assert kw["RANK_MAJOR"] is rank_major
    assert seen == expected_kernels


@pytest.mark.parametrize("parent_mix_k", [1, 2, 4])
def test_build_markov_coupled_shortlists_fp8_vs_dense_reference_parity(
    parent_mix_k: int,
):
    """CPU Markov-coupled shortlist reference matches between RowScaledFP8MarkovWeight and dequantized FP32 head."""
    torch.manual_seed(parent_mix_k)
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
        parent_mix_k=parent_mix_k,
        temperatures=0.8,
    )
    lp_ref, ids_ref = build_markov_coupled_shortlists(
        base_logits,
        roots,
        top_k=8,
        markov_root_fn=make_markov_logits_fn(mk_embed, dequant_head),
        parent_mix_k=parent_mix_k,
        temperatures=0.8,
    )
    assert torch.equal(ids_fp8, ids_ref)
    torch.testing.assert_close(lp_fp8, lp_ref, rtol=1e-5, atol=1e-5)


def test_build_markov_coupled_shortlists_excludes_noise_token_on_peaked_distributions():
    """noise_token_id stays excluded at every depth even when underflow clamps other tokens to 1e-30."""
    assert DEFAULT_NOISE_TOKEN_ID == DEFAULT_MASK_TOKEN_ID
    vocab = 16
    base_logits = torch.zeros((2, 3, vocab), dtype=torch.float32)
    base_logits[:, :, 3] = 10.0
    base_logits[:, :, 7] = 9.5

    def zero_mk(toks: torch.Tensor) -> torch.Tensor:
        return torch.zeros((toks.shape[0], vocab), dtype=torch.float32)

    roots = torch.tensor([3, 7], dtype=torch.int64)

    for mix_k in (1, 2, 4):
        lp, ids = build_markov_coupled_shortlists(
            base_logits,
            roots,
            top_k=4,
            markov_root_fn=zero_mk,
            noise_token_id=0,
            parent_mix_k=mix_k,
            temperatures=0.1,
        )
        assert lp.shape == (2, 3, 4)
        assert ids.shape == (2, 3, 4)
        assert not (ids == 0).any().item(), f"noise_token_id=0 leaked at mix_k={mix_k}"
        assert torch.isfinite(lp).all().item()


@pytest.mark.parametrize("fp8", [False, True])
def test_precompute_markov_d0_mutated_output_disjoint_from_inputs(
    monkeypatch, fp8: bool
):
    """precompute_markov_d0 never aliases mutated OutMk with MarkScale or any read-only operand."""
    captured: list[tuple[object, tuple, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    captured.append((kernel, args, kwargs))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)
    vocab, rank = 128, 64
    mk_embed = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    if fp8:
        mk_head = RowScaledFP8MarkovWeight(
            values=torch.zeros((vocab, rank), dtype=torch.float8_e4m3fn),
            scale=torch.ones((vocab,), dtype=torch.float32),
        )
    else:
        mk_head = torch.zeros((vocab, rank), dtype=torch.bfloat16)

    vp = PreparedVPMarkovShortlists(
        batch=2,
        depth=2,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=8,
        start=0,
        world_size=1,
        device="cpu",
        markov_embed=mk_embed,
        markov_head=mk_head,
    )
    dst = vp.precompute_markov_d0(torch.tensor([1, 2], dtype=torch.int64))
    assert dst is not None
    assert len(captured) == 1
    kernel, args, kw = captured[0]
    assert kernel is vp_mod._vp_markov_precompute_d0_kernel
    assert kw["FP8"] is fp8
    out_arg = args[4]
    assert out_arg is dst
    input_ids = {id(a) for a in args[:4] if isinstance(a, torch.Tensor)}
    assert id(out_arg) not in input_ids
