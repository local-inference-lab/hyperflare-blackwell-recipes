# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and mathematical reference tests for VP tree verifier and DualBf16 projection."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from b12x.comm import pcie
from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather

from hyperflare_recipes.components import collectives as col_mod
from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components import vocabulary_filter as vf_mod
from hyperflare_recipes.components import vp_tree_verifier as vt_mod
from hyperflare_recipes.components.dual_bf16_gemv import (
    PreparedDualBf16Projection,
    dual_bf16_gemv_supported,
)
from hyperflare_recipes.components.vp_tree_verifier import (
    DEFAULT_CARRY_BLOCK,
    PreparedVPTreeVerifier,
    _run_tree_walk_accept,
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
    return SimpleNamespace(
        tokens=t, parents=p, depths=d, valid_nodes=v, budget=budget or t.shape[1]
    )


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


def test_sample_and_match_tree_verify_cpu_walk_eos_limits_carry_and_raw_lse():
    """CPU tree verifier matches deepest valid child, enforces EOS/limits/carry_block, and masks path_raw_lse."""
    assert DEFAULT_CARRY_BLOCK == 8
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
    assert res.carry_src_rows.shape == (2, DEFAULT_CARRY_BLOCK)
    assert res.carry_top8_ids is not None and res.carry_top8_ids.shape == (2, 4, 8)
    assert res.carry_top8_probs is not None and res.carry_top8_probs.shape == (2, 4, 8)

    # EOS truncation at token 40 stops after emitting [30, 40] (path_len=2) and maps trailing path_raw_lse to node 0.
    raw_lse = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32
    )
    res_eos = _run_tree_walk_accept(
        tree,
        sampled_tokens=torch.tensor([[30, 0, 40, 55], [5, 5, 5, 5]], dtype=torch.int64),
        active=torch.tensor([True, False]),
        row_slot_ids=torch.tensor([1, 0], dtype=torch.int32),
        eos_ids=torch.tensor([[99], [40]], dtype=torch.int64),
        eos_counts=torch.tensor([1, 1], dtype=torch.int32),
        raw_lse=raw_lse,
    )
    assert res_eos.path_len.tolist() == [2, 0]
    assert res_eos.emitted_tokens[0, :2].tolist() == [30, 40]
    assert res_eos.path_nodes[0].tolist() == [0, 2, 0, 0]
    assert res_eos.path_raw_lse is not None
    assert res_eos.path_raw_lse[0].tolist() == [1.0, 3.0, 1.0, 1.0]
    assert res_eos.path_raw_lse[1].tolist() == [5.0, 5.0, 5.0, 5.0]

    # Sample index remapping follows path_nodes along accepted path, including non-contiguous slices.
    sample_idx = torch.arange(8, dtype=torch.int64)
    mapped = map_tree_sample_indices_to_accepted_path(
        sample_idx, res.path_nodes, batch=2, width=4
    )
    assert mapped[:3].tolist() == [0, 2, 3]
    non_contig = torch.arange(16, dtype=torch.int64).reshape(2, 8)[:, ::2]
    assert not non_contig.is_contiguous()
    mapped_nc = map_tree_sample_indices_to_accepted_path(
        non_contig, res.path_nodes, batch=2, width=4
    )
    assert mapped_nc[:3].tolist() == [0, 4, 6]
    with pytest.raises(ValueError, match="path_nodes must have shape"):
        map_tree_sample_indices_to_accepted_path(
            sample_idx, res.path_nodes[:, :3], batch=2, width=4
        )
    with pytest.raises(ValueError, match="base_sample_indices must have"):
        map_tree_sample_indices_to_accepted_path(
            sample_idx[:6], res.path_nodes, batch=2, width=4
        )

    # carry_block < 1 and bool are rejected across public and internal entry points.
    for bad_carry in (0, -1, False):
        with pytest.raises(ValueError, match="carry_block"):
            sample_and_match_tree_verify(
                tree,
                seeds=torch.tensor([1, 2], dtype=torch.int64),
                root_positions=torch.tensor([5, 5], dtype=torch.int64),
                active=torch.tensor([True, False]),
                target_logits=logits,
                carry_block=bad_carry,
            )


def test_prepared_vp_tree_verifier_cpu_geometry_and_validation_contracts():
    """PreparedVPTreeVerifier chooses 1024/2048 unfiltered fused tiles vs 256 filtered tiles and validates args."""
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

    # Applying filters with world_size > 1 and gather_fn without filter_gather_fn fails in __init__.
    with pytest.raises(ValueError, match="filter_gather_fn"):
        PreparedVPTreeVerifier(
            batch=2,
            nodes=4,
            local_vocab=128,
            vocab_size=512,
            start=0,
            world_size=4,
            device="cpu",
            requests=SimpleNamespace(),
            apply_filters=True,
            gather_fn=lambda pkt: pkt.repeat(1, 4),
            filter_gather_fn=None,
        )


def test_prepared_vp_tree_verifier_eos_slots_and_carry_block_contract(monkeypatch):
    """PreparedVPTreeVerifier.__call__ resolves EOS RowSlotIds from caller slots (never tree.depths) and enforces carry_block."""
    captured: list[tuple[object, tuple, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    captured.append((kernel, args, kwargs))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)

    verifier = PreparedVPTreeVerifier(
        batch=2,
        nodes=4,
        local_vocab=64,
        vocab_size=64,
        start=0,
        world_size=1,
        device="cpu",
        requests=None,
        apply_filters=False,
    )
    tree = _dummy_tree(
        tokens=[[10, 20, 30, 40], [10, 20, 30, 40]],
        parents=[[-1, 0, 0, 2], [-1, 0, 0, 2]],
        depths=[[0, 1, 1, 2], [0, 1, 1, 2]],
        valid_nodes=[4, 4],
    )
    logits = torch.zeros((2, 4, 64), dtype=torch.float32)
    seeds = torch.tensor([1, 2], dtype=torch.int64)
    root_pos = torch.tensor([10, 20], dtype=torch.int64)
    active = torch.tensor([True, True])
    eos_ids = torch.full((12, 2), -1, dtype=torch.int64)
    eos_ids[5, 0] = 40
    eos_counts = torch.zeros((12,), dtype=torch.int32)
    eos_counts[5] = 1

    # Passing eos_ids or eos_counts with slots=None must fail closed.
    with pytest.raises(ValueError, match="requires runtime slots"):
        verifier(
            tree,
            logits,
            seeds=seeds,
            root_positions=root_pos,
            active=active,
            slots=None,
            eos_ids=eos_ids,
            eos_counts=eos_counts,
        )
    with pytest.raises(ValueError, match="requires runtime slots"):
        verifier(
            tree,
            logits,
            seeds=seeds,
            root_positions=root_pos,
            active=active,
            slots=None,
            eos_counts=eos_counts,
        )

    # carry_block < 1 must fail closed.
    for bad_carry in (0, -2, False):
        with pytest.raises(ValueError, match="carry_block"):
            verifier(
                tree,
                logits,
                seeds=seeds,
                root_positions=root_pos,
                active=active,
                carry_block=bad_carry,
            )

    # With caller slots distinct from tree.depths, _vp_tree_pick_and_walk_kernel receives caller slots and DEFAULT_CARRY_BLOCK.
    caller_slots = torch.tensor([5, 9], dtype=torch.int32)
    res = verifier(
        tree,
        logits,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        slots=caller_slots,
        eos_ids=eos_ids,
        eos_counts=eos_counts,
    )
    assert res.carry_src_rows.shape == (2, DEFAULT_CARRY_BLOCK)
    pick_calls = [
        item for item in captured if item[0] is vt_mod._vp_tree_pick_and_walk_kernel
    ]
    assert len(pick_calls) == 1
    _, pick_args, pick_kwargs = pick_calls[0]
    row_slot_ids_arg = pick_args[8]
    assert torch.equal(row_slot_ids_arg, caller_slots)
    assert not torch.equal(row_slot_ids_arg, tree.depths.reshape(-1)[:2])
    assert pick_kwargs["HAS_EOS"] is True
    assert pick_kwargs["CARRY_BLOCK"] == DEFAULT_CARRY_BLOCK
    assert pick_kwargs["ROWS"] == 8
    assert pick_kwargs["RANK_MAJOR"] is False


def test_prepared_vp_tree_verifier_allgather_rank_major_transports_and_filters(
    monkeypatch,
):
    """PreparedVPTreeVerifier constructs rank-major PreparedAllGather for SmP2P/DMA and adapts filter_scores."""
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    declared = []
    monkeypatch.setattr(
        col_mod, "declare", lambda sess, reqs, **kw: declared.extend(reqs)
    )

    # 1) Real PCIeSmP2PAllGather with apply_filters=False and apply_filters=True (no has_gate=True rejection).
    sm_rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=16384)
    fake_requests = SimpleNamespace(
        parameters=torch.zeros((8, 6), dtype=torch.float32),
        top_k=torch.zeros((8,), dtype=torch.int32),
        histogram=torch.zeros((8, 256), dtype=torch.int32),
        grammar_mask=torch.zeros((8, 8), dtype=torch.int32),
        grammar_enabled=torch.zeros((8,), dtype=torch.int32),
        capacity=8,
    )
    v_sm = PreparedVPTreeVerifier(
        batch=2,
        nodes=4,
        local_vocab=64,
        vocab_size=256,
        start=0,
        world_size=4,
        device="cpu",
        requests=fake_requests,
        apply_filters=True,
        runtime=sm_rt,
        session=object(),
        coordinator=None,
        name="vt.sm",
    )
    assert v_sm.rank_major is True
    assert v_sm.gather is not None
    assert v_sm.gather.sm_p2p is True
    assert v_sm.gather.output_layout[0] == (4, 8, 32)
    assert v_sm.filter_gather is not None
    assert v_sm.filter_gather.sm_p2p is True
    assert v_sm.filter_gather.gated is False
    assert v_sm.filter_gather.output_layout[0] == (4, 8, 32)

    # 2) Mocked DmaAllReduce allocates 3D rank-major [world, rows, 32].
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
    v_dma = PreparedVPTreeVerifier(
        batch=2,
        nodes=4,
        local_vocab=64,
        vocab_size=256,
        start=0,
        world_size=4,
        device="cpu",
        runtime=dma_rt,
        session=object(),
        coordinator=None,
        name="vt.dma",
    )
    assert v_dma.rank_major is True
    assert v_dma.gather is not None and v_dma.gather.dma is True
    assert v_dma.gather.output_layout[0] == (4, 8, 32)

    # 3) Exercise rank-major apply_filters=True orchestration: filter_scores sees batch-major [rows, world*32],
    #    while _vp_tree_pick_and_walk_kernel receives rank-major [world, rows, 32] with RANK_MAJOR=True.
    captured_kernels: list[tuple[object, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    captured_kernels.append((kernel, kwargs))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)
    seen_filter_shapes: list[tuple[int, ...]] = []

    def _fake_filter_scores(
        scores, indices, partials, records, slots, params, top_k, gather, **kw
    ):
        seen_filter_shapes.append(tuple(records.shape))
        radix_out = torch.empty_like(records)
        g_out = gather(
            torch.zeros((8, 32), dtype=torch.float32),
            output=radix_out,
            gate=torch.ones((1,), dtype=torch.int32),
        )
        seen_filter_shapes.append(tuple(g_out.shape))
        return torch.ones((1,), dtype=torch.int32)

    monkeypatch.setattr(vf_mod, "filter_scores", _fake_filter_scores)
    v_sm.gather = lambda src, **kw: torch.zeros((4, 8, 32), dtype=torch.float32)
    v_sm.filter_gather = lambda src, **kw: torch.zeros((4, 8, 32), dtype=torch.float32)

    tree = _dummy_tree(
        tokens=[[10, 20, 30, 40], [10, 20, 30, 40]],
        parents=[[-1, 0, 0, 2], [-1, 0, 0, 2]],
        depths=[[0, 1, 1, 2], [0, 1, 1, 2]],
        valid_nodes=[4, 4],
    )
    v_sm(
        tree,
        torch.zeros((2, 4, 64), dtype=torch.float32),
        seeds=torch.tensor([1, 2], dtype=torch.int64),
        root_positions=torch.tensor([5, 5], dtype=torch.int64),
        active=torch.tensor([True, True]),
        slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert seen_filter_shapes == [(8, 128), (8, 128)]
    reduce_calls = [
        kw
        for kernel, kw in captured_kernels
        if kernel is vt_mod._vp_tree_reduce_summary_kernel
    ]
    assert len(reduce_calls) == 2
    assert reduce_calls[1]["HAS_GATE"] is False
    pick_calls = [
        kw
        for kernel, kw in captured_kernels
        if kernel is vt_mod._vp_tree_pick_and_walk_kernel
    ]
    assert len(pick_calls) == 1
    assert pick_calls[0]["RANK_MAJOR"] is True
    assert pick_calls[0]["ROWS"] == 8

    # 4) Gated filter_gather receives a zero-initialized output buffer distinct from gathered1.
    gated_outputs: list[tuple[torch.Tensor | None, torch.Tensor]] = []
    v_sm.rank_major = False
    gathered1_sentinel = torch.full((8, 128), 7.0, dtype=torch.float32)
    v_sm.gather = lambda src, **kw: gathered1_sentinel

    class _FakeGatedFilterGather:
        gated = True

        def __call__(self, src, output=None, gate=None):
            gated_outputs.append((output, src))
            return (
                output
                if output is not None
                else torch.zeros((8, 128), dtype=torch.float32)
            )

    v_sm.filter_gather = _FakeGatedFilterGather()
    v_sm(
        tree,
        torch.zeros((2, 4, 64), dtype=torch.float32),
        seeds=torch.tensor([1, 2], dtype=torch.int64),
        root_positions=torch.tensor([5, 5], dtype=torch.int64),
        active=torch.tensor([True, True]),
        slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    # Last filter_gather call is the post-filter summary2 exchange (after filter_scores radix calls).
    last_out, _ = gated_outputs[-1]
    assert last_out is not None
    assert last_out is not gathered1_sentinel
    assert tuple(last_out.shape) == (8, 128)
    assert torch.count_nonzero(last_out).item() == 0


def test_run_tree_walk_accept_wrap_triton_mutated_outputs_disjoint(monkeypatch):
    """_run_tree_walk_accept passes mutually disjoint mutated output operands under FakeTensor CUDA tracing."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    captured: list[tuple[object, tuple, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    captured.append((kernel, args, kwargs))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)

    with FakeTensorMode():
        for nodes in (1, 4):
            tree = SimpleNamespace(
                tokens=torch.zeros((2, nodes), dtype=torch.int64, device="cuda"),
                parents=torch.full((2, nodes), -1, dtype=torch.int32, device="cuda"),
                depths=torch.zeros((2, nodes), dtype=torch.int32, device="cuda"),
                valid_nodes=torch.full((2,), nodes, dtype=torch.int32, device="cuda"),
                budget=nodes,
            )
            sampled = torch.zeros((2, nodes), dtype=torch.int64, device="cuda")
            active = torch.ones((2,), dtype=torch.bool, device="cuda")
            _run_tree_walk_accept(tree, sampled_tokens=sampled, active=active)
            _run_tree_walk_accept(
                tree,
                sampled_tokens=sampled,
                active=active,
                token_limits=torch.full((2,), nodes, dtype=torch.int32, device="cuda"),
                row_slot_ids=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                eos_ids=torch.zeros((4, 2), dtype=torch.int64, device="cuda"),
                eos_counts=torch.zeros((4,), dtype=torch.int32, device="cuda"),
                dist_ok_per_node=torch.ones(
                    (2, nodes), dtype=torch.bool, device="cuda"
                ),
                raw_lse=torch.zeros((2, nodes), dtype=torch.float32, device="cuda"),
            )

    assert len(captured) == 4
    for kernel, args, _kw in captured:
        assert kernel is vt_mod._tree_walk_accept_kernel
        input_ids = {id(a) for a in args[:11] if isinstance(a, torch.Tensor)}
        output_ids = [id(a) for a in args[11:] if isinstance(a, torch.Tensor)]
        assert len(output_ids) == 12
        assert len(output_ids) == len(set(output_ids))
        assert input_ids.isdisjoint(output_ids)


def test_dual_bf16_gemv_synchronous_and_side_stream_contract(monkeypatch):
    """PreparedDualBf16Projection validates shapes and dtypes synchronously and registers paired side_streams.Task runners."""
    # CPU and shape guards on dual_bf16_gemv_supported.
    wa = torch.zeros((512, 128), dtype=torch.bfloat16)
    wb = torch.zeros((512, 128), dtype=torch.bfloat16)
    assert dual_bf16_gemv_supported("cpu", 8, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 0, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 33, 128, wa, wb) is False
    assert dual_bf16_gemv_supported("cuda:0", 8, 96, wa, wb) is False
    assert (
        dual_bf16_gemv_supported("cuda:0", 8, 128, wa, wb, source_dtype=torch.float32)
        is False
    )

    # Construct a projection stub on CPU to validate run_into and make_side_stream_task contracts.
    proj = PreparedDualBf16Projection.__new__(PreparedDualBf16Projection)
    proj.weight_a = wa
    proj.weight_b = wb
    proj.device = torch.device("cpu")
    proj.n_a = 512
    proj.n_b = 512
    proj.hidden = 128
    proj.max_rows = 8
    proj.out_a_fp32 = True
    proj.out_a_dtype = torch.float32
    proj.out_b_dtype = torch.float32
    proj.split_k = 2
    proj.flags = torch.zeros((16,), dtype=torch.uint32)
    proj.scratch_numel = 64

    calls: list[tuple] = []
    fake_mod = SimpleNamespace(bf16_dual_gemv_out=lambda *args: calls.append(args))
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf16_gemv", fake_mod)

    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    out_a, out_b, scratch = proj.allocate_outputs(4)
    got_a, got_b = proj.run_into(x, out_a, out_b, scratch)
    assert got_a is out_a and got_b is out_b
    assert len(calls) == 1

    # Shape, dtype, contiguity, and device guards fail closed in run_into and __call__.
    with pytest.raises(ValueError, match="expected 2D source"):
        proj(torch.zeros((128,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="exceeding prepared max_rows"):
        proj.run_into(
            torch.zeros((9, 128), dtype=torch.bfloat16), out_a, out_b, scratch
        )
    with pytest.raises(ValueError, match="expected bfloat16 source"):
        proj.run_into(x.to(torch.float32), out_a, out_b, scratch)
    with pytest.raises(ValueError, match="contiguous source"):
        proj.run_into(
            torch.zeros((4, 256), dtype=torch.bfloat16)[:, ::2], out_a, out_b, scratch
        )
    with pytest.raises(ValueError, match="expected source on"):
        proj.run_into(
            torch.empty((4, 128), dtype=torch.bfloat16, device="meta"),
            out_a,
            out_b,
            scratch,
        )
    with pytest.raises(ValueError, match="expected out_a"):
        proj.run_into(x, out_a.to(torch.bfloat16), out_b, scratch)
    with pytest.raises(ValueError, match="contiguous out_a"):
        proj.run_into(
            x, torch.zeros((4, 1024), dtype=torch.float32)[:, ::2], out_b, scratch
        )
    with pytest.raises(ValueError, match="expected out_a on"):
        proj.run_into(
            x,
            torch.empty((4, 512), dtype=torch.float32, device="meta"),
            out_b,
            scratch,
        )
    with pytest.raises(ValueError, match="contiguous out_b"):
        proj.run_into(
            x, out_a, torch.zeros((4, 1024), dtype=torch.float32)[:, ::2], scratch
        )
    with pytest.raises(ValueError, match="expected out_b on"):
        proj.run_into(
            x,
            out_a,
            torch.empty((4, 512), dtype=torch.float32, device="meta"),
            scratch,
        )
    with pytest.raises(ValueError, match="expected float32 scratch"):
        proj.run_into(x, out_a, out_b, torch.zeros((32,), dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous scratch"):
        proj.run_into(x, out_a, out_b, torch.zeros((128,), dtype=torch.float32)[::2])
    with pytest.raises(ValueError, match="expected scratch on"):
        proj.run_into(
            x,
            out_a,
            out_b,
            torch.empty((64,), dtype=torch.float32, device="meta"),
        )

    # make_side_stream_task delegates to side_streams.register and validates (inputs, outputs) arity.
    registered: list[tuple] = []

    def _fake_register(
        run, purpose, device, *, low_priority=False, high_priority=False
    ):
        registered.append((run, purpose, device, low_priority, high_priority))
        return SimpleNamespace(run=run, purpose=purpose)

    monkeypatch.setattr(side_streams, "register", _fake_register)
    task = proj.make_side_stream_task("dual-proj-test", high_priority=True)
    assert len(registered) == 1
    assert registered[0][1:] == ("dual-proj-test", torch.device("cpu"), False, True)
    task.run([x], [out_a, out_b, scratch])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="inputs=\\(source,\\)"):
        task.run([x], [out_a, out_b])
