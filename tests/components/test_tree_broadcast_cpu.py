# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for hybrid tree+chain width planning, PreparedTreeBroadcast, and metadata packing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.litetree import DraftTreeBatch
from hyperflare_recipes.components.tree_broadcast import (
    PreparedTreeBroadcast,
    _pack_tree_round_prologue_kernel,
    _resolve_prologue_strided_inputs,
    _tree_broadcast_pack_kernel,
    pack_tree_round_prologue,
    pack_tree_verify_metadata,
    resolve_hybrid_tree_widths,
    tree_broadcast_words_per_row,
)


def test_resolve_hybrid_tree_widths_bridge_rungs():
    """Hybrid width planner includes B=1 P=4,5 bridge rungs via explicit parameter control."""
    # B=1 default includes tree widths (8, 6) and chains (5, 4, 3, 2).
    assert resolve_hybrid_tree_widths(1, max_width=8) == ((8, 6), (5, 4, 3, 2))
    # Explicit bridge_chain_widths=() disables B=1 bridge rungs cleanly.
    assert resolve_hybrid_tree_widths(1, max_width=8, bridge_chain_widths=()) == (
        (8, 6),
        (3, 2),
    )
    # B=2 omits bridge rungs and keeps trees (8, 6) + narrow chains (3, 2).
    assert resolve_hybrid_tree_widths(2, max_width=8) == ((8, 6), (3, 2))
    # B >= 4 uses linear chains only (returns empty hybrid widths).
    assert resolve_hybrid_tree_widths(4, max_width=8) == ((), ())
    assert resolve_hybrid_tree_widths(16, max_width=8) == ((), ())


def test_prepared_tree_broadcast_channel_width_and_striped_verify_pack(monkeypatch):
    """PreparedTreeBroadcast adapts to fixed PCIe vs SmP2P/RoCE and unpacks striped rank-0 packets accurately."""
    monkeypatch.setattr(
        collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce"
    )
    monkeypatch.setattr(
        collectives,
        "_sm_p2p_all_gather",
        lambda rt: getattr(rt, "kind", None) == "sm_p2p",
    )
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    # Verify channel geometry on fixed PCIe vs SmP2PAllGather/RoCE using a stubbed PreparedAllGather.
    from hyperflare_recipes.components import tree_broadcast as tb_mod

    seen = []

    class _FakeAG:
        def __init__(self, pkt_ex, out_ex, **kw):
            seen.append((tuple(pkt_ex.shape), tuple(out_ex.shape)))

        def functional(self, **kw):
            return self

    monkeypatch.setattr(tb_mod, "PreparedAllGather", _FakeAG)

    dcp_rt = SimpleNamespace(
        heads_per_rank=2, query_head_dim=16, max_batch_size=32
    )  # 16 FP32 words/row
    b_dcp = PreparedTreeBroadcast(
        batch=2, width=8, world_size=4, device="cpu", runtime=dcp_rt
    )
    assert b_dcp._packet_row_words == 16
    assert b_dcp._gather_rows > 1
    assert b_dcp._rank_major is False
    assert seen[0][1] == (b_dcp._gather_rows, 4 * 16)

    sm_rt = SimpleNamespace(
        heads_per_rank=2, query_head_dim=16, max_batch_size=32, kind="sm_p2p"
    )
    b_sm = PreparedTreeBroadcast(
        batch=2, width=8, world_size=4, device="cpu", runtime=sm_rt
    )
    assert b_sm._gather_rows == 1
    assert b_sm._packet_row_words >= b_sm.total_words
    assert b_sm._rank_major is True
    assert seen[1][1] == (4, 1, b_sm._packet_row_words)

    # End-to-end CPU striped rank-0 broadcast + verify Metadata packing + confidence table update.
    batch, width, cap, out_d = 2, 4, 4, 3
    tree = DraftTreeBatch(
        tokens=torch.tensor([[10, 20, 30, 40], [11, 21, 31, 41]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0, 0, 2], [-1, 0, 1, 2]], dtype=torch.int32),
        depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
        positions=torch.tensor([[5, 6, 6, 7], [12, 13, 14, -1]], dtype=torch.int64),
        lengths=torch.tensor([4, 3], dtype=torch.int32),
        reach_probs=torch.tensor(
            [[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32
        ),
        selected_budget=torch.tensor([4, 3], dtype=torch.int32),
        confidence_reach_probs=torch.tensor(
            [[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32
        ),
        confidence_depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
    )

    def _sim_gather(pkt: torch.Tensor) -> torch.Tensor:
        # Rank 0 supplies `pkt`; ranks 1..3 supply poison to confirm rank-0 authority.
        poison = torch.full_like(pkt, -999.0)
        return torch.cat([pkt, poison, poison, poison], dim=-1)

    bcast = PreparedTreeBroadcast(
        batch=batch,
        width=width,
        world_size=4,
        device="cpu",
        gather_fn=_sim_gather,
        packet_row_words=16,
    )
    assert tree_broadcast_words_per_row(width, width) == bcast.row_stride

    starts = torch.tensor([5, 12], dtype=torch.int64)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    active = torch.tensor([True, False])
    page_table = torch.zeros((batch, 2), dtype=torch.int32)
    qsl = torch.arange(0, batch * width + 1, width, dtype=torch.int32)
    live_counts = torch.tensor([batch * width, batch], dtype=torch.int32)
    sample_indices = torch.arange(batch * width, dtype=torch.int64)
    requests = torch.arange(batch, dtype=torch.int32).repeat_interleave(width)
    conf_out = torch.full((2, cap, out_d), -1.0, dtype=torch.float32)
    frame = torch.tensor([1], dtype=torch.int64)

    out_tree, meta, tree_parents = bcast.broadcast_and_prepare_verify(
        tree,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
        qsl=qsl,
        live_counts=live_counts,
        sample_indices=sample_indices,
        requests=requests,
        confidence_output=conf_out,
        confidence_frame=frame,
    )
    assert torch.equal(out_tree.tokens, tree.tokens)
    assert torch.equal(out_tree.parents, tree.parents)
    assert torch.equal(out_tree.depths, tree.depths)
    assert torch.equal(out_tree.lengths, tree.lengths)
    assert torch.equal(tree_parents[:width], tree.parents[0])
    assert tree_parents[width:].tolist() == [
        -1,
        -1,
        -1,
        -1,
    ]  # inactive row parents masked to -1
    assert meta.positions[:width].tolist() == [5, 6, 6, 7]
    assert meta.positions[width:].tolist() == [
        -1,
        -1,
        -1,
        -1,
    ]  # inactive row masked to -1
    # Confidence table frame 1 updated: row 0 active, rows 1..3 zeroed cleanly.
    assert (conf_out[1, 0] >= 0.0).all()
    assert (conf_out[1, 1:] == 0.0).all()

    # 0-D scalar confidence_frame updates identically to [1]; multi-element frames fail closed.
    conf_scalar = torch.full((2, cap, out_d), -1.0, dtype=torch.float32)
    bcast.broadcast_and_prepare_verify(
        tree,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
        qsl=qsl,
        live_counts=live_counts,
        sample_indices=sample_indices,
        requests=requests,
        confidence_output=conf_scalar,
        confidence_frame=torch.tensor(1, dtype=torch.int64),
    )
    assert torch.equal(conf_scalar, conf_out)
    with pytest.raises(ValueError, match="exactly 1 element"):
        bcast.broadcast_and_prepare_verify(
            tree,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
            active=active,
            qsl=qsl,
            live_counts=live_counts,
            sample_indices=sample_indices,
            requests=requests,
            confidence_output=conf_scalar,
            confidence_frame=torch.tensor([0, 1], dtype=torch.int64),
        )

    # Standalone pack_tree_verify_metadata agrees with broadcast_and_prepare_verify.
    meta_ref, parents_ref = pack_tree_verify_metadata(
        tree,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
    )
    assert torch.equal(meta.positions, meta_ref.positions)
    assert torch.equal(tree_parents, parents_ref)

    # Rank-major 3D gather output [world, gather_rows, packet_words] also extracts rank 0 cleanly.
    def _sim_rank_major_gather(pkt: torch.Tensor) -> torch.Tensor:
        poison = torch.full_like(pkt, -777.0)
        return torch.stack([pkt, poison, poison, poison], dim=0)

    bcast_rm = PreparedTreeBroadcast(
        batch=batch,
        width=width,
        world_size=4,
        device="cpu",
        gather_fn=_sim_rank_major_gather,
        packet_row_words=16,
    )
    out_rm = bcast_rm(tree, starts=starts)
    assert torch.equal(out_rm.tokens, tree.tokens)
    assert torch.equal(out_rm.parents, tree.parents)
    assert torch.equal(out_rm.lengths, tree.lengths)


def test_pack_tree_round_prologue_strided_state_pool_and_params_cpu():
    """pack_tree_round_prologue preserves exact strides for Helios state_pool views, page tables, and 1D/2D params."""
    cap, batch, width, block_len, vocab, max_blocks = 6, 3, 8, 4, 1024, 4

    # Simulate Helios strided views into a wide state pool and padded page table.
    state_pool = torch.full((cap, 256), -111, dtype=torch.int64)
    state_pool[:, 17] = torch.tensor([100, 126, 250, 300, 400, 500], dtype=torch.int64)
    req_consumed = state_pool[:, 17]  # 1D non-contiguous view with stride(0) == 256!
    assert req_consumed.stride(0) == 256

    srow_pool = torch.full((cap, 12), -222, dtype=torch.int64)
    srow_pool[:, 5] = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64)
    req_state_rows = srow_pool[:, 5]  # 1D non-contiguous view with stride(0) == 12!
    assert req_state_rows.stride(0) == 12

    pt_backing = torch.full((cap, 10), -55, dtype=torch.int32)
    for r in range(cap):
        pt_backing[r, :max_blocks] = torch.tensor(
            [r * 10 + j for j in range(max_blocks)], dtype=torch.int32
        )
    req_page_tables = pt_backing[
        :, :max_blocks
    ]  # 2D row-padded view: stride(0)==10, stride(1)==1!
    assert req_page_tables.stride() == (10, 1)

    # Also check non-unit inner stride page table copies once and binds copy's exact stride(0).
    pt_transposed = req_page_tables.T.contiguous().T
    assert pt_transposed.stride(1) != 1

    params_backing = torch.full((cap, 5), -9.0, dtype=torch.float32)
    params_backing[:, 2] = torch.tensor(
        [0.5, 0.7, 0.9, 1.1, 1.3, 1.5], dtype=torch.float32
    )
    params_1d_strided = params_backing[:, 2]  # 1D strided view: stride(0) == 5!
    assert params_1d_strided.ndim == 1 and params_1d_strided.stride(0) == 5

    fallback = torch.ones((batch,), dtype=torch.float32)
    c_arg, c_st, sr_arg, sr_st, pt_arg, pt_st, p_arg, p_st = (
        _resolve_prologue_strided_inputs(
            req_consumed,
            req_state_rows,
            req_page_tables,
            params_1d_strided,
            fallback_params=fallback,
            max_blocks=max_blocks,
        )
    )
    assert (
        c_arg.data_ptr() == req_consumed.data_ptr() and c_st == c_arg.stride(0) == 256
    )
    assert (
        sr_arg.data_ptr() == req_state_rows.data_ptr()
        and sr_st == sr_arg.stride(0) == 12
    )
    assert (
        pt_arg.data_ptr() == req_page_tables.data_ptr()
        and pt_st == pt_arg.stride(0) == 10
    )
    assert (
        p_arg.data_ptr() == params_1d_strided.data_ptr()
        and p_st == p_arg.stride(0) == 5
    )

    _, _, _, _, pt_copy, pt_copy_st, _, _ = _resolve_prologue_strided_inputs(
        req_consumed,
        req_state_rows,
        pt_transposed,
        None,
        fallback_params=fallback,
        max_blocks=max_blocks,
    )
    assert pt_copy.is_contiguous() and pt_copy_st == pt_copy.stride(0) == max_blocks

    # Execute full prologue with active slots >= 1 (slot 4, slot 1) and inactive row 2 (row >= live_rows).
    row_slots = torch.tensor([4, 1, 3], dtype=torch.int32)
    row_gens = torch.tensor([7, 8, 9], dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    req_gen = torch.tensor([0, 8, 0, 9, 7, 0], dtype=torch.int64)
    req_status = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.int32)
    req_pending = torch.tensor([0, 42, 0, 99, 77, 0], dtype=torch.int64)
    req_seed = torch.tensor([1, 2, 3, 4, -(1 << 63) + 55, 6], dtype=torch.int64)
    req_max_new = torch.tensor([10, 10, 10, 10, 10, 10], dtype=torch.int64)
    req_gen_toks = torch.tensor([0, 7, 0, 0, 2, 0], dtype=torch.int64)
    host_limits = torch.tensor([8, 6, 8], dtype=torch.int32)

    (
        out_active,
        out_starts,
        out_srows,
        out_pend,
        out_seeds,
        out_temps,
        out_tlim,
        out_dtok,
        out_dpos,
        out_dlen,
        out_pt,
        out_odd,
    ) = pack_tree_round_prologue(
        row_slots=row_slots,
        row_gens=row_gens,
        live_rows=live_rows,
        req_gen=req_gen,
        req_status=req_status,
        req_consumed=req_consumed,
        req_state_rows=req_state_rows,
        req_pending=req_pending,
        req_page_tables=req_page_tables,
        req_seed_i64=req_seed,
        req_params=params_1d_strided,
        req_max_new=req_max_new,
        req_gen_toks=req_gen_toks,
        host_limits=host_limits,
        batch=batch,
        width=width,
        block_len=block_len,
        capacity=cap,
        vocab=vocab,
        max_blocks=max_blocks,
        noise_token_id=999,
        scratch_page_nonneg=False,
    )
    assert out_active.tolist() == [True, True, False]
    assert out_starts.tolist() == [400, 126, 0]
    assert out_srows.tolist() == [14, 11, 0]
    assert out_pend.tolist() == [77, 42, 0]
    assert out_seeds.tolist() == [55, 2, 4]
    torch.testing.assert_close(out_temps, torch.tensor([1.3, 0.7, 1.0]))
    assert out_tlim.tolist() == [8, 3, 0]
    assert out_dlen.tolist() == [4, 4, 0]
    assert out_dtok.tolist() == [77, 999, 999, 999, 42, 999, 999, 999, 0, 999, 999, 999]
    assert out_dpos.tolist() == [400, 401, 402, 403, 126, 127, 128, 129, -1, -1, -1, -1]
    assert out_pt[0].tolist() == [40, 41, 42, 43]
    assert out_pt[1].tolist() == [10, 11, 12, 13]
    assert out_pt[2].tolist() == [-1, -1, -1, -1]
    # Row 0: 400 % 128 = 16 -> free_in_p0 = 64 - 8 = 56 -> clamped to W=8. Row 1: 126+7=133 crosses page -> W=8.
    assert out_odd.tolist() == [8, 8, 8]


def test_tree_broadcast_and_prologue_wrap_triton_no_mutated_aliasing_fake_cuda(
    monkeypatch,
):
    """wrap_triton calls in PreparedTreeBroadcast and pack_tree_round_prologue never alias mutated outputs when optionals are None."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.multiprocessing.reductions import StorageWeakRef

    captured_calls: list[tuple[object, tuple, dict]] = []
    orig_wrap = torch.library.wrap_triton

    def _recording_wrap(kernel):
        wrapped = orig_wrap(kernel)

        class _Proxy:
            def __getitem__(self, grid):
                inner = wrapped[grid]

                def _call(*args, **kwargs):
                    captured_calls.append((kernel, args, kwargs))
                    return inner(*args, **kwargs)

                return _call

        return _Proxy()

    monkeypatch.setattr(torch.library, "wrap_triton", _recording_wrap)

    def _assert_disjoint_from_mutated(
        args: tuple, mutated_indices: tuple[int, ...], label: str
    ) -> None:
        mutated_storages = {
            StorageWeakRef(args[i].untyped_storage())
            for i in mutated_indices
            if isinstance(args[i], torch.Tensor)
        }
        for idx, arg in enumerate(args):
            if idx in mutated_indices or not isinstance(arg, torch.Tensor):
                continue
            assert StorageWeakRef(arg.untyped_storage()) not in mutated_storages, (
                f"{label}: read-only arg {idx} aliases mutated output storage"
            )

    with FakeTensorMode():
        dev = torch.device("cuda:0")
        batch, width, cap, block_len, vocab, max_blocks = 2, 4, 4, 4, 64, 4

        def _fake_gather(pkt: torch.Tensor) -> torch.Tensor:
            return torch.cat([pkt, pkt], dim=-1)

        bcast = PreparedTreeBroadcast(
            batch=batch,
            width=width,
            world_size=2,
            device=dev,
            gather_fn=_fake_gather,
            packet_row_words=16,
        )
        tree_none = DraftTreeBatch(
            tokens=torch.empty((batch, width), dtype=torch.int64, device=dev),
            parents=torch.empty((batch, width), dtype=torch.int32, device=dev),
            depths=torch.empty((batch, width), dtype=torch.int32, device=dev),
            positions=torch.empty((batch, width), dtype=torch.int64, device=dev),
            lengths=torch.empty((batch,), dtype=torch.int32, device=dev),
            reach_probs=None,
            selected_budget=None,
            confidence_reach_probs=None,
            confidence_depths=None,
        )
        starts = torch.empty((batch,), dtype=torch.int64, device=dev)
        state_rows = torch.empty((batch,), dtype=torch.int64, device=dev)
        page_table = torch.empty((batch, max_blocks), dtype=torch.int32, device=dev)
        active = torch.empty((batch,), dtype=torch.bool, device=dev)
        qsl = torch.empty((batch + 1,), dtype=torch.int32, device=dev)
        live_counts = torch.empty((2,), dtype=torch.int32, device=dev)
        sample_indices = torch.empty((batch * width,), dtype=torch.int64, device=dev)
        requests = torch.empty((batch * width,), dtype=torch.int32, device=dev)

        # 1. PreparedTreeBroadcast.__call__ with reach_probs=None and confidence_reach_probs=None
        captured_calls.clear()
        gm_bcast = make_fx(
            lambda s: bcast(tree_none, starts=s).tokens, tracing_mode="fake"
        )(starts)
        assert any(
            n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation
            for n in gm_bcast.graph.nodes
        )
        pack_calls = [c for c in captured_calls if c[0] is _tree_broadcast_pack_kernel]
        assert len(pack_calls) == 1
        # Packet is arg 9 in _tree_broadcast_pack_kernel.
        _assert_disjoint_from_mutated(
            pack_calls[0][1], (9,), "PreparedTreeBroadcast.__call__"
        )

        # 2. PreparedTreeBroadcast.broadcast_and_prepare_verify with reach_probs=None and confidence_reach_probs=None
        captured_calls.clear()
        gm_fused = make_fx(
            lambda s, sr, pt, act: (
                bcast.broadcast_and_prepare_verify(
                    tree_none,
                    starts=s,
                    state_rows=sr,
                    page_table=pt,
                    active=act,
                    qsl=qsl,
                    live_counts=live_counts,
                    sample_indices=sample_indices,
                    requests=requests,
                )[1].positions
            ),
            tracing_mode="fake",
        )(starts, state_rows, page_table, active)
        assert any(
            n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation
            for n in gm_fused.graph.nodes
        )
        pack_calls_fused = [
            c for c in captured_calls if c[0] is _tree_broadcast_pack_kernel
        ]
        assert len(pack_calls_fused) == 1
        _assert_disjoint_from_mutated(
            pack_calls_fused[0][1],
            (9,),
            "PreparedTreeBroadcast.broadcast_and_prepare_verify",
        )

        # 3. pack_tree_round_prologue with req_params=None
        captured_calls.clear()
        row_slots = torch.empty((batch,), dtype=torch.int32, device=dev)
        row_gens = torch.empty((batch,), dtype=torch.int64, device=dev)
        live_rows = torch.empty((1,), dtype=torch.int32, device=dev)
        req_gen = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_status = torch.empty((cap,), dtype=torch.int32, device=dev)
        req_consumed = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_state_rows = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_pending = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_page_tables = torch.empty((cap, max_blocks), dtype=torch.int32, device=dev)
        req_seed = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_max_new = torch.empty((cap,), dtype=torch.int64, device=dev)
        req_gen_toks = torch.empty((cap,), dtype=torch.int64, device=dev)
        host_limits = torch.empty((batch,), dtype=torch.int32, device=dev)

        gm_pro = make_fx(
            lambda rs, rg, lr: pack_tree_round_prologue(
                row_slots=rs,
                row_gens=rg,
                live_rows=lr,
                req_gen=req_gen,
                req_status=req_status,
                req_consumed=req_consumed,
                req_state_rows=req_state_rows,
                req_pending=req_pending,
                req_page_tables=req_page_tables,
                req_seed_i64=req_seed,
                req_params=None,
                req_max_new=req_max_new,
                req_gen_toks=req_gen_toks,
                host_limits=host_limits,
                batch=batch,
                width=width,
                block_len=block_len,
                capacity=cap,
                vocab=vocab,
                max_blocks=max_blocks,
            )[5],
            tracing_mode="fake",
        )(row_slots, row_gens, live_rows)
        assert any(
            n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation
            for n in gm_pro.graph.nodes
        )
        pro_calls = [
            c for c in captured_calls if c[0] is _pack_tree_round_prologue_kernel
        ]
        assert len(pro_calls) == 1
        # Outputs are args 14..25 (OutActive..OutMaxOdd) in _pack_tree_round_prologue_kernel.
        _assert_disjoint_from_mutated(
            pro_calls[0][1],
            tuple(range(14, 26)),
            "pack_tree_round_prologue(req_params=None)",
        )
