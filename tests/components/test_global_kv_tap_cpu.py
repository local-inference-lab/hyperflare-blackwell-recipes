# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, DAG anchoring, and reference parity tests for GlobalKVTap, GlobalKVIndexState, and tree KV commit."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather
from ignition.preparation import rebuild_manifest
from ignition.preparation.compilation import _lower_storage
from hyperflare_recipes.components import collectives
from hyperflare_recipes.components import global_kv_index as gkv_index_mod
from hyperflare_recipes.components import global_kv_tap as gkv_tap_mod
from hyperflare_recipes.components.global_kv_index import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexBroadcast,
)
from hyperflare_recipes.components.global_kv_tap import (
    _GLOBAL_KV_TAP_EXTEND_MIN_ROWS,
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    dequantize_packed_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import (
    ALLOWED_GLOBAL_KV_TAP_PLACEMENTS,
    GlobalKVTapWeights,
    REQUIRED_GLOBAL_KV_TAP_SUFFIXES,
    resolve_global_kv_tap_prefix,
    resolve_manifest_global_kv_tap_config,
    validate_global_kv_tap_config,
)
from hyperflare_recipes.components.tree_kv_commit import (
    TreeKVStageRecord,
    commit_tree_global_kv_batched,
    commit_tree_global_kv_layer,
)


def _make_tap_weights(
    *,
    dim: int = 128,
    num_heads: int = 2,
    head_dim: int = 64,
    q_rank: int = 32,
    o_rank: int = 32,
    kv_source_layer: int = 20,
    index_source_layer: int = 36,
):
    torch.manual_seed(7)
    prefix = "mtp.2.global_kv_tap"
    tensors = {
        f"{prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        f"{prefix}.q_down.weight": (torch.randn(q_rank, dim) * 0.05).bfloat16(),
        f"{prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16),
        f"{prefix}.q_up.weight": (torch.randn(num_heads * head_dim, q_rank) * 0.05).bfloat16(),
        f"{prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32),
        f"{prefix}.o_down.weight": (torch.randn(o_rank, num_heads * head_dim) * 0.05).bfloat16(),
        f"{prefix}.o_up.weight": (torch.randn(dim, o_rank) * 0.05).bfloat16(),
    }
    return GlobalKVTapWeights.from_tensors(
        tensors,
        "cpu",
        prefix=prefix,
        head_dim=head_dim,
        kv_source_layer=kv_source_layer,
        index_source_layer=index_source_layer,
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


def test_global_kv_tap_weights_validation_and_manifest_container():
    """GlobalKVTapWeights validates shapes, layer args, floating-point dtypes, and manifest registration."""
    w = _make_tap_weights()
    assert w.dim == 128
    assert w.num_heads == 2
    assert w.head_dim == 64
    assert w.q_rank == 32
    assert w.o_rank == 32
    assert w.kv_source_layer == 20
    assert w.index_source_layer == 36
    assert w.parameter_count > 0

    type_key = f"{GlobalKVTapWeights.__module__}.{GlobalKVTapWeights.__qualname__}"
    assert rebuild_manifest.CONTAINER_FIELDS[type_key] == (
        "in_norm",
        "q_down",
        "q_norm",
        "q_up",
        "attn_sink",
        "o_down",
        "o_up",
    )

    # Layer indices are explicit caller/manifest parameters (no hardcoded model defaults).
    valid_tensors = {
        "p.in_norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "p.q_down.weight": torch.zeros((32, 128), dtype=torch.bfloat16),
        "p.q_norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "p.q_up.weight": torch.zeros((128, 32), dtype=torch.bfloat16),
        "p.attn_sink": torch.zeros(2, dtype=torch.float32),
        "p.o_down.weight": torch.zeros((32, 128), dtype=torch.bfloat16),
        "p.o_up.weight": torch.zeros((128, 32), dtype=torch.bfloat16),
    }
    with pytest.raises(TypeError):
        GlobalKVTapWeights.from_tensors(valid_tensors, "cpu", prefix="p", head_dim=64)  # type: ignore[call-arg]
    for bad_layer in (-1, True):
        with pytest.raises(ValueError, match="kv_source_layer"):
            GlobalKVTapWeights.from_tensors(
                valid_tensors, "cpu", prefix="p", head_dim=64, kv_source_layer=bad_layer, index_source_layer=36
            )
        with pytest.raises(ValueError, match="index_source_layer"):
            GlobalKVTapWeights.from_tensors(
                valid_tensors, "cpu", prefix="p", head_dim=64, kv_source_layer=20, index_source_layer=bad_layer
            )

    # Missing suffix rejected cleanly.
    incomplete = {f"p.{s}": torch.zeros(1) for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES[:-1]}
    with pytest.raises(KeyError, match="missing required tensors"):
        GlobalKVTapWeights.from_tensors(
            incomplete, "cpu", prefix="p", head_dim=64, kv_source_layer=20, index_source_layer=36
        )

    # Non-finite weight rejected cleanly.
    bad = dict(valid_tensors)
    bad["p.in_norm.weight"] = torch.tensor([float("nan")] * 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-finite"):
        GlobalKVTapWeights.from_tensors(
            bad, "cpu", prefix="p", head_dim=64, kv_source_layer=20, index_source_layer=36
        )

    # Non-floating-point and unscaled FP8 weights are rejected fail-closed (Principle 9).
    for bad_dtype in (torch.int8, torch.float8_e4m3fn):
        quant_bad = dict(valid_tensors)
        quant_bad["p.q_down.weight"] = torch.zeros((32, 128), dtype=bad_dtype)
        with pytest.raises(ValueError, match="floating-point"):
            GlobalKVTapWeights.from_tensors(
                quant_bad, "cpu", prefix="p", head_dim=64, kv_source_layer=20, index_source_layer=36
            )


def test_global_kv_index_state_linear_tree_reset_oob_and_no_clobber():
    """GlobalKVIndexState commits terminal linear/tree rows without clobbering active slots on inactive/OOB rows."""
    state = GlobalKVIndexState.allocate(slots=4, device="cpu", topk=4)
    assert (state.indices == -1).all()

    selected = torch.tensor(
        [
            [10, 11, 12, 13],  # req 0 node 0
            [20, 21, 22, 23],  # req 0 node 1
            [30, 31, 32, 33],  # req 0 node 2
            [40, 41, 42, 43],  # req 1 node 0
            [50, 51, 52, 53],  # req 1 node 1
            [60, 61, 62, 63],  # req 1 node 2
        ],
        dtype=torch.int32,
    )
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        state_rows=torch.tensor([1, 3], dtype=torch.int32),
    )

    # Linear commit: req 0 commits 2 tokens (terminal = idx 1), req 1 inactive (count = 0).
    state.commit(selected, torch.tensor([2, 0], dtype=torch.int32), meta)
    assert state.indices[1].tolist() == [20, 21, 22, 23]
    assert state.indices[3].tolist() == [-1, -1, -1, -1]

    # Tree commit: req 0 follows accepted_path[0, 1] = node 2; req 1 follows accepted_path[1, 0] = node 0.
    accepted_path = torch.tensor([[0, 2, -1], [0, 1, -1]], dtype=torch.int32)
    state.commit(selected, torch.tensor([2, 1], dtype=torch.int32), meta, accepted_path=accepted_path)
    assert state.indices[1].tolist() == [30, 31, 32, 33]
    assert state.indices[3].tolist() == [40, 41, 42, 43]

    # Active rows at boundary slots (0 and cap-1=3) must NOT be clobbered when later requests in the
    # same batch are OOB (>= cap or < 0) or inactive (count == 0) on the same slots.
    overlap_sel = torch.tensor(
        [
            [101, 102, 103, 104],  # active slot 3
            [201, 202, 203, 204],  # active slot 0
            [301, 302, 303, 304],  # OOB +99 (would clamp to 3)
            [401, 402, 403, 404],  # OOB -5 (would clamp to 0)
            [501, 502, 503, 504],  # inactive on slot 3
            [601, 602, 603, 604],  # inactive on slot 0
        ],
        dtype=torch.int32,
    )
    overlap_meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.int32),
        state_rows=torch.tensor([3, 0, 99, -5, 3, 0], dtype=torch.int32),
    )
    state.commit(overlap_sel, torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.int32), overlap_meta)
    assert state.indices[3].tolist() == [101, 102, 103, 104]
    assert state.indices[0].tolist() == [201, 202, 203, 204]
    assert state.indices[1].tolist() == [30, 31, 32, 33]

    # OOB state_rows alone must not mutate valid slots or raise.
    oob_meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        state_rows=torch.tensor([99], dtype=torch.int32),
    )
    before = state.indices.clone()
    state.commit(selected[:3], torch.tensor([1], dtype=torch.int32), oob_meta)
    assert torch.equal(state.indices, before)

    # Reset clears all slots to -1.
    state.reset()
    assert (state.indices == -1).all()


def test_global_kv_index_state_from_buffer_vmm_tp_invalidation_and_maintenance():
    """from_buffer respects VMM memory_capacity, allow_zero=False, TP>1 invalidation, and StateCommands."""
    backing = torch.full((8, 12), -99, dtype=torch.int32)
    view = backing[:, 2:6]  # strided view [8, 4] with stride=(12, 1)
    mem_cap = torch.tensor([4, 0], dtype=torch.int64)  # only rows 0..3 physically backed
    state = GlobalKVIndexState.from_buffer(view, widen_width=1, world_size=4, memory_capacity=mem_cap, allow_zero=False)

    # reset() touches ONLY rows < memory_capacity[0] and preserves surrounding columns & unbacked rows.
    state.reset()
    assert (view[:4] == -1).all()
    assert (view[4:] == -99).all()
    assert (backing[:, :2] == -99).all() and (backing[:, 6:] == -99).all()

    # Seed valid rows 1, 2, 3 and row 0 sentinel.
    view[0].fill_(777)
    view[1].copy_(torch.tensor([10, 11, 12, 13], dtype=torch.int32))
    view[2].copy_(torch.tensor([20, 21, 22, 23], dtype=torch.int32))
    view[3].copy_(torch.tensor([30, 31, 32, 33], dtype=torch.int32))

    # load() masks row 0 (allow_zero=False) and rows >= memory_capacity[0] without touching unbacked rows.
    loaded = state.load(torch.tensor([0, 1, 3, 4, 99, -1], dtype=torch.int32))
    assert loaded[0].tolist() == [-1, -1, -1, -1]
    assert loaded[1].tolist() == [10, 11, 12, 13]
    assert loaded[2].tolist() == [30, 31, 32, 33]
    assert loaded[3].tolist() == [-1, -1, -1, -1]
    assert loaded[4].tolist() == [-1, -1, -1, -1]
    assert loaded[5].tolist() == [-1, -1, -1, -1]

    # TP>1 commit with broadcast_indices_fn=None NEVER persists rank-local indices: active valid rows become -1,
    # while inactive rows, null row 0, and rows >= memory_capacity[0] remain untouched.
    sel = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=torch.int32)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
        state_rows=torch.tensor([1, 2, 0, 4], dtype=torch.int32),
    )
    state.commit(sel, torch.tensor([1, 0, 1, 1], dtype=torch.int32), meta, broadcast_indices_fn=None)
    assert view[1].tolist() == [-1, -1, -1, -1]
    assert view[2].tolist() == [20, 21, 22, 23]  # inactive row untouched
    assert view[0].tolist() == [777, 777, 777, 777]  # null slot 0 untouched
    assert view[4].tolist() == [-99, -99, -99, -99]  # unbacked VMM row untouched

    # TP>1 commit WITH broadcast_indices_fn persists rank-agreed indices.
    override = torch.tensor(
        [[41, 42, 43, 44], [51, 52, 53, 54], [61, 62, 63, 64], [71, 72, 73, 74]], dtype=torch.int32
    )
    state.commit(sel, torch.tensor([1, 0, 1, 1], dtype=torch.int32), meta, broadcast_indices_fn=lambda _t: override)
    assert view[1].tolist() == [41, 42, 43, 44]
    assert view[2].tolist() == [20, 21, 22, 23]
    assert view[0].tolist() == [777, 777, 777, 777]

    # apply_maintenance(commands, init_only=True): simulates ContinuationPool._copy_rows zero-fill on init.
    view[2].zero_()  # zero-filled by _copy_rows for init destination 2
    commands = SimpleNamespace(
        source_slots=torch.tensor([-1, 1, -1, -1, -1, -1], dtype=torch.int32),
        destination_slots=torch.tensor([2, 3, 1, 0, 4, 3], dtype=torch.int32),
        operation=torch.tensor([1, 0, 1, 1, 1, 1], dtype=torch.int32),
        errors=torch.tensor([0, 0, 8, 0, 0, 0], dtype=torch.int32),  # row 2 rejected by rank agreement
        num_ops=torch.tensor([5], dtype=torch.int32),  # row 5 is past num_ops
    )
    state.apply_maintenance(commands, init_only=True)
    assert view[2].tolist() == [-1, -1, -1, -1]  # init op=1 filled with -1
    assert view[3].tolist() == [30, 31, 32, 33]  # copy op=0 skipped when init_only=True and row 5 past num_ops
    assert view[1].tolist() == [41, 42, 43, 44]  # errored op skipped
    assert view[0].tolist() == [777, 777, 777, 777]  # null slot 0 untouched
    assert view[4].tolist() == [-99, -99, -99, -99]  # >= memory_capacity[0] untouched

    # apply_maintenance(commands, init_only=False): also executes snapshot/restore copy (op=0: src=1 -> dst=3).
    state.apply_maintenance(commands, init_only=False)
    assert view[3].tolist() == [41, 42, 43, 44]
    assert view[2].tolist() == [-1, -1, -1, -1]

    # 0-D scalar memory_capacity works identically across reset, load, and commit.
    scalar_buf = torch.full((4, 4), -88, dtype=torch.int32)
    scalar_cap = torch.tensor(2, dtype=torch.int64)
    scalar_state = GlobalKVIndexState.from_buffer(
        scalar_buf, widen_width=1, world_size=1, memory_capacity=scalar_cap, allow_zero=False
    )
    scalar_state.reset()
    assert (scalar_buf[:2] == -1).all() and (scalar_buf[2:] == -88).all()
    scalar_buf[1].copy_(torch.tensor([7, 8, 9, 10], dtype=torch.int32))
    loaded_scalar = scalar_state.load(torch.tensor([0, 1, 2], dtype=torch.int32))
    assert loaded_scalar.tolist() == [[-1, -1, -1, -1], [7, 8, 9, 10], [-1, -1, -1, -1]]


def test_prepared_global_kv_index_broadcast_real_sm_p2p_dcp_and_roce(monkeypatch):
    """PreparedGlobalKVIndexBroadcast validates and executes on real PCIeSmP2PAllGather, DcpAllToAll, and RoCE."""
    # 1. Real PCIeSmP2PAllGather (no mocking away PreparedAllGather / PreparedBroadcast validation).
    sm_rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=16384)  # shard_capacity = 4096 B
    assert sm_rt.shard_capacity == 4096
    assert PreparedGlobalKVIndexBroadcast.fits(1, 512, sm_rt) is True
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, sm_rt) is True  # 4096 B == shard_capacity
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, sm_rt) is False  # 6144 B > shard_capacity
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, sm_rt, allow_chunked=True) is True
    assert PreparedGlobalKVIndexBroadcast.fits(1, 3, sm_rt) is False  # 12 B not 16-byte aligned
    assert PreparedGlobalKVIndexBroadcast.fits(4, 3, sm_rt) is True  # 48 B 16-byte aligned
    assert PreparedGlobalKVIndexBroadcast.fits(4, 3, sm_rt, allow_chunked=True) is True

    closed_sm = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=16384)
    closed_sm._closed = True
    assert PreparedGlobalKVIndexBroadcast.fits(1, 512, closed_sm) is False
    with pytest.raises(ValueError, match="open runtime"):
        PreparedGlobalKVIndexBroadcast(
            1, 512, "cpu", runtime=closed_sm, session=object(), coordinator=None, name="closed"
        )

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    declared = []
    monkeypatch.setattr(collectives, "declare", lambda sess, reqs, **kw: declared.extend(reqs))

    b_sm_single = PreparedGlobalKVIndexBroadcast(
        2, 512, "cpu", runtime=sm_rt, session=object(), coordinator=None, name="idx.sm.single"
    )
    assert b_sm_single._sm_p2p is True
    assert b_sm_single._direct_gather is False
    assert len(b_sm_single._sm_p2p_parts) == 1
    assert b_sm_single._sm_p2p_parts[0].sm_p2p is True
    assert b_sm_single._sm_p2p_parts[0].plan.query.surface == "SmP2PAllGather.all_gather_to_dst"

    b_sm_chunked = PreparedGlobalKVIndexBroadcast(
        5, 512, "cpu", runtime=sm_rt, session=object(), coordinator=None, name="idx.sm.chunked"
    )
    assert b_sm_chunked._sm_p2p is True
    assert b_sm_chunked._sm_p2p_bounds == ((0, 2), (2, 4), (4, 5))
    assert len(b_sm_chunked._sm_p2p_parts) == 3

    # Verify rank-0 slice extraction end-to-end through PreparedAllGather -> all_gather_to_dst.
    def _fake_sm_gather(inp, *, plan=None, out=None, launcher=None):
        assert out.shape == (4, *inp.shape) and out.dtype == torch.int32
        out[0].copy_(inp + 1000)  # distinct rank-0 payload
        for r in range(1, 4):
            out[r].copy_(inp + (r + 1) * 10000)
        return out

    monkeypatch.setattr(sm_rt, "all_gather_to_dst", _fake_sm_gather)
    inp_single = torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
    out_single = b_sm_single(inp_single)
    assert torch.equal(out_single, inp_single + 1000)

    inp_chunked = torch.arange(5 * 512, dtype=torch.int32).view(5, 512)
    out_chunked = b_sm_chunked(inp_chunked)
    assert torch.equal(out_chunked, inp_chunked + 1000)

    # Unsupported runtime (missing channel geometry) fails closed instead of crashing with AttributeError.
    bad_rt = SimpleNamespace(world_size=4)
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, bad_rt) is False
    with pytest.raises(ValueError, match="Unsupported runtime"):
        PreparedGlobalKVIndexBroadcast(2, 512, "cpu", runtime=bad_rt, session=object(), coordinator=None, name="bad")

    # 2. Fixed-channel PCIe DcpAllToAll & RoCE channel selection and chunked fits.
    created = []

    class _FakeGather:
        def __init__(self, send_ex, recv_ex, **kw):
            self.world = recv_ex.shape[1] // send_ex.shape[1]
            self.send_shape = tuple(send_ex.shape)
            self.recv_shape = tuple(recv_ex.shape)
            created.append(("gather", self.send_shape, self.recv_shape))

        def functional(self, **kw):
            return self

        def __call__(self, send):
            assert tuple(send.shape) == self.send_shape and send.dtype == torch.bfloat16
            send_i32 = send.contiguous().view(torch.int32)
            rank_cols = [
                (send_i32 + (r + 1) * 1000).contiguous().view(torch.bfloat16)
                for r in range(self.world)
            ]
            return torch.cat(rank_cols, dim=1).contiguous()

    class _FakeBcast:
        def __init__(self, tensors, **kw):
            self.shape = tuple(tensors[0].shape)
            created.append(("broadcast", self.shape))

        def functional(self, **kw):
            return self

        def __call__(self, tensors):
            assert len(tensors) == 1
            dst = tensors[0]
            assert tuple(dst.shape) == self.shape and dst.dtype == torch.int32
            assert dst.is_contiguous()
            dst.add_(2000)

    monkeypatch.setattr(collectives, "PreparedChunkedAllGather", _FakeGather)
    monkeypatch.setattr(collectives, "PreparedBroadcast", _FakeBcast)
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma")

    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, world_size=4, max_batch_size=32)
    b_dcp = PreparedGlobalKVIndexBroadcast(2, 512, "cpu", runtime=dcp_rt, session=None, coordinator=None, name="idx")
    assert b_dcp._direct_gather is True
    assert b_dcp._row_words == 256
    assert b_dcp._gather_rows == 4
    assert created[-1] == ("gather", (4, 512), (4, 2048))
    inp_dcp = torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
    raw_dcp = b_dcp.gather_raw(inp_dcp)
    assert raw_dcp.shape == (4, 2048) and raw_dcp.dtype == torch.bfloat16
    assert torch.equal(raw_dcp[:, :512].contiguous().view(torch.int32).view(2, 512), inp_dcp + 1000)
    assert torch.equal(raw_dcp[:, 512:1024].contiguous().view(torch.int32).view(2, 512), inp_dcp + 2000)
    assert torch.equal(b_dcp(inp_dcp), inp_dcp + 1000)

    roce_rt = SimpleNamespace(world_size=4, kind="roce", max_gather_bytes=4096)
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, roce_rt) is True
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, roce_rt) is False
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, roce_rt, allow_chunked=True) is True
    b_roce_single = PreparedGlobalKVIndexBroadcast(
        2, 512, "cpu", runtime=roce_rt, session=None, coordinator=None, name="idx.roce.single"
    )
    inp_roce_single_before = inp_dcp.clone()
    assert torch.equal(b_roce_single(inp_dcp), inp_roce_single_before + 2000)
    assert torch.equal(inp_dcp, inp_roce_single_before)
    b_roce_chunked = PreparedGlobalKVIndexBroadcast(
        3, 512, "cpu", runtime=roce_rt, session=None, coordinator=None, name="idx.roce"
    )
    assert b_roce_chunked._bcast_bounds == ((0, 2), (2, 3))
    assert created[-2:] == [("broadcast", (2, 512)), ("broadcast", (1, 512))]
    inp_roce = torch.arange(3 * 512, dtype=torch.int32).view(3, 512)
    inp_roce_before = inp_roce.clone()
    assert torch.equal(b_roce_chunked(inp_roce), inp_roce_before + 2000)
    assert torch.equal(inp_roce, inp_roce_before)

    dma_rt = SimpleNamespace(world_size=4, kind="dma", max_bytes=16384)
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, dma_rt) is False
    with pytest.raises(ValueError, match="DmaAllReduce"):
        PreparedGlobalKVIndexBroadcast(2, 512, "cpu", runtime=dma_rt, session=None, coordinator=None, name="dma")

    # Single-rank pass-through returns input unchanged.
    b_single = PreparedGlobalKVIndexBroadcast(2, 8, "cpu", runtime=None, session=None, coordinator=None, name="idx")
    inp = torch.arange(16, dtype=torch.int32).view(2, 8)
    assert b_single(inp) is inp


def test_prepared_global_kv_tap_cpu_validation_fused_draft_tail_and_tree_commit():
    """PreparedGlobalKVTap validates page_size/rope_dim, runs fused_draft_tail fallback on CPU, and validates tree commit."""
    w = _make_tap_weights(dim=128, num_heads=2, head_dim=64, q_rank=32, o_rank=32)
    freqs = torch.zeros((32,), dtype=torch.float32)  # zero angular frequency -> identity RoPE
    latent_page = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    tap = PreparedGlobalKVTap(w, latent_page, freqs, page_size=64, rope_dim=64)

    # page_size auto-inference and mismatch/rope_dim fail-closed validation.
    latent_128 = torch.zeros((2, 128 * 288), dtype=torch.uint8)
    tap_inferred = PreparedGlobalKVTap(w, latent_128, freqs)
    assert tap_inferred.page_size == 128
    with pytest.raises(ValueError, match="page_size \\* 288"):
        PreparedGlobalKVTap(w, latent_128, freqs, page_size=64)
    with pytest.raises(ValueError, match="rope_dim=64"):
        PreparedGlobalKVTap(w, latent_page, freqs, page_size=64, rope_dim=128)
    with pytest.raises(ValueError, match="2D latent_page"):
        PreparedGlobalKVTap(w, torch.zeros((2, 64, 288), dtype=torch.uint8), freqs, page_size=64)

    batch, m_len, k_sel = 2, 3, 4
    hidden = torch.randn((batch * m_len, 128), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
    kv = torch.randn((batch, k_sel, 64), dtype=torch.bfloat16) * 0.2
    kv_valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.int8)

    out = tap.forward_with_dequantized_kv(hidden, positions=positions, kv=kv, kv_valid=kv_valid)
    assert out.shape == (batch * m_len, 128)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # Zero-valid KV rows still produce finite output (all attention weight goes to attn_sink).
    out_empty = tap.forward_with_dequantized_kv(
        hidden,
        positions=positions,
        kv=kv,
        kv_valid=torch.zeros_like(kv_valid),
    )
    assert torch.isfinite(out_empty).all()
    assert out_empty.abs().max().item() == 0.0

    # CPU dequantizer returns zeros & valid=0 when selected_indices are -1, and validates page_size.
    kv_dq, valid_dq = dequantize_packed_global_kv_cpu(
        latent_page,
        page_table=torch.zeros((2, 2), dtype=torch.int32),
        selected_indices=torch.full((2, 4), -1, dtype=torch.int32),
        committed_lens=torch.tensor([10, 10], dtype=torch.int64),
    )
    assert kv_dq.shape == (2, 4, 512)
    assert (valid_dq == 0).all()
    with pytest.raises(ValueError, match="page_size \\* 288"):
        dequantize_packed_global_kv_cpu(
            latent_128,
            page_table=torch.zeros((2, 2), dtype=torch.int32),
            selected_indices=torch.full((2, 4), -1, dtype=torch.int32),
            committed_lens=torch.tensor([10, 10], dtype=torch.int64),
            page_size=64,
        )

    # Fused small-M cap covers M=64 (extend begins at 65); forward_pre_ffn_4lane & forward_fused_draft_tail
    # both work cleanly on CPU fallback and preserve padded rows.
    assert _GLOBAL_KV_TAP_EXTEND_MIN_ROWS == 65
    w512 = _make_tap_weights(dim=128, num_heads=2, head_dim=512, q_rank=32, o_rank=32)
    latent_live = torch.zeros((2, 64, 288), dtype=torch.uint8)
    latent_live[0, 0, :256] = 0x33
    latent_live[0, 0, 256:288] = torch.full((32,), 0.5, dtype=torch.float8_e4m3fn).view(torch.uint8)
    tap512 = PreparedGlobalKVTap(w512, latent_live.reshape(2, 64 * 288), freqs, page_size=64, rope_dim=64)
    res4 = torch.randn((batch * m_len, 4, 128), dtype=torch.bfloat16)
    mix = torch.softmax(torch.randn((batch * m_len, 4), dtype=torch.float32), dim=-1)
    draft_norm_w = torch.ones((128,), dtype=torch.bfloat16)
    pos_with_pad = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int64)
    starts = torch.tensor([10, 10], dtype=torch.int64)
    pt = torch.zeros((2, 2), dtype=torch.int32)
    idx_table = torch.tensor([[-1, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    srows = torch.tensor([1, 2], dtype=torch.int64)

    out4 = tap512.forward_pre_ffn_4lane(
        hidden,
        res4,
        positions=pos_with_pad,
        starts=starts,
        page_table=pt,
        index_table=idx_table,
        state_rows=srows,
    )
    assert out4.shape == res4.shape and out4.dtype == res4.dtype
    assert not torch.equal(out4[0], res4[0])
    assert torch.equal(out4[-1], res4[-1])

    # forward_fused_draft_tail CPU parity (index_table + state_rows AND direct selected_indices).
    head_out_t, hidden_t = tap512.forward_fused_draft_tail(
        res4,
        mix,
        draft_norm_weight=draft_norm_w,
        positions=pos_with_pad,
        starts=starts,
        page_table=pt,
        index_table=idx_table,
        state_rows=srows,
    )
    sel_direct = idx_table.index_select(0, srows)
    head_out_d, hidden_d = tap512.forward_fused_draft_tail(
        res4,
        mix,
        draft_norm_weight=draft_norm_w,
        positions=pos_with_pad,
        starts=starts,
        page_table=pt,
        selected_indices=sel_direct,
    )
    assert torch.equal(head_out_t, head_out_d)
    assert torch.equal(hidden_t, hidden_d)
    head_in_ref, x_norm_ref = _draft_collapse_and_rmsnorm(res4, mix, w512.in_norm, tap512.eps, positions=pos_with_pad)
    kv_ref, kv_v_ref = dequantize_packed_global_kv_cpu(tap512.latent_page, pt, sel_direct, starts, page_size=64)
    delta_ref = tap512.forward_with_dequantized_kv(
        x_norm_ref, positions=pos_with_pad, kv=kv_ref, kv_valid=kv_v_ref, pre_normed=True
    )
    exp_head = (head_in_ref.float() + delta_ref.float()).to(head_in_ref.dtype)
    exp_hidden = F.rms_norm(exp_head.float(), (128,), draft_norm_w.float(), tap512.eps).to(exp_head.dtype)
    assert torch.equal(head_out_t, exp_head)
    assert torch.equal(hidden_t, exp_hidden)
    assert torch.equal(head_out_t[-1], head_in_ref[-1])  # padded row gets zero delta

    # Fail-closed validation for missing index_src / missing state_rows / direct fused call when unavailable.
    with pytest.raises(ValueError, match="selected_indices or index_table"):
        tap512.forward_fused_draft_tail(
            res4, mix, draft_norm_weight=draft_norm_w, positions=pos_with_pad, starts=starts, page_table=pt
        )
    with pytest.raises(ValueError, match="state_rows"):
        tap512.forward_fused_draft_tail(
            res4,
            mix,
            draft_norm_weight=draft_norm_w,
            positions=pos_with_pad,
            starts=starts,
            page_table=pt,
            index_table=idx_table,
            state_rows=None,
        )
    with pytest.raises(ValueError, match="selected_indices or index_table"):
        tap512.forward_pre_ffn_4lane(hidden, res4, positions=pos_with_pad, starts=starts, page_table=pt)
    with pytest.raises(ValueError, match="state_rows"):
        tap512.forward_pre_ffn_4lane(
            hidden, res4, positions=pos_with_pad, starts=starts, page_table=pt, index_table=idx_table, state_rows=None
        )
    with pytest.raises(RuntimeError, match="fused small-M path unavailable"):
        tap512._forward_b12x_mla_fused(
            hidden,
            positions=pos_with_pad,
            starts=starts,
            page_table=pt,
            index_src=sel_direct,
            state_rows=None,
            use_state_table=False,
            batch=batch,
            k_sel=k_sel,
        )

    # Empty 0-row index_table safely gathers all -1 without OOB index_select.
    empty_idx = torch.empty((0, 4), dtype=torch.int32)
    gathered_empty = PreparedGlobalKVTap._gather_index_table(empty_idx, srows)
    assert gathered_empty.shape == (2, 4) and (gathered_empty == -1).all()

    # Empty 0-row forward_fused_draft_tail returns distinct empty (0, dim) tensors without launching kernels.
    empty_head, empty_hidden = tap512.forward_fused_draft_tail(
        torch.empty((0, 4, 128), dtype=torch.bfloat16),
        torch.empty((0, 4), dtype=torch.float32),
        draft_norm_weight=draft_norm_w,
        positions=torch.empty((0,), dtype=torch.int64),
        starts=starts,
        page_table=pt,
        index_table=idx_table,
        state_rows=srows,
    )
    assert empty_head.shape == (0, 128) and empty_head.dtype == torch.bfloat16
    assert empty_hidden.shape == (0, 128) and empty_hidden.dtype == torch.bfloat16
    assert empty_head.data_ptr() != empty_hidden.data_ptr() or empty_head is not empty_hidden

    # VMM memory_capacity (1-D and 0-D scalar) and allow_zero=False mask unbacked and row-0 slots to -1.
    vmm_table = torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=torch.int32)
    vmm_srows = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    for vmm_cap in (torch.tensor([2], dtype=torch.int32), torch.tensor(2, dtype=torch.int32)):
        gathered_vmm = PreparedGlobalKVTap._gather_index_table(
            vmm_table, vmm_srows, memory_capacity=vmm_cap, allow_zero=False
        )
        assert gathered_vmm.tolist() == [[-1, -1], [20, 21], [-1, -1], [-1, -1]]
    head_out_vmm, _ = tap512.forward_fused_draft_tail(
        res4,
        mix,
        draft_norm_weight=draft_norm_w,
        positions=pos_with_pad,
        starts=starts,
        page_table=pt,
        index_table=idx_table,
        state_rows=torch.tensor([0, 3], dtype=torch.int64),
        index_memory_capacity=torch.tensor([2], dtype=torch.int32),
        index_allow_zero=False,
    )
    assert torch.equal(head_out_vmm, head_in_ref)

    # tree_kv_commit fails closed cleanly on CPU, bad ratios, and bad cache widths.
    assert commit_tree_global_kv_batched([], [], torch.zeros((2,), dtype=torch.int32), None, None) is False
    dummy_meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int32),
        page_table=torch.zeros((1, 2), dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="ratio in \\(1, 2\\)"):
        commit_tree_global_kv_layer(
            torch.zeros((2, 64 * 288), dtype=torch.uint8),
            torch.zeros((2,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.int32),
            dummy_meta,
            torch.zeros((1, 2), dtype=torch.int32),
            ratio=3,
        )
    with pytest.raises(ValueError, match="latent_cache"):
        commit_tree_global_kv_layer(
            torch.zeros((2, 64 * 288), dtype=torch.uint8),
            torch.zeros((2,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.int32),
            dummy_meta,
            torch.zeros((1, 2), dtype=torch.int32),
            ratio=2,
        )
    dummy_rec = TreeKVStageRecord(
        values=torch.zeros((2, 512)), gates=torch.zeros((2, 512)), stage_physical_slots=torch.zeros((2,), dtype=torch.int32)
    )
    assert (
        commit_tree_global_kv_batched(
            [(SimpleNamespace(ratio=2), dummy_rec, None)] * 3,
            [(SimpleNamespace(ratio=1), dummy_rec, None)] * 3,
            torch.ones((1,), dtype=torch.int32),
            dummy_meta,
            torch.zeros((1, 2), dtype=torch.int32),
        )
        is False
    )


def test_global_kv_tap_placement_manifest_coercion_and_prefix_inference():
    """GlobalKVTap config validation, disabled-manifest short-circuit, null coercion, and strict explicit prefix."""
    assert ALLOWED_GLOBAL_KV_TAP_PLACEMENTS == frozenset({"post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"})
    assert validate_global_kv_tap_config() == ("post_mtp2", 1, 15)
    assert validate_global_kv_tap_config(placement="pre_mtp2_ffn", index_widen_width=8, max_batch=15) == (
        "pre_mtp2_ffn",
        8,
        15,
    )
    assert validate_global_kv_tap_config(placement="pre_mtp1_ffn", index_widen_width=8, max_batch=0) == (
        "pre_mtp1_ffn",
        8,
        0,
    )
    assert validate_global_kv_tap_config(placement=None, index_widen_width=None, max_batch=None) == (
        "post_mtp2",
        1,
        15,
    )
    with pytest.raises(ValueError, match="placement"):
        validate_global_kv_tap_config(placement="invalid_place")
    for bad_widen in (0, 17, True):
        with pytest.raises(ValueError, match="index_widen_width"):
            validate_global_kv_tap_config(index_widen_width=bad_widen)
    for bad_batch in (-1, True):
        with pytest.raises(ValueError, match="max_batch"):
            validate_global_kv_tap_config(max_batch=bad_batch)

    # Disabled/omitted/None manifest entries short-circuit validation even when sibling fields are invalid.
    for disabled_meta in (
        None,
        {"enabled": False, "placement": "invalid_stub", "index_widen_width": 0, "max_batch": -1},
        {"enabled": None, "placement": "invalid_stub", "index_widen_width": 0, "max_batch": -1},
        {"placement": "invalid_stub", "index_widen_width": 0, "max_batch": -1},
    ):
        assert resolve_manifest_global_kv_tap_config(disabled_meta) == (False, "post_mtp2", 1, 15, None)
    assert resolve_manifest_global_kv_tap_config(
        {"enabled": True, "placement": None, "index_widen_width": None, "max_batch": None}
    ) == (True, "post_mtp2", 1, 15, None)
    assert resolve_manifest_global_kv_tap_config(
        {"enabled": True, "prefix": "mtp.1.global_kv_tap", "placement": None, "index_widen_width": 8, "max_batch": 8}
    ) == (True, "pre_mtp1_ffn", 8, 8, "mtp.1.global_kv_tap")

    for expected_prefix in (
        "mtp.2.global_kv_tap",
        "mtp.1.global_kv_tap",
        "model.layers.mtp.2.global_kv_tap",
        "model.layers.mtp.1.global_kv_tap",
        "global_kv_tap",
    ):
        sample_keys = {f"{expected_prefix}.in_norm.weight": None}
        assert resolve_global_kv_tap_prefix(sample_keys) == expected_prefix

    # Explicit prefix must NOT silently fall back to another tap's prefix.
    only_mtp2 = {"mtp.2.global_kv_tap.in_norm.weight": None, "global_kv_tap.in_norm.weight": None}
    assert resolve_global_kv_tap_prefix(only_mtp2, prefix="mtp.1.global_kv_tap") is None
    assert resolve_global_kv_tap_prefix(only_mtp2, prefix="model.layers.mtp.2.global_kv_tap") == "mtp.2.global_kv_tap"

    # Manifest-less mtp.1.global_kv_tap tensors infer pre_mtp1_ffn in both from_tensors and load_from_loader.
    dim, num_heads, head_dim, q_rank, o_rank = 128, 2, 64, 32, 32
    mtp1_prefix = "mtp.1.global_kv_tap"
    mtp1_tensors = {
        f"{mtp1_prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_down.weight": torch.zeros((q_rank, dim), dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_up.weight": torch.zeros((num_heads * head_dim, q_rank), dtype=torch.bfloat16),
        f"{mtp1_prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32),
        f"{mtp1_prefix}.o_down.weight": torch.zeros((o_rank, num_heads * head_dim), dtype=torch.bfloat16),
        f"{mtp1_prefix}.o_up.weight": torch.zeros((dim, o_rank), dtype=torch.bfloat16),
    }
    w_direct = GlobalKVTapWeights.from_tensors(
        mtp1_tensors, "cpu", head_dim=head_dim, kv_source_layer=20, index_source_layer=36
    )
    assert w_direct.placement == "pre_mtp1_ffn"
    assert w_direct.index_widen_width == 1
    assert w_direct.max_batch == 15

    class _FakeLoader:
        def __init__(self, sources):
            self._sources = sources
            self.flushes = 0
            self._session = SimpleNamespace(flush=self._flush)

        def _flush(self):
            self.flushes += 1

        def _require_open(self):
            return None

        def _queue_tensor(self, name, dtype=None):
            return self._sources[name].to(dtype=dtype)

    # Default prefix=None discovers mtp.1.global_kv_tap; explicit absent prefix returns None.
    fake_loader = _FakeLoader(mtp1_tensors)
    w_loaded = GlobalKVTapWeights.load_from_loader(
        fake_loader, head_dim=head_dim, kv_source_layer=20, index_source_layer=36
    )
    assert w_loaded is not None and w_loaded.placement == "pre_mtp1_ffn"
    assert fake_loader.flushes == 1
    assert (
        GlobalKVTapWeights.load_from_loader(
            _FakeLoader(mtp1_tensors),
            prefix="mtp.2.global_kv_tap",
            head_dim=head_dim,
            kv_source_layer=20,
            index_source_layer=36,
        )
        is None
    )

    # Quantized integer and unscaled FP8 source metadata must fail closed in load_from_loader too.
    for bad_dtype in (torch.int8, torch.float8_e4m3fn):
        bad_quant_sources = dict(mtp1_tensors)
        bad_quant_sources[f"{mtp1_prefix}.q_down.weight"] = torch.zeros((q_rank, dim), dtype=bad_dtype)
        with pytest.raises(ValueError, match="floating-point"):
            GlobalKVTapWeights.load_from_loader(
                _FakeLoader(bad_quant_sources),
                head_dim=head_dim,
                kv_source_layer=20,
                index_source_layer=36,
            )


def test_global_kv_index_broadcast_fits_and_cpu_right_widening(monkeypatch):
    """Broadcast capacity checks gate B <= 8 (and allow_chunked=True) and CPU widening matches reference."""
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: False)
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    rt_16k = SimpleNamespace(world_size=4, heads_per_rank=1, query_head_dim=256, max_batch_size=32)
    rt_4k = SimpleNamespace(world_size=4, heads_per_rank=1, query_head_dim=256, max_batch_size=8)
    for b in range(1, 9):
        assert PreparedGlobalKVIndexBroadcast.fits(b, 512, rt_16k) is True
    assert PreparedGlobalKVIndexBroadcast.fits(9, 512, rt_16k) is False
    assert PreparedGlobalKVIndexBroadcast.fits(16, 512, rt_16k, allow_chunked=True) is True
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, rt_4k) is True
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, rt_4k) is False
    assert PreparedGlobalKVIndexBroadcast.fits(8, 512, rt_4k, allow_chunked=True) is True
    assert PreparedGlobalKVIndexBroadcast.fits(1, 512, None) is False

    rt_roce = SimpleNamespace(kind="roce", max_gather_bytes=16384)
    assert PreparedGlobalKVIndexBroadcast.fits(8, 512, rt_roce) is True
    assert PreparedGlobalKVIndexBroadcast.fits(9, 512, rt_roce) is False
    assert PreparedGlobalKVIndexBroadcast.fits(16, 512, rt_roce, allow_chunked=True) is True

    with pytest.raises(ValueError, match="widen_width"):
        GlobalKVIndexState.allocate(slots=2, device="cpu", topk=8, widen_width=0)
    with pytest.raises(ValueError, match="widen_width"):
        GlobalKVIndexState.allocate(slots=2, device="cpu", topk=8, widen_width=17)

    # CPU right-widening: peak at 20 (score 5.0) emits [20, 21, 22], peak at 19 (score 1.0)
    # emits only [19] because 20 and 21 are already claimed, peak at 29 clamps at lim=30 -> [29].
    state = GlobalKVIndexState.allocate(slots=4, device="cpu", topk=8, widen_width=3)
    sel = torch.tensor(
        [
            [19, 20, 20, 29, -1, 35, 10, 11],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int32,
    )
    scores = torch.tensor(
        [
            [1.0, 5.0, 2.0, 4.0, 9.0, 8.0, float("nan"), -0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int32),
        starts=torch.tensor([29, 7], dtype=torch.int64),
    )
    # Request 0 has lim=30 > topk=8 (widened); request 1 has lim=8 <= topk=8 (short-context bypass).
    state.commit(sel, torch.tensor([1, 1], dtype=torch.int32), meta, scores=scores)
    assert state.indices[1].tolist() == [20, 21, 22, 29, 19, 11, 12, 13]
    assert state.indices[2].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]

    # Fail-closed validation for malformed commit/maintenance/broadcast/op inputs.
    with pytest.raises(ValueError, match="2D selected with width 8"):
        state.commit(sel[:, :4], torch.tensor([1, 1], dtype=torch.int32), meta)
    with pytest.raises(ValueError, match="scores of shape"):
        state.commit(sel, torch.tensor([1, 1], dtype=torch.int32), meta, scores=scores[:, :4])
    with pytest.raises(ValueError, match="accepted_path"):
        state.commit(
            sel,
            torch.tensor([1, 1], dtype=torch.int32),
            meta,
            accepted_path=torch.empty((2, 0), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="apply_maintenance"):
        state.apply_maintenance(
            SimpleNamespace(
                source_slots=torch.zeros((1,), dtype=torch.int32),
                destination_slots=torch.zeros((2,), dtype=torch.int32),
                operation=torch.zeros((2,), dtype=torch.int32),
                num_ops=torch.tensor([2], dtype=torch.int32),
                errors=torch.zeros((2,), dtype=torch.int32),
            )
        )
    bcast_single = PreparedGlobalKVIndexBroadcast(
        2, 8, "cpu", runtime=None, session=None, coordinator=None, name="single"
    )
    with pytest.raises(ValueError, match="expected int32 tensor"):
        bcast_single(torch.zeros((2, 4), dtype=torch.int32))
    with pytest.raises(ValueError, match="expected int32 tensor"):
        bcast_single(torch.zeros((2, 8), dtype=torch.int64))
    with pytest.raises(RuntimeError, match="direct-gather"):
        bcast_single.gather_raw(torch.zeros((2, 8), dtype=torch.int32))
    with pytest.raises(ValueError, match="topk in \\[1, 1024\\]"):
        torch.ops.flare.global_kv_index_gather_widen(
            sel,
            scores,
            meta.starts,
            meta.query_start_loc,
            torch.tensor([1, 1], dtype=torch.int32),
            meta.state_rows,
            torch.zeros((2, 1), dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            state.indices,
            1,
            2048,
            8,
            False,
            True,
            0,
            False,
        )
    with pytest.raises(ValueError, match="widen_width in \\[1, 16\\]"):
        torch.ops.flare.global_kv_index_gather_widen(
            sel,
            scores,
            meta.starts,
            meta.query_start_loc,
            torch.tensor([1, 1], dtype=torch.int32),
            meta.state_rows,
            torch.zeros((2, 1), dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            state.indices,
            1,
            8,
            17,
            False,
            True,
            0,
            False,
        )


@torch.library.custom_op("flare::test_gkv_stub_rw", mutates_args=("out",))
def _stub_rw(inp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_stub_rw.register_fake
def _fake_stub_rw(inp, out):
    pass


@torch.library.custom_op("flare::test_gkv_stub_mla", mutates_args=("out",))
def _stub_mla(q: torch.Tensor, slots: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_stub_mla.register_fake
def _fake_stub_mla(q, slots, lens, out):
    pass


def _storage_root(node):
    seen = set()
    cur = node
    while isinstance(cur, torch.fx.Node) and cur not in seen:
        seen.add(cur)
        if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
            schema = cur.target._schema
            if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                aliases = schema.returns[0].alias_info.before_set
                next_node = None
                for idx, arg_spec in enumerate(schema.arguments):
                    if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                        val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                        if isinstance(val, torch.fx.Node):
                            next_node = val
                            break
                if next_node is not None:
                    cur = next_node
                    continue
        break
    return cur


def _trace_storage_dag(fn):
    module = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
    calls = _lower_storage(module)
    lowered_ops = [
        node.target._schema.name
        for node in module.graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    ]
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    storage_nodes = []
    transitive_roots = {}
    next_aux_id = len(calls)
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = set()
            for x in node.args[0]:
                if isinstance(x, torch.fx.Node):
                    reads.add(_storage_root(x))
                    reads.update(transitive_roots.get(x, ()))
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))
        elif (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.is_mutable
        ):
            reads = set()
            writes = set()
            schema = node.target._schema
            for idx, arg_spec in enumerate(schema.arguments):
                val = node.args[idx] if idx < len(node.args) else node.kwargs.get(arg_spec.name)
                if not isinstance(val, torch.fx.Node):
                    continue
                if arg_spec.alias_info is not None and arg_spec.alias_info.is_write:
                    writes.add(_storage_root(val))
                else:
                    reads.add(_storage_root(val))
                    reads.update(transitive_roots.get(val, ()))
            if writes:
                storage_nodes.append((next_aux_id, reads, writes))
                next_aux_id += 1
        else:
            root = _storage_root(node)
            acc = {root} if root is not node else set()
            for inp in node.all_input_nodes:
                acc.add(_storage_root(inp))
                acc.update(transitive_roots.get(inp, ()))
            if acc:
                transitive_roots[node] = acc

    n = len(storage_nodes)
    adj = {h: set() for h, _, _ in storage_nodes}
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return lowered_ops, call_names, adj


def _has_dep_path(adj, src_handle: int, dst_handle: int) -> bool:
    visited = {src_handle}
    queue = deque([src_handle])
    while queue:
        u = queue.popleft()
        if u == dst_handle:
            return True
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return False


def test_global_kv_tap_overlap_and_maintenance_lowered_storage_dag(monkeypatch):
    """Verify ExternalStream overlap anchoring and reserved_region maintenance ordering with zero snapshots."""
    # 1. PreparedGlobalKVTap._forward_b12x_mla_fused overlap anchoring:
    # start_global_kv_tap_map_slots -> order_barrier -> q_down -> join_global_kv_tap_map_slots -> mla.
    class _StubWrappedTriton:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, _grid_spec):
            kernel = self.kernel

            def _launch(*args, **kw):
                if kernel is gkv_tap_mod._global_kv_tap_q_down_splitk_kernel:
                    _stub_rw(args[0], args[2])
                elif kernel is gkv_tap_mod._global_kv_tap_reduce_q_norm_kernel:
                    _stub_rw(args[0], args[2])
                elif kernel is gkv_tap_mod._global_kv_tap_q_up_rope_kernel:
                    _stub_rw(args[0], args[4])
                elif kernel is gkv_tap_mod._global_kv_tap_o_down_inv_rope_splitk_kernel:
                    _stub_rw(args[0], args[3])
                elif kernel is gkv_tap_mod._global_kv_tap_reduce_o_low_kernel:
                    _stub_rw(args[0], args[1])
                elif kernel is gkv_tap_mod._global_kv_tap_o_up_epilogue_kernel:
                    _stub_rw(args[0], args[3])
                elif kernel is gkv_index_mod._global_kv_index_maintenance_kernel:
                    _stub_rw(args[3], args[6])

            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", _StubWrappedTriton)

    dim, num_heads, head_dim, q_rank, o_rank = 256, 16, 512, 64, 64
    batch, m_len, k_sel = 2, 4, 64
    total_rows = batch * m_len

    def _run_tap_overlap(use_barrier: bool):
        orig_barrier = gkv_tap_mod.order_barrier
        if not use_barrier:
            monkeypatch.setattr(gkv_tap_mod, "order_barrier", lambda anchor, deps: None)
        try:
            with FakeTensorMode():
                dev = torch.device("cuda:0")
                tap = object.__new__(PreparedGlobalKVTap)
                tap.weights = SimpleNamespace(
                    q_down=torch.empty((q_rank, dim), dtype=torch.bfloat16, device=dev),
                    q_norm=torch.empty((q_rank,), dtype=torch.bfloat16, device=dev),
                    q_up=torch.empty((num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=dev),
                    o_down=torch.empty((o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=dev),
                    o_up=torch.empty((dim, o_rank), dtype=torch.bfloat16, device=dev),
                )
                tap.latent_page = torch.empty((2, 64 * 288), dtype=torch.uint8, device=dev)
                tap.frequencies = torch.empty((32,), dtype=torch.float32, device=dev)
                tap.eps = 1e-6
                tap.page_size = 64
                tap.dim = dim
                tap.head_dim = head_dim
                tap.num_heads = num_heads
                tap.q_rank = q_rank
                tap.o_rank = o_rank
                tap._q_down_split_k = 1
                tap._has_aux_stream = True
                tap._aux_stream_handle = 77
                tap._use_fused_small_m = True
                tap._mla_rows = total_rows
                tap._mla_k_sel = k_sel
                tap._swa_lengths = torch.empty((total_rows,), dtype=torch.int32, device=dev)

                def _mla_fn(q, swa_idx, swa_lens, *, indexed_indices, indexed_lengths):
                    out = torch.empty_like(q)
                    _stub_mla(q, indexed_indices, indexed_lengths, out)
                    return out

                tap._mla = _mla_fn

                x_norm = torch.empty((total_rows, dim), dtype=torch.bfloat16, device=dev)
                res4 = torch.empty((total_rows, 4, dim), dtype=torch.bfloat16, device=dev)
                positions = torch.empty((total_rows,), dtype=torch.int64, device=dev)
                starts = torch.empty((batch,), dtype=torch.int64, device=dev)
                page_table = torch.empty((batch, 2), dtype=torch.int32, device=dev)
                index_table = torch.empty((4, k_sel), dtype=torch.int32, device=dev)
                state_rows = torch.empty((batch,), dtype=torch.int64, device=dev)

                def forward():
                    out = tap.forward_pre_ffn_4lane(
                        x_norm,
                        res4,
                        positions=positions,
                        starts=starts,
                        page_table=page_table,
                        index_table=index_table,
                        state_rows=state_rows,
                        index_memory_capacity=torch.empty((1,), dtype=torch.int32, device=dev),
                        index_allow_zero=False,
                    )
                    return out.sum()

                return _trace_storage_dag(forward)
        finally:
            monkeypatch.setattr(gkv_tap_mod, "order_barrier", orig_barrier)

    lowered_ok, names_ok, adj_ok = _run_tap_overlap(True)
    assert "flare::snapshot" not in lowered_ok
    start_h = names_ok.index("flare::start_global_kv_tap_map_slots")
    q_down_h = names_ok.index("flare::test_gkv_stub_rw")
    join_h = names_ok.index("flare::join_global_kv_tap_map_slots")
    mla_h = names_ok.index("flare::test_gkv_stub_mla")
    assert _has_dep_path(adj_ok, start_h, q_down_h)
    assert _has_dep_path(adj_ok, q_down_h, join_h)
    assert _has_dep_path(adj_ok, join_h, mla_h)

    # Negative control: removing order_barrier leaves start_global_kv_tap_map_slots unordered vs q_down.
    _, names_no, adj_no = _run_tap_overlap(False)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_global_kv_tap_map_slots"),
        names_no.index("flare::test_gkv_stub_rw"),
    )

    # 2. GlobalKVIndexState.apply_maintenance ordering after ContinuationPool._copy_rows:
    # Distinct storage (reserved_region) requires dependency=pool.backing -> order_barrier edge;
    # Shared storage (pool.region) keeps direct WAW edge without redundant order_barrier.
    for distinct_storage in (True, False):
        with FakeTensorMode():
            dev = torch.device("cuda:0")
            pool_backing = torch.empty((8, 16), dtype=torch.int32, device=dev)
            indices = (
                torch.empty((8, 4), dtype=torch.int32, device=dev)
                if distinct_storage
                else pool_backing[:, :4]
            )
            state = GlobalKVIndexState.from_buffer(indices, widen_width=1, world_size=4, allow_zero=False)
            commands = SimpleNamespace(
                source_slots=torch.empty((4,), dtype=torch.int32, device=dev),
                destination_slots=torch.empty((4,), dtype=torch.int32, device=dev),
                operation=torch.empty((4,), dtype=torch.int32, device=dev),
                num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
                errors=torch.empty((4,), dtype=torch.int32, device=dev),
            )
            trigger = torch.empty((1,), dtype=torch.int32, device=dev)

            def forward_maint():
                # Simulate PreparedStateTransfer._copy_rows mutating pool_backing.
                _stub_rw(trigger, pool_backing)
                state.apply_maintenance(commands, init_only=True, dependency=pool_backing)
                return indices.sum()

            lowered_m, names_m, adj_m = _trace_storage_dag(forward_maint)
            assert "flare::snapshot" not in lowered_m
            rw_handles = [i for i, n in enumerate(names_m) if n == "flare::test_gkv_stub_rw"]
            assert len(rw_handles) == 2
            if distinct_storage:
                assert "flare::order_barrier" in names_m
            else:
                assert "flare::order_barrier" not in names_m
            assert _has_dep_path(adj_m, rw_handles[0], rw_handles[1])

    # 3. Chunked PreparedGlobalKVIndexBroadcast inter-chunk storage DAG serialization:
    # Both SmP2PAllGather and RoCE PreparedBroadcast must serialize chunks with zero flare::snapshot.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    monkeypatch.setattr(collectives, "declare", lambda sess, reqs, **kw: None)
    monkeypatch.setattr(collectives, "register_finalizer", lambda sess, fn: None)

    sm_rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=16384)
    b_sm_chunked = PreparedGlobalKVIndexBroadcast(
        5, 512, "cpu", runtime=sm_rt, session=object(), coordinator=None, name="dag.sm.chunked"
    )
    with FakeTensorMode():
        term_in = torch.empty((5, 512), dtype=torch.int32)

        def forward_sm_chunked():
            return b_sm_chunked(term_in)

        lowered_sm, names_sm, adj_sm = _trace_storage_dag(forward_sm_chunked)
    assert "flare::snapshot" not in lowered_sm
    sm_handles = [i for i, n in enumerate(names_sm) if n == "flare::pcie_all_gather"]
    assert len(sm_handles) == 3
    assert _has_dep_path(adj_sm, sm_handles[0], sm_handles[1])
    assert _has_dep_path(adj_sm, sm_handles[1], sm_handles[2])

    # Negative control: omitting dependencies leaves chunk gathers unordered in the lowered storage DAG.
    with FakeTensorMode():
        term_in_nc = torch.empty((5, 512), dtype=torch.int32)

        def forward_sm_unlinked():
            out = torch.empty((5, 512), dtype=torch.int32, device=term_in_nc.device)
            for (begin, end), part in zip(b_sm_chunked._sm_p2p_bounds, b_sm_chunked._sm_p2p_parts, strict=True):
                out[begin:end].copy_(part(term_in_nc[begin:end])[0])
            return out

        _, names_sm_nc, adj_sm_nc = _trace_storage_dag(forward_sm_unlinked)
    sm_nc_handles = [i for i, n in enumerate(names_sm_nc) if n == "flare::pcie_all_gather"]
    assert len(sm_nc_handles) == 3
    assert not _has_dep_path(adj_sm_nc, sm_nc_handles[0], sm_nc_handles[1])
    assert not _has_dep_path(adj_sm_nc, sm_nc_handles[1], sm_nc_handles[2])

    # Chunked RoCE PreparedBroadcast serializes pack_i -> gather_i -> unpack_i -> pack_{i+1} on shared storage.
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_roce_plan", lambda rt, coord, surf: SimpleNamespace(request=lambda **kw: kw))
    roce_rt = SimpleNamespace(world_size=4, kind="roce", max_gather_bytes=4096, group=object())
    b_roce_chunked = PreparedGlobalKVIndexBroadcast(
        5, 512, "cpu", runtime=roce_rt, session=object(), coordinator=None, name="dag.roce.chunked"
    )
    for part in b_roce_chunked._bcast_parts:
        part.send = part.received = part._tensors = part._byte_views = None
    with FakeTensorMode():
        term_roce_in = torch.empty((5, 512), dtype=torch.int32)

        def forward_roce_chunked():
            return b_roce_chunked(term_roce_in + 1)

        lowered_roce, names_roce, adj_roce = _trace_storage_dag(forward_roce_chunked)
    assert "flare::snapshot" not in lowered_roce
    pack_h = [i for i, n in enumerate(names_roce) if n == "flare::broadcast_pack"]
    gather_h = [i for i, n in enumerate(names_roce) if n == "flare::pcie_all_gather"]
    unpack_h = [i for i, n in enumerate(names_roce) if n == "flare::broadcast_unpack"]
    assert len(pack_h) == 3 and len(gather_h) == 3 and len(unpack_h) == 3
    for idx in range(3):
        assert _has_dep_path(adj_roce, pack_h[idx], gather_h[idx])
        assert _has_dep_path(adj_roce, gather_h[idx], unpack_h[idx])
    assert _has_dep_path(adj_roce, unpack_h[0], pack_h[1])
    assert _has_dep_path(adj_roce, unpack_h[1], pack_h[2])
