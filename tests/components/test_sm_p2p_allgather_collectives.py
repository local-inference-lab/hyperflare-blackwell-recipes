# SPDX-License-Identifier: Apache-2.0
"""Contract and multi-GPU CUDA graph tests for SmP2PAllGather and unified SM-P2P preparation."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b12x.comm import pcie
from b12x.comm.pcie.pcie_dcp_kv_gather import PCIeDCPKVGather, kv_gather_reference
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    PCIeDCPKVReconstruct,
    dcp_kv_reconstruct_reference,
)
from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather, sm_all_gather_reference
from b12x.preparation import CollectiveRequirement, PreparationSession

from hyperflare_recipes.components import collectives as col_mod
from hyperflare_recipes.components import row_ownership as ro_mod
from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedChunkedGatherShards,
    PreparedGatherShards,
    PreparedReduceScatter,
    create_sm_all_gather_runtime,
    row_shard_surfaces,
)
from hyperflare_recipes.components.row_ownership import PreparedOwnedRowAllGather
from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
from hyperflare_recipes.recipes.deepseek41.dcp import (
    NVFP4_LATENT_RECORD_BYTES,
    PreparedDCPKVGather,
    PreparedDCPKVReconstruct,
)


def _cpu_sm_allgather(rank: int = 0, world_size: int = 4, max_bytes: int = 4096):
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


def _cpu_kv_gather(rank: int = 0, world_size: int = 3, max_rows: int = 8):
    ch = PCIeDCPKVGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging0_ptrs=[0x10000 + i * 0x100000 for i in range(world_size)],
        staging1_ptrs=[0x80000 + i * 0x100000 for i in range(world_size)],
        max_rows=max_rows,
        topk=512,
        record_bytes=288,
        exchange_group=SimpleNamespace(tag="pg"),
        max_resident_blocks=64,
    )
    ch._scratch_views = (
        torch.zeros((max_rows, 512, 288), dtype=torch.uint8),
        torch.zeros((max_rows, 512, 288), dtype=torch.uint8),
    )
    return ch


def _cpu_kv_reconstruct(rank: int = 0, world_size: int = 4):
    return PCIeDCPKVReconstruct(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_shard_bytes=1 << 20,
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging_ptrs=[0x10000 + i * 0x100000 for i in range(world_size)],
        exchange_group=SimpleNamespace(tag="pg"),
        threads=256,
        blocks=32,
    )


def test_create_sm_all_gather_runtime_validation_and_forwarding(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda grp: 1)
    with pytest.raises(ValueError, match="world_size >= 2"):
        create_sm_all_gather_runtime(object(), "cuda:0", max_bytes=4096)

    monkeypatch.setattr(dist, "get_world_size", lambda grp: 4)
    with pytest.raises(ValueError, match="positive integer max_bytes"):
        create_sm_all_gather_runtime(object(), "cuda:0", max_bytes=0)

    captured = {}

    def _fake_from_exchange_group(**kwargs):
        captured.update(kwargs)
        return "sm_runtime"

    monkeypatch.setattr(pcie.SmP2PAllGather, "from_exchange_group", staticmethod(_fake_from_exchange_group))
    grp = object()
    ipc = object()
    result = create_sm_all_gather_runtime(
        grp, "cuda:0", max_bytes=8192, ipc=ipc, threads=128, block_limit=32, stream_affine=True
    )
    assert result == "sm_runtime"
    assert captured == {
        "exchange_group": grp,
        "device": "cuda:0",
        "max_bytes": 8192,
        "ipc": ipc,
        "threads": 128,
        "block_limit": 32,
        "stream_affine": True,
    }


def test_prepared_all_gather_routes_sm_p2p_through_b12x_preparation(monkeypatch):
    rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=4096)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    declared = []
    monkeypatch.setattr(col_mod, "declare", lambda sess, reqs, **kw: declared.extend(reqs))

    source = torch.zeros((4, 16), dtype=torch.bfloat16)
    output = torch.zeros((4, 4, 16), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="does not support gated gathers"):
        PreparedAllGather(
            source, output, runtime=rt, session=object(), coordinator=None, name="gated", has_gate=True
        )
    with pytest.raises(ValueError, match="matching \\[world, \\*source\\] output"):
        PreparedAllGather(
            source,
            torch.zeros((4, 64), dtype=torch.bfloat16),
            runtime=rt,
            session=object(),
            coordinator=None,
            name="bad_shape",
        )

    op = PreparedAllGather(
        source, output, runtime=rt, session=object(), coordinator=None, name="ag.sm"
    )
    assert op.sm_p2p is True
    assert op.dma is False
    assert op.roce is False
    assert op.plan.query.surface == "SmP2PAllGather.all_gather_to_dst"
    assert len(declared) == 1
    assert declared[0].name == "ag.sm"
    assert declared[0].collective == CollectiveRequirement(key="ag.sm", ranks=(0, 1, 2, 3))

    calls = []
    monkeypatch.setattr(
        rt,
        "all_gather_to_dst",
        lambda inp, *, plan=None, out=None, launcher=None: calls.append((inp, out, plan)) or out,
    )
    res = op.run_eager(source, output)
    assert res is output
    assert len(calls) == 1
    assert calls[0][0] is source and calls[0][1] is output and calls[0][2] is op.plan


def test_prepared_gather_shards_accepts_sm_p2p_without_enabling_reduce_scatter(monkeypatch):
    rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=4096)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    declared = []
    monkeypatch.setattr(col_mod, "declare", lambda sess, reqs, **kw: declared.extend(reqs))

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    output = torch.zeros((8, 64), dtype=torch.bfloat16)
    assert row_shard_surfaces(rt) is False
    assert PreparedReduceScatter.fits(rt, output, source) is False
    assert PreparedGatherShards.fits(rt, source, output) is True
    assert PreparedChunkedGatherShards.fits(rt, source, output) is True

    op = PreparedGatherShards(
        source, output, runtime=rt, session=object(), coordinator=None, name="gs.sm"
    )
    assert op.sm_p2p is True
    assert op.pcie is True
    assert op.dma is False
    assert op.plan.query.surface == "SmP2PAllGather.all_gather_to_dst"
    assert len(declared) == 1
    assert declared[0].collective == CollectiveRequirement(key="gs.sm", ranks=(0, 1, 2, 3))

    calls = []
    monkeypatch.setattr(
        rt,
        "all_gather_to_dst",
        lambda inp, *, plan=None, out=None, launcher=None: calls.append((inp, tuple(out.shape), plan)) or out,
    )
    res = op(source, output)
    assert res is output
    assert len(calls) == 1
    assert calls[0] == (source, (4, 2, 64), op.plan)


def test_owned_row_allgather_and_dcp_ops_use_native_b12x_preparation(monkeypatch):
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    ro_declared = []
    ro_finalizers = []
    monkeypatch.setattr(ro_mod, "declare", lambda sess, reqs, **kw: ro_declared.extend(reqs))
    monkeypatch.setattr(ro_mod, "register_finalizer", lambda sess, cb, **kw: ro_finalizers.append(cb))

    sm_rt = _cpu_sm_allgather(rank=0, world_size=4, max_bytes=4096)
    src = torch.zeros((2, 32), dtype=torch.int32)
    dst = torch.zeros((8, 32), dtype=torch.int32)
    owned = PreparedOwnedRowAllGather(
        src,
        dst,
        runtime=sm_rt,
        session=object(),
        coordinator=None,
        name="owned.sm",
        buffers=SimpleNamespace(zeros=lambda s, d: torch.zeros(s, dtype=d)),
    )
    assert owned._uses_owner_plan is True
    assert owned.plan.query.surface == "SmP2PAllGather.all_gather_to_dst"
    assert len(ro_declared) == 1
    assert ro_declared[0].collective == CollectiveRequirement(key="owned.sm", ranks=(0, 1, 2, 3))
    assert ro_finalizers == []

    dcp_declared = []
    dcp_finalizers = []
    monkeypatch.setattr(dcp_mod, "declare", lambda sess, reqs, **kw: dcp_declared.extend(reqs))
    monkeypatch.setattr(dcp_mod, "register_finalizer", lambda sess, cb, **kw: dcp_finalizers.append(cb))

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2])
    kvg_rt = _cpu_kv_gather(rank=0, world_size=3, max_rows=8)
    kvg = PreparedDCPKVGather(
        runtime=kvg_rt, rows=4, ratio=2, slot=0, session=object(), coordinator=None, name="kvg.test"
    )
    assert kvg.plan_no_req is not None and kvg.plan_req is not None
    assert kvg.plan_no_req.query.surface == "DcpKvGather.gather"
    assert kvg.plan_no_req.query.call["has_request_ids"] is False
    assert kvg.plan_req.query.call["has_request_ids"] is True
    assert len(dcp_declared) == 2
    assert dcp_finalizers == []

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    kvr_rt = _cpu_kv_reconstruct(rank=0, world_size=4)
    kvr = PreparedDCPKVReconstruct(
        max_superpages=4,
        ratio=2,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=4,
        runtime=kvr_rt,
        session=object(),
        coordinator=None,
        name="kvr.test",
        device=torch.device("cpu"),
    )
    assert kvr.plan is not None
    assert kvr.plan.query.surface == "DcpKvReconstruct.reconstruct"
    assert len(dcp_declared) == 3
    assert dcp_declared[2].collective == CollectiveRequirement(key="kvr.test", ranks=(0, 1, 2, 3))
    assert dcp_finalizers == []


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gpu_worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    group = dist.group.WORLD
    ranks = tuple(range(world_size))

    def barrier(key, req_ranks):
        assert tuple(req_ranks) == ranks
        with torch.cuda.device(device):
            dist.barrier(group=group, device_ids=[rank])

    session = PreparationSession(
        device=device,
        autotune=False,
        compile_workers=1,
        collective_barrier=barrier,
    )
    coordinator = lambda state: (
        state.ready_collectives[0].key if state.ready_collectives else None
    )

    sm_rt = create_sm_all_gather_runtime(group, device, max_bytes=world_size * 4096)
    kvg_rt = PCIeDCPKVGather.from_exchange_group(
        exchange_group=group, device=device, max_rows=8, topk=512, record_bytes=288
    )
    kvr_rt = PCIeDCPKVReconstruct.from_exchange_group(
        exchange_group=group, device=device, max_shard_bytes=1 << 20
    )
    try:
        # 1. PreparedAllGather over SmP2PAllGather
        ag_src = torch.full((4, 32), float(rank + 1), dtype=torch.bfloat16, device=device)
        ag_out = torch.zeros((world_size, 4, 32), dtype=torch.bfloat16, device=device)
        ag_op = PreparedAllGather(
            ag_src, ag_out, runtime=sm_rt, session=session, coordinator=coordinator, name="rec.ag"
        )

        # 2. PreparedGatherShards over SmP2PAllGather
        gs_src = torch.full((2, 64), float(rank + 10), dtype=torch.bfloat16, device=device)
        gs_out = torch.zeros((world_size * 2, 64), dtype=torch.bfloat16, device=device)
        gs_op = PreparedGatherShards(
            gs_src, gs_out, runtime=sm_rt, session=session, coordinator=coordinator, name="rec.gs"
        )

        # 3. PreparedOwnedRowAllGather over SmP2PAllGather
        or_src = torch.full((2, 32), rank + 100, dtype=torch.int32, device=device)
        or_out = torch.zeros((world_size * 2, 32), dtype=torch.int32, device=device)
        or_op = PreparedOwnedRowAllGather(
            or_src,
            or_out,
            runtime=sm_rt,
            session=session,
            coordinator=coordinator,
            name="rec.owned",
            buffers=SimpleNamespace(zeros=lambda s, d: torch.zeros(s, dtype=d, device=device)),
        )

        # 4. PreparedDCPKVGather and PreparedDCPKVReconstruct
        rows = 4
        kvg_op = PreparedDCPKVGather(
            runtime=kvg_rt,
            rows=rows,
            ratio=2,
            slot=0,
            session=session,
            coordinator=coordinator,
            name="rec.kvg",
        )
        max_sp = 4
        kvr_op = PreparedDCPKVReconstruct(
            max_superpages=max_sp,
            ratio=2,
            record_bytes=NVFP4_LATENT_RECORD_BYTES,
            world_size=world_size,
            runtime=kvr_rt,
            session=session,
            coordinator=coordinator,
            name="rec.kvr",
            device=device,
        )

        # Prepare all five ops through the unified PreparationSession!
        session.prepare_declared(coordinator=coordinator) if hasattr(session, "prepare_declared") else None
        # Flush any queued declarations if declare() buffered them; else already prepared.
        session.freeze()

        assert sm_rt._prepared_launcher is None
        assert not kvg_rt._prepared_launchers
        assert not kvr_rt._prepared_launchers

        all_caches_cpu = []
        for r in range(world_size):
            gen = torch.Generator(device="cpu").manual_seed(300 + r)
            all_caches_cpu.append(
                torch.randint(0, 256, (4, 64 * 288), dtype=torch.uint8, generator=gen)
            )
        all_pts_cpu = [torch.tensor([[0, 1, 2, 3]], dtype=torch.int32) for _ in range(world_size)]
        gen_idx = torch.Generator(device="cpu").manual_seed(111)
        g_idx_cpu = torch.randint(0, 128, (rows, 512), dtype=torch.int32, generator=gen_idx)
        g_idx = g_idx_cpu.to(device)
        latent_cache = all_caches_cpu[rank].to(device)
        page_table = all_pts_cpu[rank].to(device)
        scratch_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
        recon_dst = torch.zeros(kvr_op.dst_shape, dtype=torch.uint8, device=device)
        positions = torch.arange(0, 2 * 128 * world_size, dtype=torch.int32, device=device)

        g_ag = torch.cuda.CUDAGraph()
        g_gs = torch.cuda.CUDAGraph()
        g_or = torch.cuda.CUDAGraph()
        g_kvg = torch.cuda.CUDAGraph()
        g_kvr = torch.cuda.CUDAGraph()
        kvg_copy = torch.empty((rows, 512, 288), dtype=torch.uint8, device=device)

        dist.barrier(group=group, device_ids=[rank])
        with session.capture():
            with torch.cuda.graph(g_ag):
                ag_op(ag_src, ag_out)
            with torch.cuda.graph(g_gs):
                gs_op(gs_src, gs_out)
            with torch.cuda.graph(g_or):
                or_op(or_src, output=or_out)
            with kvg_rt.capture(plan=kvg_op.plan_no_req), torch.cuda.graph(g_kvg):
                mla_view, _ = kvg_op(g_idx, latent_cache, page_table, scratch_indices=scratch_idx)
                kvg_copy.copy_(mla_view.view(rows, 512, 288))
            with torch.cuda.graph(g_kvr):
                kvr_op.reconstruct_full(latent_cache, page_table, positions, recon_dst)

        ag_src.fill_(float(rank + 5))
        ag_out.zero_()
        g_ag.replay()
        torch.cuda.synchronize(device)
        exp_ag = sm_all_gather_reference(
            [torch.full((4, 32), float(r + 5), dtype=torch.bfloat16, device=device) for r in range(world_size)]
        )
        assert torch.equal(ag_out, exp_ag)

        gs_src.fill_(float(rank + 20))
        gs_out.zero_()
        g_gs.replay()
        torch.cuda.synchronize(device)
        exp_gs = torch.cat(
            [torch.full((2, 64), float(r + 20), dtype=torch.bfloat16, device=device) for r in range(world_size)],
            dim=0,
        )
        assert torch.equal(gs_out, exp_gs)

        or_src.fill_(rank + 200)
        or_out.zero_()
        g_or.replay()
        torch.cuda.synchronize(device)
        exp_or = torch.cat(
            [torch.full((2, 32), r + 200, dtype=torch.int32, device=device) for r in range(world_size)],
            dim=0,
        )
        assert torch.equal(or_out, exp_or)

        kvg_copy.zero_()
        scratch_idx.fill_(-9)
        g_kvg.replay()
        torch.cuda.synchronize(device)
        ref_kvg, ref_sidx = kv_gather_reference(
            g_idx_cpu, all_caches_cpu, all_pts_cpu, group_records=8, local_page_records=64
        )
        assert torch.equal(kvg_copy.cpu(), ref_kvg)
        assert torch.equal(scratch_idx.cpu(), ref_sidx)

        recon_dst.zero_()
        g_kvr.replay()
        torch.cuda.synchronize(device)
        ref_kvr = dcp_kv_reconstruct_reference(
            all_caches_cpu,
            all_pts_cpu,
            start_sp=0,
            end_sp=2,
            max_superpages=max_sp,
            local_page_bytes=64 * 288,
            group_bytes=8 * 288,
            planar_index=False,
        ).reshape(kvr_op.dst_shape)
        assert torch.equal(recon_dst.cpu(), ref_kvr)
    finally:
        kvr_rt.close()
        kvg_rt.close()
        sm_rt.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >= 2 CUDA GPUs",
)
def test_sm_p2p_collectives_unified_preparation_cuda_graph_tp2():
    port = _free_port()
    mp.spawn(_gpu_worker, args=(2, port), nprocs=2, join=True)
