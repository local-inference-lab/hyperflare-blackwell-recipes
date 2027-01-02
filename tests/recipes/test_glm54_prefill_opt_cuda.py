# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for GLM-5.4 prefill communication and MLA optimizations.

Covers:
1. Opt-in high-priority side-stream selection in ``ConcurrentAllReduce`` and
   ``ConcurrentChunkedAllReduce`` across CPU and CUDA ``ScratchArena``s.
2. Backward-compatible ``use_memop_sync`` probing, ``_collective_reserve_sms``
   capability resolution, and ``PreparedAllReduce.fused_add_rms_norm`` signature
   gating.
3. Single-pass ``flare::glm54_add_rms_norm`` parity against
   ``flashinfer.triton.norm.rms_norm``, shape validation, and
   ``ConcurrentAllReduce`` fused/fallback Add+RMSNorm paths.
4. Transient Cycle-0 current-chunk latent cache parity against full
   ``PreparedGlm54DcpReconstruct.reconstruct_latent`` with full-slab sentinel
   verification under CUDA graph capture.
5. Native SM120 MXFP8 ``BatchedQuantizedProjection`` parity for ``kv_b_proj``
   at ``rows=64`` (Cycle 0 and Cycle 1) and ``rows=2048`` (prefill microbatch
   width), plus ``load_attention`` BMM probing at ``max_m=4096``.
6. ``collect_attention_plans`` / ``collect_mlp_plans`` coverage (including
   ``indexer.weight_projection``, ``quantizer_plan``, and ``act_plan``) and
   ``PreparedGlm54Stack`` ``reserve_sms`` forwarding.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight, pack_weight
from b12x.preparation import Plan, PreparationSession
from flashinfer.triton.norm import rms_norm
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import collectives, side_streams
from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    ConcurrentChunkedAllReduce,
    PendingAllReduceAddRmsNorm,
    PreparedAllReduce,
    _collective_reserve_sms,
    create_dma_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
)
from hyperflare_recipes.components.linear import _BMM_ROWS, BatchedQuantizedProjection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
)
from hyperflare_recipes.recipes.glm54.dcp import (
    DCP_PAGE_TOKENS,
    PreparedGlm54DcpReconstruct,
    gather_current_latents_op,
    scatter_current_latents_op,
    warmup_dcp_kernels,
)
from hyperflare_recipes.recipes.glm54.decoder import (
    collect_attention_plans,
    collect_mlp_plans,
    fused_add_rms_norm,
)
from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
from hyperflare_recipes.recipes.glm54.mla import (
    HIDDEN_SIZE,
    KV_LORA_RANK,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QKV_A_WIDTH,
    V_HEAD_DIM,
    MLAScratch,
    PreparedGlm54MLA,
)
from hyperflare_recipes.recipes.glm54.model import (
    Glm54Attention,
    Glm54Config,
    Glm54TextConfig,
)
from hyperflare_recipes.recipes.glm54.state import IndexState, LoopMLAState, MLAState
from hyperflare_recipes.recipes.glm54.weights import Glm54WeightLoader


def _fake_dma_reduce(runtime, handle: int = 1, rows: int = 8):
    plan = SimpleNamespace(
        name=f"dma_plan_{handle}",
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
    )
    return SimpleNamespace(
        single=False,
        runtime=runtime,
        plan=plan,
        handle=handle,
        output=None,
        output_layout=((rows, 8), (8, 1), torch.bfloat16),
        concurrent_input=None,
        fused_add_rms_norm=False,
        functional=lambda *, session: None,
    )


def test_concurrent_stream_selection_cpu_arena_skips_cuda(monkeypatch) -> None:
    """Verify CPU ScratchArena keeps auxiliary_stream even when high_priority_stream=True."""
    from b12x.comm import pcie

    class _FakeDma:
        _use_memop_sync = True

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDma)
    monkeypatch.setattr(collectives, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(
        side_streams,
        "side_stream",
        lambda *a, **k: pytest.fail("CPU ScratchArena must not call side_streams.side_stream"),
    )

    started: list[int] = []
    joined: list[int] = []
    monkeypatch.setattr(
        collectives,
        "_start_all_reduce",
        lambda send, out, deps, handle, stream: started.append(stream),
    )
    monkeypatch.setattr(
        collectives,
        "_join_all_reduce",
        lambda send, out, deps, dep, stream: joined.append(stream),
    )

    arena = ScratchArena("cpu", overlap=True)
    arena._auxiliary_stream = SimpleNamespace(cuda_stream=41)
    rt = _FakeDma()

    cr_default = ConcurrentAllReduce(
        _fake_dma_reduce(rt, 1), workspace=arena, session=object(), parallel_plans=(object(),)
    )
    assert cr_default.stream is arena.auxiliary_stream
    assert cr_default.stream_handle == 41

    cr_hp = ConcurrentAllReduce(
        _fake_dma_reduce(rt, 2),
        workspace=arena,
        session=object(),
        parallel_plans=(object(),),
        high_priority_stream=True,
    )
    assert cr_hp.stream is arena.auxiliary_stream
    assert cr_hp.stream_handle == 41

    parts = [_fake_dma_reduce(rt, 3, rows=4), _fake_dma_reduce(rt, 4, rows=4)]
    cc = ConcurrentChunkedAllReduce(
        parts,
        [(0, 4), (4, 8)],
        workspace=arena,
        session=object(),
        parallel_plans=(object(),),
        high_priority_stream=True,
    )
    assert cc.stream is arena.auxiliary_stream
    assert cc.stream_handle == 41
    pending = cc.start(torch.zeros((8, 8), dtype=torch.bfloat16))
    cc.finish(pending, torch.zeros(1))
    assert started == [41, 41]
    assert joined == [41]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_concurrent_stream_selection_and_chunked_join_cuda(monkeypatch) -> None:
    """Verify opt-in high-priority side_stream reuse and matching chunked start/join handles on CUDA."""
    import cuda.bindings.driver as cuda
    from b12x.comm import pcie

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    class _FakeDma:
        _use_memop_sync = True

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDma)
    monkeypatch.setattr(collectives, "register_finalizer", lambda session, fn: None)

    ws = ScratchArena(device, overlap=True)
    rt = _FakeDma()

    # Default (high_priority_stream=False) stays on workspace.auxiliary_stream for all other recipes.
    cr_default = ConcurrentAllReduce(
        _fake_dma_reduce(rt, 10), workspace=ws, session=object(), parallel_plans=(object(),)
    )
    assert cr_default.stream is ws.auxiliary_stream
    assert cr_default.stream_handle == ws.auxiliary_stream.cuda_stream

    # Opt-in high_priority_stream=True delegates to side_streams.side_stream(..., high_priority=True).
    expected_hp = side_streams.side_stream(device, "dma_all_reduce", high_priority=True)
    cr_hp = ConcurrentAllReduce(
        _fake_dma_reduce(rt, 11),
        workspace=ws,
        session=object(),
        parallel_plans=(object(),),
        high_priority_stream=True,
    )
    assert cr_hp.stream is expected_hp
    assert cr_hp.stream_handle == expected_hp.cuda_stream

    pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
    if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
        st, prio = cuda.cuStreamGetPriority(cuda.CUstream(cr_hp.stream_handle))
        assert st == cuda.CUresult.CUDA_SUCCESS and prio == greatest

    # ConcurrentChunkedAllReduce forwards high_priority_stream and joins the exact same handle.
    started: list[int] = []
    joined: list[int] = []
    monkeypatch.setattr(
        collectives,
        "_start_all_reduce",
        lambda send, out, deps, handle, stream: started.append(stream),
    )
    monkeypatch.setattr(
        collectives,
        "_join_all_reduce",
        lambda send, out, deps, dep, stream: joined.append(stream),
    )
    parts = [_fake_dma_reduce(rt, 12, rows=4), _fake_dma_reduce(rt, 13, rows=4)]
    cc = ConcurrentChunkedAllReduce(
        parts,
        [(0, 4), (4, 8)],
        workspace=ws,
        session=object(),
        parallel_plans=(object(),),
        high_priority_stream=True,
    )
    assert cc.stream is expected_hp
    assert cc.stream_handle == expected_hp.cuda_stream
    assert all(p.stream_handle == cc.stream_handle for p in cc.parts)
    src = torch.zeros((8, 8), dtype=torch.bfloat16, device=device)
    pending = cc.start(src)
    cc.finish(pending, torch.zeros(1, device=device))
    assert started == [expected_hp.cuda_stream, expected_hp.cuda_stream]
    assert joined == [expected_hp.cuda_stream]


def test_dma_runtime_use_memop_sync_and_fused_norm_signature_gating(monkeypatch) -> None:
    """Verify backward-compatible use_memop_sync forwarding, reserve_sms probing, and fused_add_rms_norm gating."""
    from b12x.comm import pcie

    calls: list[dict[str, object]] = []

    class _LegacyDma:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
            calls.append(
                {
                    "cls": "legacy",
                    "exchange_group": exchange_group,
                    "device": device,
                    "max_bytes": max_bytes,
                    "ipc": ipc,
                }
            )

    monkeypatch.setattr(pcie, "DmaAllReduce", _LegacyDma)
    create_dma_all_reduce_runtime("grp", "cpu", max_tokens=1024, hidden_size=64)
    create_prefill_dma_all_reduce_runtime(
        "grp", "cpu", max_tokens=1024, hidden_size=64, use_memop_sync=True
    )
    assert len(calls) == 2
    assert all("use_memop_sync" not in c for c in calls)

    # AsyncTransfer disables prefill DMA allocation completely.
    assert (
        create_prefill_dma_all_reduce_runtime(
            "grp",
            "cpu",
            max_tokens=1024,
            hidden_size=64,
            async_transfer_enabled=True,
            use_memop_sync=True,
        )
        is None
    )

    calls.clear()

    class _MemopDma:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None, use_memop_sync=False):
            calls.append({"cls": "memop", "use_memop_sync": use_memop_sync})
            self._use_memop_sync = bool(use_memop_sync)

    monkeypatch.setattr(pcie, "DmaAllReduce", _MemopDma)
    rt_off = create_dma_all_reduce_runtime("grp", "cpu", max_tokens=1024, hidden_size=64)
    rt_on = create_dma_all_reduce_runtime(
        "grp", "cpu", max_tokens=1024, hidden_size=64, use_memop_sync=True
    )
    assert calls == [{"cls": "memop", "use_memop_sync": False}, {"cls": "memop", "use_memop_sync": True}]
    assert _collective_reserve_sms(rt_off) == 2
    assert _collective_reserve_sms(rt_on) == 0

    # Public capability attributes take precedence over private _use_memop_sync.
    rt_pub_res = _MemopDma(exchange_group="g", device="cpu", max_bytes=128, use_memop_sync=False)
    rt_pub_res.reserve_sms = 1
    assert _collective_reserve_sms(rt_pub_res) == 1
    rt_pub_memop = _MemopDma(exchange_group="g", device="cpu", max_bytes=128, use_memop_sync=False)
    rt_pub_memop.uses_memop_sync = True
    assert _collective_reserve_sms(rt_pub_memop) == 0

    # PreparedAllReduce.fused_add_rms_norm requires matching canonical comm.pcie signature.
    class _MismatchedFusedDma:
        group = object()

        def supports_fused_add_rms_norm(self, inp):
            return True

        def all_reduce_fused_add_rms_norm(
            self,
            inp,
            residual,
            weight,
            *,
            eps,
            plan,
            res_out=None,
            norm_out=None,
            round_before_weight=True,
        ):
            return res_out, norm_out

    class _ValidFusedDma:
        group = object()

        def supports_fused_add_rms_norm(self, inp):
            return True

        def all_reduce_fused_add_rms_norm(
            self,
            inp,
            residual,
            weight,
            epsilon=1e-6,
            *,
            plan,
            out=None,
            residual_out=None,
            round_before_weight=False,
        ):
            return out, residual_out

    monkeypatch.setattr(collectives, "declare", lambda *a, **k: None)
    monkeypatch.setattr(pcie, "dma_query_from_metadata", lambda rt, **k: object())
    monkeypatch.setattr(
        pcie,
        "plan",
        lambda q, runtime: SimpleNamespace(request=lambda **k: object()),
    )
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: [0, 1])

    src = torch.zeros((8, 64), dtype=torch.bfloat16)
    dst = torch.zeros_like(src)

    monkeypatch.setattr(pcie, "DmaAllReduce", _MismatchedFusedDma)
    ar_mismatch = PreparedAllReduce(
        src, dst, runtime=_MismatchedFusedDma(), session=object(), coordinator=None, name="ar_mis"
    )
    assert ar_mismatch.fused_add_rms_norm is False

    monkeypatch.setattr(pcie, "DmaAllReduce", _ValidFusedDma)
    ar_valid = PreparedAllReduce(
        src, dst, runtime=_ValidFusedDma(), session=object(), coordinator=None, name="ar_ok"
    )
    assert ar_valid.fused_add_rms_norm is True

    # Verify _start_all_reduce_add_rms_norm dispatches epsilon, out, and residual_out by keyword.
    captured: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _RecordingRuntime:
        def all_reduce_fused_add_rms_norm(
            self,
            inp,
            residual,
            weight,
            *,
            epsilon=1e-6,
            plan,
            out=None,
            residual_out=None,
            round_before_weight=False,
        ):
            captured.append(
                (
                    (inp, residual, weight),
                    {
                        "epsilon": epsilon,
                        "plan": plan,
                        "out": out,
                        "residual_out": residual_out,
                        "round_before_weight": round_before_weight,
                    },
                )
            )
            return out, residual_out

    fake_plan = object()
    fake_owner = SimpleNamespace(runtime=_RecordingRuntime(), plan=fake_plan)
    monkeypatch.setattr(
        collectives,
        "_launch_auxiliary",
        lambda send, out_buf, handle, stream, fn: fn(fake_owner, send, out_buf),
    )
    res_in = torch.zeros_like(src)
    weight_in = torch.ones((64,), dtype=torch.bfloat16)
    res_out_buf = torch.zeros_like(src)
    norm_out_buf = torch.zeros_like(src)
    collectives._start_all_reduce_add_rms_norm(
        src, res_in, weight_in, res_out_buf, norm_out_buf, [], 1e-5, True, 0, 0
    )
    assert len(captured) == 1
    pos_args, kw_args = captured[0]
    assert pos_args == (src, res_in, weight_in)
    assert kw_args == {
        "epsilon": 1e-5,
        "plan": fake_plan,
        "out": norm_out_buf,
        "residual_out": res_out_buf,
        "round_before_weight": True,
    }


def test_concurrent_all_reduce_fused_add_rms_norm_end_to_end(monkeypatch) -> None:
    """Verify ConcurrentAllReduce.start_add_rms_norm / finish_add_rms_norm fused path end-to-end."""
    rows, hidden = 8, 64
    gen = torch.Generator().manual_seed(42)
    src = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen)
    res = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen)
    weight = torch.randn((hidden,), dtype=torch.bfloat16, generator=gen)

    fused_calls: list[dict[str, object]] = []
    join_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

    class _KwOnlyFusedRuntime:
        def all_reduce_fused_add_rms_norm(
            self,
            inp,
            residual,
            w,
            *,
            epsilon=1e-6,
            plan,
            out=None,
            residual_out=None,
            round_before_weight=False,
        ):
            fused_calls.append(
                {
                    "epsilon": epsilon,
                    "plan": plan,
                    "round_before_weight": round_before_weight,
                }
            )
            summed = (residual.float() + inp.float()).to(residual_out.dtype)
            residual_out.copy_(summed)
            rms = torch.rsqrt((summed.float() ** 2).mean(dim=-1, keepdim=True) + float(epsilon))
            normed = summed.float() * rms
            if round_before_weight:
                normed = normed.to(residual_out.dtype).float()
            out.copy_((normed * w.float()).to(out.dtype))
            return out, residual_out

    fake_plan = object()
    fake_owner = SimpleNamespace(runtime=_KwOnlyFusedRuntime(), plan=fake_plan)
    monkeypatch.setattr(
        collectives,
        "_launch_auxiliary",
        lambda send, out_buf, handle, stream, fn: fn(fake_owner, send, out_buf),
    )
    monkeypatch.setattr(
        collectives,
        "_join_all_reduce_add_rms_norm",
        lambda s, r, w, ro, no, deps, dep, stream: join_calls.append((r, w, ro, no, stream)),
    )

    cr = object.__new__(ConcurrentAllReduce)
    cr.supports_fused_add_rms_norm = True
    cr.reduce = SimpleNamespace(handle=77, concurrent_input=None, output=None)
    cr.stream_handle = 99

    pending = cr.start_add_rms_norm(src, res, weight, 1e-5, round_before_weight=True)
    assert pending.fused is True
    assert pending.residual is res
    assert pending.weight is weight
    assert fused_calls == [{"epsilon": 1e-5, "plan": fake_plan, "round_before_weight": True}]

    dep = torch.zeros((1,), dtype=torch.bfloat16)
    got_res, got_norm = cr.finish_add_rms_norm(pending, dep)
    assert len(join_calls) == 1
    assert join_calls[0] == (res, weight, got_res, got_norm, 99)

    ref_res = (res.float() + src.float()).to(torch.bfloat16)
    ref_rms = torch.rsqrt((ref_res.float() ** 2).mean(dim=-1, keepdim=True) + 1e-5)
    ref_norm = ((ref_res.float() * ref_rms).to(torch.bfloat16).float() * weight.float()).to(torch.bfloat16)
    assert torch.equal(got_res, ref_res)
    assert torch.equal(got_norm, ref_norm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_add_rms_norm_independent_reference_and_fallback_cuda() -> None:
    """Verify flare::glm54_add_rms_norm and ConcurrentAllReduce fallback against flashinfer rms_norm."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(1234)

    for rows, hidden in ((16, 128), (32, HIDDEN_SIZE)):
        res = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen)
        delta = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen)
        w = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen)

        expected_res = (res.float() + delta.float()).to(torch.bfloat16)
        expected_norm = torch.empty_like(expected_res)
        rms_norm(expected_res, w, expected_norm, 1e-5, round_before_weight=True)

        got_res, got_norm = fused_add_rms_norm(res, delta, w, 1e-5)
        torch.cuda.synchronize(device)
        assert torch.equal(got_res, expected_res)
        max_err = (got_norm.float() - expected_norm.float()).abs().max().item()
        assert max_err <= 2e-2, f"hidden={hidden} max_err={max_err}"

    # Shape, device, dtype, and contiguity validation in flare::glm54_add_rms_norm.
    a = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    w64 = torch.ones(64, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="matching 2D tensors"):
        fused_add_rms_norm(a, torch.zeros((4, 32), dtype=torch.bfloat16, device=device), w64, 1e-5)
    with pytest.raises(ValueError, match="1D weight"):
        fused_add_rms_norm(a, a, torch.ones(32, dtype=torch.bfloat16, device=device), 1e-5)
    with pytest.raises(ValueError, match="same device"):
        fused_add_rms_norm(a, torch.zeros((4, 64), dtype=torch.bfloat16, device="cpu"), w64, 1e-5)
    with pytest.raises(ValueError, match="bfloat16"):
        fused_add_rms_norm(a, torch.zeros((4, 64), dtype=torch.float32, device=device), w64, 1e-5)
    non_contig = torch.zeros((64, 4), dtype=torch.bfloat16, device=device).transpose(0, 1)
    assert not non_contig.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        fused_add_rms_norm(a, non_contig, w64, 1e-5)
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.flare.glm54_add_rms_norm(a, a, w64, non_contig, torch.empty_like(a), 1e-5)

    # ConcurrentAllReduce fallback matches independent rms_norm both with default and custom fallback_fn.
    res = torch.randn((16, 128), dtype=torch.bfloat16, device=device, generator=gen)
    src = torch.randn((16, 128), dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.randn((128,), dtype=torch.bfloat16, device=device, generator=gen)
    expected_res = res + src
    expected_norm = torch.empty_like(expected_res)
    rms_norm(expected_res, w, expected_norm, 1e-5, round_before_weight=True)

    cr = object.__new__(ConcurrentAllReduce)
    cr.supports_fused_add_rms_norm = False
    cr.stream = torch.cuda.current_stream(device)
    cr.stream_handle = cr.stream.cuda_stream
    cr.start = lambda s, **_kw: SimpleNamespace(source=s, output=s.clone(), dependencies=[])
    cr.finish = lambda p, _dep: p.output

    pending_default = cr.start_add_rms_norm(src, res, w, 1e-5)
    assert pending_default.fused is False
    got_res_def, got_norm_def = cr.finish_add_rms_norm(pending_default, src)
    assert torch.equal(got_res_def, expected_res)
    assert torch.equal(got_norm_def, expected_norm)

    pending_custom = cr.start_add_rms_norm(src, res, w, 1e-5)
    got_res_cus, got_norm_cus = cr.finish_add_rms_norm(
        pending_custom, src, fallback_fn=fused_add_rms_norm
    )
    assert torch.equal(got_res_cus, expected_res)
    assert (got_norm_cus.float() - expected_norm.float()).abs().max().item() <= 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_cycle0_current_latent_cache_cold_multichunk_and_cudagraph_cuda() -> None:
    """Verify Cycle-0 cache + prior-only reconstruct_latent matches full reconstruct_latent across the entire slab."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    warmup_dcp_kernels(device, dcp_size=4, max_blocks=8)

    dcp_size = 4
    max_superpages = 6
    total_linear_blocks = max_superpages * dcp_size
    total_slots = total_linear_blocks * PAGE_RECORDS  # 1,536 slots
    chunk_tokens = 256

    gen = torch.Generator(device=device).manual_seed(2027)
    gt_full = torch.randint(
        0, 256, (total_slots, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device, generator=gen
    )

    # Stub PreparedGlm54DcpReconstruct._latent_op to exercise the real reconstruct_latent wrapper.
    recon = object.__new__(PreparedGlm54DcpReconstruct)
    recon.world_size = dcp_size
    recon.max_superpages = max_superpages
    recon.device = device
    recon._zero_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
    recon._latent_page_bytes = PAGE_RECORDS * LATENT_RECORD_BYTES

    def _fake_latent_op(cache_view, page_table_view, dst_view, start_sp, end_sp, *, dependencies=()):
        del cache_view, page_table_view, start_sp, dependencies
        n_sp = int(end_sp.item())
        if n_sp > 0:
            dst_view.view(-1, LATENT_RECORD_BYTES)[: n_sp * DCP_PAGE_TOKENS].copy_(
                gt_full[: n_sp * DCP_PAGE_TOKENS]
            )

    recon._latent_op = _fake_latent_op

    cache_dummy = torch.zeros((max_superpages, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
    page_table = torch.arange(max_superpages, dtype=torch.int32, device=device).unsqueeze(0)

    linear_slab = torch.zeros(
        (total_linear_blocks, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
    )
    ref_slab = torch.zeros_like(linear_slab)
    cycle0_cache = torch.zeros((chunk_tokens, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
    positions = torch.full((chunk_tokens,), -1, dtype=torch.int64, device=device)
    dep = torch.zeros((1,), dtype=torch.bfloat16, device=device)

    gather_current_latents_op(linear_slab, positions, cycle0_cache, [dep])
    scatter_current_latents_op(cycle0_cache, positions, linear_slab, [])
    torch.cuda.synchronize(device)

    g_gather = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_gather):
        gather_current_latents_op(linear_slab, positions, cycle0_cache, [dep])
    g_scatter = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_scatter):
        scatter_current_latents_op(cycle0_cache, positions, linear_slab, [])

    scenarios = [
        ("cold_prefill", 0, 256, 0),
        ("aligned_multichunk", 512, 256, 2),
        ("unaligned_with_pad_tail", 100, 200, 1),
    ]
    for name, start_pos, valid_tokens, expected_prior_sp in scenarios:
        prior_end_sp = (start_pos + DCP_PAGE_TOKENS - 1) // DCP_PAGE_TOKENS
        end_pos = start_pos + valid_tokens
        full_end_sp = (end_pos + DCP_PAGE_TOKENS - 1) // DCP_PAGE_TOKENS
        assert prior_end_sp == expected_prior_sp, name

        pos_vec = torch.full((chunk_tokens,), -1, dtype=torch.int64, device=device)
        pos_vec[:valid_tokens] = torch.arange(
            start_pos, end_pos, dtype=torch.int64, device=device
        )
        positions.copy_(pos_vec)

        # Reference: full reconstruct_latent over [0, full_end_sp).
        ref_slab.fill_(0x33)
        recon.reconstruct_latent(
            cache_dummy,
            page_table,
            torch.tensor([full_end_sp], dtype=torch.int32, device=device),
            ref_slab,
        )

        # Cycle 0: prior reconstruct + local write of current chunk [start_pos, end_pos).
        linear_slab.fill_(0x5A)
        recon.reconstruct_latent(
            cache_dummy,
            page_table,
            torch.tensor([prior_end_sp], dtype=torch.int32, device=device),
            linear_slab,
        )
        flat = linear_slab.view(-1, LATENT_RECORD_BYTES)
        flat[start_pos:end_pos].copy_(gt_full[start_pos:end_pos])

        cycle0_cache.fill_(0xA5)
        g_gather.replay()

        # Cycle 1: prior-only reconstruct_latent + cached current-chunk scatter.
        linear_slab.fill_(0x33)
        recon.reconstruct_latent(
            cache_dummy,
            page_table,
            torch.tensor([prior_end_sp], dtype=torch.int32, device=device),
            linear_slab,
        )
        g_scatter.replay()
        torch.cuda.synchronize(device)

        ref_flat = ref_slab.view(-1, LATENT_RECORD_BYTES)
        assert torch.equal(flat[:end_pos], ref_flat[:end_pos]), f"mismatch in scenario {name}"
        # Sentinel check proves scatter never corrupts positions past end_pos.
        assert torch.equal(
            flat[end_pos:], torch.full_like(flat[end_pos:], 0x33)
        ), f"out-of-range write past end_pos in scenario {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_mxfp8_kv_b_proj_single_and_dual_bank_parity_cuda() -> None:
    """Verify native SM120 MXFP8 BatchedQuantizedProjection matches BF16 kv_b_proj on Cycle 0 and Cycle 1."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    rows = 64
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
    text_cfg = Glm54TextConfig()
    attn_mod = Glm54Attention(text_cfg, layer_idx=26)

    gen = torch.Generator(device=device).manual_seed(777)
    kv_vals_fp8 = (
        torch.randn(local_heads * kv_head_width, KV_LORA_RANK, device=device, generator=gen) * 0.25
    ).to(torch.float8_e4m3fn)
    kv_scales_u8 = torch.randint(
        123, 129, (local_heads * kv_head_width, KV_LORA_RANK // 32), dtype=torch.uint8, device=device, generator=gen
    )
    kv_b_mxfp8 = pack_weight(kv_vals_fp8, kv_scales_u8, recipe="mxfp8")
    scale_f32 = torch.ldexp(torch.ones_like(kv_scales_u8, dtype=torch.float32), kv_scales_u8.to(torch.int32) - 127)
    kv_b_bf16 = (
        kv_vals_fp8.float().view(local_heads * kv_head_width, KV_LORA_RANK // 32, 32)
        * scale_f32.unsqueeze(-1)
    ).view(local_heads, kv_head_width, KV_LORA_RANK).to(torch.bfloat16)

    shared_weights = {
        "qkv_a_proj": torch.randn(QKV_A_WIDTH, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_b_proj": torch.randn(local_heads * QK_HEAD_DIM, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "o_proj": torch.randn(HIDDEN_SIZE, local_heads * V_HEAD_DIM, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_a_layernorm.weight": torch.ones(2048, dtype=torch.bfloat16, device=device),
        "kv_a_layernorm.weight": torch.ones(KV_LORA_RANK, dtype=torch.bfloat16, device=device),
        "indexer.wk": torch.randn(128, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.wq_b": torch.randn(32 * 128, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.weights_proj": torch.randn(32, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.k_norm.weight": torch.ones(128, dtype=torch.float32, device=device),
        "indexer.k_norm.bias": torch.zeros(128, dtype=torch.float32, device=device),
    }

    def _build_pair(kv_weight):
        weights = dict(shared_weights, kv_b_proj=kv_weight)
        blocks = 4
        state = MLAState(
            cache=torch.zeros((blocks, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
            index=IndexState(
                cache=torch.zeros((blocks, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
            ),
            loop=LoopMLAState(
                cache=torch.zeros((2, LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
                window_tokens=LOOP_SWA_WINDOW,
                ring_capacity=LOOP_SWA_WINDOW,
            ),
        )
        scratch = MLAScratch.allocate(rows, local_heads, blocks, "prefill", device)
        meta = IndexMetadata.allocate(rows, 1, blocks, device, swa_blocks=blocks)
        pos = torch.arange(rows, dtype=torch.int64, device=device)
        meta.positions.copy_(pos)
        meta.mrope_positions.copy_(pos.unsqueeze(0).expand(3, -1))
        meta.token_slots.copy_(pos)
        meta.swa_token_slots.copy_(pos)
        meta.requests.zero_()
        meta.state_slots.zero_()
        meta.query_start_loc.copy_(torch.tensor([0, rows], dtype=torch.int32, device=device))
        meta.block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.swa_block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.num_tokens.fill_(rows)
        meta.num_seqs.fill_(1)

        src = torch.zeros((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        workspace = ScratchArena(device, overlap=False)
        with PreparationSession(device=device, autotune=False) as session:
            c0 = PreparedGlm54MLA(
                attn_mod,
                weights,
                src,
                scratch,
                state,
                meta,
                mode="prefill",
                session=session,
                name="mla_c0",
                workspace=workspace,
            )
            c1 = c0.prepare_cycle1(
                session=session,
                name="mla_c1",
                workspace=workspace,
                scratch=scratch,
                metadata=meta,
            )
            c0.functional(session=session)
            c1.functional(session=session)
        return c0, c1, meta

    c0_bf16, c1_bf16, meta_bf16 = _build_pair(kv_b_bf16)
    c0_mx, c1_mx, meta_mx = _build_pair(kv_b_mxfp8)
    assert c0_bf16._kv_b_quantized is False and c1_bf16._kv_b_quantized is False
    assert c0_mx._kv_b_quantized is True and c1_mx._kv_b_quantized is True

    x = torch.randn((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    out0_bf16, topk0_bf16, len0_bf16 = c0_bf16(x, meta_bf16)
    out0_mx, topk0_mx, len0_mx = c0_mx(x, meta_mx)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out0_mx, out0_bf16, atol=1e-2, rtol=1.6e-2)
    assert (out0_mx.float() - out0_bf16.float()).abs().mean().item() <= 1e-3

    out1_bf16, _, _ = c1_bf16(x, meta_bf16, prev_topk_indices=topk0_bf16, prev_selected_lengths=len0_bf16)
    out1_mx, _, _ = c1_mx(x, meta_mx, prev_topk_indices=topk0_mx, prev_selected_lengths=len0_mx)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out1_mx, out1_bf16, atol=1e-2, rtol=1.6e-2)
    assert (out1_mx.float() - out1_bf16.float()).abs().mean().item() <= 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_mxfp8_bmm_large_m_2048_parity_cuda() -> None:
    """Verify BatchedQuantizedProjection matches BF16 torch.bmm at prefill microbatch width rows=2048."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    rows = 2048
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM

    gen = torch.Generator(device=device).manual_seed(2048)
    kv_vals_fp8 = (
        torch.randn(local_heads * kv_head_width, KV_LORA_RANK, device=device, generator=gen) * 0.25
    ).to(torch.float8_e4m3fn)
    kv_scales_u8 = torch.randint(
        123,
        129,
        (local_heads * kv_head_width, KV_LORA_RANK // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    kv_packed = pack_weight(kv_vals_fp8, kv_scales_u8, recipe="mxfp8").weight
    vals_3d = kv_packed.values.view(local_heads, kv_head_width, KV_LORA_RANK)
    scales_3d = kv_packed.scale_rows.view(local_heads, kv_head_width, KV_LORA_RANK // 32)
    absorb_w = (vals_3d[:, :QK_NOPE_HEAD_DIM, :], scales_3d[:, :QK_NOPE_HEAD_DIM, :])
    expand_w = (vals_3d[:, QK_NOPE_HEAD_DIM:, :], scales_3d[:, QK_NOPE_HEAD_DIM:, :])

    scale_f32 = torch.ldexp(
        torch.ones_like(kv_scales_u8, dtype=torch.float32), kv_scales_u8.to(torch.int32) - 127
    )
    kv_bf16 = (
        kv_vals_fp8.float().view(local_heads * kv_head_width, KV_LORA_RANK // 32, 32)
        * scale_f32.unsqueeze(-1)
    ).view(local_heads, kv_head_width, KV_LORA_RANK).to(torch.bfloat16)
    absorb_bf16 = kv_bf16[:, :QK_NOPE_HEAD_DIM, :].contiguous()
    expand_bf16 = kv_bf16[:, QK_NOPE_HEAD_DIM:, :].transpose(1, 2).contiguous()

    q_in = torch.randn((local_heads, rows, QK_NOPE_HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    q_out = torch.empty((local_heads, rows, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
    v_in = torch.randn((local_heads, rows, KV_LORA_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    v_out = torch.empty((local_heads, rows, V_HEAD_DIM), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        proj_absorb = BatchedQuantizedProjection(
            q_in, absorb_w, q_out, major="n", session=session, name="absorb_2048"
        )
        proj_expand = BatchedQuantizedProjection(
            v_in, expand_w, v_out, major="k", session=session, name="expand_2048"
        )

    got_q = proj_absorb(q_in, q_out)
    got_v = proj_expand(v_in, v_out)
    ref_q = torch.bmm(q_in, absorb_bf16)
    ref_v = torch.bmm(v_in, expand_bf16)
    torch.cuda.synchronize(device)

    assert (got_q.float() - ref_q.float()).abs().max().item() <= 2e-2
    assert (got_v.float() - ref_v.float()).abs().max().item() <= 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_mla_mrope_col_offset_fallback_parity_cuda(monkeypatch) -> None:
    """Verify PreparedGlm54MLA falls back to torch.cat when run_mrope lacks q_out_col_offset."""
    from hyperflare_recipes.recipes.glm54 import mla as glm54_mla

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    rows = 32
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
    attn_mod = Glm54Attention(Glm54TextConfig(), layer_idx=26)

    gen = torch.Generator(device=device).manual_seed(971)
    kv_b_bf16 = (
        torch.randn(local_heads, kv_head_width, KV_LORA_RANK, dtype=torch.bfloat16, device=device, generator=gen)
        * 0.1
    )
    kv_vals_fp8 = (
        torch.randn(local_heads * kv_head_width, KV_LORA_RANK, device=device, generator=gen) * 0.25
    ).to(torch.float8_e4m3fn)
    kv_scales_u8 = torch.randint(
        123,
        129,
        (local_heads * kv_head_width, KV_LORA_RANK // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    kv_b_mxfp8 = pack_weight(kv_vals_fp8, kv_scales_u8, recipe="mxfp8")

    shared_weights = {
        "qkv_a_proj": torch.randn(QKV_A_WIDTH, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_b_proj": torch.randn(local_heads * QK_HEAD_DIM, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "o_proj": torch.randn(HIDDEN_SIZE, local_heads * V_HEAD_DIM, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_a_layernorm.weight": torch.ones(2048, dtype=torch.bfloat16, device=device),
        "kv_a_layernorm.weight": torch.ones(KV_LORA_RANK, dtype=torch.bfloat16, device=device),
        "indexer.wk": torch.randn(128, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.wq_b": torch.randn(32 * 128, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.weights_proj": torch.randn(32, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.k_norm.weight": torch.ones(128, dtype=torch.float32, device=device),
        "indexer.k_norm.bias": torch.zeros(128, dtype=torch.float32, device=device),
    }

    def _build_pair(kv_weight):
        weights = dict(shared_weights, kv_b_proj=kv_weight)
        blocks = 4
        state = MLAState(
            cache=torch.zeros((blocks, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
            index=IndexState(
                cache=torch.zeros((blocks, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
            ),
            loop=LoopMLAState(
                cache=torch.zeros((2, LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
                window_tokens=LOOP_SWA_WINDOW,
                ring_capacity=LOOP_SWA_WINDOW,
            ),
        )
        scratch = MLAScratch.allocate(rows, local_heads, blocks, "prefill", device)
        meta = IndexMetadata.allocate(rows, 1, blocks, device, swa_blocks=blocks)
        pos = torch.arange(rows, dtype=torch.int64, device=device)
        meta.positions.copy_(pos)
        meta.mrope_positions.copy_(pos.unsqueeze(0).expand(3, -1))
        meta.token_slots.copy_(pos)
        meta.swa_token_slots.copy_(pos)
        meta.requests.zero_()
        meta.state_slots.zero_()
        meta.query_start_loc.copy_(torch.tensor([0, rows], dtype=torch.int32, device=device))
        meta.block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.swa_block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.num_tokens.fill_(rows)
        meta.num_seqs.fill_(1)
        src = torch.zeros((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        workspace = ScratchArena(device, overlap=False)
        with PreparationSession(device=device, autotune=False) as session:
            c0 = PreparedGlm54MLA(
                attn_mod,
                weights,
                src,
                scratch,
                state,
                meta,
                mode="prefill",
                session=session,
                name="mla_mrope_c0",
                workspace=workspace,
            )
            c1 = c0.prepare_cycle1(
                session=session,
                name="mla_mrope_c1",
                workspace=workspace,
                scratch=scratch,
                metadata=meta,
            )
            c0.functional(session=session)
            c1.functional(session=session)
        return c0, c1, meta

    orig_run_mrope = glm54_mla.run_mrope
    fallback_calls = 0

    def _legacy_run_mrope(plan, q_rot, k_rot, position_ids, inv_freq, *, q_out=None, k_out=None):
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_run_mrope(
            plan, q_rot, k_rot, position_ids, inv_freq, q_out=q_out, k_out=k_out
        )

    x = torch.randn((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    for kv_weight in (kv_b_bf16, kv_b_mxfp8):
        c0_direct, c1_direct, meta_direct = _build_pair(kv_weight)
        out0_direct, topk0_d, len0_d = c0_direct(x, meta_direct)
        out1_direct, _, _ = c1_direct(
            x, meta_direct, prev_topk_indices=topk0_d, prev_selected_lengths=len0_d
        )

        fallback_calls = 0
        with monkeypatch.context() as mp:
            mp.setattr(glm54_mla, "run_mrope", _legacy_run_mrope)
            c0_fb, c1_fb, meta_fb = _build_pair(kv_weight)
            assert c0_fb._mrope_supports_col_offset is False
            assert c1_fb._mrope_supports_col_offset is False
            out0_fb, topk0_fb, len0_fb = c0_fb(x, meta_fb)
            out1_fb, _, _ = c1_fb(
                x, meta_fb, prev_topk_indices=topk0_fb, prev_selected_lengths=len0_fb
            )
        torch.cuda.synchronize(device)
        assert fallback_calls == 2
        assert torch.equal(out0_fb, out0_direct)
        assert torch.equal(out1_fb, out1_direct)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_load_attention_probes_serving_bmm_width_and_preserves_formats_cuda(monkeypatch) -> None:
    """Verify load_attention probes can_implement_bmm at max_m=1 and _BMM_ROWS and preserves formats."""
    from b12x import gemm as b12x_gemm

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = Glm54Config(text_config=Glm54TextConfig())
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM

    def _make_stub_loader(kv_fmt: str):
        loader = object.__new__(Glm54WeightLoader)
        loader.config = cfg
        loader.device = device
        loader.online_mxfp8 = False
        loader.shard = SimpleNamespace(partition=lambda n: (0, local_heads))
        loader._layer = lambda idx: f"model.layers.{idx}"
        loader._load_projection_group = lambda *a, **k: "qkv_a"
        loader._load_projection = lambda *a, **k: "proj"
        loader.load_tensor = (
            lambda name, **k: torch.zeros(
                (local_heads * kv_head_width, KV_LORA_RANK),
                dtype=torch.bfloat16,
                device=device,
            )
            if name.endswith(".kv_b_proj.weight")
            else name
        )
        loader.linear_format = lambda p: kv_fmt if p.endswith(".kv_b_proj") else "bfloat16"
        loader.load_linear_group = lambda prefixes, *, row_ranges, **k: pack_weight(
            torch.zeros((local_heads * kv_head_width, KV_LORA_RANK), dtype=torch.float8_e4m3fn, device=device),
            torch.full((local_heads * kv_head_width, KV_LORA_RANK // 32), 127, dtype=torch.uint8, device=device),
            recipe="mxfp8",
        )
        return loader

    probed_max_m: list[int] = []
    orig_can_bmm = b12x_gemm.can_implement_bmm

    def _spying_can_bmm(*args, **kwargs):
        probed_max_m.append(int(kwargs["max_m"]))
        return orig_can_bmm(*args, **kwargs)

    monkeypatch.setattr(b12x_gemm, "can_implement_bmm", _spying_can_bmm)
    mx_attn = _make_stub_loader("mxfp8").load_attention(3)
    assert isinstance(mx_attn["kv_b_proj"], MXFP8LinearWeight)
    assert 1 in probed_max_m and _BMM_ROWS in probed_max_m

    # Reject native MXFP8 when serving slice width _BMM_ROWS is unsupported on non-SM103 GPUs.
    monkeypatch.setattr(
        b12x_gemm, "can_implement_bmm", lambda *a, **k: int(k["max_m"]) < _BMM_ROWS
    )
    with pytest.raises(ValueError, match="BF16 or supported MXFP8"):
        _make_stub_loader("mxfp8").load_attention(3)

    # Guard missing can_implement_bmm on non-SM103 GPUs, and keep native MXFP8 on SM103.
    from hyperflare_recipes.components import sm103

    monkeypatch.setattr(b12x_gemm, "can_implement_bmm", None)
    with pytest.raises(ValueError, match="BF16 or supported MXFP8"):
        _make_stub_loader("mxfp8").load_attention(3)

    monkeypatch.setattr(sm103, "is_sm103", lambda _dev: True)
    sm103_attn = _make_stub_loader("mxfp8").load_attention(3)
    assert isinstance(sm103_attn["kv_b_proj"], MXFP8LinearWeight)

    monkeypatch.setattr(sm103, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(b12x_gemm, "can_implement_bmm", orig_can_bmm)
    bf16_attn = _make_stub_loader("bfloat16").load_attention(3)
    assert isinstance(bf16_attn["kv_b_proj"], torch.Tensor)
    assert bf16_attn["kv_b_proj"].dtype == torch.bfloat16
    assert tuple(bf16_attn["kv_b_proj"].shape) == (local_heads, kv_head_width, KV_LORA_RANK)


def test_collect_plans_includes_weight_projection_quantizer_and_act_plans() -> None:
    """Verify collect_attention_plans and collect_mlp_plans capture indexer weight_projection, quantizer_plan, and act_plan."""

    class _FakePlan(Plan):
        def __init__(self, tag: str):
            self.tag = tag

    p_proj = _FakePlan("proj")
    p_quant = _FakePlan("quantizer")
    p_act = _FakePlan("act")
    p_idx_w = _FakePlan("indexer_weight")
    p_idx_q = _FakePlan("indexer_query")
    p_idx_k = _FakePlan("indexer_key")
    p_down = _FakePlan("mlp_down")
    p_up = _FakePlan("mlp_up")
    p_up_q = _FakePlan("mlp_up_quant")

    fake_attn = SimpleNamespace(
        projections={"qkv_a": SimpleNamespace(plan=p_proj, quantizer_plan=p_quant)},
        query_absorption=None,
        value_expansion=None,
        mrope_plan=None,
        writer=None,
        attention=None,
        indexer=SimpleNamespace(
            query_projection=SimpleNamespace(plan=p_idx_q),
            key_projection=SimpleNamespace(plan=p_idx_k),
            weight_projection=SimpleNamespace(plan=p_idx_w),
            key_plan=None,
            query_plan=None,
            scratch_plans=(),
            selectors=(),
        ),
    )
    attn_plans = collect_attention_plans(fake_attn)
    assert p_proj in attn_plans
    assert p_quant in attn_plans
    assert p_idx_w in attn_plans
    assert p_idx_q in attn_plans
    assert p_idx_k in attn_plans

    fake_mlp = object.__new__(PreparedMLP)
    fake_mlp.up_projection = SimpleNamespace(plan=p_up, quantizer_plan=p_up_q)
    fake_mlp.activation_plan = None
    fake_mlp.down_projection = SimpleNamespace(plan=p_down, act_plan=p_act)
    mlp_plans = collect_mlp_plans(fake_mlp)
    assert set(mlp_plans) == {p_up, p_up_q, p_down, p_act}


def test_prepared_glm54_stack_forwards_collective_reserve_sms(monkeypatch) -> None:
    """Verify PreparedGlm54Stack forwards _collective_reserve_sms(runtime) into pipelined decoder layers."""
    from b12x.comm import pcie
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
    from hyperflare_recipes.recipes.glm54.stack import PreparedGlm54Stack

    class _FakeDma:
        def __init__(self, use_memop: bool):
            self.uses_memop_sync = use_memop

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDma)

    captured_reserve_sms: list[int] = []

    class _StubLayer:
        def __init__(self, *args, **kwargs):
            captured_reserve_sms.append(int(kwargs.get("reserve_sms", -1)))
            self.cr_mlp_1 = None
            self.attention = SimpleNamespace(indexer=None)

        def prepare_cycle1(self, **kwargs):
            return SimpleNamespace(cr_mlp_1=None, attention=SimpleNamespace(indexer=None))

    monkeypatch.setattr(glm54_stack, "PreparedGlm54DecoderLayer", _StubLayer)
    monkeypatch.setattr(glm54_stack, "PreparedEmbedding", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(glm54_stack, "PreparedLoopDampGate", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(glm54_stack, "PreparedSwaSlotBuilder", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(glm54_stack, "warmup_glm54_add_rms_norm", lambda *a, **k: None)
    monkeypatch.setattr(glm54_stack, "_warmup_ring_swa_staging", lambda *a, **k: None)
    monkeypatch.setattr(glm54_stack, "record_numeric_tensor", lambda *a, **k: None)

    for use_memop, world_size, expected_sms in ((True, 4, 0), (False, 4, 2), (False, 1, 0)):
        captured_reserve_sms.clear()
        cfg = Glm54Config(
            text_config=Glm54TextConfig(
                num_hidden_layers=1,
                loop_prelude_layers=0,
                loop_layers=1,
                loop_coda_layers=0,
                first_k_dense_replace=1,
                indexer_types=("full",),
                layer_types=("indexed_attention",),
                mlp_layer_types=("dense",),
            )
        )
        lang = SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=None),
            layers=[SimpleNamespace()],
            loop_gates=[],
            norm=SimpleNamespace(weight=None, variance_epsilon=1e-5),
        )
        model = SimpleNamespace(language_model=lang)
        weights = SimpleNamespace(
            config=cfg,
            tree=SimpleNamespace(model=model),
            embedding=torch.zeros((16, HIDDEN_SIZE), dtype=torch.bfloat16),
            layers=[SimpleNamespace(mlp=SimpleNamespace())],
            loop_gates=[
                SimpleNamespace(weight=None, bias=None),
                SimpleNamespace(weight=None, bias=None),
            ],
            norm=torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16),
            head=None,
            steering=None,
            shard=TensorParallelShard(rank=0, world_size=world_size),
        )
        loop_state = SimpleNamespace(
            ring_capacity=LOOP_SWA_WINDOW,
            window_tokens=LOOP_SWA_WINDOW,
            cache=torch.zeros((2, LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), dtype=torch.uint8),
        )
        state = SimpleNamespace(
            layers=[SimpleNamespace(loop=loop_state)],
            loop_start=0,
            loop_end=1,
        )
        tokens = 4096
        mla_scratch = SimpleNamespace(
            swa_selected_indices=torch.zeros((tokens, LOOP_SWA_WINDOW), dtype=torch.int32),
            swa_selected_lengths=torch.zeros((tokens,), dtype=torch.int32),
        )
        scratch = SimpleNamespace(
            embedding=torch.zeros((tokens, HIDDEN_SIZE), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, HIDDEN_SIZE), dtype=torch.bfloat16),
            hidden=torch.zeros((1, HIDDEN_SIZE), dtype=torch.bfloat16),
            mla=mla_scratch,
            local_logits=None,
            logits=None,
            layer=lambda *, sparse: SimpleNamespace(),
            rows=lambda n, mode, *, sample_rows=1: SimpleNamespace(
                embedding=torch.zeros((n, HIDDEN_SIZE), dtype=torch.bfloat16),
                residual=torch.zeros((n, HIDDEN_SIZE), dtype=torch.bfloat16),
                mla=SimpleNamespace(
                    swa_selected_indices=torch.zeros((n, LOOP_SWA_WINDOW), dtype=torch.int32),
                    swa_selected_lengths=torch.zeros((n,), dtype=torch.int32),
                ),
                layer=lambda *, sparse: SimpleNamespace(),
            ),
        )
        meta = SimpleNamespace(
            token_ids=torch.zeros((tokens,), dtype=torch.int64),
            sample_indices=torch.zeros((1,), dtype=torch.int64),
            indexed=SimpleNamespace(
                positions=torch.arange(tokens, dtype=torch.int64),
                mrope_positions=torch.zeros((3, tokens), dtype=torch.int64),
                token_slots=torch.zeros((tokens,), dtype=torch.int64),
                swa_token_slots=torch.zeros((tokens,), dtype=torch.int64),
                requests=torch.zeros((tokens,), dtype=torch.int32),
                state_slots=torch.zeros((1,), dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
                block_table=torch.zeros((1, 4), dtype=torch.int32),
                swa_block_table=torch.zeros((1, 4), dtype=torch.int32),
                num_tokens=torch.tensor([tokens], dtype=torch.int32),
                num_seqs=torch.tensor([1], dtype=torch.int32),
                active_width=None,
            ),
        )
        arena = ScratchArena("cpu", overlap=True)
        stack_obj = PreparedGlm54Stack(
            weights,
            scratch,
            state,
            meta,
            mode="prefill",
            runtime=_FakeDma(use_memop=use_memop) if world_size > 1 else None,
            vocabulary_runtime=None,
            coordinator=None,
            session=object(),
            name="glm54_test",
            workspace=arena,
            sample=False,
        )
        assert stack_obj.pipelined_prefill is (world_size > 1)
        assert captured_reserve_sms == [expected_sms]


def test_join_all_reduce_add_rms_norm_preserves_residual_and_weight_lifetimes() -> None:
    """Verify fused PendingAllReduceAddRmsNorm and join op keep residual and weight live."""
    arg_names = [
        arg.name for arg in torch.ops.flare.join_all_reduce_add_rms_norm.default._schema.arguments
    ]
    assert "residual" in arg_names
    assert "weight" in arg_names
    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    res = torch.zeros_like(src)
    w = torch.ones((8,), dtype=torch.bfloat16)
    pending = PendingAllReduceAddRmsNorm(
        source=src,
        res_out=torch.empty_like(src),
        norm_out=torch.empty_like(src),
        dependencies=[],
        fused=True,
        residual=res,
        weight=w,
    )
    assert pending.residual is res
    assert pending.weight is w
