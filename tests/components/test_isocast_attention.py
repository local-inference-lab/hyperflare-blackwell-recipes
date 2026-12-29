# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, tracing, and SM121 CUDA tests for PreparedIsoCastAttention."""

from __future__ import annotations

from dataclasses import replace
import math
import os

import pytest
import torch
from b12x.attention import isocast
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.isocast_attention import (
    PreparedIsoCastAttention,
    isocast_cache_plane_specs,
    pool_from_planes,
)

_TORCH_DTYPE = {
    "uint8": torch.uint8,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
}


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def test_isocast_cache_plane_specs_and_pool_roundtrip():
    specs = isocast_cache_plane_specs(num_pages=2, num_kv_heads=4, head_dim=128)
    assert len(specs) == 6
    planes = tuple(
        torch.zeros(shape, dtype=_TORCH_DTYPE[dt_name])
        for _name, shape, dt_name in specs
    )
    pool = pool_from_planes(planes)
    assert pool.num_pages == 2
    assert pool.num_kv_heads == 4
    assert pool.head_dim == 128

    with pytest.raises(ValueError, match="exactly 6 plane tensors"):
        pool_from_planes(planes[:5])


@pytest.mark.parametrize("return_lse", [False, True])
def test_isocast_attention_traces_with_unbacked_plan_handles(return_lse: bool):
    graphs = []
    handles = []

    def backend(module, examples):
        graphs.append(module)

        def run(*arguments):
            handles.extend(value for value in arguments if type(value) is int)
            return module.forward(*arguments)

        return run

    caps = isocast.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        max_batch=2,
        max_pages_per_req=4,
        max_exact_tokens=32,
        mode="balanced",
        return_lse=return_lse,
        include_pack=False,
    )
    comp = object.__new__(PreparedIsoCastAttention)
    comp.caps = caps
    comp.plan = isocast.plan(caps)
    comp.softmax_scale = 1.0 / math.sqrt(128.0)
    comp._functional = True
    comp.binding = None
    comp.workspace = None
    comp.scratch_layout = (((64,), torch.uint8),)
    expected_handles = [comp.plan.handle]

    specs = isocast_cache_plane_specs(num_pages=4, num_kv_heads=4, head_dim=128)
    with FakeTensorMode(), torch.compiler.config.patch(unbacked_sources=r".*\._?handle$"):
        q = torch.empty((2, 16, 1, 128), dtype=torch.bfloat16)
        k_ex = torch.empty((2, 4, 32, 128), dtype=torch.bfloat16)
        v_ex = torch.empty((2, 4, 32, 128), dtype=torch.bfloat16)
        planes = tuple(
            torch.empty(shape, dtype=_TORCH_DTYPE[dt_name])
            for _name, shape, dt_name in specs
        )
        page_table = torch.empty((2, 4), dtype=torch.int32)
        num_cells = torch.empty((2,), dtype=torch.int32)
        t_ex = torch.empty((2,), dtype=torch.int32)
        signs = torch.empty((128,), dtype=torch.float32)

        def fn(q_t, ke_t, ve_t, p0, p1, p2, p3, p4, p5, pt_t, nc_t, tex_t, sg_t):
            return comp(
                q_t,
                ke_t,
                ve_t,
                (p0, p1, p2, p3, p4, p5),
                pt_t,
                nc_t,
                tex_t,
                sg_t,
            )

        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        res = compiled(q, k_ex, v_ex, *planes, page_table, num_cells, t_ex, signs)
        comp.plan = replace(comp.plan)
        expected_handles.append(comp.plan.handle)
        rebound = compiled(q, k_ex, v_ex, *planes, page_table, num_cells, t_ex, signs)

    if return_lse:
        out, lse = res
        out2, lse2 = rebound
        assert out.shape == out2.shape == (2, 1, 16, 128)
        assert lse.shape == lse2.shape == (2, 16)
        assert lse.dtype == lse2.dtype == torch.float32
    else:
        assert res.shape == rebound.shape == (2, 1, 16, 128)
        assert res.dtype == rebound.dtype == torch.bfloat16
    assert len(graphs) == 1
    assert handles == expected_handles
    calls = [
        node
        for node in graphs[0].graph.nodes
        if node.target is torch.ops.flare.isocast_decode.default
    ]
    assert len(calls) == 1
    handle_arg = calls[0].args[-1]
    assert handle_arg.op == "placeholder"
    assert isinstance(handle_arg.meta["example_value"], torch.SymInt)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_attention_bound_functional_and_cuda_graph_parity_cuda():
    from b12x.attention.isocast.reference import exact_gqa_decode_reference, make_rademacher_signs

    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    dev = torch.device("cuda:0")
    batch, h_q, h_kv, head_dim = 1, 16, 4, 128
    num_pages = 2
    n_compressed = num_pages * isocast.PAGE_TOKENS
    t_ex = 32
    scale = 1.0 / math.sqrt(float(head_dim))

    caps = isocast.Caps(
        device=dev,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        max_batch=batch,
        max_pages_per_req=num_pages,
        max_exact_tokens=t_ex,
        mode="ceiling",
        return_lse=True,
        include_pack=True,
    )
    gen = torch.Generator(device=dev).manual_seed(101)
    k_all = torch.randn((batch, h_kv, n_compressed + t_ex, head_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.45
    v_all = torch.randn((batch, h_kv, n_compressed + t_ex, head_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.45
    q = torch.randn((batch, h_q, 1, head_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.45
    signs = make_rademacher_signs(head_dim, device=dev)

    k_comp = k_all[:, :, :n_compressed, :].contiguous()
    v_comp = v_all[:, :, :n_compressed, :].contiguous()
    k_ex = k_all[:, :, n_compressed:, :].contiguous()
    v_ex = v_all[:, :, n_compressed:, :].contiguous()
    pool = isocast.PagedIsoCastPool.allocate(num_pages, h_kv, head_dim, dev)
    page_table = torch.arange(num_pages, device=dev, dtype=torch.int32).reshape(batch, num_pages)
    num_cells = torch.full((batch,), num_pages * isocast.PAGE_CELLS, device=dev, dtype=torch.int32)
    t_ex_dev = torch.full((batch,), t_ex, device=dev, dtype=torch.int32)
    k_ex_t = torch.empty_like(k_ex)
    v_ex_t = torch.empty_like(v_ex)
    bound_out = torch.empty((batch, 1, h_q, head_dim), device=dev, dtype=torch.bfloat16)
    bound_lse = torch.empty((batch, h_q), device=dev, dtype=torch.float32)

    from ignition.preparation.compilation import compile_forward

    with RecordedPreparationSession(
        device=dev,
        checkpoint="component-test",
        workload_schema="component-test",
        numerical_policy="fp32",
        autotune_effort="off",
        compile_workers=1,
    ) as tuning_session:
        arena = ScratchArena(device=dev)
        tuning_session.register_scratch(arena)
        bound_comp = PreparedIsoCastAttention(
            caps=caps,
            session=tuning_session,
            name="isocast_bound",
            workspace=arena,
            softmax_scale=scale,
            bound_operands={
                "q": q,
                "k_exact": k_ex_t,
                "v_exact": v_ex_t,
                "pool": pool,
                "page_table": page_table,
                "num_cells_per_req": num_cells,
                "t_ex_per_req": t_ex_dev,
                "max_cells": num_pages * isocast.PAGE_CELLS,
                "signs": signs,
                "output": bound_out,
                "output_lse": bound_lse,
            },
        )
        func_comp = PreparedIsoCastAttention(
            caps=caps,
            session=tuning_session,
            name="isocast_func",
            workspace=arena,
            softmax_scale=scale,
        ).functional(session=tuning_session)
        assert func_comp.workspace is None
        tuning_session.tune()
        assert bound_comp.binding is not None
        assert func_comp.workspace is None
        arena_lo = arena.tensor.data_ptr()
        arena_hi = arena_lo + arena.tensor.nbytes
        bound_scratch = tuple(bound_comp.binding.ws.values())
        assert len(bound_scratch) > 0
        for buf in bound_scratch:
            assert arena_lo <= buf.data_ptr() < arena_hi

        with pytest.raises(ValueError, match="replacement operands"):
            bound_comp(q=torch.zeros_like(q))

        ws_bufs = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in func_comp.plan.scratch_specs()
        )
        out_vref_sum = torch.zeros((batch, h_kv, 1), device=dev, dtype=torch.float32)
        isocast.bisect_and_pack_paged(
            func_comp.plan,
            scratch=ws_bufs,
            k_far_raw=k_comp,
            v_far_raw=v_comp,
            signs=signs,
            pool=pool,
            page_table=page_table,
            out_vref_sum=out_vref_sum,
            page_off=0,
        )
        isocast.transform_exact(
            func_comp.plan,
            k_in=k_ex,
            v_in=v_ex,
            signs=signs,
            k_out=k_ex_t,
            v_out=v_ex_t,
        )

        planes = (
            pool.plane_p1,
            pool.cell_stats,
            pool.plane_mo,
            pool.plane_v,
            pool.s_V,
            pool.plane_k_lsb,
        )
        out_bound, lse_bound = bound_comp()
        out_eager, lse_eager = func_comp(
            q,
            k_ex_t,
            v_ex_t,
            planes,
            page_table,
            num_cells,
            t_ex_dev,
            signs,
            max_cells=num_pages * isocast.PAGE_CELLS,
        )
        ref_out, ref_lse = exact_gqa_decode_reference(q, k_all, v_all, softmax_scale=scale, return_lse=True)
        min_head_cos = (
            torch.nn.functional.cosine_similarity(out_eager.float(), ref_out.float(), dim=-1).min().item()
        )
        max_lse_diff = (lse_eager - ref_lse.float()).abs().max().item()
        assert min_head_cos >= 0.985, f"Expected min head cosine >= 0.985, got {min_head_cos}"
        assert max_lse_diff <= 0.15, f"Expected max LSE abs diff <= 0.15, got {max_lse_diff}"
        torch.testing.assert_close(out_bound, out_eager, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(lse_bound, lse_eager, atol=1e-4, rtol=1e-4)

        compiled_out = torch.empty_like(out_eager)
        compiled_lse = torch.empty_like(lse_eager)

        def forward() -> None:
            o, lse = func_comp(
                q,
                k_ex_t,
                v_ex_t,
                planes,
                page_table,
                num_cells,
                t_ex_dev,
                signs,
                max_cells=num_pages * isocast.PAGE_CELLS,
            )
            compiled_out.copy_(o)
            compiled_lse.copy_(lse)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with tuning_session.capture(), torch.cuda.graph(g):
                compiled()
            tuning_session.freeze()
            compiled_out.fill_(float("nan"))
            compiled_lse.fill_(float("nan"))
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            torch.testing.assert_close(compiled_out, out_eager, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(compiled_lse, lse_eager, atol=1e-4, rtol=1e-4)
        finally:
            g.reset()


def test_isocast_attention_real_constructor_declares_and_functionalizes(monkeypatch):
    import hyperflare_recipes.components.isocast_attention as mod

    declared = []
    finalizers = []
    monkeypatch.setattr(mod, "declare", lambda session, reqs: declared.extend(reqs))
    monkeypatch.setattr(
        mod,
        "register_finalizer",
        lambda session, fn, workspace=None: finalizers.append(fn),
    )

    caps = isocast.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        max_batch=2,
        max_pages_per_req=4,
        max_exact_tokens=32,
        include_pack=False,
    )
    ws_sentinel = object()
    comp = PreparedIsoCastAttention(
        caps=caps, session=object(), name="layer0_isocast", workspace=ws_sentinel
    )
    assert len(declared) == 1
    assert declared[0].name == "layer0_isocast"
    assert declared[0].benchmark_call is not None
    assert len(finalizers) == 1
    assert comp.workspace is ws_sentinel

    with pytest.raises(RuntimeError, match="finalized before bound call"):
        comp()

    comp.functional(session=object())
    assert comp.workspace is None
    assert len(finalizers) == 2
    # Repeated functional() calls are idempotent and do not duplicate finalizers.
    comp.functional(session=object())
    assert len(finalizers) == 2

    with pytest.raises(ValueError, match="requires q, k_exact"):
        comp()
    with pytest.raises(RuntimeError, match="not finalized"):
        comp(
            torch.empty((1, 16, 1, 128), dtype=torch.bfloat16),
            torch.empty((1, 4, 32, 128), dtype=torch.bfloat16),
            torch.empty((1, 4, 32, 128), dtype=torch.bfloat16),
            tuple(torch.empty((1,)) for _ in range(6)),
            torch.empty((1, 4), dtype=torch.int32),
            torch.empty((1,), dtype=torch.int32),
            torch.empty((1,), dtype=torch.int32),
            torch.empty((128,), dtype=torch.float32),
        )


def test_isocast_rejects_invalid_softmax_scale_and_capacity_overflow(monkeypatch):
    import hyperflare_recipes.components.isocast_attention as mod

    monkeypatch.setattr(mod, "declare", lambda session, reqs: None)
    monkeypatch.setattr(mod, "register_finalizer", lambda session, fn, workspace=None: None)
    caps = isocast.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=4,
        max_exact_tokens=32,
        return_lse=True,
    )
    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="softmax_scale"):
            PreparedIsoCastAttention(caps=caps, session=object(), name="bad_scale", softmax_scale=bad_scale)

    comp = PreparedIsoCastAttention(caps=caps, session=object(), name="cap_check").functional(session=object())
    comp._finalize_functional()
    q_big = torch.empty((2, 1, 16, 128), dtype=torch.bfloat16)
    k_ex = torch.empty((2, 32, 2, 128), dtype=torch.bfloat16)
    v_ex = torch.empty((2, 32, 2, 128), dtype=torch.bfloat16)
    planes = tuple(torch.empty((1,), dtype=torch.uint8) for _ in range(6))
    pt = torch.zeros((2, 4), dtype=torch.int32)
    nc = torch.zeros((2,), dtype=torch.int32)
    tex = torch.zeros((2,), dtype=torch.int32)
    signs = torch.ones((128,), dtype=torch.float32)
    with pytest.raises(ValueError, match="max_batch"):
        comp(q_big, k_ex, v_ex, planes, pt, nc, tex, signs)
    with pytest.raises(ValueError, match="max_cells"):
        comp(q_big[:1], k_ex[:1], v_ex[:1], planes, pt[:1], nc[:1], tex[:1], signs, max_cells=9999)
