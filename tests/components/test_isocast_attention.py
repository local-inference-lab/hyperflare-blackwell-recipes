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
def test_isocast_attention_functional_and_cuda_graph_parity_cuda():
    from b12x.attention.isocast.reference import exact_gqa_decode_reference, make_rademacher_signs
    from b12x.preparation import PreparationSession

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

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        comp = object.__new__(PreparedIsoCastAttention)
        comp.caps = caps
        comp.plan = isocast.plan(caps)
        comp.softmax_scale = scale
        comp._functional = True
        comp.binding = None
        res = session.prepare((comp.plan.request(name="isocast_test", prepare_call=comp.plan._benchmark_call),))
        comp.plan = res.plans["isocast_test"]
        comp._finalize_functional()

        state = comp.plan.prepared.state
        ws_bufs = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in comp.plan.scratch_specs()
        )
        out_vref_sum = torch.zeros((batch, h_kv, 1), device=dev, dtype=torch.float32)
        isocast.bisect_and_pack_paged(
            comp.plan,
            scratch=ws_bufs,
            k_far_raw=k_comp,
            v_far_raw=v_comp,
            signs=signs,
            pool=pool,
            page_table=page_table,
            out_vref_sum=out_vref_sum,
            page_off=0,
        )
        k_ex_t = torch.empty_like(k_ex)
        v_ex_t = torch.empty_like(v_ex)
        isocast.transform_exact(
            comp.plan,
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
        out_eager, lse_eager = comp(
            q, k_ex_t, v_ex_t, planes, page_table, num_cells, t_ex_dev, signs
        )
        ref_out, ref_lse = exact_gqa_decode_reference(q, k_all, v_all, softmax_scale=scale, return_lse=True)
        cos = torch.nn.functional.cosine_similarity(
            out_eager.squeeze(1).float(), ref_out.squeeze(1).float(), dim=-1
        )
        assert float(cos.min()) >= 0.985, f"min head cosine={float(cos.min()):.4f}"
        assert float((lse_eager - ref_lse).abs().max()) <= 0.15

        # CUDA Graph capture & replay parity
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            out_graph, lse_graph = comp(
                q, k_ex_t, v_ex_t, planes, page_table, num_cells, t_ex_dev, signs
            )
        out_graph.fill_(float("nan"))
        lse_graph.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)
        assert torch.equal(lse_graph, lse_eager)
        assert state is not None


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
        mode="balanced",
        include_pack=False,
    )
    comp = PreparedIsoCastAttention(caps=caps, session=object(), name="layer0_isocast")
    assert len(declared) == 1
    assert declared[0].name == "layer0_isocast"
    assert len(finalizers) == 1

    comp.functional(session=object())
    assert len(finalizers) == 2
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
