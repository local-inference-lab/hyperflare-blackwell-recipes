# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, tracing, and SM121 CUDA tests for PreparedIsoIndexSelector."""

from __future__ import annotations

from dataclasses import replace
import os

import pytest
import torch
from b12x.attention import isoindex
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.isoindex_indexer import (
    PreparedIsoIndexSelector,
    isoindex_cache_plane_specs,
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


@pytest.mark.parametrize("lsb_bits", [2, 4])
def test_isoindex_cache_plane_specs_and_pool_roundtrip(lsb_bits: int):
    specs = isoindex_cache_plane_specs(num_pages=4, lsb_bits=lsb_bits)
    assert len(specs) == 3
    planes = tuple(
        torch.zeros(shape, dtype=_TORCH_DTYPE[dt_name])
        for _name, shape, dt_name in specs
    )
    pool = pool_from_planes(planes)
    assert pool.num_pages == 4
    assert pool.lsb_bits == lsb_bits

    with pytest.raises(ValueError, match="exactly 3 plane tensors"):
        pool_from_planes(planes[:2])


@pytest.mark.parametrize(
    "variant,num_heads,group_size,budget,signed,lsb_bits,expected_width",
    [
        ("qsa", 4, 4, 512, False, 2, 2051),
        ("dsa", 64, 1, 2048, True, 4, 2048),
    ],
)
def test_isoindex_selector_traces_with_unbacked_plan_handles(
    variant: str,
    num_heads: int,
    group_size: int,
    budget: int,
    signed: bool,
    lsb_bits: int,
    expected_width: int,
):
    graphs = []
    handles = []

    def backend(module, examples):
        graphs.append(module)

        def run(*arguments):
            handles.extend(value for value in arguments if type(value) is int)
            return module.forward(*arguments)

        return run

    caps = isoindex.Caps(
        device="cuda:0",
        variant=variant,
        num_index_heads=num_heads,
        group_size=group_size,
        budget_groups=budget,
        lsb_bits=lsb_bits,
        max_batch=2,
        max_groups=4096,
        signed_weights=signed,
        apply_norm_rope=False,
        include_pack=False,
    )
    comp = object.__new__(PreparedIsoIndexSelector)
    comp.caps = caps
    comp.plan = isoindex.plan(caps)
    comp.z_param = 1.0
    comp.rms_eps = 1e-6
    comp._functional = True
    comp.binding = None
    comp.workspace = None
    comp.scratch_layout = (((64,), torch.uint8),)
    expected_handles = [comp.plan.handle]

    specs = isoindex_cache_plane_specs(num_pages=16, lsb_bits=lsb_bits)
    # Persistent per-layer gauge weights exist before FakeTensorMode tracing
    # (IsoIndexGauge.__post_init__ validates concrete bit-exact symmetry).
    with FakeTensorMode(), torch.compiler.config.patch(unbacked_sources=r".*\._?handle$"):
        iq = torch.empty((2, num_heads, isoindex.D_IDX), dtype=torch.bfloat16)
        planes = tuple(
            torch.empty(shape, dtype=_TORCH_DTYPE[dt_name])
            for _name, shape, dt_name in specs
        )
        gauge = object.__new__(isoindex.IsoIndexGauge)
        object.__setattr__(gauge, "mu_k_nope", torch.empty((64,), dtype=torch.float32))
        object.__setattr__(gauge, "gq_rope", torch.empty((64,), dtype=torch.float32))
        object.__setattr__(gauge, "gk_rope", torch.empty((64,), dtype=torch.float32))
        object.__setattr__(gauge, "GQ_nope", torch.empty((64, 64), dtype=torch.float32))
        object.__setattr__(gauge, "GK_nope", torch.empty((64, 64), dtype=torch.float32))
        object.__setattr__(gauge, "rad128", torch.empty((128,), dtype=torch.float32))
        bt = torch.empty((2, 16), dtype=torch.int32)
        qpos = torch.empty((2,), dtype=torch.int64)
        seqlens = torch.empty((2,), dtype=torch.int32)
        hw = torch.empty((2, num_heads), dtype=torch.float32) if variant == "dsa" else None

        def fn(iq_t, p0, p1, p2, bt_t, qp_t, sl_t, hw_t):
            return comp(
                iq_t,
                (p0, p1, p2),
                gauge,
                bt_t,
                qp_t,
                sl_t,
                head_weights=hw_t,
            )

        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        res = compiled(iq, *planes, bt, qpos, seqlens, hw)
        comp.plan = replace(comp.plan)
        expected_handles.append(comp.plan.handle)
        rebound = compiled(iq, *planes, bt, qpos, seqlens, hw)

    assert res.shape == rebound.shape == (2, expected_width)
    assert res.dtype == rebound.dtype == torch.int32
    assert len(graphs) == 1
    assert handles == expected_handles
    calls = [
        node
        for node in graphs[0].graph.nodes
        if node.target is torch.ops.flare.isoindex_select.default
    ]
    assert len(calls) == 1
    handle_arg = calls[0].args[-1]
    assert handle_arg.op == "placeholder"
    assert isinstance(handle_arg.meta["example_value"], torch.SymInt)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "variant,num_heads,group_size,budget,signed,lsb_bits,n_groups,min_recall",
    [
        ("qsa", 4, 4, 512, False, 2, 2048, 0.90),
        ("dsa", 64, 1, 2048, True, 4, 4096, 0.88),
    ],
)
def test_isoindex_selector_bound_functional_and_cuda_graph_parity_cuda(
    variant: str,
    num_heads: int,
    group_size: int,
    budget: int,
    signed: bool,
    lsb_bits: int,
    n_groups: int,
    min_recall: float,
):
    from b12x.attention.isoindex.reference import exact_relu_index_scores

    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    dev = torch.device("cuda:0")
    batch = 1
    n_pages = (n_groups + isoindex.PAGE_SIZE_GROUPS - 1) // isoindex.PAGE_SIZE_GROUPS
    caps = isoindex.Caps(
        device=dev,
        variant=variant,
        num_index_heads=num_heads,
        group_size=group_size,
        budget_groups=budget,
        lsb_bits=lsb_bits,
        max_batch=batch,
        max_groups=n_groups,
        signed_weights=signed,
        apply_norm_rope=False,
        include_pack=True,
    )
    gen = torch.Generator(device=dev).manual_seed(202)
    k_groups = torch.randn((n_groups, isoindex.D_IDX), device=dev, dtype=torch.bfloat16, generator=gen)
    iq = torch.randn((batch, num_heads, isoindex.D_IDX), device=dev, dtype=torch.bfloat16, generator=gen)
    hw = (
        torch.randn((batch, num_heads), device=dev, dtype=torch.float32, generator=gen)
        if variant == "dsa"
        else None
    )
    gauge = isoindex.fit_centered_bures_gauge(
        iq.reshape(-1, isoindex.D_IDX), k_groups
    )
    pool = isoindex.IsoIndexPagedPool.allocate(n_pages, lsb_bits, dev)
    slot_map = torch.arange(n_groups, device=dev, dtype=torch.int32)
    bt = torch.arange(n_pages, device=dev, dtype=torch.int32).reshape(batch, n_pages)
    seqlen = n_groups * group_size
    qpos = torch.full((batch,), seqlen - 1, device=dev, dtype=torch.int64)
    seqlens = torch.full((batch,), seqlen, device=dev, dtype=torch.int32)
    bound_selected = torch.empty((batch, budget * group_size + (group_size - 1)), device=dev, dtype=torch.int32)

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
        bound_comp = PreparedIsoIndexSelector(
            caps=caps,
            session=tuning_session,
            name=f"isoindex_bound_{variant}",
            workspace=arena,
            bound_operands={
                "pool": pool,
                "gauge": gauge,
                "index_query": iq,
                "comp_block_table": bt,
                "query_positions": qpos,
                "sequence_lengths": seqlens,
                "selected_positions": bound_selected,
                "head_weights": hw,
            },
        )
        func_comp = PreparedIsoIndexSelector(
            caps=caps,
            session=tuning_session,
            name=f"isoindex_func_{variant}",
            workspace=arena,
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
            bound_comp(index_query=torch.zeros_like(iq), comp_block_table=torch.zeros_like(bt))

        isoindex.pack_groups(
            func_comp.plan,
            pool=pool,
            gauge=gauge,
            k_in=k_groups,
            slot_mapping=slot_map,
        )
        planes = (pool.msb_u8, pool.lsb_u8, pool.scale_s2)
        out_bound = bound_comp()
        out_eager = func_comp(iq, planes, gauge, bt, qpos, seqlens, head_weights=hw)

        raw_row = [int(x) for x in out_eager[0].tolist()]
        if variant == "qsa":
            valid = [x for x in raw_row if x >= 0]
            pads = [x for x in raw_row if x < 0]
            assert len(valid) == budget * group_size, f"Expected {budget * group_size} valid positions, got {len(valid)}"
            assert pads == [-1] * (group_size - 1), f"Expected {group_size - 1} -1 pads, got {pads[:8]}"
            assert all(0 <= x < seqlen for x in valid), "QSA emitted out-of-range token position"
            assert len(set(valid)) == len(valid), "QSA emitted duplicate token positions"
            group_offsets: dict[int, set[int]] = {}
            for pos in valid:
                group_offsets.setdefault(pos // group_size, set()).add(pos % group_size)
            assert len(group_offsets) == budget, f"Expected {budget} distinct QSA groups, got {len(group_offsets)}"
            expected_offsets = set(range(group_size))
            assert all(offs == expected_offsets for offs in group_offsets.values()), (
                "Each selected QSA group must contain all group_size offsets exactly once"
            )
            ref_scores = exact_relu_index_scores(iq, k_groups)
            ref_top = set(torch.topk(ref_scores[0], budget).indices.tolist())
            got_groups = set(group_offsets.keys())
        else:
            valid = [x for x in raw_row if x >= 0]
            assert len(valid) == budget, f"Expected {budget} valid DSA positions, got {len(valid)}"
            assert all(0 <= x < seqlen for x in valid), "DSA emitted out-of-range token position"
            assert len(set(valid)) == budget, "DSA emitted duplicate token positions"
            ref_scores = exact_relu_index_scores(iq, k_groups, head_weights=hw)
            ref_top = set(torch.topk(ref_scores[0], budget).indices.tolist())
            got_groups = set(valid)
        recall = len(ref_top & got_groups) / float(budget)
        assert recall >= min_recall, f"{variant} recall={recall:.3f} < {min_recall}"
        assert torch.equal(
            torch.sort(out_bound, dim=-1).values,
            torch.sort(out_eager, dim=-1).values,
        )

        compiled_out = torch.empty_like(out_eager)

        def forward() -> None:
            compiled_out.copy_(func_comp(iq, planes, gauge, bt, qpos, seqlens, head_weights=hw))

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with tuning_session.capture(), torch.cuda.graph(g):
                compiled()
            tuning_session.freeze()
            compiled_out.fill_(-999)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            assert torch.equal(
                torch.sort(compiled_out, dim=-1).values,
                torch.sort(out_eager, dim=-1).values,
            )
        finally:
            g.reset()


def test_isoindex_selector_real_constructor_declares_and_functionalizes(monkeypatch):
    import hyperflare_recipes.components.isoindex_indexer as mod

    declared = []
    finalizers = []
    monkeypatch.setattr(mod, "declare", lambda session, reqs: declared.extend(reqs))
    monkeypatch.setattr(
        mod,
        "register_finalizer",
        lambda session, fn, workspace=None: finalizers.append(fn),
    )

    caps = isoindex.Caps(
        device="cuda:0",
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=2,
        max_groups=4096,
        include_pack=False,
    )
    ws_sentinel = object()
    comp = PreparedIsoIndexSelector(
        caps=caps, session=object(), name="layer0_isoindex", workspace=ws_sentinel
    )
    assert len(declared) == 1
    assert declared[0].name == "layer0_isoindex"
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

    with pytest.raises(ValueError, match="requires index_query"):
        comp()
    with pytest.raises(RuntimeError, match="not finalized"):
        comp(
            torch.empty((1, 4, 128), dtype=torch.bfloat16),
            tuple(torch.empty((1,)) for _ in range(3)),
            isoindex.IsoIndexGauge.identity("cpu"),
            torch.empty((1, 16), dtype=torch.int32),
            torch.empty((1,), dtype=torch.int64),
            torch.empty((1,), dtype=torch.int32),
        )


def test_isoindex_bound_call_rejects_replacement_operands(monkeypatch):
    import hyperflare_recipes.components.isoindex_indexer as mod

    monkeypatch.setattr(mod, "declare", lambda session, reqs: None)
    monkeypatch.setattr(mod, "register_finalizer", lambda session, fn, workspace=None: None)
    caps = isoindex.Caps(
        device="cuda:0",
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        max_batch=1,
        max_groups=2048,
    )
    comp = PreparedIsoIndexSelector(caps=caps, session=object(), name="bound_reject")
    comp.binding = object()
    with pytest.raises(ValueError, match="replacement operands"):
        comp(index_query=torch.zeros((1, 4, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="replacement operands"):
        comp(comp_block_table=torch.zeros((1, 16), dtype=torch.int32))
