# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Projection-chain temporaries remain live through auxiliary-stream joins."""

import os

import pytest
import torch

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an assigned CUDA device")


@pytest.mark.parametrize("rows", [3, 129])
@torch.no_grad()
def test_functional_projection_chain_replay_preserves_local_input(rows):
    device = torch.device("cuda:0")
    torch.manual_seed(321)
    seed = torch.randn(rows, 128, dtype=torch.bfloat16, device=device)
    template = torch.empty_like(seed)
    weights = [torch.randn(128, 128, dtype=torch.bfloat16, device=device) * .1 for _ in range(3)]
    expected_side, expected_main = torch.empty_like(seed), torch.empty_like(seed)
    side, main_output = torch.empty_like(seed), torch.empty_like(seed)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="projection-chain",
            workload_schema="projection-chain", numerical_policy="bf16") as session:
        session.register_scratch(arena)
        first = UnquantizedProjection(template, weights[0], torch.empty_like(seed), session=session, name="first")
        second = UnquantizedProjection(first.output, weights[1], torch.empty_like(seed), session=session, name="second")
        main = UnquantizedProjection(template, weights[2], torch.empty_like(seed), session=session, name="main")
        chain = ConcurrentProjectionChain((first, second), parallel_plans=(main.plan,), session=session, workspace=arena)
        chain.functional(session=session)
        main.functional(session=session)
        session.tune()
        arena.release_preparation()
        assert chain.projections is chain.workspace is chain.arena is None

        def forward():
            source = seed.clone()
            pending = chain.start(source)
            dependency = main(source)
            result = chain.finish(pending, dependency)
            side.copy_(result)
            main_output.copy_(dependency)
            source.fill_(float("nan"))

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        try:
            for gain in (1., -.5, 2.):
                seed.mul_(gain)
                expected_side.copy_(second(first(seed)))
                expected_main.copy_(main(seed))
                side.fill_(float("nan"))
                main_output.fill_(float("nan"))
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for field in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                    assert after[field] == before[field]
                torch.testing.assert_close(side, expected_side, rtol=0, atol=0)
                torch.testing.assert_close(main_output, expected_main, rtol=0, atol=0)
        finally:
            graph.reset()


@torch.no_grad()
def test_concurrent_attention_aux_indexed_tune_and_cudagraph_replay():
    """ConcurrentAttentionAux(has_indexer=True) tunes, captures, and replays at 0-ULP parity."""
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.gemm.blockscaled import pack_weight

    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
    from hyperflare_recipes.components.projection_overlap import (
        ConcurrentAttentionAux,
        _PENDING_INDEX_EVENTS,
        _run_mxfp8_with_rope,
    )
    from hyperflare_recipes.components.sm103_projection import bf16_out

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202681)
    rows, hidden = 32, 1280
    q_heads, q_head_dim = 4, 512
    iq_heads, iq_head_dim, rope_dim = 32, 128, 64
    pages, page_size = 16, 64
    iw_scale = float(128 ** -0.5 * 32 ** -0.5)

    def make_mxfp8_weight(out_features: int, in_features: int, *, positive: bool = False):
        w_bf16 = (
            ((torch.rand((out_features, in_features), generator=gen) + 0.5) * 0.05)
            if positive
            else (torch.randn((out_features, in_features), generator=gen) * 0.05)
        ).to(device=device, dtype=torch.bfloat16)
        q = quantize_mxfp8_rows_torch(w_bf16)
        packed = pack_weight(
            q.values.contiguous(),
            q.scale_rows.view(torch.uint8).reshape(out_features, -1).contiguous(),
            recipe="mxfp8",
        )
        return packed

    q_weight = make_mxfp8_weight(q_heads * q_head_dim, hidden)
    iq_weight = make_mxfp8_weight(iq_heads * iq_head_dim, hidden, positive=True)
    iw_weight = ((torch.rand((iq_heads, hidden), generator=gen) + 0.5) * 0.05).to(device=device, dtype=torch.bfloat16)
    main_weight = (torch.randn((128, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)

    query_low = ((torch.rand((rows, hidden), generator=gen) + 0.5) * 0.2).to(device=device, dtype=torch.bfloat16)
    source = ((torch.rand((rows, hidden), generator=gen) + 0.5) * 0.2).to(device=device, dtype=torch.bfloat16)
    theta = torch.randn((rows, rope_dim // 2), generator=gen, dtype=torch.float32)
    layer_angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).to(device=device).contiguous()
    theta_iq = torch.randn((rows, rope_dim // 2), generator=gen, dtype=torch.float32)
    index_angles = torch.cat([torch.cos(theta_iq), torch.sin(theta_iq)], dim=-1).to(device=device).contiguous()

    index_cache = torch.empty((pages, page_size * 68), dtype=torch.uint8, device=device)
    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    lengths = torch.full((rows,), pages * page_size, dtype=torch.int32, device=device)
    active_width = torch.tensor([pages * page_size], dtype=torch.int32, device=device)

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="aux-indexed-overlap", workload_schema="aux-indexed-overlap",
        numerical_policy="default", autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        q_b = QuantizedProjection(
            query_low, q_weight, torch.empty((rows, q_heads * q_head_dim), dtype=torch.bfloat16, device=device),
            session=session, name="q_b", workspace=arena, activation_mode="auto",
        )
        index_query = QuantizedProjection(
            query_low, iq_weight, torch.empty((rows, iq_heads * iq_head_dim), dtype=torch.bfloat16, device=device),
            session=session, name="index_query", workspace=arena, activation_mode="auto",
        )
        index_weight = UnquantizedProjection(
            source, iw_weight, torch.empty((rows, iq_heads), dtype=torch.bfloat16, device=device),
            session=session, name="index_weight", alpha=iw_scale,
        )
        main = UnquantizedProjection(
            source, main_weight, torch.empty((rows, 128), dtype=torch.bfloat16, device=device),
            session=session, name="main",
        )
        selector = PreparedMXFP4Indexer(
            index_query.output.view(rows, iq_heads, iq_head_dim), index_weight.output, index_cache,
            page_table, lengths, active_width, torch.empty((rows, 512), dtype=torch.int32, device=device),
            page_size=page_size, session=session, name="selector", workspace=arena, mode="decode",
        )
        aux = ConcurrentAttentionAux(
            q_b, parallel_plans=(main.plan,), session=session, workspace=arena,
            index_query=index_query, index_weight=index_weight,
            selectors=(selector,), selector_rows=rows,
            q_head_dim=q_head_dim, iq_head_dim=iq_head_dim, rope_dim=rope_dim,
        )
        # Call functional() before session.tune() matching PreparedAttention.__init__.
        aux.functional(session=session)
        main.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        # Populate alternating hot/cold keys on the nope half (dims 0..63) so top-512 has no BF16
        # cutoff ties and flips cleanly between even and odd indices as query_low changes sign.
        keys = torch.zeros((pages * page_size, iq_head_dim), dtype=torch.bfloat16, device=device)
        keys[0::2, : iq_head_dim - rope_dim].fill_(1.0)
        keys[1::2, : iq_head_dim - rope_dim].fill_(-1.0)
        selector.write_keys(keys, torch.arange(pages * page_size, device=device))

        out_q = torch.empty((rows, q_heads * q_head_dim), dtype=torch.bfloat16, device=device)
        out_iq = torch.empty((rows, iq_heads * iq_head_dim), dtype=torch.bfloat16, device=device)
        out_iw = torch.empty((rows, iq_heads), dtype=torch.bfloat16, device=device)
        out_sel = torch.empty((rows, 512), dtype=torch.int32, device=device)
        out_main = torch.empty((rows, 128), dtype=torch.bfloat16, device=device)

        def forward():
            pending = aux.start(query_low, source, layer_angles, index_angles=index_angles)
            dep = main(source)
            iq_flat, iw, quantized = aux.finish_indexer(pending, dep)
            sel = selector(iq_flat.view(rows, iq_heads, iq_head_dim), iw, page_table, lengths, active_width,
                           quantized=quantized[0])
            q_flat = aux.finish(pending, sel)
            out_q.copy_(q_flat)
            out_iq.copy_(iq_flat)
            out_iw.copy_(iw)
            out_sel.copy_(sel)
            out_main.copy_(dep)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        ref_ws = torch.empty(aux.workspace_nbytes, dtype=torch.uint8, device=device)
        ref_q = torch.empty_like(out_q)
        ref_iq = torch.empty_like(out_iq)
        ref_iw = torch.empty_like(out_iw)
        try:
            for gain in (1.0, -0.5, 0.75, -1.25, 1.5):
                query_low.mul_(gain)
                source.mul_(abs(gain))
                stream = torch.cuda.current_stream(device)
                _run_mxfp8_with_rope(
                    query_low, aux.iq_weights[0], aux.iq_weights[1], aux.iq_gain, aux.iq_act_scale,
                    aux.iq_scale_kind, ref_iq, ref_ws, aux.iq_handle, index_angles, iq_head_dim, rope_dim, stream,
                )
                bf16_out(source, aux.iw_weight, ref_iw, aux.iw_handle)
                ref_sel = selector(ref_iq.view(rows, iq_heads, iq_head_dim), ref_iw, page_table, lengths, active_width)
                _run_mxfp8_with_rope(
                    query_low, aux.q_weights[0], aux.q_weights[1], aux.q_gain, aux.q_act_scale,
                    aux.q_scale_kind, ref_q, ref_ws, aux.q_handle, layer_angles, q_head_dim, rope_dim, stream,
                )
                ref_main = main(source)

                out_q.fill_(float("nan"))
                out_iq.fill_(float("nan"))
                out_iw.fill_(float("nan"))
                out_sel.fill_(-1)
                out_main.fill_(float("nan"))
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for field in ("allocation.all.allocated", "allocation.all.freed",
                              "segment.all.allocated", "segment.all.freed"):
                    assert after[field] == before[field]
                assert not _PENDING_INDEX_EVENTS
                assert torch.equal(out_q.view(torch.uint16), ref_q.view(torch.uint16))
                assert torch.equal(out_iq.view(torch.uint16), ref_iq.view(torch.uint16))
                assert torch.equal(out_iw.view(torch.uint16), ref_iw.view(torch.uint16))
                expected_iw = (source.float() @ iw_weight.float().T) * iw_scale
                torch.testing.assert_close(out_iw.float(), expected_iw, rtol=2e-2, atol=1e-3)
                assert torch.equal(out_sel, ref_sel)
                assert torch.equal(out_main.view(torch.uint16), ref_main.view(torch.uint16))
        finally:
            graph.reset()


@torch.no_grad()
def test_bf16_out_splitk_persistent_flags_applies_alpha_once():
    """Forced split-K tc bf16_out with persistent flags applies alpha=1/64 exactly once."""
    from b12x.gemm import bf16_gemv
    from b12x.gemm.bf16_gemv._tuning import GemvConfig
    from b12x.preparation import PreparedCall
    from b12x.preparation.types import require_prepared

    from hyperflare_recipes.components.sm103_projection import bf16_out
    from ignition.preparation.tuning import declare

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("b12x tc split-K persistent flags requires SM12x")

    gen = torch.Generator(device="cpu").manual_seed(202682)
    rows, hidden, out_features = 8, 5120, 32
    iw_scale = float(128 ** -0.5 * 32 ** -0.5)
    source = ((torch.rand((rows, hidden), generator=gen) + 0.5) * 0.2).to(device=device, dtype=torch.bfloat16)
    weight = ((torch.rand((out_features, hidden), generator=gen) + 0.5) * 0.05).to(device=device, dtype=torch.bfloat16)
    out = torch.empty((rows, out_features), dtype=torch.bfloat16, device=device)

    query = bf16_gemv.query_from_call(
        source,
        weight,
        out=out,
        alpha=iw_scale,
    )
    override = GemvConfig(backend="tc", split_k=4, tc_gemv_dsmem=False)
    plan = bf16_gemv.plan(query, override=override)
    with RecordedPreparationSession(
        device=device,
        checkpoint="bf16-splitk-flags-alpha",
        workload_schema="bf16-splitk-flags-alpha",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        declare(
            session,
            (
                plan.request(
                    name="iw_splitk_flags",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, weight, out=out)
                    ),
                ),
            ),
        )
        session.tune(show_progress=False)

        state = require_prepared(plan, "gemm.bf16_gemv", device)
        assert state.tc_split_k == 4
        flags = state.allocate_persistent_flags()
        assert flags is not None
        workspace = torch.empty((max(state.required_workspace, 1),), dtype=torch.uint8, device=device)

        expected = (source.float() @ weight.float().T) * iw_scale
        for call_ws in (workspace, None):
            out.fill_(float("nan"))
            bf16_out(source, weight, out, plan.handle, flags=flags, workspace=call_ws)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=1e-3)
