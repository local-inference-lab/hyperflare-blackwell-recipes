# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for GLM-5.3 KDA decode gate overlap."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.preparation import PreparationSession
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA
from ignition.preparation.scratch import ScratchArena


def _require_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("FLARE_RUN_CUDA_TESTS=1 and CUDA required")


def _dummy_kda_module():
    return SimpleNamespace(
        num_heads=64,
        head_dim=128,
        conv_kernel_size=4,
        layer_norm_epsilon=1e-6,
        o_norm=SimpleNamespace(activation="sigmoid", variance_epsilon=1e-6, weight=None),
        forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0),
    )


def _make_kda_weights(device, heads=32):
    width = heads * 128
    qkv = torch.randn((3 * width, 4096), dtype=torch.bfloat16, device=device) * 0.02
    bf = torch.randn((heads + 128, 4096), dtype=torch.bfloat16, device=device) * 0.02
    return {
        "input_proj": GroupedLinearWeights(parts=(qkv, bf), widths=(3 * width, heads + 128)),
        "f_b_proj": torch.randn((width, 128), dtype=torch.bfloat16, device=device) * 0.02,
        "g_a_proj": torch.randn((128, 4096), dtype=torch.bfloat16, device=device) * 0.02,
        "g_b_proj": torch.randn((width, 128), dtype=torch.bfloat16, device=device) * 0.02,
        "o_proj": torch.randn((4096, width), dtype=torch.bfloat16, device=device) * 0.02,
        "A_log": torch.randn((heads,), dtype=torch.float32, device=device) * 0.1,
        "dt_bias": torch.randn((width,), dtype=torch.float32, device=device) * 0.1,
        "o_norm.weight": torch.ones((128,), dtype=torch.bfloat16, device=device),
        "conv1d.weight": torch.randn((3 * width, 4), dtype=torch.bfloat16, device=device) * 0.1,
    }


def _make_delta_state_and_meta(device, tokens, heads=32, drafts=3):
    width = heads * 128
    slots = max(drafts + 2, 4)
    state = DeltaState(
        convolution=torch.zeros((slots, 3 * width, 3 + drafts), dtype=torch.bfloat16, device=device),
        recurrent=torch.zeros((slots, heads, 128, 128), dtype=torch.float32, device=device),
    )
    meta = DeltaMetadata(
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        convolution_slots=torch.tensor([1], dtype=torch.int64, device=device),
        fresh=torch.tensor([True], dtype=torch.bool, device=device),
        accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        state_indices=torch.arange(1, drafts + 2, dtype=torch.int32, device=device).unsqueeze(0),
        initial_state_indices=torch.tensor([1], dtype=torch.int32, device=device),
        final_state_indices=torch.tensor([1], dtype=torch.int32, device=device),
        checkpoint_state_indices=torch.zeros((1,), dtype=torch.int32, device=device),
        checkpoint_offsets=torch.zeros((1,), dtype=torch.int32, device=device),
        num_seqs=torch.zeros((1,), dtype=torch.int32, device=device),
        num_tokens=torch.zeros((1,), dtype=torch.int32, device=device),
    )
    return state, meta


@pytest.mark.parametrize("tokens", [1, 4, 5])
def test_glm53_kda_side_overlap_bit_exact_and_trace(tokens):
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(200 + tokens)
    heads = 32
    weights = _make_kda_weights(device, heads=heads)
    source = torch.randn((tokens, 4096), dtype=torch.bfloat16, device=device) * 0.1

    state_ov, meta_ov = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=max(tokens - 1, 1))
    state_ref, meta_ref = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=max(tokens - 1, 1))
    scratch_ov = KDAScratch.allocate(tokens, heads, device)
    scratch_ref = KDAScratch.allocate(tokens, heads, device)
    arena_ov = ScratchArena(device=device, overlap=True)
    arena_ref = ScratchArena(device=device, overlap=False)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        kda_ov = PreparedGlmKDA(
            _dummy_kda_module(),
            weights,
            source,
            scratch_ov,
            state_ov,
            meta_ov,
            mode="decode",
            session=session,
            name="kda_ov",
            workspace=arena_ov,
            overlap_gate=True,
        )
        kda_ref = PreparedGlmKDA(
            _dummy_kda_module(),
            weights,
            source,
            scratch_ref,
            state_ref,
            meta_ref,
            mode="decode",
            session=session,
            name="kda_ref",
            workspace=arena_ref,
            overlap_gate=False,
        )
        from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
        from hyperflare_recipes.recipes.glm53.kda_projections import DecodeGates, should_fuse_decode_projections

        fused_active = should_fuse_decode_projections("decode", tokens, heads, device)
        assert kda_ov.decode_side.stream_handle is not None
        assert kda_ov.gate_overlap is None
        if fused_active:
            assert isinstance(kda_ov.decode_side, DecodeGates)
            assert isinstance(kda_ref.decode_side, DecodeGates)
            assert kda_ref.decode_side.stream_handle is None
        else:
            assert isinstance(kda_ov.decode_side, ConcurrentProjectionChain)
            assert kda_ref.decode_side is None
        kda_ov.functional(session=session)
        kda_ref.functional(session=session)
        arena_ov.finalize()
        arena_ov.freeze()
        arena_ref.finalize()
        arena_ref.freeze()
        session.freeze()

        meta_ov.num_seqs.fill_(1)
        meta_ov.num_tokens.fill_(tokens)
        meta_ref.num_seqs.fill_(1)
        meta_ref.num_tokens.fill_(tokens)

        traced = make_fx(lambda x: kda_ov(x, meta_ov))(source)
        op_names = [str(n.target) for n in traced.graph.nodes if n.op == "call_function"]
        start = "start_glm_kda_gates" if fused_active else "start_projection_chain"
        assert any(start in name for name in op_names)
        assert any("join_projection_chain" in name for name in op_names)

        # Reset states after trace execution and verify bit-exact parity.
        state_ov.convolution.zero_()
        state_ov.recurrent.zero_()
        state_ref.convolution.zero_()
        state_ref.recurrent.zero_()
        out_ov = kda_ov(source, meta_ov)
        out_ref = kda_ref(source, meta_ref)
        torch.cuda.synchronize()
        assert torch.equal(out_ov, out_ref)
        assert torch.equal(state_ov.recurrent, state_ref.recurrent)


def test_glm53_kda_side_overlap_partial_live_rows():
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(299)
    tokens, live_tokens, heads = 4, 2, 32
    weights = _make_kda_weights(device, heads=heads)
    source = torch.zeros((tokens, 4096), dtype=torch.bfloat16, device=device)
    source[:live_tokens].copy_(
        torch.randn((live_tokens, 4096), dtype=torch.bfloat16, device=device) * 0.1
    )

    state_ov, meta_ov = _make_delta_state_and_meta(device, live_tokens, heads=heads, drafts=tokens - 1)
    state_ref, meta_ref = _make_delta_state_and_meta(device, live_tokens, heads=heads, drafts=tokens - 1)
    scratch_ov = KDAScratch.allocate(tokens, heads, device)
    scratch_ref = KDAScratch.allocate(tokens, heads, device)
    arena_ov = ScratchArena(device=device, overlap=True)
    arena_ref = ScratchArena(device=device, overlap=False)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        kda_ov = PreparedGlmKDA(
            _dummy_kda_module(),
            weights,
            source,
            scratch_ov,
            state_ov,
            meta_ov,
            mode="decode",
            session=session,
            name="kda_partial_ov",
            workspace=arena_ov,
            overlap_gate=True,
        )
        kda_ref = PreparedGlmKDA(
            _dummy_kda_module(),
            weights,
            source,
            scratch_ref,
            state_ref,
            meta_ref,
            mode="decode",
            session=session,
            name="kda_partial_ref",
            workspace=arena_ref,
            overlap_gate=False,
        )
        assert kda_ov.decode_side.stream_handle is not None
        kda_ov.functional(session=session)
        kda_ref.functional(session=session)
        arena_ov.finalize()
        arena_ov.freeze()
        arena_ref.finalize()
        arena_ref.freeze()
        session.freeze()

        meta_ov.query_start_loc.copy_(torch.tensor([0, live_tokens], dtype=torch.int32, device=device))
        meta_ov.num_seqs.fill_(1)
        meta_ov.num_tokens.fill_(live_tokens)
        meta_ref.query_start_loc.copy_(torch.tensor([0, live_tokens], dtype=torch.int32, device=device))
        meta_ref.num_seqs.fill_(1)
        meta_ref.num_tokens.fill_(live_tokens)

        # Warm up allocator pools before priming NaN-filled blocks, then reset state.
        _ = kda_ov(source, meta_ov)
        _ = kda_ref(source, meta_ref)
        torch.cuda.synchronize()
        state_ov.convolution.zero_()
        state_ov.recurrent.zero_()
        state_ref.convolution.zero_()
        state_ref.recurrent.zero_()

        # Prime multiple NaN-filled blocks of each intermediate size so torch.empty
        # buffers (gated and convolved_qkv) reuse poisoned caching-allocator blocks
        # even after live projection outputs (raw_g, z, projected_qkv) claim earlier ones.
        poison = [
            *(
                torch.full((tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device)
                for _ in range(6)
            ),
            *(
                torch.full((tokens, 3 * heads * 128), float("nan"), dtype=torch.bfloat16, device=device)
                for _ in range(5)
            ),
        ]
        del poison

        out_ov = kda_ov(source, meta_ov)
        out_ref = kda_ref(source, meta_ref)
        torch.cuda.synchronize()
        assert torch.isfinite(out_ov[:live_tokens]).all()
        assert torch.isfinite(out_ref[:live_tokens]).all()
        assert torch.equal(out_ov[:live_tokens], out_ref[:live_tokens])
        assert torch.equal(state_ov.recurrent, state_ref.recurrent)
        assert torch.equal(state_ov.convolution, state_ref.convolution)


def test_concurrent_projection_chain_edges_arena_path_cpu(monkeypatch):
    from hyperflare_recipes.components import projection_overlap

    class _CpuArena(ScratchArena):
        def __init__(self):
            self._aux_stream = SimpleNamespace(cuda_stream=123)
            self.parallel_pairs = []
            self.finalizers = []

        @property
        def auxiliary_stream(self):
            return self._aux_stream

        def register_parallel(self, main, side):
            self.parallel_pairs.append((main, side))

        def register_finalizer(self, callback):
            self.finalizers.append(callback)

        def views(self, *specs):
            return tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specs)

    class _FakeUnquantized(UnquantizedProjection):
        def __init__(self, rows, in_features, out_features, handle):
            self.weight = torch.zeros((out_features, in_features), dtype=torch.bfloat16)
            self.bias = None
            self.output = torch.zeros((rows, out_features), dtype=torch.bfloat16)
            self.plan = SimpleNamespace(
                handle=handle,
                memory_requirements=lambda: SimpleNamespace(scratch_nbytes=16),
            )

    arena = _CpuArena()
    main_plan = SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=32))
    p0 = _FakeUnquantized(2, 8, 6, handle=10)
    p1 = _FakeUnquantized(2, 4, 5, handle=11)
    p2 = _FakeUnquantized(2, 8, 3, handle=12)

    chain = projection_overlap.ConcurrentProjectionChain(
        (p0, p1, p2),
        edges=((-1, 0), (0, 2), (-1, 0)),
        return_all=True,
        parallel_plans=(main_plan,),
        session=None,
        workspace=arena,
    )
    assert chain.input_indices == [-1, 0, -1]
    assert chain.slice_starts == [0, 2, 0]
    assert len(arena.parallel_pairs) == 3

    seen = {}
    monkeypatch.setattr(projection_overlap, "_start", lambda *args: seen.setdefault("start", args))
    monkeypatch.setattr(projection_overlap, "_join", lambda *args: seen.setdefault("join", args))

    src = torch.zeros((2, 8), dtype=torch.bfloat16)
    dep = torch.zeros((2, 8), dtype=torch.bfloat16)
    pending = chain.start(src)
    assert pending is src
    assert seen["start"][6] == [-1, 0, -1]
    assert seen["start"][7] == [0, 2, 0]
    outputs = chain.finish(pending, dep)
    assert outputs == (p0.output, p1.output, p2.output)
    assert seen["join"][0] is src
    assert seen["join"][1] is dep

    # Verify finish falls back to dependency if a caller passes pending=None.
    seen.clear()
    chain.finish(None, dep)
    assert seen["join"][0] is dep

    # Invalid edge index, non-zero source slice_start, and mismatched sliced width are rejected explicitly.
    with pytest.raises(ValueError, match="input index"):
        projection_overlap.ConcurrentProjectionChain(
            (p0, p1), edges=((-1, 0), (1, 0)), parallel_plans=(main_plan,), session=None, workspace=arena
        )
    with pytest.raises(ValueError, match="slice_start"):
        projection_overlap.ConcurrentProjectionChain(
            (p0, p1), edges=((-1, 1), (0, 0)), parallel_plans=(main_plan,), session=None, workspace=arena
        )
    with pytest.raises(ValueError, match="width"):
        projection_overlap.ConcurrentProjectionChain(
            (p0, p1), edges=((-1, 0), (0, 1)), parallel_plans=(main_plan,), session=None, workspace=arena
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_concurrent_projection_chain_sliced_edges_multitoken_cuda():
    """Multi-token sliced edge (M=4, slice_start=16) materializes contiguous input for bf16_out and matches sequential."""
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    tokens = 4
    edges = ((-1, 0), (0, 16), (-1, 0), (2, 0))

    x = torch.randn((tokens, 512), dtype=torch.bfloat16, device=device) * 0.25
    w_main = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.1
    w_bf = torch.randn((144, 512), dtype=torch.bfloat16, device=device) * 0.1
    w_fb = torch.randn((256, 128), dtype=torch.bfloat16, device=device) * 0.1
    w_ga = torch.randn((128, 512), dtype=torch.bfloat16, device=device) * 0.1
    w_gb = torch.randn((256, 128), dtype=torch.bfloat16, device=device) * 0.1

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="test", numerical_policy="bf16",
    ) as sess:
        sess.register_scratch(arena)
        p_main = UnquantizedProjection(x, w_main, torch.empty((tokens, 512), dtype=torch.bfloat16, device=device), session=sess, name="main")
        p_bf = UnquantizedProjection(x, w_bf, torch.empty((tokens, 144), dtype=torch.bfloat16, device=device), session=sess, name="bf")
        p_fb = UnquantizedProjection(torch.empty((tokens, 128), dtype=torch.bfloat16, device=device), w_fb, torch.empty((tokens, 256), dtype=torch.bfloat16, device=device), session=sess, name="fb")
        p_ga = UnquantizedProjection(x, w_ga, torch.empty((tokens, 128), dtype=torch.bfloat16, device=device), session=sess, name="ga")
        p_gb = UnquantizedProjection(torch.empty((tokens, 128), dtype=torch.bfloat16, device=device), w_gb, torch.empty((tokens, 256), dtype=torch.bfloat16, device=device), session=sess, name="gb")
        chain = ConcurrentProjectionChain(
            (p_bf, p_fb, p_ga, p_gb),
            edges=edges,
            parallel_plans=(p_main.plan,),
            workspace=arena,
            session=sess,
            return_all=True,
        )
        chain_f = chain.functional(session=sess)
        main_f, bf_f, fb_f, ga_f, gb_f = (p.functional(session=sess) for p in (p_main, p_bf, p_fb, p_ga, p_gb))
        sess.tune()
        arena.release_preparation()

        ref_main = main_f(x)
        ref_bf = bf_f(x)
        ref_fb = fb_f(ref_bf[:, 16:].contiguous())
        ref_ga = ga_f(x)
        ref_gb = gb_f(ref_ga)

        tok = chain_f.start(x)
        got_main = main_f(x)
        got_bf, got_fb, got_ga, got_gb = chain_f.finish(tok, got_main)
        torch.cuda.synchronize()

        for got, ref in (
            (got_main, ref_main),
            (got_bf, ref_bf),
            (got_fb, ref_fb),
            (got_ga, ref_ga),
            (got_gb, ref_gb),
        ):
            assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.parametrize("heads,tokens", [(16, 1), (16, 4), (32, 4), (64, 4)])
@pytest.mark.parametrize("dense_input", [False, True])
def test_glm53_kda_fused_vs_unfused_prepared_parity(heads, tokens, dense_input, monkeypatch):
    _require_cuda()
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("GLM fused KDA gate projections require SM120 or SM121")
    import hyperflare_recipes.recipes.glm53.kda as kda_mod

    torch.manual_seed(400 + heads * 13 + tokens + int(dense_input))
    weights = _make_kda_weights(device, heads=heads)
    if dense_input:
        qkv, beta_forget = weights["input_proj"].parts
        weights = {**weights, "input_proj": torch.cat((qkv, beta_forget), dim=0).contiguous()}
    source = torch.randn((tokens, 4096), dtype=torch.bfloat16, device=device) * 0.1

    state_f, meta_f = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=7)
    state_u, meta_u = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=7)
    scratch_f = KDAScratch.allocate(tokens, heads, device)
    scratch_u = KDAScratch.allocate(tokens, heads, device)
    arena_f = ScratchArena(device=device, overlap=True)
    arena_u = ScratchArena(device=device, overlap=True)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        kda_f = PreparedGlmKDA(
            _dummy_kda_module(), weights, source, scratch_f, state_f, meta_f,
            mode="decode", session=session, name="kda_fused", workspace=arena_f, overlap_gate=True,
        )
        assert isinstance(kda_f.decode_side, kda_mod.DecodeGates)
        assert kda_f.zero_copy_segment is False
        with monkeypatch.context() as mp:
            mp.setattr(kda_mod, "decode_projection_weights", lambda *args, **kwargs: None)
            kda_u = PreparedGlmKDA(
                _dummy_kda_module(), weights, source, scratch_u, state_u, meta_u,
                mode="decode", session=session, name="kda_unfused", workspace=arena_u, overlap_gate=True,
            )
        assert not isinstance(kda_u.decode_side, kda_mod.DecodeGates)
        kda_f.functional(session=session)
        kda_u.functional(session=session)
        arena_f.finalize()
        arena_f.freeze()
        arena_u.finalize()
        arena_u.freeze()
        session.freeze()

        meta_f.num_seqs.fill_(1)
        meta_f.num_tokens.fill_(tokens)
        meta_u.num_seqs.fill_(1)
        meta_u.num_tokens.fill_(tokens)
        out_f = kda_f(source, meta_f)
        out_u = kda_u(source, meta_u)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_f, out_u, atol=2e-2, rtol=2e-2)
        assert (out_f.float() - out_u.float()).norm() <= 0.015 * max(out_u.float().norm().item(), 1e-6)
        torch.testing.assert_close(state_f.recurrent, state_u.recurrent, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads,tokens", [(16, 4), (32, 2)])
def test_glm53_kda_fused_vs_unfused_mtp_records_parity(heads, tokens, monkeypatch):
    _require_cuda()
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("GLM fused KDA gate projections require SM120 or SM121")
    import hyperflare_recipes.recipes.glm53.kda as kda_mod
    from hyperflare_recipes.recipes.glm53.kda import KDARecords

    torch.manual_seed(600 + heads * 17 + tokens)
    weights = _make_kda_weights(device, heads=heads)
    source = torch.randn((tokens, 4096), dtype=torch.bfloat16, device=device) * 0.1

    state_f, meta_f = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=7)
    state_u, meta_u = _make_delta_state_and_meta(device, tokens, heads=heads, drafts=7)
    records_f = KDARecords.allocate({0: weights}, state_f.recurrent.shape[0], state_f.recurrent.shape[1], device)
    records_u = KDARecords.allocate({0: weights}, state_u.recurrent.shape[0], state_u.recurrent.shape[1], device)
    scratch_f = KDAScratch.allocate(tokens, heads, device)
    scratch_u = KDAScratch.allocate(tokens, heads, device)
    arena_f = ScratchArena(device=device, overlap=True)
    arena_u = ScratchArena(device=device, overlap=True)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        kda_f = PreparedGlmKDA(
            _dummy_kda_module(), weights, source, scratch_f, state_f, meta_f,
            mode="decode", session=session, name="kda_mtp_fused", workspace=arena_f,
            overlap_gate=True, records=records_f.layer(0),
        )
        assert isinstance(kda_f.decode_side, kda_mod.DecodeGates)
        assert kda_f.zero_copy_segment is False
        with monkeypatch.context() as mp:
            mp.setattr(kda_mod, "decode_projection_weights", lambda *args, **kwargs: None)
            kda_u = PreparedGlmKDA(
                _dummy_kda_module(), weights, source, scratch_u, state_u, meta_u,
                mode="decode", session=session, name="kda_mtp_unfused", workspace=arena_u,
                overlap_gate=True, records=records_u.layer(0),
            )
        assert not isinstance(kda_u.decode_side, kda_mod.DecodeGates)
        kda_f.functional(session=session)
        kda_u.functional(session=session)
        arena_f.finalize()
        arena_f.freeze()
        arena_u.finalize()
        arena_u.freeze()
        session.freeze()

        meta_f.num_seqs.fill_(1)
        meta_f.num_tokens.fill_(tokens)
        meta_u.num_seqs.fill_(1)
        meta_u.num_tokens.fill_(tokens)
        out_f = kda_f(source, meta_f, records=records_f.layer(0))
        out_u = kda_u(source, meta_u, records=records_u.layer(0))
        torch.cuda.synchronize()
        torch.testing.assert_close(out_f, out_u, atol=2e-2, rtol=2e-2)
        for rec_f, rec_u in zip(records_f.layer(0), records_u.layer(0), strict=True):
            torch.testing.assert_close(rec_f, rec_u, atol=2e-2, rtol=2e-2)
