# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA-graph tests proving zero split-K memset nodes and replay parity."""

from __future__ import annotations

import os

import pytest
import torch
from b12x.gemm import blockscaled, wo_projection
from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
from b12x.gemm.bf16_gemv._tuning import TUNING as BF16_TUNING, GemvConfig
from b12x.gemm.blockscaled._tuning import TUNING as BS_TUNING, BlockscaledConfig
from b12x.gemm.wo_projection._tuning import WoProjectionConfig

from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import (
    ParallelProjections,
    QuantizedProjection,
    UnquantizedProjection,
    ensure_persistent_flags,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.projection_overlap import (
    _TC_GEMV_ROPE_RUNNERS,
    ConcurrentProjectionChain,
    register_tc_gemv_rope,
    run_mxfp8_projection_rope,
)
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _require_persistent_flags_api() -> None:
    if not (
        hasattr(wo_projection, "allocate_persistent_flags")
        and hasattr(blockscaled, "allocate_persistent_flags")
    ):
        pytest.skip("requires FlashInfer b12x with wo_projection and blockscaled persistent flags")


def _forbid_zero_u32_async(monkeypatch: pytest.MonkeyPatch) -> None:
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nvfp4_tc
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    def _fail(*_args, **_kwargs):
        raise AssertionError("zero_u32_async must not run when per-call persistent flags are bound")

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", _fail)
    monkeypatch.setattr(mxfp8_tc, "zero_u32_async", _fail)
    monkeypatch.setattr(nvfp4_tc, "zero_u32_async", _fail)
    monkeypatch.setattr(wo_tc, "zero_u32_async", _fail)
    if hasattr(bf16_tc, "zero_u32_async"):
        monkeypatch.setattr(bf16_tc, "zero_u32_async", _fail)


def _count_memset_nodes(graph: torch.cuda.CUDAGraph) -> int:
    import cuda.bindings.runtime as cudart

    raw = graph.raw_cuda_graph()
    err, nodes, count = cudart.cudaGraphGetNodes(raw, 0)
    assert err == cudart.cudaError_t.cudaSuccess, f"cudaGraphGetNodes count failed: {err}"
    if count == 0:
        return 0
    err, nodes, count = cudart.cudaGraphGetNodes(raw, count)
    assert err == cudart.cudaError_t.cudaSuccess, f"cudaGraphGetNodes fetch failed: {err}"
    memsets = 0
    for node in nodes[:count]:
        err, node_type = cudart.cudaGraphNodeGetType(node)
        assert err == cudart.cudaError_t.cudaSuccess, f"cudaGraphNodeGetType failed: {err}"
        if node_type == cudart.cudaGraphNodeType.cudaGraphNodeTypeMemset:
            memsets += 1
    return memsets


def _make_mxfp8_weight(out_features: int, in_features: int, *, device: torch.device, gen: torch.Generator):
    w_bf16 = (torch.randn((out_features, in_features), generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    q = quantize_mxfp8_rows_torch(w_bf16)
    return blockscaled.pack_weight(
        q.values.contiguous(),
        q.scale_rows.view(torch.uint8).reshape(out_features, -1).contiguous(),
        recipe="mxfp8",
    )


def _make_nvfp4_weight(out_features: int, in_features: int, *, device: torch.device, gen: torch.Generator):
    from b12x._lib.intrinsics.reference import swizzle_block_scale

    codes = torch.randint(0, 16, (out_features, in_features), generator=gen).to(device)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).contiguous()
    scales = (torch.rand((out_features, in_features // 16), generator=gen).to(device) * 2.0 + 0.0625).to(
        torch.float8_e4m3fn
    )
    storage = swizzle_block_scale(scales)
    global_scale = torch.tensor([0.125], dtype=torch.float32, device=device)
    return blockscaled.pack_weight(
        packed,
        storage,
        global_scale=global_scale,
        recipe="nvfp4",
    )


def _make_wo_weights(groups: int, group_width: int, rank: int, hidden: int, *, device, gen):
    def part(shape):
        vals = (torch.randn(shape, device=device, generator=gen) * 16).to(torch.float8_e4m3fn)
        scales = torch.full((shape[0] // 32, shape[1] // 32), 117, dtype=torch.uint8, device=device)
        return vals, scales.view(torch.float8_e8m0fnu)

    a, sa = part((groups * rank, group_width))
    b, sb = part((hidden, groups * rank))
    return wo_projection.pack_weights(
        a, sa, b, sb, groups=groups, group_width=group_width, rank=rank, hidden=hidden, block_size=(32, 32)
    )


@pytest.mark.parametrize("inv_rope", [False, True])
@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_wo_projection_persistent_flags_zero_memset_and_25_replays(monkeypatch, inv_rope, functional):
    _require_persistent_flags_api()
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9101)
    tokens, groups, width, rank, hidden = 4, 2, 4096, 1024, 5120
    packed_a = _make_wo_weights(groups, width, rank, hidden, device=device, gen=gen)
    packed_b = _make_wo_weights(groups, width, rank, hidden, device=device, gen=gen)

    orig_plan = wo_projection.plan
    forced_cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_dsmem=False,
        wo_b_dsmem=False,
    )
    monkeypatch.setattr(
        wo_projection,
        "plan",
        lambda caps, *, invocation=None, override=None: orig_plan(
            caps,
            **({} if invocation is None else {"invocation": invocation}),
            override=forced_cfg,
        ),
    )

    if inv_rope:
        source = torch.randn((tokens, groups * 8, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.125
        positions = torch.arange(tokens, dtype=torch.int64, device=device)
        cos_sin = torch.randn((16, 64), dtype=torch.float32, device=device, generator=gen)
        inv_kw = dict(
            inv_rope=True,
            heads_per_group=8,
            positions=positions,
            cos_sin_cache=cos_sin,
            nope_dim=448,
            rope_dim=64,
        )
    else:
        source = torch.randn((tokens, groups, width), dtype=torch.bfloat16, device=device, generator=gen) * 0.125
        inv_kw = {}
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    output_b = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint=f"wo-{inv_rope}-{functional}", workload_schema="persistent-flags", numerical_policy="mxfp8"
    ) as session:
        op_a = PreparedGroupedOutputProjection(source, packed_a, output, session=session, name="wo_a", workspace=None, **inv_kw)
        op_b = PreparedGroupedOutputProjection(source, packed_b, output_b, session=session, name="wo_b", workspace=None, **inv_kw)
        if functional:
            op_a.functional(session=session)
            op_b.functional(session=session)
        session.tune()

        assert op_a.woa_persistent_flags is not None and op_a.wob_persistent_flags is not None
        assert op_b.woa_persistent_flags is not None and op_b.wob_persistent_flags is not None
        # Two projections sharing one WO Plan own strictly distinct flag storage.
        assert op_a.woa_persistent_flags.data_ptr() != op_b.woa_persistent_flags.data_ptr()
        assert op_a.wob_persistent_flags.data_ptr() != op_b.wob_persistent_flags.data_ptr()

        _forbid_zero_u32_async(monkeypatch)

        if inv_rope:
            forward = compile_forward(lambda: output.copy_(op_a(source, positions=positions, cos_sin_cache=cos_sin)))
        else:
            forward = compile_forward(lambda: output.copy_(op_a(source)))
        forward()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            forward()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        try:
            for step in range(25):
                source.normal_(0.0, 0.125, generator=gen)
                if inv_rope:
                    positions.copy_(torch.arange(tokens, dtype=torch.int64, device=device) + (step % 8))
                if not functional:
                    op_a.scratch.fill_(0xFF)
                output.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc

                # Persistent flags self-reset cleanly to all zeros after every replay.
                assert int(op_a.woa_persistent_flags.sum().item()) == 0
                assert int(op_a.wob_persistent_flags.sum().item()) == 0

                if step in (0, 12, 24):
                    if inv_rope:
                        ref = op_a(source, positions=positions, cos_sin_cache=cos_sin).clone()
                    else:
                        ref = op_a(source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, ref, rtol=0, atol=0)
        finally:
            graph.reset()


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_quantized_projection_persistent_flags_zero_memset_and_25_replays(monkeypatch, recipe, functional):
    _require_persistent_flags_api()
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(9202)
    if recipe == "mxfp8":
        rows, out_dim, in_dim, split_k = 5, 1152, 5120, 5
        weight_a = _make_mxfp8_weight(out_dim, in_dim, device=device, gen=gen)
        weight_b = _make_mxfp8_weight(out_dim, in_dim, device=device, gen=gen)
    else:
        rows, out_dim, in_dim, split_k = 4, 512, 4096, 8
        weight_a = _make_nvfp4_weight(out_dim, in_dim, device=device, gen=gen)
        weight_b = _make_nvfp4_weight(out_dim, in_dim, device=device, gen=gen)

    forced_payload = dict(
        BS_TUNING.encode_config(
            BlockscaledConfig(
                mode="a16",
                a16_backend="tc_gemv",
                tile_n=16,
                tile_k=64,
                split_k=split_k,
                mma_warps=4,
                tc_gemv_dsmem=False if recipe == "mxfp8" and split_k in (2, 4) else None,
            )
        )
    )
    source = torch.randn((rows, in_dim), dtype=torch.bfloat16, device=device) * 0.125
    output = torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device)
    output_b = torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device, checkpoint=f"bs-{recipe}", workload_schema="persistent-flags", numerical_policy=recipe
    ) as session:
        session.register_scratch(arena)
        proj_a = QuantizedProjection(
            source, weight_a, output, session=session, name="proj_a", workspace=arena,
            activation_mode="a16", plan_override=forced_payload,
        )
        proj_b = QuantizedProjection(
            source, weight_b, output_b, session=session, name="proj_b", workspace=arena,
            activation_mode="a16", plan_override=forced_payload,
        )
        if functional:
            proj_a.functional(session=session)
            proj_b.functional(session=session)
        session.tune()
        arena.release_preparation()

        assert proj_a.persistent_flags is not None and proj_b.persistent_flags is not None
        assert proj_a.persistent_flags.data_ptr() != proj_b.persistent_flags.data_ptr()

        _forbid_zero_u32_async(monkeypatch)

        forward = compile_forward(lambda: output.copy_(proj_a(source)))
        forward()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            forward()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        try:
            for step in range(25):
                source.normal_(0.0, 0.125)
                if not functional and proj_a.workspace is not None:
                    proj_a.workspace.fill_(0xFF)
                output.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc
                assert int(proj_a.persistent_flags.sum().item()) == 0
                if step in (0, 12, 24):
                    ref = proj_a(source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, ref, rtol=0, atol=0)
        finally:
            graph.reset()


@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_bf16_gemv_router_persistent_flags_zero_memset_and_25_replays(monkeypatch, functional):
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    rows, out_dim, in_dim = 5, 384, 5120
    torch.manual_seed(9303)
    weight = (torch.randn((out_dim, in_dim), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    source = (torch.randn((rows, in_dim), dtype=torch.bfloat16, device=device) * 0.125).contiguous()
    output = torch.empty((rows, out_dim), dtype=torch.float32, device=device)
    forced_payload = dict(BF16_TUNING.encode_config(GemvConfig(backend="tc", split_k=8)))

    with RecordedPreparationSession(
        device=device, checkpoint="router-bf16", workload_schema="persistent-flags", numerical_policy="bf16"
    ) as session:
        proj = UnquantizedProjection(
            source, weight, output, session=session, name="router", plan_override=forced_payload
        )
        if functional:
            proj.functional(session=session)
        session.tune()

        assert proj.persistent_flags is not None

        _forbid_zero_u32_async(monkeypatch)

        forward = compile_forward(lambda: output.copy_(proj(source)))
        forward()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            forward()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        try:
            for step in range(25):
                source.normal_(0.0, 0.125)
                output.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc
                assert int(proj.persistent_flags.sum().item()) == 0
                if step in (0, 12, 24):
                    ref = proj(source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, ref, rtol=0, atol=0)
        finally:
            graph.reset()


@torch.no_grad()
def test_overlapped_and_fused_rope_paths_zero_memset_and_25_replays(monkeypatch):
    """ParallelProjections (shared Plan across 2 streams), ConcurrentSharedExpert, and fused-RoPE TC-GEMV."""
    _require_persistent_flags_api()
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(9404)
    rows, in_dim = 4, 2048
    out_dim = 1024
    forced_mx_cfg = BlockscaledConfig(
        mode="a16",
        a16_backend="tc_gemv",
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        tc_gemv_dsmem=False,
    )
    forced_mx = dict(BS_TUNING.encode_config(forced_mx_cfg))
    forced_bf16 = dict(BF16_TUNING.encode_config(GemvConfig(backend="tc", split_k=8)))

    w_par_0 = _make_mxfp8_weight(out_dim, in_dim, device=device, gen=gen)
    w_par_1 = _make_mxfp8_weight(out_dim, in_dim, device=device, gen=gen)
    w_up = _make_mxfp8_weight(out_dim * 2, in_dim, device=device, gen=gen)
    w_down = _make_mxfp8_weight(in_dim, out_dim, device=device, gen=gen)
    w_gate = (torch.randn((256, in_dim), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    w_rope = _make_mxfp8_weight(2048, in_dim, device=device, gen=gen)
    w_rope_b = _make_mxfp8_weight(2048, in_dim, device=device, gen=gen)

    source = (torch.randn((rows, in_dim), dtype=torch.bfloat16, device=device) * 0.125).contiguous()
    angles = torch.randn((rows, 64), dtype=torch.float32, device=device)
    par0_out = torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device)
    par1_out = torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device)
    exp_out = torch.empty((rows, in_dim), dtype=torch.bfloat16, device=device)
    chain_out = torch.empty((rows, 256), dtype=torch.bfloat16, device=device)
    rope_out = torch.empty((rows, 2048), dtype=torch.bfloat16, device=device)
    rope_b_out = torch.empty((rows, 2048), dtype=torch.bfloat16, device=device)

    orig_bs_plan = blockscaled.plan
    monkeypatch.setattr(
        blockscaled,
        "plan",
        lambda query, *, invocation=None, override=None: orig_bs_plan(
            query,
            **({} if invocation is None else {"invocation": invocation}),
            override=forced_mx_cfg if override is None else override,
        ),
    )

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="overlap-flags", workload_schema="persistent-flags", numerical_policy="mxfp8"
    ) as session:
        session.register_scratch(arena)
        p0 = QuantizedProjection(
            source, w_par_0, torch.empty_like(par0_out), session=session, name="par0",
            workspace=arena, activation_mode="a16", plan_override=forced_mx,
        )
        p1 = QuantizedProjection(
            source, w_par_1, torch.empty_like(par1_out), session=session, name="par1",
            workspace=arena, activation_mode="a16", plan_override=forced_mx,
        )
        parallel = ParallelProjections(p0, p1, session=session, workspace=arena)
        parallel.functional(session=session)

        mlp = PreparedMLP(
            source,
            MLPWeights(gate_up=w_up, down=w_down),
            torch.empty((rows, out_dim * 2), dtype=torch.bfloat16, device=device),
            torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device),
            torch.empty_like(exp_out),
            session=session,
            name="shared_mlp",
            workspace=arena,
            activation_mode="a16",
        )
        gate_proj = UnquantizedProjection(
            source, w_gate, torch.empty((rows, 256), dtype=torch.bfloat16, device=device),
            session=session, name="shared_gate", plan_override=forced_bf16,
        )
        shared_exp = ConcurrentSharedExpert(
            mlp, parallel_plans=(p0.plan,), session=session, workspace=arena, gate_projection=gate_proj,
        )
        shared_exp.functional(session=session)

        chain_bf16 = UnquantizedProjection(
            source, w_gate, torch.empty((rows, 256), dtype=torch.bfloat16, device=device),
            session=session, name="chain_bf16", plan_override=forced_bf16,
        )
        chain = ConcurrentProjectionChain(
            (chain_bf16,), parallel_plans=(p0.plan,), session=session, workspace=arena,
        )
        chain.functional(session=session)

        rope_proj = QuantizedProjection(
            source, w_rope, torch.empty_like(rope_out), session=session, name="rope_proj",
            workspace=arena, activation_mode="a16", plan_override=forced_mx,
        )
        rope_proj.functional(session=session)
        rope_proj_b = QuantizedProjection(
            source, w_rope_b, torch.empty_like(rope_b_out), session=session, name="rope_proj_b",
            workspace=arena, activation_mode="a16", plan_override=forced_mx,
        )
        rope_proj_b.functional(session=session)

        session.tune()
        arena.release_preparation()

        # Share one Plan handle across two fused-RoPE projections so both invoke the same
        # flagless _TC_GEMV_ROPE_RUNNERS entry with distinct per-instance persistent_flags.
        rope_proj_b.plan = rope_proj.plan
        assert ensure_persistent_flags(rope_proj) is not None
        assert ensure_persistent_flags(rope_proj_b) is not None
        assert register_tc_gemv_rope(rope_proj.plan, head_dim=512, rope_dim=64)
        assert _TC_GEMV_ROPE_RUNNERS[(rope_proj.plan.handle, 512, 64)].tc_flags is None

        # Two same-shape concurrent projections in ParallelProjections and two fused-RoPE
        # projections sharing one Plan each own distinct flag tensors.
        assert len(parallel.flag_tensors) == 2
        assert parallel.flag_tensors[0].data_ptr() != parallel.flag_tensors[1].data_ptr()
        assert len(shared_exp.flag_tensors) == 3
        assert len(chain.flag_tensors) == 1
        assert rope_proj.persistent_flags is not None
        assert rope_proj_b.persistent_flags is not None
        assert rope_proj.persistent_flags.data_ptr() != rope_proj_b.persistent_flags.data_ptr()

        _forbid_zero_u32_async(monkeypatch)

        def forward():
            o0, o1 = parallel(source)
            pending_exp = shared_exp.start(source)
            pending_chain = chain.start(source)
            r = run_mxfp8_projection_rope(rope_proj, source, angles, head_dim=512, rope_dim=64)
            r_b = run_mxfp8_projection_rope(rope_proj_b, source, angles, head_dim=512, rope_dim=64)
            e = shared_exp.finish(pending_exp, r)
            c = chain.finish(pending_chain, r_b)
            par0_out.copy_(o0)
            par1_out.copy_(o1)
            exp_out.copy_(e)
            chain_out.copy_(c)
            rope_out.copy_(r)
            rope_b_out.copy_(r_b)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        all_flags = [
            *parallel.flag_tensors,
            *shared_exp.flag_tensors,
            *chain.flag_tensors,
            rope_proj.persistent_flags,
            rope_proj_b.persistent_flags,
        ]
        try:
            for step in range(25):
                source.normal_(0.0, 0.125)
                for buf in (par0_out, par1_out, exp_out, chain_out, rope_out, rope_b_out):
                    buf.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc
                for flag in all_flags:
                    assert int(flag.sum().item()) == 0
                if step in (0, 12, 24):
                    ref_p0 = p0(source).clone()
                    ref_p1 = p1(source).clone()
                    ref_r = run_mxfp8_projection_rope(rope_proj, source, angles, head_dim=512, rope_dim=64).clone()
                    ref_r_b = run_mxfp8_projection_rope(rope_proj_b, source, angles, head_dim=512, rope_dim=64).clone()
                    ref_c = chain_bf16(source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(par0_out, ref_p0, rtol=0, atol=0)
                    torch.testing.assert_close(par1_out, ref_p1, rtol=0, atol=0)
                    torch.testing.assert_close(rope_out, ref_r, rtol=0, atol=0)
                    torch.testing.assert_close(rope_b_out, ref_r_b, rtol=0, atol=0)
                    torch.testing.assert_close(chain_out, ref_c, rtol=0, atol=0)
        finally:
            graph.reset()


@pytest.mark.parametrize("mode", ["padded_inv_rope", "run_split_plain", "run_split_inv_rope"])
@torch.no_grad()
def test_wo_projection_padded_inv_rope_and_run_split_zero_memset_and_25_replays(monkeypatch, mode):
    """Padded inverse-RoPE WO and split WO-A/WO-B forward persistent flags with 0 memsets."""
    _require_persistent_flags_api()
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9505)
    tokens, groups, width, rank, hidden = 4, 2, 4096, 1024, 5120
    pad_rows = tokens + 4
    inv_rope = mode != "run_split_plain"
    packed = _make_wo_weights(groups, width, rank, hidden, device=device, gen=gen)

    orig_plan = wo_projection.plan
    forced_cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_dsmem=False,
        wo_b_dsmem=False,
    )
    monkeypatch.setattr(
        wo_projection,
        "plan",
        lambda caps, *, invocation=None, override=None: orig_plan(
            caps,
            **({} if invocation is None else {"invocation": invocation}),
            override=forced_cfg,
        ),
    )

    if inv_rope:
        source = torch.randn((tokens, groups * 8, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.125
        positions = torch.arange(tokens, dtype=torch.int64, device=device)
        cos_sin = torch.randn((16, 64), dtype=torch.float32, device=device, generator=gen)
        inv_kw = dict(
            inv_rope=True,
            heads_per_group=8,
            positions=positions,
            cos_sin_cache=cos_sin,
            nope_dim=448,
            rope_dim=64,
        )
    else:
        source = torch.randn((tokens, groups, width), dtype=torch.bfloat16, device=device, generator=gen) * 0.125
        positions = None
        cos_sin = None
        inv_kw = {}

    out_rows = pad_rows if mode == "padded_inv_rope" else tokens
    output = torch.empty((out_rows, hidden), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint=f"wo-{mode}", workload_schema="persistent-flags", numerical_policy="mxfp8"
    ) as session:
        op = PreparedGroupedOutputProjection(
            source, packed, torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
            session=session, name=f"wo_{mode}", workspace=None, **inv_kw,
        )
        op.functional(session=session)
        session.tune()

        assert op.woa_persistent_flags is not None and op.wob_persistent_flags is not None

        _forbid_zero_u32_async(monkeypatch)

        if mode == "padded_inv_rope":
            forward = compile_forward(
                lambda: output.copy_(op(source, positions=positions, cos_sin_cache=cos_sin, pad_rows=pad_rows))
            )
        elif mode == "run_split_inv_rope":
            forward = compile_forward(
                lambda: output.copy_(
                    op.run_split(
                        source,
                        wo_a=packed.wo_a,
                        finish_wo_b_fn=lambda _dep: packed.wo_b,
                        positions=positions,
                        cos_sin_cache=cos_sin,
                    )
                )
            )
        else:
            forward = compile_forward(
                lambda: output.copy_(
                    op.run_split(
                        source,
                        wo_a=packed.wo_a,
                        finish_wo_b_fn=lambda _dep: packed.wo_b,
                    )
                )
            )
        forward()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            forward()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        try:
            for step in range(25):
                source.normal_(0.0, 0.125, generator=gen)
                if inv_rope:
                    positions.copy_(torch.arange(tokens, dtype=torch.int64, device=device) + (step % 8))
                output.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc
                assert int(op.woa_persistent_flags.sum().item()) == 0
                assert int(op.wob_persistent_flags.sum().item()) == 0
                if step in (0, 12, 24):
                    if inv_rope:
                        ref = op(source, positions=positions, cos_sin_cache=cos_sin).clone()
                    else:
                        ref = op(source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output[:tokens], ref, rtol=0, atol=0)
        finally:
            graph.reset()


@torch.no_grad()
def test_preencoded_shared_expert_persistent_flags_zero_memset_and_25_replays(monkeypatch):
    """Preencoded ConcurrentSharedExpert forwards step 1-2 persistent flags with 0 memsets."""
    _require_persistent_flags_api()
    from b12x.preparation import PreparedCall
    from b12x.quantization import mxfp8
    from ignition.preparation.tuning import declare

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(9606)
    rows, in_dim, out_dim = 4, 2048, 1024
    forced_mx_cfg = BlockscaledConfig(
        mode="a16",
        a16_backend="tc_gemv",
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        tc_gemv_dsmem=False,
    )
    forced_bf16 = dict(BF16_TUNING.encode_config(GemvConfig(backend="tc", split_k=8)))

    w_up = _make_mxfp8_weight(out_dim * 2, in_dim, device=device, gen=gen)
    w_down = _make_mxfp8_weight(in_dim, out_dim, device=device, gen=gen)
    w_gate = (torch.randn((256, in_dim), dtype=torch.bfloat16, device=device) * 0.05).contiguous()

    source = (torch.randn((rows, in_dim), dtype=torch.bfloat16, device=device) * 0.125).contiguous()
    exp_out = torch.empty((rows, in_dim), dtype=torch.bfloat16, device=device)
    shapes = mxfp8.dense_rows_storage_shapes(rows, in_dim)
    bases = (
        torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.empty(shapes[1], dtype=torch.uint8, device=device),
        torch.empty(shapes[2], dtype=torch.uint8, device=device),
    )
    encoded = mxfp8.dense_rows_from_bases(*bases)

    orig_bs_plan = blockscaled.plan
    monkeypatch.setattr(
        blockscaled,
        "plan",
        lambda query, *, invocation=None, override=None: orig_bs_plan(
            query,
            **({} if invocation is None else {"invocation": invocation}),
            override=(
                forced_mx_cfg
                if override is None and getattr(query, "in_features", None) == out_dim
                else override
            ),
        ),
    )

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="preencoded-shared-flags", workload_schema="persistent-flags", numerical_policy="mxfp8"
    ) as session:
        session.register_scratch(arena)
        encoder = mxfp8.plan(
            mxfp8.query_from_call(
                source, encoded.values, encoded.scale_rows, encoded.scale_mma, min_amax=1e-4, release_dependents=True
            )
        )
        declare(
            session,
            (
                encoder.request(
                    name="encoder",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, encoded.values, encoded.scale_rows, encoded.scale_mma)
                    ),
                ),
            ),
        )
        mlp = PreparedMLP(
            source,
            MLPWeights(gate_up=w_up, down=w_down),
            torch.empty((rows, out_dim * 2), dtype=torch.bfloat16, device=device),
            torch.empty((rows, out_dim), dtype=torch.bfloat16, device=device),
            torch.empty_like(exp_out),
            session=session,
            name="preencoded_shared_mlp",
            workspace=arena,
            activation_mode="auto",
            encoded=encoded,
        )
        gate_proj = UnquantizedProjection(
            source, w_gate, torch.empty((rows, 256), dtype=torch.bfloat16, device=device),
            session=session, name="preencoded_shared_gate", plan_override=forced_bf16,
        )
        shared_exp = ConcurrentSharedExpert(
            mlp,
            parallel_plans=(encoder,),
            session=session,
            workspace=arena,
            gate_projection=gate_proj,
            accept_external_encoded=True,
        )
        shared_exp.functional(session=session)

        session.tune()
        arena.release_preparation()

        assert len(shared_exp.flag_tensors) == 2
        assert shared_exp.flag_indices == [-1, 0, 1]

        _forbid_zero_u32_async(monkeypatch)

        def forward():
            mxfp8.quantize_dense_rows(source, *bases, plan=encoder)
            pending = shared_exp.start(source, encoded_bases=bases)
            out = shared_exp.finish(pending, source)
            exp_out.copy_(out)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        torch.cuda.synchronize()
        assert _count_memset_nodes(graph) == 0

        try:
            for step in range(25):
                source.normal_(0.0, 0.125)
                exp_out.fill_(float("nan"))
                before_alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == before_alloc
                for flag in shared_exp.flag_tensors:
                    assert int(flag.sum().item()) == 0
                if step in (0, 12, 24):
                    mxfp8.quantize_dense_rows(source, *bases, plan=encoder)
                    ref_pending = shared_exp.start(source, encoded_bases=bases)
                    ref = shared_exp.finish(ref_pending, source).clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(exp_out, ref, rtol=0, atol=0)
        finally:
            graph.reset()
