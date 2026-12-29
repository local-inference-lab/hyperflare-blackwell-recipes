# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live SM120 CUDA-graph tests for pipelined/row-sharded num_valid_tokens and DeepSeek V4 residual fusion."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import blockscaled
from b12x.moe import fused_moe
from ignition import runtime_patches
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import (
    PreparedRoutedExperts,
    PreparedRouter,
    RouterScratch,
    slice_valid_tokens,
    strided_slice_valid_tokens,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek4.decoder import PreparedLayer as DeepSeek4PreparedLayer

runtime_patches.apply()

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not fused_moe.is_supported(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and fused_moe CUDA support",
)


def _make_mxfp4_experts(num_experts: int, hidden: int, intermediate: int, device: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, intermediate // 2), generator=gen, dtype=torch.uint8).to(device)
    s13 = torch.randint(118, 122, (num_experts, 2 * intermediate, hidden // 32), generator=gen, dtype=torch.uint8).to(device)
    s2 = torch.randint(118, 122, (num_experts, hidden, intermediate // 32), generator=gen, dtype=torch.uint8).to(device)
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0),
        geometry=fused_moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate),
    )
    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13,
        w2_block_scales=s2,
        w13_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
        w2_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
    )
    return fused_moe.prepare_weights(plan=plan, weights=packed)


@pytest.mark.parametrize("recipe_mode", ["kimi3_halves", "glm53_contiguous_halves", "glm53_quarters", "qwen38_row_shard"])
@torch.no_grad()
def test_pipelined_valid_token_routing_cuda_graph_poisoned_scratch(recipe_mode: str):
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden = 512
    intermediate = 128
    num_experts = 32
    top_k = 8
    total_tokens = 256
    world_size = 4

    if recipe_mode == "kimi3_halves":
        slice_rows = 128
        num_slices = 2
        score_func = "sigmoid"
        has_bias = True
        scaling = 2.5
    elif recipe_mode == "glm53_contiguous_halves":
        slice_rows = 128
        num_slices = 2
        score_func = "sigmoid"
        has_bias = True
        scaling = 2.5
    elif recipe_mode == "glm53_quarters":
        slice_rows = 64
        num_slices = 4
        score_func = "sigmoid"
        has_bias = True
        scaling = 2.5
    else:  # qwen38_row_shard: one rank's shard (st = 32 rows) across half A and half B
        slice_rows = 32
        num_slices = 2
        score_func = "softmax"
        has_bias = False
        scaling = 1.0

    experts_w = _make_mxfp4_experts(num_experts, hidden, intermediate, device, seed=9100 + num_slices)
    gen = torch.Generator(device="cpu").manual_seed(9200)
    bias = (torch.randn(num_experts, generator=gen, dtype=torch.float32) * 0.1).to(device) if has_bias else None

    full_hidden = torch.randn((total_tokens, hidden), generator=gen, dtype=torch.bfloat16).to(device)
    full_logits = torch.randn((total_tokens, num_experts), generator=gen, dtype=torch.float32).to(device)
    live_buf = torch.tensor([total_tokens], dtype=torch.int32, device=device)

    arena = ScratchArena(device, overlap=False)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"pipelined-valid-{recipe_mode}",
        workload_schema=f"{recipe_mode}-{slice_rows}",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        src_buf = torch.zeros((slice_rows, hidden), dtype=torch.bfloat16, device=device)
        log_buf = torch.zeros((slice_rows, num_experts), dtype=torch.float32, device=device)
        r_scratch = RouterScratch.allocate(slice_rows, device, experts=num_experts, top_k=top_k)
        out_buf = torch.zeros((slice_rows, hidden), dtype=torch.bfloat16, device=device)

        router = PreparedRouter(
            log_buf,
            r_scratch,
            session=session,
            name=f"{recipe_mode}.router",
            score_func=score_func,
            renormalize=True,
            routed_scaling_factor=scaling,
            correction_bias=bias,
            num_valid_tokens=live_buf,
        ).functional(session=session)
        experts = PreparedRoutedExperts(
            src_buf,
            experts_w,
            r_scratch.ids,
            r_scratch.weights,
            out_buf,
            session=session,
            name=f"{recipe_mode}.experts",
            workspace=arena,
            router_plan=router.plan,
        ).functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        # Prepare per-slice views matching each recipe's exact rank/slice partitioning
        shard_rank = 1  # non-zero rank for qwen38_row_shard
        rank_off_a = torch.tensor([shard_rank * 32], dtype=torch.int64, device=device)
        rank_off_b = torch.tensor([128 + shard_rank * 32], dtype=torch.int64, device=device)

        # Independent CPU global-token-index oracle for each slice (never derived via slice helpers)
        all_row_ids = torch.arange(total_tokens, dtype=torch.int64)
        slice_global_row_ids: list[torch.Tensor] = []
        for s_idx in range(num_slices):
            if recipe_mode == "kimi3_halves":
                slice_global_row_ids.append(all_row_ids[s_idx * 128 : (s_idx + 1) * 128])
            elif recipe_mode == "glm53_contiguous_halves":
                slice_global_row_ids.append(all_row_ids.view(world_size, 2, 32)[:, s_idx].reshape(128))
            elif recipe_mode == "glm53_quarters":
                slice_global_row_ids.append(all_row_ids.view(world_size, 4, 16)[:, s_idx].reshape(64))
            else:
                off_int = shard_rank * 32 if s_idx == 0 else 128 + shard_rank * 32
                slice_global_row_ids.append(all_row_ids[off_int : off_int + 32])

        out_ids = [torch.empty((slice_rows, top_k), dtype=torch.int32, device=device) for _ in range(num_slices)]
        out_weights = [torch.empty((slice_rows, top_k), dtype=torch.float32, device=device) for _ in range(num_slices)]
        out_routed = [torch.empty((slice_rows, hidden), dtype=torch.bfloat16, device=device) for _ in range(num_slices)]

        def _slice_inputs(s_idx: int):
            if recipe_mode == "kimi3_halves":
                h_slice = full_hidden[s_idx * 128 : (s_idx + 1) * 128].contiguous()
                l_slice = full_logits[s_idx * 128 : (s_idx + 1) * 128].contiguous()
                v = slice_valid_tokens(live_buf, s_idx * 128, 128)
                return h_slice, l_slice, v
            if recipe_mode == "glm53_contiguous_halves":
                h_slice = full_hidden.view(world_size, 2, 32, hidden)[:, s_idx].reshape(128, hidden).contiguous()
                l_slice = full_logits.view(world_size, 2, 32, num_experts)[:, s_idx].reshape(128, num_experts).contiguous()
                v = strided_slice_valid_tokens(live_buf, block_tokens=64, slice_index=s_idx, slice_tokens=32, max_tokens=128)
                return h_slice, l_slice, v
            if recipe_mode == "glm53_quarters":
                h_slice = full_hidden.view(world_size, 4, 16, hidden)[:, s_idx].reshape(64, hidden).contiguous()
                l_slice = full_logits.view(world_size, 4, 16, num_experts)[:, s_idx].reshape(64, num_experts).contiguous()
                v = strided_slice_valid_tokens(live_buf, block_tokens=64, slice_index=s_idx, slice_tokens=16, max_tokens=64)
                return h_slice, l_slice, v
            # qwen38_row_shard (rank 1: half A is [32..64), half B is [160..192))
            off_int = shard_rank * 32 if s_idx == 0 else 128 + shard_rank * 32
            off_t = rank_off_a if s_idx == 0 else rank_off_b
            h_slice = full_hidden[off_int : off_int + 32].contiguous()
            l_slice = full_logits[off_int : off_int + 32].contiguous()
            v = slice_valid_tokens(live_buf, off_t, 32)
            return h_slice, l_slice, v

        def forward():
            for s_idx in range(num_slices):
                h_s, l_s, v_s = _slice_inputs(s_idx)
                routes = router(l_s, num_valid_tokens=v_s)
                routed = experts(h_s, routes.ids, routes.weights)
                out_ids[s_idx].copy_(routes.ids)
                out_weights[s_idx].copy_(routes.weights)
                out_routed[s_idx].copy_(routed)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            # Capture full-live baseline routes and active outputs first
            live_buf.fill_(total_tokens)
            graph.replay()
            torch.cuda.synchronize()
            full_ids = [t.clone() for t in out_ids]
            full_weights = [t.clone() for t in out_weights]
            full_routed = [t.clone() for t in out_routed]

            for live_count in (0, 1, 31, 45, 64, 95, 128, 129, 175, 256):
                live_buf.fill_(live_count)
                for s_idx in range(num_slices):
                    out_ids[s_idx].fill_(999)
                    out_weights[s_idx].fill_(float("nan"))
                    out_routed[s_idx].fill_(float("nan"))
                if arena.nbytes > 0:
                    arena.tensor.fill_(0xA5)
                graph.replay()
                torch.cuda.synchronize()

                for s_idx in range(num_slices):
                    active_mask = slice_global_row_ids[s_idx] < live_count
                    v_exp = int(active_mask.sum().item())
                    assert bool(active_mask[:v_exp].all()) and bool((~active_mask[v_exp:]).all())
                    if v_exp < slice_rows:
                        assert bool((out_ids[s_idx][v_exp:] == -1).all())
                        assert bool((out_weights[s_idx][v_exp:] == 0.0).all())
                        assert bool((out_routed[s_idx][v_exp:] == 0).all())
                    if v_exp > 0:
                        assert torch.equal(out_ids[s_idx][:v_exp], full_ids[s_idx][:v_exp])
                        assert torch.equal(out_weights[s_idx][:v_exp], full_weights[s_idx][:v_exp])
                        # Active routed outputs must stay finite and match full-chunk within BF16 tolerance
                        assert torch.isfinite(out_routed[s_idx][:v_exp]).all()
                        torch.testing.assert_close(
                            out_routed[s_idx][:v_exp], full_routed[s_idx][:v_exp], rtol=1e-2, atol=2e-2
                        )
        finally:
            if graph is not None:
                graph.reset()


@pytest.mark.parametrize("single", [True, False])
@torch.no_grad()
def test_deepseek4_shared_expert_residual_fusion_cuda_parity(single: bool):
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    rows, hidden, intermediate = 128, 4096, 1536
    gen = torch.Generator(device="cpu").manual_seed(4404)

    def _pack_mxfp8(out_f: int, in_f: int):
        values = (torch.randn((out_f, in_f), generator=gen) * 0.5).to(torch.float8_e4m3fn).to(device)
        scales = torch.randint(120, 125, (out_f, in_f // 32), generator=gen, dtype=torch.uint8).to(device)
        return blockscaled.pack_weight(values, scales, recipe="mxfp8")

    w_up = (torch.randn((2 * intermediate, hidden), generator=gen) * 0.02).to(torch.bfloat16).to(device)
    w_down = _pack_mxfp8(hidden, intermediate)
    shared_weights = MLPWeights(w_up, w_down)

    x_cases = [
        (torch.randn((rows, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
        (torch.randn((rows, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
    ]
    routed_cases = [
        (torch.randn((rows, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
        (torch.randn((rows, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
    ]
    x_buf = x_cases[0].clone()
    routed_buf = routed_cases[0].clone()
    fused_out_buf = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"ds4-residual-fusion-single-{int(single)}",
        workload_schema="ds4-128",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        gate_up = torch.zeros((rows, 2 * intermediate), dtype=torch.bfloat16, device=device)
        inter = torch.zeros((rows, intermediate), dtype=torch.bfloat16, device=device)
        out_buf = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        mlp = PreparedMLP(
            x_buf,
            shared_weights,
            gate_up,
            inter,
            out_buf,
            session=session,
            name="ds4.shared",
            workspace=arena,
        )
        assert mlp.supports_residual is True
        mlp.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        # Eager unfused reference outputs (shared(x) + routed) before freezing session.
        # For single=False (e.g. TP>1 DmaAllReduce with fused_addend=False), scale by 2.0
        # in the reduction stub to prove mlp_reduce(summed) runs without an addend.
        scale = 1.0 if single else 2.0
        ref_outputs = [(mlp(xc) + rc) * scale for xc, rc in zip(x_cases, routed_cases, strict=True)]
        torch.cuda.synchronize()

        class _StubReduce:
            def __init__(self, is_single: bool):
                self.single = is_single
                self.fused_addend = False

            def __call__(self, tensor, *, addend=None):
                assert not self.single, "single=True must bypass mlp_reduce"
                assert addend is None, "fused-residual path must reduce summed without addend"
                return tensor * 2.0

        reduce_stub = _StubReduce(single)

        # Verify through actual DeepSeek4PreparedLayer.__call__ compiled + captured in a CUDA graph
        layer = object.__new__(DeepSeek4PreparedLayer)
        layer.attention_hc = lambda inc: (inc, inc, inc, inc)
        layer.attention = lambda src, meta, idx: (src, None)
        layer.attention_reduce = lambda t: t
        layer.ffn_hc = lambda att, r, p, c: (r, p, c, att)
        layer.router_projection = lambda norm: norm
        layer.router = lambda logits, meta: SimpleNamespace(ids=None, weights=None)
        layer.experts = lambda norm, ids, w: routed_buf
        layer.shared = mlp
        layer.concurrent_shared = None
        layer.mlp_reduce = reduce_stub
        layer.post = None

        def forward():
            (fused_out, _, _, _), _ = layer((x_buf,), None, None)
            fused_out_buf.copy_(fused_out)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            for xc, rc, ref_out in zip(x_cases, routed_cases, ref_outputs, strict=True):
                x_buf.copy_(xc)
                routed_buf.copy_(rc)
                fused_out_buf.fill_(float("nan"))
                if arena.nbytes > 0:
                    arena.tensor.fill_(0xA5)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(fused_out_buf).all()
                rel_l2 = ((fused_out_buf.float() - ref_out.float()).norm() / ref_out.float().norm().clamp_min(1e-6)).item()
                assert rel_l2 < 1e-3, f"fused residual CUDA-graph replay rel_l2={rel_l2}"
        finally:
            if graph is not None:
                graph.reset()
