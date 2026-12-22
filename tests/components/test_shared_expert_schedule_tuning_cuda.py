# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and live race_compositions tests for ConcurrentSharedExpert schedule selection."""

from __future__ import annotations

import os
from functools import partial

import pytest
import torch

from hyperflare_recipes.components.expert_overlap import (
    ALL_SHARED_EXPERT_SCHEDULES,
    BASE_SHARED_EXPERT_SCHEDULES,
    SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
    SHARED_EXPERT_SCHEDULE_SERIAL,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE,
    ConcurrentSharedExpert,
    active_sm_count_for_device,
    make_bf16_schedule_trial_buffers,
    make_shared_expert_schedule_key,
    schedule_launch_order,
    select_shared_expert_schedule,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPWeights, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)


class _SyntheticSharedRoutedBlock:
    """Picklable checkpoint-free BF16 router + routed-proxy + SwiGLU shared-expert block."""

    def __init__(
        self,
        *,
        rows: int,
        hidden: int,
        sh_intermediate: int,
        num_experts: int,
        top_k: int,
        device: torch.device,
        session: RecordedPreparationSession,
        arena: ScratchArena,
    ) -> None:
        gen = torch.Generator(device="cpu").manual_seed(42)

        def _w(out_dim: int, in_dim: int) -> torch.Tensor:
            return (
                torch.randn((out_dim, in_dim), generator=gen, dtype=torch.bfloat16) * 0.05
            ).to(device)

        source = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        logits = torch.empty((rows, num_experts), dtype=torch.float32, device=device)
        route_scratch = RouterScratch.allocate(rows, device, experts=num_experts, top_k=top_k)
        routed_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

        router_w = _w(num_experts, hidden)
        routed_w = _w(hidden, hidden)
        gate_up_w = _w(2 * sh_intermediate, hidden)
        down_w = _w(hidden, sh_intermediate)

        self.router_proj = UnquantizedProjection(
            source, router_w, logits, session=session, name="router_proj"
        )
        self.router = PreparedRouter(
            logits,
            route_scratch,
            session=session,
            name="route_topk",
            score_func="sigmoid",
            renormalize=True,
        )
        self.routed_proj = UnquantizedProjection(
            source, routed_w, routed_out, session=session, name="routed_proj"
        )
        self.shared = PreparedMLP(
            source,
            MLPWeights(gate_up_w, down_w),
            torch.empty((rows, 2 * sh_intermediate), dtype=torch.bfloat16, device=device),
            torch.empty((rows, sh_intermediate), dtype=torch.bfloat16, device=device),
            torch.empty((rows, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="shared",
            workspace=arena,
        )
        self.concurrent = ConcurrentSharedExpert(
            self.shared,
            parallel_plans=(self.router.plan, self.routed_proj.plan),
            session=session,
            workspace=arena,
        )
        self.router_proj.functional(session=session)
        self.router.functional(session=session)
        self.routed_proj.functional(session=session)
        self.shared.functional(session=session)
        self.concurrent.functional(session=session)

    @property
    def plans(self) -> tuple[tuple[str, object], ...]:
        return (
            ("router_proj", self.router_proj.plan),
            ("router", self.router.plan),
            ("routed_proj", self.routed_proj.plan),
            ("shared_up", self.shared.up_projection.plan),
            ("shared_down", self.shared.down_projection.plan),
        )

    def run_schedule(self, x: torch.Tensor, schedule: str) -> torch.Tensor:
        route_logits = self.router_proj(x)
        order = schedule_launch_order(schedule)
        if schedule == SHARED_EXPERT_SCHEDULE_SERIAL:
            routes = self.router(route_logits)
            routed = self.routed_proj(x) * routes.weights[:, :1].to(x.dtype)
            return routed + self.shared(x)
        if schedule == SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE:
            routes = self.router(route_logits)
            pending = self.concurrent.start(x, anchors=(route_logits, routes.ids), launch_order=order)
            routed = self.routed_proj(x) * routes.weights[:, :1].to(x.dtype)
            return routed + self.concurrent.finish(pending, routed, launch_order=order)
        pending = self.concurrent.start(x, anchors=(route_logits,), launch_order=order)
        routes = self.router(route_logits)
        routed = self.routed_proj(x) * routes.weights[:, :1].to(x.dtype)
        return routed + self.concurrent.finish(pending, routed, launch_order=order)


class _SyntheticScheduleForward:
    """Picklable trial forward for ``CompilePool`` compilation during ``race_compositions``."""

    def __init__(
        self,
        block: _SyntheticSharedRoutedBlock,
        source_buf: torch.Tensor,
        output_buf: torch.Tensor,
        schedule: str,
    ) -> None:
        self.block = block
        self.source_buf = source_buf
        self.output_buf = output_buf
        self.schedule = schedule

    def __call__(self) -> None:
        self.output_buf.copy_(self.block.run_schedule(self.source_buf, self.schedule))


@pytest.mark.parametrize("rows", [1, 8])
@torch.no_grad()
def test_shared_expert_all_schedules_cuda_parity(rows, tmp_path):
    """Every schedule (base + split_down pre/post route) matches the serial reference on CUDA."""
    del tmp_path
    device = torch.device("cuda:0")
    hidden, sh_intermediate = 512, 256
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-shared-expert-parity",
        workload_schema="unit",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        block = _SyntheticSharedRoutedBlock(
            rows=rows,
            hidden=hidden,
            sh_intermediate=sh_intermediate,
            num_experts=16,
            top_k=4,
            device=device,
            session=session,
            arena=arena,
        )
        session.tune(show_progress=False)

        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.1
        expected = block.run_schedule(x, SHARED_EXPERT_SCHEDULE_SERIAL).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(expected).all()

        out = torch.empty_like(expected)
        for schedule in ALL_SHARED_EXPERT_SCHEDULES:
            out.fill_(float("nan"))
            out.copy_(block.run_schedule(x, schedule))
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all(), schedule
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("split_down", [False, True])
@torch.no_grad()
def test_select_shared_expert_schedule_live_race_compositions_cuda(split_down, tmp_path):
    """Live race_compositions benchmarks candidates, caches per session, and respects autotune off."""
    device = torch.device("cuda:0")
    rows, hidden, sh_intermediate = 4, 512, 256
    active_sms = active_sm_count_for_device(device)
    assert active_sms > 0

    key = make_shared_expert_schedule_key(
        hidden=hidden,
        sh_intermediate=sh_intermediate,
        routed_signature={"recipe": "synthetic_cuda", "num_experts": 16, "top_k": 4},
        rows=rows,
        device=device,
        split_down=split_down,
    )
    assert key.active_sms == active_sms

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-shared-expert-live-race",
        workload_schema="unit",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x_cache"
        session.register_scratch(arena)
        block = _SyntheticSharedRoutedBlock(
            rows=rows,
            hidden=hidden,
            sh_intermediate=sh_intermediate,
            num_experts=16,
            top_k=4,
            device=device,
            session=session,
            arena=arena,
        )
        session.tune(show_progress=False)

        source_buf, output_buf, producers, holdouts, owners, resident_bytes = (
            make_bf16_schedule_trial_buffers(rows, hidden, device)
        )

        def build_forward(schedule: str):
            return _SyntheticScheduleForward(block, source_buf, output_buf, schedule)

        first = select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=session,
            build_candidate_forward=build_forward,
            plans=block.plans,
            output_tensor=output_buf,
            produce_inputs=producers,
            holdout_producers=holdouts,
            cache_root=tmp_path / "forward_cache",
            resident_bytes=resident_bytes,
            benchmark_repetitions=4,
            owners=owners,
        )
        expected_candidates = (
            ALL_SHARED_EXPERT_SCHEDULES if split_down else BASE_SHARED_EXPERT_SCHEDULES
        )
        assert first["implementation"] in expected_candidates
        assert first["session_cache_hit"] is False
        assert first["benchmarked_candidates"] == len(expected_candidates)

        # Second call in the same session hits the in-session cache with zero work.
        second = select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=session,
            build_candidate_forward=lambda _s: (_ for _ in ()).throw(
                AssertionError("session cache miss")
            ),
            plans=block.plans,
            output_tensor=output_buf,
            produce_inputs=producers,
        )
        assert second["implementation"] == first["implementation"]
        assert second["session_cache_hit"] is True

        # Clearing the in-session cache hits b12x persistent selection cache on disk.
        session._shared_expert_schedule_cache.clear()
        third = select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=session,
            build_candidate_forward=build_forward,
            plans=block.plans,
            output_tensor=output_buf,
            produce_inputs=producers,
            holdout_producers=holdouts,
            cache_root=tmp_path / "forward_cache",
            resident_bytes=resident_bytes,
            benchmark_repetitions=4,
            owners=owners,
        )
        assert third["implementation"] == first["implementation"]
        assert third["source"] == "cached"
        assert third["cache_hits"] >= 1
        assert third["benchmarked_candidates"] == 0

    # Verify --autotune-effort off returns conservative default without running GPU races.
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-shared-expert-live-race-off",
        workload_schema="unit",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=4,
    ) as off_session:
        off_result = select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
            session=off_session,
            build_candidate_forward=partial(
                lambda _s: (_ for _ in ()).throw(AssertionError("must not run"))
            ),
        )
        assert off_result["implementation"] == SHARED_EXPERT_SCHEDULE_SERIAL
        assert off_result["source"] == "default"
        assert off_result["benchmarked_candidates"] == 0


def _make_b12x_fp4_experts(*, num_experts: int, hidden: int, inter: int, gated: bool, nonlinearity: str, device: torch.device, swiglu_limit=None):
    """Build compact valid b12x fp4_e8m0_k32 MoE weights on ``device`` without an external checkpoint."""
    from b12x.moe import fused_moe as b12x_moe
    from hyperflare_recipes.components.weights import prepare_experts_weights

    w13_rows = 2 * inter if gated else inter
    gen = torch.Generator(device="cpu").manual_seed(123)
    # Use small-magnitude packed FP4 nibbles (0x11 -> +/-0.5) and e8m0 scale 123 (2^-4) so outputs stay well-scaled.
    w13 = torch.randint(0, 16, (num_experts, w13_rows, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 16, (num_experts, hidden, inter // 2), generator=gen, dtype=torch.uint8).to(device)
    s1 = torch.full((num_experts, w13_rows, hidden // 32), 123, dtype=torch.uint8, device=device)
    s2 = torch.full((num_experts, hidden, inter // 32), 123, dtype=torch.uint8, device=device)
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    act_kwargs = {"swiglu_limit": swiglu_limit} if swiglu_limit is not None else {}
    plan = b12x_moe.plan_weights(
        source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=b12x_moe.ActivationSpec(
            mode="a8",
            nonlinearity=nonlinearity,
            io_dtype=torch.bfloat16,
            **act_kwargs,
        ),
        geometry=b12x_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    packed = b12x_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s1,
        w2_block_scales=s2,
        w13_global_scales=ones,
        w2_global_scales=ones,
    )
    return prepare_experts_weights(plan=plan, weights=packed)


@torch.no_grad()
def test_prepared_latent_moe_live_schedule_tuning_cuda(tmp_path):
    """Real PreparedLatentMoE (nemotron_h): live tune_shared_expert_schedules coalescing, graph replay, and parity."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )
    from hyperflare_recipes.recipes.nemotron_h.moe import PreparedLatentMoE

    device = torch.device("cuda:0")
    rows, hidden, latent, inter, shared_w = 4, 512, 256, 256, 256
    gen = torch.Generator(device="cpu").manual_seed(77)

    def _w(o: int, i: int) -> torch.Tensor:
        return (torch.randn((o, i), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)

    experts = _make_b12x_fp4_experts(
        num_experts=16, hidden=latent, inter=inter, gated=False, nonlinearity="relu2", device=device
    )
    weights = {
        "router": _w(16, hidden),
        "correction": torch.zeros(16, dtype=torch.float32, device=device),
        "latent_down": _w(latent, hidden),
        "latent_up": _w(hidden, latent),
        "experts": experts,
        "shared_up": _w(shared_w, hidden),
        "shared_down": _w(hidden, shared_w),
    }
    config = SimpleNamespace(
        hidden=hidden,
        text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
        block_config=lambda idx: {
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": inter,
        },
        local_shared_intermediate=lambda shard: shared_w,
    )
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-real-nemotron-latent-moe",
        workload_schema="unit",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x_cache"
        session.register_scratch(arena)
        src_decl = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        live_decl = torch.tensor([rows], dtype=torch.int32, device=device)
        layer0 = PreparedLatentMoE(
            weights, src_decl, config, 1, session=session, name="nh0",
            workspace=arena, num_valid_tokens=live_decl,
        ).functional(session=session)
        layer1 = PreparedLatentMoE(
            weights, src_decl, config, 1, session=session, name="nh1",
            workspace=arena, num_valid_tokens=live_decl,
        ).functional(session=session)
        assert has_shared_expert_schedule_targets(session) is True
        session.tune(show_progress=False)

        report = tune_shared_expert_schedules(session, cache_root=tmp_path / "fwd_cache")
        assert len(report) == 1
        assert report[0]["targets"] == 2
        winner = report[0]["implementation"]
        assert winner in BASE_SHARED_EXPERT_SCHEDULES
        assert layer0.shared_expert_schedule == winner
        assert layer1.shared_expert_schedule == winner

        x = (torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.1)
        meta = SimpleNamespace(live_counts=live_decl)
        expected = layer0._run_schedule(x, schedule=SHARED_EXPERT_SCHEDULE_SERIAL, live_tokens=live_decl).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(expected).all()

        out = torch.empty_like(expected)
        for _ in range(3):
            out.copy_(layer0(x, meta))
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            out.copy_(layer0(x, meta))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)
        graph.reset()


@pytest.mark.parametrize("combine_output", [True, False])
@torch.no_grad()
def test_prepared_glm_moe_live_schedule_tuning_cuda(combine_output, tmp_path):
    """Real PreparedGlmMoe (glm53): live tune_shared_expert_schedules for combine_output=True and False."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )
    from hyperflare_recipes.recipes.glm53.moe import MoeScratch, PreparedGlmMoe

    device = torch.device("cuda:0")
    rows = 4
    gen = torch.Generator(device="cpu").manual_seed(91)

    def _w(o: int, i: int) -> torch.Tensor:
        return (torch.randn((o, i), generator=gen, dtype=torch.bfloat16) * 0.03).to(device)

    experts = _make_b12x_fp4_experts(
        num_experts=288,
        hidden=4096,
        inter=512,
        gated=True,
        nonlinearity="silu",
        device=device,
        swiglu_limit=10.0,
    )
    weights = SimpleNamespace(
        router=_w(288, 4096),
        correction=torch.zeros(288, dtype=torch.float32, device=device),
        experts=experts,
        shared=MLPWeights(_w(1024, 4096), _w(4096, 512)),
        experts_a4_prefill=False,
    )
    gate = SimpleNamespace(
        num_group=1, topk_group=1, top_k=8, num_experts=288,
        norm_topk_prob=True, routed_scaling_factor=2.5,
    )
    module = SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=10.0))
    scratch = MoeScratch.allocate(rows, 4, device)
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-real-glm-moe-{combine_output}",
        workload_schema="unit",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x_cache"
        session.register_scratch(arena)
        src_decl = torch.empty((rows, 4096), dtype=torch.bfloat16, device=device)
        moe0 = PreparedGlmMoe(
            module, src_decl, weights, scratch, session=session, name="glm0",
            workspace=arena, combine_output=combine_output,
        ).functional(session=session)
        moe1 = PreparedGlmMoe(
            module, src_decl, weights, scratch, session=session, name="glm1",
            workspace=arena, combine_output=combine_output,
        ).functional(session=session)
        assert has_shared_expert_schedule_targets(session) is True
        session.tune(show_progress=False)

        report = tune_shared_expert_schedules(session, cache_root=tmp_path / "fwd_cache")
        assert len(report) == 1
        assert report[0]["targets"] == 2
        assert report[0]["geometry"]["routed_signature"]["combine_output"] is combine_output
        winner = report[0]["implementation"]
        assert winner in BASE_SHARED_EXPERT_SCHEDULES
        assert moe0.shared_expert_schedule == winner
        assert moe1.shared_expert_schedule == winner

        x = torch.randn((rows, 4096), dtype=torch.bfloat16, device=device) * 0.1

        def _run_serial():
            ref_res = moe0._run_schedule(
                x, schedule=SHARED_EXPERT_SCHEDULE_SERIAL, combine_output=combine_output
            )
            return (ref_res[0] + ref_res[1]).clone() if not combine_output else ref_res.clone()

        from hyperflare_recipes.components.expert_overlap import (
            measure_reference_repeatability,
            validate_schedule_output_close,
        )

        ref_samples = [_run_serial(), _run_serial(), _run_serial()]
        torch.cuda.synchronize(device)
        assert all(torch.isfinite(sample).all() for sample in ref_samples)
        ref_stats = measure_reference_repeatability(
            ref_samples,
            reference_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
            rtol=2e-2,
            atol=2e-2,
        )
        out = torch.empty_like(ref_samples[0])

        def _invoke():
            res = moe0(x, combine_output=combine_output)
            out.copy_(res[0] + res[1] if not combine_output else res)

        for _ in range(3):
            _invoke()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            _invoke()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        validate_schedule_output_close(out, ref_stats, rtol=2e-2, atol=2e-2)
        graph.reset()
