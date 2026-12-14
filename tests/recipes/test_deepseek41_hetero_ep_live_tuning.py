# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import moe
from hyperflare_recipes.fixtures.fused_moe import ExpertBenchmarkInputs


@dataclass
class _FakeRouterScratch:
    ids: torch.Tensor
    weights: torch.Tensor
    selected_logits: torch.Tensor


def _fake_allocate_router(tokens, device, *, experts, top_k):
    return _FakeRouterScratch(
        ids=torch.empty((tokens, top_k), dtype=torch.int32, device=device),
        weights=torch.empty((tokens, top_k), dtype=torch.float32, device=device),
        selected_logits=torch.empty((tokens, top_k), dtype=torch.float32, device=device),
    )


def test_expert_benchmark_inputs_pads_tail_routes_and_weights(monkeypatch):
    import b12x.moe.fused_moe.workloads as workloads

    seen_tokens = []

    def fake_make_tuning_routes(tokens, top_k, experts, *, device):
        seen_tokens.append(tokens)
        base = torch.arange(tokens * top_k, dtype=torch.int32, device=device).view(tokens, top_k) % experts
        return torch.stack((base, (base + 1) % experts), dim=0)

    monkeypatch.setattr(workloads, "make_tuning_routes", fake_make_tuning_routes)

    source = torch.zeros((64, 16), dtype=torch.bfloat16)
    inputs = ExpertBenchmarkInputs(
        source,
        experts=8,
        top_k=2,
        allocate_router=_fake_allocate_router,
        benchmark_live_tokens=12,
    )
    assert seen_tokens == [12]
    assert inputs.benchmark_live_tokens == 12
    assert isinstance(inputs.routes, torch.Tensor)
    assert inputs.routes.shape == (2, 64, 2)
    assert torch.all(inputs.routes[:, :12] >= 0)
    assert torch.all(inputs.routes[:, 12:] == -1)
    assert inputs.route_weights.shape == (64, 2)
    assert torch.all(inputs.route_weights[:12] > 0)
    assert torch.all(inputs.route_weights[12:] == 0)
    assert inputs.nbytes > 0

    inputs.producers[0]()
    assert torch.all(inputs.router.ids[:12] >= 0)
    assert torch.all(inputs.router.ids[12:] == -1)
    assert torch.all(inputs.router.weights[:12] > 0)
    assert torch.all(inputs.router.weights[12:] == 0)


def test_expert_benchmark_inputs_normalizes_full_and_rejects_oversized_live_tokens(monkeypatch):
    import b12x.moe.fused_moe.workloads as workloads

    seen_tokens = []

    def fake_make_tuning_routes(tokens, top_k, experts, *, device):
        seen_tokens.append(tokens)
        return torch.zeros((1, tokens, top_k), dtype=torch.int32, device=device)

    monkeypatch.setattr(workloads, "make_tuning_routes", fake_make_tuning_routes)

    source = torch.zeros((32, 16), dtype=torch.bfloat16)
    for value in (None, 32):
        inputs = ExpertBenchmarkInputs(
            source,
            experts=8,
            top_k=2,
            allocate_router=_fake_allocate_router,
            benchmark_live_tokens=value,
        )
        assert inputs.benchmark_live_tokens is None
    assert seen_tokens == [32, 32]

    with pytest.raises(ValueError, match="must not exceed token capacity"):
        ExpertBenchmarkInputs(
            source,
            experts=8,
            top_k=2,
            allocate_router=_fake_allocate_router,
            benchmark_live_tokens=64,
        )

    for bad in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="benchmark_live_tokens must be a positive integer"):
            ExpertBenchmarkInputs(
                source,
                experts=8,
                top_k=2,
                allocate_router=_fake_allocate_router,
                benchmark_live_tokens=bad,
            )


def test_strip_unsupported_ep_local_kwargs_handles_benchmark_live_tokens():
    cleaned = moe._strip_unsupported_ep_local_kwargs(
        {"a": 1, "ep_local_world_size": 1, "ep_expert_layout": "interleaved", "benchmark_live_tokens": None},
        "TestBackend",
    )
    assert cleaned == {"a": 1}
    with pytest.raises(ValueError, match="TestBackend does not support benchmark_live_tokens=16"):
        moe._strip_unsupported_ep_local_kwargs({"benchmark_live_tokens": 16}, "TestBackend")


def test_prepared_routed_experts_sets_tuning_live_tokens_invocation_key(monkeypatch):
    from b12x.moe import fused_moe

    captured = {}

    class _FakePlan:
        def request(self, **kwargs):
            captured.setdefault("requests", []).append(kwargs)
            return SimpleNamespace(name=kwargs["name"])

        def scratch_specs(self):
            return ()

    monkeypatch.setattr(fused_moe, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(
        fused_moe,
        "plan_execution",
        lambda **kwargs: captured.update(invocation=dict(kwargs["invocation"])) or _FakePlan(),
    )
    monkeypatch.setattr(moe, "declare", lambda session, reqs: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, fn, **kwargs: None)

    experts = SimpleNamespace(
        num_experts=8,
        hidden_size=64,
        has_csf_blocks=False,
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        representation=None,
        nvfp4_csf=None,
        mxfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
    )
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)
    source = torch.zeros((128, 64), dtype=torch.bfloat16)
    ids = torch.zeros((128, 2), dtype=torch.int32)
    weights = torch.zeros((128, 2), dtype=torch.float32)
    output = torch.zeros((128, 64), dtype=torch.bfloat16)

    moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=object(), name="layer0.experts", benchmark_live_tokens=32,
    )
    assert captured["invocation"]["tuning_live_tokens"] == 32
    assert captured["invocation"]["tuning_live_tokens_binding"] is False
    assert captured["requests"][0]["benchmark_call"].keywords["benchmark_live_tokens"] == 32

    # Prequantized MXFP8 builds distinguish P5 cache keys when prepared_moe_mxfp8_live_out is present vs absent.
    mxfp8_src = torch.zeros((128, 64), dtype=torch.float8_e4m3fn)
    mxfp8_scales = torch.full((128, 2), 127, dtype=torch.uint8)
    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", lambda *a: None, raising=False)
    captured.clear()
    moe.PreparedRoutedExperts(
        mxfp8_src, experts, ids, weights, output,
        session=object(), name="layer0.experts", a_scales=mxfp8_scales, benchmark_live_tokens=32,
    )
    assert captured["invocation"]["tuning_live_tokens"] == 32
    assert captured["invocation"]["tuning_live_tokens_binding"] is True

    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", None, raising=False)
    captured.clear()
    moe.PreparedRoutedExperts(
        mxfp8_src, experts, ids, weights, output,
        session=object(), name="layer0.experts", a_scales=mxfp8_scales, benchmark_live_tokens=32,
    )
    assert captured["invocation"]["tuning_live_tokens"] == 32
    assert captured["invocation"]["tuning_live_tokens_binding"] is False

    # Oversized benchmark_live_tokens > source.shape[0] fails closed.
    with pytest.raises(ValueError, match="must not exceed token capacity"):
        moe.PreparedRoutedExperts(
            source, experts, ids, weights, output,
            session=object(), name="layer0.experts", benchmark_live_tokens=256,
        )

    captured.clear()
    moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=object(), name="layer0.experts", benchmark_live_tokens=128,
    )
    assert "tuning_live_tokens" not in captured["invocation"]
    assert "tuning_live_tokens_binding" not in captured["invocation"]
    assert captured["requests"][0]["benchmark_call"].keywords["benchmark_live_tokens"] is None


@pytest.mark.parametrize(
    ("max_local_tokens", "expected"),
    [
        # Small-M below SM120 M128 crossover (ep_nom * 6 < 3072): band at 256.
        (1, 256),
        (16, 256),
        (24, 256),
        (32, 256),
        (39, 256),
        (48, 256),
        (64, 256),
        (78, 256),
        (96, 256),
        # At/above M128 crossover (ep_nom * 6 >= 3072): retain 1024 floor (warm E2 hit).
        (128, 1024),
        (157, 1024),
        (192, 1024),
        (256, 1024),
        # Above 1024: benchmark at nominal fleet tokens.
        (314, 1256),
        (384, 1536),
        (512, 2048),
        (627, 2508),
        (768, 3072),
        (1024, 4096),
        (1536, 6144),
        (2048, 8192),
        # At or above max_ep_tokens: full-capacity tuning (None).
        (3072, None),
        (4096, None),
    ],
)
def test_dp_ep_benchmark_live_tokens_target_c1024_crossover(max_local_tokens, expected):
    from hyperflare_recipes.recipes.deepseek41.decoder import _dp_ep_benchmark_live_tokens

    actual = _dp_ep_benchmark_live_tokens(
        world_size=4,
        max_local_tokens=max_local_tokens,
        max_ep_tokens=12288,
        num_experts=96,
        top_k=6,
    )
    assert actual == expected


@pytest.mark.parametrize(
    ("max_local_tokens", "expected"),
    [
        # Draft (E=32, K=3): M128 crossover is max(32 * 32, 2048) = 2048 rows -> ep_nom >= 683.
        # proposal{1..32}x6 (T=5..160, ep_nom=20..640, rr=60..1920) band at 256.
        (5, 256),
        (10, 256),
        (20, 256),
        (30, 256),
        (40, 256),
        (80, 256),
        (160, 256),
        # proposal16x8 (D=7, T=112, ep_nom=448, rr=1344) stays in small-M band;
        # proposal32x8 (D=7, T=224, ep_nom=896, rr=2688) crosses into 1024 floor.
        (112, 256),
        (224, 1024),
        # proposal{64,128,256}x6 stay above the M128 crossover (unclamped ep_nom).
        (320, 1280),
        (640, 2560),
        (1280, None),
    ],
)
def test_dp_ep_benchmark_live_tokens_draft_c1024_crossover(max_local_tokens, expected):
    from hyperflare_recipes.recipes.deepseek41.decoder import _dp_ep_benchmark_live_tokens

    actual = _dp_ep_benchmark_live_tokens(
        world_size=4,
        max_local_tokens=max_local_tokens,
        max_ep_tokens=5120,
        num_experts=32,
        top_k=3,
    )
    assert actual == expected


def test_dp_ep_benchmark_live_tokens_boundaries_and_validation():
    from hyperflare_recipes.recipes.deepseek41.decoder import _dp_ep_benchmark_live_tokens

    # Exact Draft crossover boundary: 682 * 3 = 2046 < 2048 vs 683 * 3 = 2049 >= 2048.
    assert _dp_ep_benchmark_live_tokens(
        world_size=1, max_local_tokens=682, max_ep_tokens=5120, num_experts=32, top_k=3,
    ) == 256
    assert _dp_ep_benchmark_live_tokens(
        world_size=1, max_local_tokens=683, max_ep_tokens=5120, num_experts=32, top_k=3,
    ) == 1024

    # Exact Target crossover boundary: 511 * 6 = 3066 < 3072 vs 512 * 6 = 3072 >= 3072.
    assert _dp_ep_benchmark_live_tokens(
        world_size=1, max_local_tokens=511, max_ep_tokens=12288, num_experts=96, top_k=6,
    ) == 256
    assert _dp_ep_benchmark_live_tokens(
        world_size=1, max_local_tokens=512, max_ep_tokens=12288, num_experts=96, top_k=6,
    ) == 1024

    # Non-hetero (max_ep_tokens == ep_nom_tokens) always returns None.
    assert _dp_ep_benchmark_live_tokens(
        world_size=4, max_local_tokens=64, max_ep_tokens=256, num_experts=96, top_k=6,
    ) is None
    assert _dp_ep_benchmark_live_tokens(
        world_size=4, max_local_tokens=512, max_ep_tokens=2048, num_experts=96, top_k=6,
    ) is None

    # Sub-2048 HeteroSplit preserves raw ep_nom_tokens.
    assert _dp_ep_benchmark_live_tokens(
        world_size=4, max_local_tokens=16, max_ep_tokens=1024, num_experts=96, top_k=6,
    ) == 64

    # High top_k caps the small-M representative strictly below m128_crossover_rows.
    assert _dp_ep_benchmark_live_tokens(
        world_size=4, max_local_tokens=16, max_ep_tokens=4096, num_experts=16, top_k=8,
    ) == 255

    # Invalid arguments fail closed.
    valid = dict(world_size=4, max_local_tokens=64, max_ep_tokens=12288, num_experts=96, top_k=6)
    for field in valid:
        for bad in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
                _dp_ep_benchmark_live_tokens(**{**valid, field: bad})


def test_dp_ep_benchmark_live_tokens_c1024_obligation_delta_vs_fixed_1024_floor():
    from dataclasses import replace
    from ignition.components.capacity import proposal_shapes
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.decoder import _dp_ep_benchmark_live_tokens

    # Derive standard DP-EP (64/rank) catalog shapes directly from PreparationConfig so
    # catalog updates in bootstrap.py are exercised automatically.
    base = PreparationConfig()
    cfg64 = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            base.parameters,
            dp_ep=True,
            max_concurrency_per_rank=64,
            ep_hetero_recv_tokens=12288,
            packed_prefill=True,
            speculation=SpeculationParameters(
                draft_tokens=5,
                max_draft_tokens=7,
                token_capacity=384,
                packed_verification=True,
                draft_prefix_selection="gpu",
                graph_budget=64,
            ),
        ),
    )
    cfg_decode_tokens = sorted(
        {*cfg64.batch_capacities, *(tokens for _, tokens in cfg64.packed_speculative_shapes)}
    )
    cfg_prefill_tokens = sorted(
        {*cfg64.prefill_capacities, *(packed for _, _, packed in cfg64.packed_prefill_shapes)}
    )
    cfg_draft_tokens = sorted({b * cfg64.draft_block_size for b, _ in proposal_shapes(cfg64.max_active, cfg64.draft_tokens)})
    assert cfg_decode_tokens and cfg_prefill_tokens and cfg_draft_tokens
    for t in cfg_decode_tokens:
        live = _dp_ep_benchmark_live_tokens(
            world_size=4, max_local_tokens=t, max_ep_tokens=max(4 * t, 12288), num_experts=96, top_k=6
        )
        assert live is None or 0 < live < max(4 * t, 12288)
    for t in cfg_draft_tokens:
        live = _dp_ep_benchmark_live_tokens(
            world_size=4, max_local_tokens=t, max_ep_tokens=max(4 * t, 5120), num_experts=32, top_k=3
        )
        assert live is None or 0 < live < max(4 * t, 5120)

    # Wide C1024 (256/rank, D=5/W=6 + wide packed prefill) hetero-EP MoE shapes:
    # (max_local_tokens, max_ep_tokens, num_experts, top_k, reserve_sms)
    target_decode_verify = [
        (t, 12288, 96, 6, 2)
        for t in (
            1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 36, 39, 48, 64, 78, 96,
            128, 157, 192, 256, 314, 384, 512, 627, 768, 1024, 1536,
        )
    ]
    # Encoder prefill256..4096, solo terminal_prefill suffix (128), and
    # wide packed prefill suffixes (256, 512, 1024) + encoders (2048).
    target_prefill = [
        (128, 12288, 96, 6, 0),
        (256, 12288, 96, 6, 0),
        (512, 12288, 96, 6, 0),
        (1024, 12288, 96, 6, 0),
        (2048, 12288, 96, 6, 0),
        (3072, 12288, 96, 6, 0),
        (4096, 16384, 96, 6, 0),
    ]
    draft_proposals = [
        (b * 5, 5120, 32, 3, 2)
        for b in (1, 2, 4, 6, 8, 16, 32, 64, 128, 256)
    ]
    all_shapes = target_decode_verify + target_prefill + draft_proposals

    def _fixed_1024_floor_live(max_local, max_ep):
        ep_nom = 4 * max_local
        target = min(max_ep, max(ep_nom, 1024)) if max_ep >= 2048 else ep_nom
        return target if max_ep > target else None

    floor_keys = {
        (max_ep, num_exp, top_k, rsms, _fixed_1024_floor_live(t, max_ep))
        for t, max_ep, num_exp, top_k, rsms in all_shapes
    }
    crossover_keys = {
        (
            max_ep,
            num_exp,
            top_k,
            rsms,
            _dp_ep_benchmark_live_tokens(
                world_size=4,
                max_local_tokens=t,
                max_ep_tokens=max_ep,
                num_experts=num_exp,
                top_k=top_k,
            ),
        )
        for t, max_ep, num_exp, top_k, rsms in all_shapes
    }

    # Relative to an unconditional 1024-token floor, splitting at the M128 crossover
    # adds only the two 256-token small-M representatives and retires (5120, 32, 3, 2, 1024).
    new_keys = crossover_keys - floor_keys
    assert new_keys == {
        (12288, 96, 6, 2, 256),
        (5120, 32, 3, 2, 256),
    }
    retired_keys = floor_keys - crossover_keys
    assert retired_keys == {(5120, 32, 3, 2, 1024)}
    # Relative to un-split full-capacity tuning (4 obligations), crossover live-token
    # representatives produce 19 distinct tuning obligations across this C1024 catalog.
    assert len(crossover_keys) == 19


@pytest.mark.parametrize(
    ("tokens", "num_experts", "top_k", "ep_hetero_recv_tokens", "expected_live"),
    [
        (64, 96, 6, 12288, 256),
        (96, 96, 6, 12288, 256),
        (128, 96, 6, 12288, 1024),
        (80, 32, 3, 5120, 256),
        (320, 32, 3, 5120, 1280),
        (1280, 32, 3, 5120, None),
    ],
)
def test_prepared_layer_dp_ep_wires_crossover_benchmark_live_tokens(
    monkeypatch, tokens, num_experts, top_k, ep_hetero_recv_tokens, expected_live,
):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    scratch = decoder.Scratch.allocate(tokens, 1, 1, "meta", experts=num_experts, top_k=top_k)
    captured = {}

    class _Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    class _FakeEpA2A:
        def __init__(self, ep_runtime, *, max_local_tokens, hidden_size, topk, max_ep_tokens=None, **kwargs):
            self.world_size = 4
            self.max_local_tokens = max_local_tokens
            self.max_ep_tokens = max_ep_tokens if max_ep_tokens is not None else 4 * max_local_tokens
            self.uses_prequantized_scales = False
            self.ep_values = torch.empty((self.max_ep_tokens, hidden_size), dtype=torch.bfloat16, device="meta")
            self.ep_scales = None
            self.ep_topk_ids = torch.empty((self.max_ep_tokens, topk), dtype=torch.int32, device="meta")
            self.ep_topk_weights = torch.empty((self.max_ep_tokens, topk), dtype=torch.float32, device="meta")

    def _capture_experts(*args, **kwargs):
        captured["benchmark_live_tokens"] = kwargs.get("benchmark_live_tokens")
        return _Component()

    for attr in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, attr, lambda *a, **kw: _Component())
    monkeypatch.setattr(decoder, "PreparedEpAllToAll", _FakeEpA2A)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _capture_experts)
    monkeypatch.setattr(decoder, "ep_runtime_max_local_tokens", lambda rt: 4096)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=SimpleNamespace(num_experts=num_experts),
            shared=None,
        ),
    )
    decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        SimpleNamespace(token_ids=torch.empty(tokens, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4, rank=0),
        mode="verify" if num_experts == 96 else "draft",
        runtime=None,
        coordinator=None,
        session=object(),
        name="layer3",
        workspace=SimpleNamespace(overlap=False),
        carry=False,
        defer_post=True,
        dp_ep=True,
        ep_runtime=object(),
        ep_hetero_recv_tokens=ep_hetero_recv_tokens,
    )
    assert captured["benchmark_live_tokens"] == expected_live
