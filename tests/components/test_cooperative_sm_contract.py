# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for cooperative SM reservation contracts across MoE builders and collectives."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components import collectives, moe, moe_sm103
from hyperflare_recipes.recipes.glm53.weight_gather import AttentionWeightGatherer


def test_prepared_routed_experts_inherits_arena_floor_and_fails_closed_on_collective_overlap(monkeypatch):
    seen_capacities = []
    plans = []

    def fake_plan_execution(*, experts, capacity, **kwargs):
        seen_capacities.append(capacity)
        plan = SimpleNamespace(
            capacity=capacity,
            request=lambda **kw: SimpleNamespace(**kw),
            scratch_specs=lambda: (),
        )
        plans.append(plan)
        return plan

    monkeypatch.setattr(moe.fused_moe, "plan_execution", fake_plan_execution)
    monkeypatch.setattr(moe, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)

    experts = SimpleNamespace(
        num_experts=8,
        has_csf_blocks=False,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        _impl=SimpleNamespace(w1_fp4=None, w2_fp4=None),
    )
    source = torch.empty((4, 16), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    output = torch.empty((4, 16), dtype=torch.bfloat16)

    # Active arena floor propagates when reserve_sms=0 is passed.
    arena = ScratchArena("cpu", min_reserve_sms=4)
    owner = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=SimpleNamespace(), name="moe0", workspace=arena,
    )
    assert seen_capacities[-1].reserve_sms == 4
    # A subsequent parallel collective needing 4 SMs succeeds; needing 8 SMs fails closed.
    arena.register_parallel(SimpleNamespace(name="collective"), owner.plan, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 8 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="roce"), owner.plan, reserve_sms=8)

    # Zero-floor arena registers reserve_sms=0; overlapping a concurrent collective fails closed.
    arena_zero = ScratchArena("cpu")
    owner_zero = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=SimpleNamespace(), name="moe1", workspace=arena_zero,
    )
    assert seen_capacities[-1].reserve_sms == 0
    with pytest.raises(ValueError, match="registered with reserve_sms=0"):
        arena_zero.register_parallel(SimpleNamespace(name="pcie_ar"), owner_zero.plan, reserve_sms=2)


def test_sm103_routed_experts_contract_forwards_reserve_sms_and_enforces_limits(monkeypatch):
    assert moe_sm103.TRTLLM_CONTRACT.semantic_version == 5
    assert "integrated_routing" in moe_sm103.TRTLLM_CONTRACT.query_fields
    assert "integrated_routing" not in moe_sm103.W4A16_CONTRACT.query_fields
    assert "reserve_sms" not in moe_sm103.TRTLLM_CONTRACT.query_fields
    assert moe_sm103.W4A16_CONTRACT.semantic_version == 4
    assert "reserve_sms" in moe_sm103.W4A16_CONTRACT.query_fields

    seen_queries = []

    def fake_native_plan(*, contract, query, device, scratch_bytes, materialize, compile_jobs):
        seen_queries.append((contract, query))
        return SimpleNamespace(
            contract=contract,
            query=query,
            request=lambda **kw: SimpleNamespace(**kw),
            memory_requirements=lambda: SimpleNamespace(scratch=()),
            scratch_specs=lambda: (),
            component_id=contract.component_id,
        )

    monkeypatch.setattr(moe_sm103, "native_plan", fake_native_plan)
    monkeypatch.setattr(moe_sm103, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe_sm103, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe_sm103, "record_numeric_tensor", lambda tensor: None)

    w13 = torch.empty((4, 128, 32), dtype=torch.uint8)
    w2 = torch.empty((4, 64, 32), dtype=torch.uint8)
    dummy = torch.empty((4,), dtype=torch.float32)
    cute_experts = moe_sm103.CuteW4A16Experts(
        w13=w13, w13_scale=dummy, w13_alpha=dummy,
        w2=w2, w2_scale=dummy, w2_alpha=dummy,
        scale_storage=(dummy, dummy),
    )

    for bad in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            moe_sm103.plan_routed_experts(cute_experts, tokens=2, top_k=2, reserve_sms=bad)

    arena = ScratchArena("cpu", min_reserve_sms=6)
    source = torch.empty((2, 64), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    output = torch.empty((2, 64), dtype=torch.bfloat16)

    sm103_owner = moe_sm103.Sm103RoutedExperts(
        source, cute_experts, ids, weights, output,
        session=SimpleNamespace(), name="sm103_moe", workspace=arena,
    )
    assert seen_queries[-1][0] is moe_sm103.W4A16_CONTRACT
    assert isinstance(seen_queries[-1][1], moe_sm103.W4A16RoutedExpertsQuery)
    assert seen_queries[-1][1].reserve_sms == 6
    with pytest.raises(ValueError, match="requires at least 8 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="roce"), sm103_owner.plan, reserve_sms=8)

    # _CuteW4A16State.run forwards query.reserve_sms into launch_w4a16_moe.
    launch_calls = []
    state = moe_sm103._CuteW4A16State.__new__(moe_sm103._CuteW4A16State)
    state.experts = cute_experts
    state.query = moe_sm103.W4A16RoutedExpertsQuery("cute_w4a16", 2, 4, 64, 64, 2, reserve_sms=6)
    state.tactic = (((128, 128, 128), (1, 1), 1),)
    state.sort_names = ()
    state.launch = lambda *args, **kwargs: launch_calls.append(kwargs)
    state.run(source, ids, weights, output, torch.empty(0, dtype=torch.uint8))
    assert launch_calls[-1]["reserve_sms"] == 6

    # TrtllmNvfp4Experts does not split TRTLLM_CONTRACT cache keys on reserve_sms and does not
    # register a cooperative SM budget on ScratchArena (its routing cluster and GEMMs are non-cooperative).
    trtllm_experts = moe_sm103.TrtllmNvfp4Experts(
        w13=w13, w13_scale=dummy, w2=w2, w2_scale=dummy,
        input_global_scale=dummy[:1], output1_scale=dummy, output1_gate_scale=dummy,
        output2_scale=dummy, gate_alpha=dummy,
    )
    for bad in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            moe_sm103.plan_routed_experts(trtllm_experts, tokens=2, top_k=2, reserve_sms=bad)
    monkeypatch.setattr(moe_sm103, "_trtllm", lambda: pytest.fail("declaration loaded the native MoE module"))
    plan_zero = moe_sm103.plan_routed_experts(trtllm_experts, tokens=2, top_k=2, reserve_sms=0)
    plan_eight = moe_sm103.plan_routed_experts(trtllm_experts, tokens=2, top_k=2, reserve_sms=8)
    assert type(plan_zero.query) is moe_sm103.TrtllmRoutedExpertsQuery
    assert plan_zero.query == plan_eight.query
    assert not plan_zero.query.integrated_routing

    per_expert = replace(trtllm_experts, input_global_scale=dummy)
    at_limit = moe_sm103.plan_routed_experts(per_expert, tokens=512, top_k=2)
    over_limit = moe_sm103.plan_routed_experts(per_expert, tokens=513, top_k=2)
    assert not at_limit.query.integrated_routing
    assert over_limit.query.integrated_routing
    wide = replace(trtllm_experts, w13=w13[:1].expand(513, -1, -1))
    assert moe_sm103.plan_routed_experts(wide, tokens=1, top_k=2).query.integrated_routing
    trtllm_arena = ScratchArena("cpu")
    trtllm_owner = moe_sm103.Sm103RoutedExperts(
        source, trtllm_experts, ids, weights, output,
        session=SimpleNamespace(), name="sm103_trtllm_moe", workspace=trtllm_arena, reserve_sms=0,
    )
    assert trtllm_owner.plan.contract is moe_sm103.TRTLLM_CONTRACT
    trtllm_arena.register_parallel(SimpleNamespace(name="roce"), trtllm_owner.plan, reserve_sms=12)
    assert trtllm_arena.reserve_sms_floor == 12


def test_collective_reserve_sms_and_concurrent_all_reduce_enforce_arena_floor(monkeypatch):
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "is_roce", False))
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=False)) == 2
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=True, pipe_blocks=6)) == 6
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=True)) == 4

    monkeypatch.setattr(collectives, "register_finalizer", lambda session, cb, **kwargs: None)
    arena = ScratchArena("cpu")
    # Avoid CUDA stream creation on CPU test host.
    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=1)))

    reduce_op = SimpleNamespace(
        single=False,
        runtime=SimpleNamespace(is_roce=False),
        plan=SimpleNamespace(name="ar_plan"),
    )
    coop_zero = SimpleNamespace(name="coop_zero")
    arena.register_cooperative_plan(coop_zero, reserve_sms=0)
    with pytest.raises(ValueError, match="requires at least 2 reserved SMs"):
        collectives.ConcurrentAllReduce(
            reduce_op,
            send_buffer=torch.empty(4),
            parallel_plans=(coop_zero,),
            workspace=arena,
            session=SimpleNamespace(),
        )

    coop_ok = SimpleNamespace(name="coop_ok")
    arena.register_cooperative_plan(coop_ok, reserve_sms=2)
    collectives.ConcurrentAllReduce(
        reduce_op,
        send_buffer=torch.empty(4),
        parallel_plans=(coop_ok,),
        workspace=arena,
        session=SimpleNamespace(),
    )
    assert arena.reserve_sms_floor == 2


def test_glm53_weight_gatherer_register_parallel_enforces_reserve_sms(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import weight_gather

    monkeypatch.setattr(weight_gather, "_roce_reserve_sms", lambda rt: rt.pipe_blocks)
    gatherer = AttentionWeightGatherer.__new__(AttentionWeightGatherer)
    gatherer.pipelined = False
    gatherer.async_roce = True
    gatherer.is_roce = True
    gatherer.runtime = SimpleNamespace(pipe_blocks=6)
    gatherer._gathers = (SimpleNamespace(single=False, plan=SimpleNamespace(name="wg_plan")),)

    arena = ScratchArena("cpu")
    undersized = SimpleNamespace(name="moe_plan")
    arena.register_cooperative_plan(undersized, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        gatherer.register_parallel(arena, (undersized,))

    sized = SimpleNamespace(name="moe_plan_ok")
    arena.register_cooperative_plan(sized, reserve_sms=6)
    gatherer.register_parallel(arena, (sized,))
    assert arena.reserve_sms_floor == 6


@pytest.mark.parametrize(
    ("pipelined", "split_moe", "is_offloaded", "is_roce", "pipe_blocks", "expected_reserve"),
    [
        (False, False, False, False, 4, 0),
        (False, False, True, False, 4, 4),
        (True, False, False, False, 4, 2),
        (True, True, False, False, 4, 4),
        (True, False, False, True, 6, 6),
        (True, True, False, True, 6, 6),
    ],
)
def test_kimi3_pipelined_latent_moe_reserves_sms_without_split_moe(
    monkeypatch, pipelined, split_moe, is_offloaded, is_roce, pipe_blocks, expected_reserve,
):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3 import decoder as kimi_decoder

    captured = {}

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.output = torch.empty((2, 8), dtype=torch.bfloat16)
            self.plan = SimpleNamespace(name="stub_plan")
            self.parts = [SimpleNamespace(plan=self.plan)]
            self.bounds = (0, 2)

        def functional(self, **kwargs):
            return self

        def enable_concurrent(self, **kwargs):
            return self

        @staticmethod
        def fits(*args, **kwargs):
            return True

    class _StubMLP(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.gate_up = _StubOp()
            self.down = _StubOp()

    class _StubExperts(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["reserve_sms"] = kwargs.get("reserve_sms")

    monkeypatch.setattr(kimi_decoder, "prepare_projection", lambda *a, **kw: _StubOp())
    monkeypatch.setattr(kimi_decoder, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedChunkedAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedChunkedAllGather", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedColumnPairGather", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedRowToColAllToAll", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedRouter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedMLP", _StubMLP)
    monkeypatch.setattr(kimi_decoder, "PreparedRoutedExperts", _StubExperts)
    monkeypatch.setattr(kimi_decoder, "ConcurrentReduceScatter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "ConcurrentAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "ConcurrentChunkedAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedReduceScatter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "_runtime_accepts_chunk", lambda *a, **kw: True)
    monkeypatch.setattr(kimi_decoder, "_collective_reserve_sms", lambda rt: pipe_blocks if is_roce else 2)

    shard = TensorParallelShard(rank=0, world_size=2)
    config = SimpleNamespace(
        text={
            "routed_expert_hidden_size": 8,
            "num_experts": 8,
            "num_experts_per_token": 2,
            "routed_scaling_factor": 1.0,
            "rms_norm_eps": 1e-6,
        }
    )
    weights = {
        "router": torch.empty((4, 16), dtype=torch.float32),
        "latent_down": object(),
        "latent_down_rows": object(),
        "latent_up": object(),
        "latent_norm": torch.ones((8,), dtype=torch.bfloat16),
        "correction": object(),
        "experts": SimpleNamespace(_is_offloaded_layer_scales=is_offloaded),
        "shared": object(),
    }
    source = torch.empty((4, 16), dtype=torch.bfloat16)
    storage = SimpleNamespace(hidden_columns=None, latent_begin=0, row_tuning=None)
    workspace = ScratchArena("cpu")
    runtime = SimpleNamespace(world_size=2, rank=0)
    kimi_decoder.PreparedLatentMoE(
        weights,
        source,
        config,
        shard,
        runtime=runtime,
        router_runtime=runtime,
        coordinator=None,
        session=SimpleNamespace(),
        name="kimi_moe",
        workspace=workspace,
        storage=storage,
        prefill_route_runtime=runtime if pipelined else None,
        chunk_rows=2 if pipelined else None,
        row_shard_prefill=split_moe,
        split_moe=split_moe,
    )
    assert captured["reserve_sms"] == expected_reserve


def test_qwen38_cross_layer_register_parallel_enforces_reserve_sms(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import (
        attention as attention_mod,
        decoder as decoder_mod,
        hyperconnection as hc_mod,
        moe as moe_mod,
        ple as ple_mod,
    )
    from ignition.components import sampling as sampling_mod
    from hyperflare_recipes.components import (
        collectives as collectives_mod,
        embedding as embedding_mod,
        gated_delta as gdn_mod,
        linear as linear_mod,
        vocabulary as vocab_mod,
    )

    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=1)))
    monkeypatch.setattr(collectives_mod, "_roce", lambda rt: getattr(rt, "is_roce", False))
    monkeypatch.setattr(decoder_mod, "_is_dma_runtime", lambda rt: getattr(rt, "is_dma", False))
    monkeypatch.setattr(collectives_mod, "row_shard_surfaces", lambda rt: getattr(rt, "is_dma", False))

    class _FakeRuntime:
        def __init__(self, *, is_roce=False, pipe_blocks=4):
            self.is_dma = True
            self.is_roce = is_roce
            self.pipe_blocks = pipe_blocks

        def should_allreduce(self, tensor):
            return True

        def should_reduce_scatter(self, tensor):
            return True

        def should_gather_shards(self, tensor):
            return True

    class _DummyOp:
        def __init__(self, *args, runtime=None, **kwargs):
            self.runtime = runtime
            self.plan = SimpleNamespace(name=kwargs.get("name", "op"))
            self.plans = {}
            self.writer = self.plan
            self.sharded = None
            self.single = False
            self.all_inputs_encoded = False
            self.accepts_input_encoded = False
            self.scratch = SimpleNamespace(output=torch.zeros((2048, 2560)))
            self.output = torch.zeros((2048, 2560))
            self.down = SimpleNamespace(plan=self.plan)
            self.gate = SimpleNamespace(plan=self.plan)
            self.projections = {}
            self.router_projection = SimpleNamespace(plan=SimpleNamespace(name="router"))
            self.routing = SimpleNamespace(plan=SimpleNamespace(name="routing"))
            self.experts = SimpleNamespace(plan=SimpleNamespace(name="experts"))
            self.shared = SimpleNamespace(
                up_projection=SimpleNamespace(plan=SimpleNamespace(name="up")),
                activation_plan=SimpleNamespace(name="act"),
                down_projection=SimpleNamespace(plan=SimpleNamespace(name="down")),
                gate_projection=SimpleNamespace(plan=SimpleNamespace(name="gate")),
            )
            self.reduce = self
            self.gather = self

        @staticmethod
        def fits(runtime, *args, **kwargs):
            return getattr(runtime, "is_dma", False)

        def prepare_combine_norm(self, *args, **kwargs):
            self.plans["combine_norm"] = SimpleNamespace(name=kwargs.get("name", "cn"))

    class _DummyConcurrent:
        def __init__(self, op, *args, **kwargs):
            # Intentionally skip same-layer register_parallel so only cross-layer registrations run.
            self.gather = op
            self.reduce = op

    def _run_case(*, prev_moe_reserve: int, is_roce: bool, pipe_blocks: int = 6):
        arena = ScratchArena("cpu")
        registered_moe = []

        class _TrackingMoe(_DummyOp):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                arena.register_cooperative_plan(self.experts.plan, reserve_sms=prev_moe_reserve)
                registered_moe.append(self.experts.plan)

        monkeypatch.setattr(embedding_mod, "PreparedEmbedding", _DummyOp)
        monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _DummyOp)
        monkeypatch.setattr(attention_mod, "PreparedAttention", _DummyOp)
        monkeypatch.setattr(gdn_mod, "PreparedGDN", _DummyOp)
        monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _TrackingMoe)
        monkeypatch.setattr(ple_mod, "PreparedPLE", _DummyOp)
        monkeypatch.setattr(collectives_mod, "PreparedAllReduce", _DummyOp)
        monkeypatch.setattr(collectives_mod, "PreparedGatherShards", _DummyOp)
        monkeypatch.setattr(collectives_mod, "PreparedChunkedGatherShards", _DummyOp)
        monkeypatch.setattr(collectives_mod, "PreparedReduceScatter", _DummyOp)
        monkeypatch.setattr(collectives_mod, "PreparedBroadcast", _DummyOp)
        monkeypatch.setattr(collectives_mod, "ConcurrentAllReduce", _DummyConcurrent)
        monkeypatch.setattr(collectives_mod, "ConcurrentGatherShards", _DummyConcurrent)
        monkeypatch.setattr(collectives_mod, "ConcurrentReduceScatter", _DummyConcurrent)
        monkeypatch.setattr(vocab_mod, "PreparedVocabularyProjection", _DummyOp)
        monkeypatch.setattr(linear_mod, "UnquantizedProjection", _DummyOp)
        monkeypatch.setattr(sampling_mod, "PreparedCompletion", lambda *a, **kw: SimpleNamespace(prepare=lambda: None))
        monkeypatch.setattr(
            sampling_mod,
            "PreparedSampling",
            lambda *a, **kw: SimpleNamespace(broadcast_tensors=(), prepare=lambda: None, attach_broadcast=lambda b: b),
        )
        fake_cuda = SimpleNamespace(type="cuda", index=0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
        for fn_name in ("zeros", "ones", "empty", "full", "arange", "tensor"):
            orig_fn = getattr(torch, fn_name)
            monkeypatch.setattr(
                torch,
                fn_name,
                lambda *a, _orig=orig_fn, device=None, **kw: _orig(
                    *a, device="cpu" if device is fake_cuda else device, **kw
                ),
            )

        def make_layer():
            ple = SimpleNamespace(key_proj=SimpleNamespace(weight=None), value_proj=SimpleNamespace(weight=None))
            return SimpleNamespace(
                attn_hyper_connection=SimpleNamespace(
                    input_mix_weight_down=SimpleNamespace(weight=torch.empty((320, 10240)))
                ),
                mlp_hyper_connection=object(),
                self_attn=object(),
                linear_attn=object(),
                ple=ple,
            )

        num_layers = 4
        language = SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=None),
            layers=[make_layer() for _ in range(num_layers)],
            hyper_connection_mixer=object(),
        )
        weights = SimpleNamespace(
            tree=SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=SimpleNamespace(weight=None)),
            layers=[SimpleNamespace(attention={}, moe=SimpleNamespace()) for _ in range(num_layers)],
            shard=SimpleNamespace(rank=0, world_size=2),
        )

        from dataclasses import dataclass

        @dataclass(frozen=True)
        class _DummyHCScratch:
            block_input: torch.Tensor

        class _CudaDeviceHidden:
            def __init__(self, backing):
                self._backing = backing
                self.device = fake_cuda
                self.shape = backing.shape
                self.dtype = backing.dtype

            def __getitem__(self, item):
                return self._backing[item]

        class _Scratch:
            def __init__(self, n, *, advertise_cuda=False):
                self.embedding = torch.zeros((n, 2560))
                self.residual = torch.zeros((n, 10240))
                hidden_t = torch.zeros((n, 2560))
                self.hidden = _CudaDeviceHidden(hidden_t) if advertise_cuda else hidden_t
                self.sample_hidden = torch.zeros((1, 2560))
                self.logits = torch.zeros((1, 16))
                self.local_logits = torch.zeros((1, 8))
                self.hyperconnection = _DummyHCScratch(block_input=torch.zeros((n, 2560)))
                self.gdn = object()
                self.qsa = object()
                self.ple = object()
                self.moe = object()

            def rows(self, n, seqs):
                return _Scratch(n)

        state = SimpleNamespace(
            tokens=4096,
            rows=1,
            mode="prefill",
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((4,), dtype=torch.int32),
                row_generations=torch.zeros((4,), dtype=torch.int64),
                live_rows=torch.zeros((1,), dtype=torch.int32),
                sample_enabled=torch.zeros((4,), dtype=torch.int32),
            ),
            requests=object(),
            ple=SimpleNamespace(token_ids=None),
            gdn=SimpleNamespace(num_tokens=None),
            qsa=SimpleNamespace(main_block_table=torch.full((1, 2), -1, dtype=torch.int32)),
            gdn_partitions=None,
            pool=SimpleNamespace(
                layout=SimpleNamespace(speculative_tokens=0),
                gdn={i: None for i in range(num_layers) if i % 4 != 3},
                ple_convolution=None,
            ),
            prepare_hidden=lambda *a, **kw: None,
            prepare_rope_delta=lambda *a, **kw: None,
            prepare_residual=lambda *a, **kw: None,
        )
        qsa_states = {i: None for i in range(3, num_layers, 4)}
        runtime = _FakeRuntime(is_roce=is_roce, pipe_blocks=pipe_blocks)
        dec = decoder_mod.PreparedDecoder(
            weights, _Scratch(4096, advertise_cuda=True), state, qsa_states, None, None, arena,
            None, None, None, session=None, name="prefill4096",
            runtime=runtime, qsa_shard_mode="row",
        )
        assert dec.row_shard_dma is True
        return arena

    # Cross-layer cr_ag_0.gather -> prev_moe fails closed when prev_moe is under-reserved.
    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        _run_case(prev_moe_reserve=4, is_roce=True, pipe_blocks=6)

    arena_ok = _run_case(prev_moe_reserve=6, is_roce=True, pipe_blocks=6)
    assert arena_ok.reserve_sms_floor == 6


def test_kimi3_cross_layer_register_parallel_enforces_reserve_sms(monkeypatch):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3 import decoder as kimi_decoder

    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=1)))
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "is_roce", False))
    monkeypatch.setattr(kimi_decoder, "row_shard_surfaces", lambda rt: True)
    monkeypatch.setattr(kimi_decoder, "_runtime_accepts_chunk", lambda *a, **kw: True)
    monkeypatch.setattr(kimi_decoder, "_route_max_rows", lambda *a, **kw: 512)
    monkeypatch.setattr(kimi_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(kimi_decoder.PreparedRowToColAllToAll, "fits", staticmethod(lambda *a, **kw: True))

    class _StubOp:
        def __init__(self, *args, runtime=None, **kwargs):
            self.runtime = runtime
            self.plan = SimpleNamespace(name=kwargs.get("name", "op"))
            self.output = torch.empty((16, 8), dtype=torch.bfloat16)
            self.prefill_route_gather = None
            self.concurrent_expert_rs = None
            self.concurrent_expert_reduce = None
            self.pipelined = True
            self.fused_reduce = None
            self.reduce = self
            self.gather = self

        def functional(self, **kwargs):
            return self

        def input_plans(self):
            return (self.plan,)

        def output_plans(self):
            return (self.plan,)

        @staticmethod
        def fits(*args, **kwargs):
            return True

    class _DummyConcurrent:
        def __init__(self, op, *args, **kwargs):
            # Intentionally skip same-layer register_parallel so only cross-layer registrations run.
            self.reduce = op
            self.gather = op

        def functional(self, **kwargs):
            return self

    def _run_case(*, prev_moe_reserve: int, pipe_blocks: int):
        arena = ScratchArena("cpu")

        class _TrackingLatentMoE(_StubOp):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.moe_plan = SimpleNamespace(name="kimi_moe_coop")
                self.all_plans = (self.moe_plan,)
                arena.register_cooperative_plan(self.moe_plan, reserve_sms=prev_moe_reserve)

        monkeypatch.setattr(kimi_decoder, "PreparedShardedEmbedding", _StubOp)
        monkeypatch.setattr(kimi_decoder, "PreparedKDA", _StubOp)
        monkeypatch.setattr(kimi_decoder, "PreparedMLA", _StubOp)
        monkeypatch.setattr(kimi_decoder, "PreparedLatentMoE", _TrackingLatentMoE)
        monkeypatch.setattr(kimi_decoder, "PreparedReduceScatter", _StubOp)
        monkeypatch.setattr(kimi_decoder, "PreparedGatherShards", _StubOp)
        monkeypatch.setattr(kimi_decoder, "ConcurrentReduceScatter", _DummyConcurrent)
        monkeypatch.setattr(kimi_decoder, "ConcurrentGatherShards", _DummyConcurrent)
        monkeypatch.setattr(kimi_decoder, "PreparedVocabularyProjection", _StubOp)

        runtime = SimpleNamespace(world_size=2, rank=0, is_roce=True, pipe_blocks=pipe_blocks)
        config = SimpleNamespace(
            layers=("kda", "kda"),
            mla_norm_eps=1e-6,
            text={
                "hidden_size": 8,
                "routed_expert_hidden_size": 8,
                "vocab_size": 32,
                "attn_res_block_size": 1,
                "rms_norm_eps": 1e-6,
            },
        )
        weights = SimpleNamespace(
            config=config,
            shard=TensorParallelShard(rank=0, world_size=2),
            embedding=torch.empty((16, 4), dtype=torch.bfloat16),
            layers=[
                {"attention": {}, "experts": object()},
                {"attention": {}, "experts": object()},
            ],
            head=object(),
            draft=None,
            final_norm=torch.ones((8,), dtype=torch.bfloat16),
        )
        scratch = SimpleNamespace(
            activations=torch.empty((1024, 8), dtype=torch.bfloat16),
            hidden=torch.empty((1024, 8), dtype=torch.bfloat16),
            logits=torch.empty((1, 32), dtype=torch.float32),
            local_logits=torch.empty((1, 16), dtype=torch.float32),
        )
        pool = SimpleNamespace(attention=lambda i: object(), recurrent=lambda i: object())
        metadata = SimpleNamespace(
            starts=torch.zeros((1,), dtype=torch.int64),
            token_ids=torch.zeros((1024,), dtype=torch.int64),
            sample_indices=torch.zeros((1,), dtype=torch.int64),
            live_counts=torch.tensor([1024], dtype=torch.int32),
            kda=SimpleNamespace(),
            mla=SimpleNamespace(),
        )
        buffers = SimpleNamespace(hidden_columns=None, latent_begin=0, row_tuning=None)
        dec = kimi_decoder.PreparedDecoder(
            weights, scratch, metadata, pool,
            mode="prefill", runtime=runtime, vocabulary_runtime=runtime,
            embedding_runtime=runtime, router_runtime=runtime, vision_state=None,
            prefill_route_runtime=runtime, prefill_runtime=runtime,
            coordinator=None, session=SimpleNamespace(), name="kimi_prefill",
            workspace=arena, buffers=buffers, sample=False, row_shard_prefill=True,
        )
        assert dec.row_shard_prefill is True
        return arena

    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        _run_case(prev_moe_reserve=4, pipe_blocks=6)

    arena_ok = _run_case(prev_moe_reserve=6, pipe_blocks=6)
    assert arena_ok.reserve_sms_floor == 6


def test_sm121_pc_combine_down_config_bounds_active_sms_and_arch_isolation(monkeypatch):
    import hyperflare_recipes.components.hyperconnection_combine as hc_comb

    cuda0 = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    for sms in (4, 32, 40, 44, 48):
        monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev, s=sms: s)
        for tokens in (1024, 4096, 8192, 16384):
            cfg_320 = hc_comb._sm121_pc_combine_down_config(tokens, 2560, 320, cuda0)
            cfg_256 = hc_comb._sm121_pc_combine_down_config(tokens, 2048, 256, cuda0)
            assert cfg_320 == (3, 16, 3, 36, sms)
            assert cfg_256 == (1, 4, 2, 48, sms)

    # Minimum SM floor is 1 + n_split (4 for R=320, 3 for R=256).
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 3)
    assert hc_comb._sm121_pc_combine_down_config(4096, 2560, 320, cuda0) is None
    assert hc_comb._sm121_pc_combine_down_config(4096, 2048, 256, cuda0) == (1, 4, 2, 48, 3)

    for bad_tokens in (256, 512, 1023, 16385, 32768):
        assert hc_comb._sm121_pc_combine_down_config(bad_tokens, 2560, 320, cuda0) is None
        assert hc_comb._sm121_pc_combine_down_config(bad_tokens, 2048, 256, cuda0) is None
    for bad_pair in ((2560, 256), (2048, 320), (3072, 384), (4096, 512)):
        assert hc_comb._sm121_pc_combine_down_config(4096, bad_pair[0], bad_pair[1], cuda0) is None

    # Active SM count < 1 + n_split must fall back cleanly.
    assert hc_comb._sm121_pc_combine_down_config(4096, 2560, 320, torch.device("cpu")) is None
    for low_sms in (0, 1, 2):
        monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev, s=low_sms: s)
        assert hc_comb._sm121_pc_combine_down_config(4096, 2560, 320, cuda0) is None
        assert hc_comb._sm121_pc_combine_down_config(4096, 2048, 256, cuda0) is None

    # SM120 and SM103 must never select the SM121 producer-consumer path.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 128)
    for cap in ((12, 0), (10, 3)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert hc_comb._sm121_pc_combine_down_config(4096, 2560, 320, cuda0) is None
        assert hc_comb._sm121_pc_combine_down_config(4096, 2048, 256, cuda0) is None

    # Both no-norm kernels keep scalar/strided pointers unspecialized while preserving
    # 16-byte vector-load specialization on the contiguous 2D [ROWS, H] PROJ_SHARED matrix.
    expected_unspecialized = {"SHARED_GATE", "INJ", "ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"}
    for kernel in (
        hc_comb._combine_norm_down_tiled_split4_no_norm.fn,
        hc_comb._combine_norm_down_pc_splitn_no_norm.fn,
    ):
        dns = set(kernel.do_not_specialize)
        assert expected_unspecialized.issubset(dns)
        assert "PROJ_SHARED" not in dns


def test_warmup_tiled_combine_down_falls_back_on_insufficient_cooperative_occupancy(monkeypatch):
    import hyperflare_recipes.components.hyperconnection_combine as hc_comb

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")

        def stride(self, dim):
            s = 1
            for d in self.shape[dim + 1 :]:
                s *= d
            return s

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(hc_comb.torch, "empty", lambda shape, **kw: _FakeCudaTensor(shape, kw.get("dtype", torch.bfloat16)))
    monkeypatch.setattr(hc_comb.torch, "zeros", lambda shape, **kw: _FakeCudaTensor(shape, kw.get("dtype", torch.int32)))

    tokens, hidden, lowrank = 4096, 2560, 320
    state = _FakeCudaTensor((tokens, 4 * hidden))
    block = _FakeCudaTensor((tokens, hidden))
    inj = _FakeCudaTensor((tokens, 4))
    gain = _FakeCudaTensor((4 * hidden,), torch.float32)
    down_w = _FakeCudaTensor((lowrank + 4, 4 * hidden))
    comb = _FakeCudaTensor((tokens, 4 * hidden))
    bot = _FakeCudaTensor((tokens, lowrank))

    warmed = []
    handles_inited = []

    def fake_warmup(fn, args, grid, **opts):
        warmed.append((fn, grid, dict(opts)))
        return SimpleNamespace(fn=fn, _init_handles=lambda f=fn: handles_inited.append(f))

    monkeypatch.setattr(hc_comb, "warmup_triton", fake_warmup)

    # Case 1: active_sms == 40, but compiled occupancy reports 0 blocks/SM -> fallback to lockstep.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 40)
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 0)
    warmed.clear()
    handles_inited.clear()
    spec_fallback = hc_comb.warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb, bot, eps=1e-6, has_next_injection=True
    )
    assert "PROD_NUM" not in spec_fallback[1]
    assert "launch_cooperative_grid" not in spec_fallback[1]
    assert spec_fallback[0] == ((tokens // 32) * 4, 1, 1)
    assert spec_fallback[3]["BM"] == 8
    assert [w[0] for w in warmed] == [
        hc_comb._combine_norm_down_pc_splitn_no_norm.fn,
        hc_comb._combine_norm_down_tiled_split4_no_norm.fn,
        hc_comb._reduce_down_partial_silu.fn,
    ]
    assert handles_inited == [hc_comb._combine_norm_down_tiled_split4_no_norm.fn]

    # Case 2: active_sms == 40 and compiled occupancy reports 2 blocks/SM -> select cooperative PC
    # with 80 CTAs, while also prewarming and loading handles for the lockstep fallback specialization.
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 2)
    warmed.clear()
    handles_inited.clear()
    spec_pc = hc_comb.warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb, bot, eps=1e-6, has_next_injection=True
    )
    assert spec_pc[0] == (80, 1, 1)
    assert spec_pc[1]["PROD_NUM"] == 3
    assert spec_pc[1]["PROD_DEN"] == 16
    assert spec_pc[1]["N_SPLIT"] == 3
    assert spec_pc[1]["WINDOW"] == 36
    assert spec_pc[1]["launch_cooperative_grid"] is True
    assert spec_pc[3]["BM"] == 1
    assert [w[0] for w in warmed] == [
        hc_comb._combine_norm_down_pc_splitn_no_norm.fn,
        hc_comb._combine_norm_down_tiled_split4_no_norm.fn,
        hc_comb._reduce_down_partial_silu_row1.fn,
    ]
    assert warmed[1][1] == ((tokens // 32) * 4, 1, 1)
    assert "PROD_NUM" not in warmed[1][2]
    assert "launch_cooperative_grid" not in warmed[1][2]
    assert handles_inited == [hc_comb._combine_norm_down_tiled_split4_no_norm.fn]

    # Case 3: active_sms == 40 and compiled occupancy reports 1 block/SM (40 >= 4) -> still selects PC at 40 CTAs.
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 1)
    warmed.clear()
    spec_1bps = hc_comb.warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb, bot, eps=1e-6, has_next_injection=True
    )
    assert spec_1bps[0] == (40, 1, 1)
    assert spec_1bps[1]["PROD_NUM"] == 3
    assert spec_1bps[3]["BM"] == 1

    # Case 4: active_sms == 3 (< 1 + n_split == 4) -> skips PC compilation entirely and uses lockstep.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 3)
    warmed.clear()
    spec_gc = hc_comb.warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb, bot, eps=1e-6, has_next_injection=True
    )
    assert "PROD_NUM" not in spec_gc[1]
    assert spec_gc[3]["BM"] == 8
    assert [w[0] for w in warmed] == [
        hc_comb._combine_norm_down_tiled_split4_no_norm.fn,
        hc_comb._reduce_down_partial_silu.fn,
    ]


def test_pc_combine_down_out_of_resources_and_prelaunch_fallback(monkeypatch):
    import hyperflare_recipes.components.hyperconnection_combine as hc_comb

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")

        def stride(self, dim):
            s = 1
            for d in self.shape[dim + 1 :]:
                s *= d
            return s

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(hc_comb.torch, "empty", lambda shape, **kw: _FakeCudaTensor(shape, kw.get("dtype", torch.bfloat16)))
    monkeypatch.setattr(hc_comb.torch, "zeros", lambda shape, **kw: _FakeCudaTensor(shape, kw.get("dtype", torch.int32)))
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 48)

    tokens, hidden, lowrank = 4096, 2560, 320
    state = _FakeCudaTensor((tokens, 4 * hidden))
    block = _FakeCudaTensor((tokens, hidden))
    inj = _FakeCudaTensor((tokens, 4))
    gain = _FakeCudaTensor((4 * hidden,), torch.float32)
    down_w = _FakeCudaTensor((lowrank + 4, 4 * hidden))
    comb = _FakeCudaTensor((tokens, 4 * hidden))
    bot = _FakeCudaTensor((tokens, lowrank))

    # 1. _pc_compiled_blocks_per_sm catches OutOfResources / RuntimeError and returns 0.
    class _FailingCompiled:
        def _init_handles(self):
            raise hc_comb._TritonOutOfResources(100, 50, "shared memory")

    assert hc_comb._pc_compiled_blocks_per_sm(_FailingCompiled()) == 0

    # 2. warmup_tiled_combine_down_no_norm falls back cleanly when PC warmup raises OutOfResources.
    warmed = []

    def fake_warmup_oor(fn, args, grid, **opts):
        warmed.append(fn)
        if fn is hc_comb._combine_norm_down_pc_splitn_no_norm.fn:
            raise hc_comb._TritonOutOfResources(100, 50, "shared memory")
        return SimpleNamespace(fn=fn)

    monkeypatch.setattr(hc_comb, "warmup_triton", fake_warmup_oor)
    spec_oor = hc_comb.warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb, bot, eps=1e-6, has_next_injection=True
    )
    assert "PROD_NUM" not in spec_oor[1]
    assert spec_oor[3]["BM"] == 8
    assert warmed == [
        hc_comb._combine_norm_down_pc_splitn_no_norm.fn,
        hc_comb._combine_norm_down_tiled_split4_no_norm.fn,
        hc_comb._reduce_down_partial_silu.fn,
    ]

    # 3. Prelaunch check inside _hc_combine_down_pc_splitn sizes grid.x from active_sms * blocks_per_sm
    #    and falls back to lockstep only when active_sms < 1 + n_split or blocks_per_sm == 0.
    inv_rms = _FakeCudaTensor((tokens, 4), torch.float32)
    partial = _FakeCudaTensor((tokens, 4, lowrank + 4), torch.float32)
    flags = _FakeCudaTensor((36,), torch.int32)
    fallback_calls = []

    class _FakeLockstep:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                fallback_calls.append((grid, kwargs))
            return _launch

    monkeypatch.setattr(hc_comb, "_combine_norm_down_tiled_split4_no_norm", _FakeLockstep())
    pc_launches = []

    class _FakeCompiledPC:
        def __getitem__(self, grid):
            def _launch(*args):
                pc_launches.append(grid)
            return _launch

    recorded_captures = []
    monkeypatch.setattr(hc_comb, "warmup_triton", lambda *a, **kw: _FakeCompiledPC())
    monkeypatch.setattr(
        hc_comb,
        "_record_pc_cooperative_capture",
        lambda compiled, total_ctas, *, n_split, blocks_per_sm=None: recorded_captures.append(
            (total_ctas, n_split, blocks_per_sm)
        ),
    )

    call_args = (
        state, block, block, inj, inj, gain, down_w, comb, inv_rms, partial, flags,
        tokens, 4, 4, 1e-6, hidden, 4, lowrank + 4, lowrank + 4, 128, False, 32, 64, 128, False,
        3, 16, 3, 36,
    )

    # 3a. Active SM count drops below 1 + n_split (3 < 4) -> lockstep fallback, no PC launch.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 3)
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 2)
    hc_comb._hc_combine_down_pc_splitn._init_fn(*call_args)
    assert len(pc_launches) == 0
    assert len(fallback_calls) == 1
    assert fallback_calls[-1][0] == ((tokens // 32) * 4,)

    # 3b. Active SM count is 40 but compiled occupancy reports 0 blocks/SM -> lockstep fallback.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 40)
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 0)
    hc_comb._hc_combine_down_pc_splitn._init_fn(*call_args)
    assert len(pc_launches) == 0
    assert len(fallback_calls) == 2

    # 3c. Active SM count of 40, 44, and 48 with 2 blocks/SM launches 80, 88, and 96 CTAs.
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _c: 2)
    for sms in (40, 44, 48):
        monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev, s=sms: s)
        hc_comb._hc_combine_down_pc_splitn._init_fn(*call_args)
    assert pc_launches == [(80, 1, 1), (88, 1, 1), (96, 1, 1)]
    assert recorded_captures == [(80, 3, 2), (88, 3, 2), (96, 3, 2)]
    assert len(fallback_calls) == 2

    # 4. Verify _record_pc_cooperative_capture records clamp_largest_axis + min_compute_sms = 1 + n_split
    #    when policy tracking is active, and falls back to grid-derived ceil(total_ctas / blocks_per_sm)
    #    when policy tracking is inactive or unavailable.
    monkeypatch.undo()
    from contextlib import contextmanager
    import threading

    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    track_policies = getattr(_static_triton, "track_capture_cooperative_policies", None)
    if track_policies is None:
        policy_local = threading.local()

        def _fallback_record_policy(function: int, policy: str) -> None:
            stack = getattr(policy_local, "stack", None)
            if stack:
                stack[-1][int(function)] = policy

        @contextmanager
        def _fallback_track_policies():
            entry: dict[int, str] = {}
            policy_local.stack = [entry]
            try:
                yield entry
            finally:
                policy_local.stack.pop()

        monkeypatch.setattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", policy_local, raising=False)
        monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", _fallback_record_policy, raising=False)
        track_policies = _fallback_track_policies

    for n_split, fn_handle in ((3, 0x1234), (2, 0x5678)):
        fake_compiled = SimpleNamespace(function=fn_handle, _init_handles=lambda: None)
        with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
            hc_comb._record_pc_cooperative_capture(fake_compiled, 96, n_split=n_split, blocks_per_sm=2)
        assert sm_tr["min_compute_sms"] == 1 + n_split
        assert pol_tr == {fn_handle: "clamp_largest_axis"}

    # Policy tracker inactive (no outer track_policies context) -> conservative grid-derived SM floor.
    fake_compiled = SimpleNamespace(function=0x9ABC, _init_handles=lambda: None)
    with track_capture_min_compute_sms() as sm_tr:
        hc_comb._record_pc_cooperative_capture(fake_compiled, 96, n_split=3, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 48

    # Policy recorder unavailable -> conservative grid-derived SM floor.
    monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", None, raising=False)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        hc_comb._record_pc_cooperative_capture(fake_compiled, 80, n_split=3, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 40
    assert pol_tr == {}


@pytest.mark.parametrize(
    ("stream_overlap", "world_size", "is_roce", "pipe_blocks", "expected_reserve"),
    [
        (False, 2, False, 4, 0),
        (True, 1, False, 4, 0),
        (True, 2, False, 4, 2),
        (True, 4, True, 6, 6),
    ],
)
def test_mistral5_overlapped_shortcut_moe_reserves_sms_and_registers_parallel(
    monkeypatch, stream_overlap, world_size, is_roce, pipe_blocks, expected_reserve,
):
    from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
    from hyperflare_recipes.recipes.mistral5 import moe as m5_moe

    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "is_roce", False))
    runtime = (
        SimpleNamespace(world_size=world_size, is_roce=is_roce, pipe_blocks=pipe_blocks)
        if world_size > 1
        else None
    )

    workspaces = m5_decoder.DecoderWorkspaces.create("cpu", stream_overlap=stream_overlap, runtime=runtime)
    if stream_overlap:
        assert workspaces.moe is not workspaces.main
        assert workspaces.moe.reserve_sms_floor == expected_reserve
    else:
        assert workspaces.moe is workspaces.main
        assert workspaces.moe.reserve_sms_floor == 0

    # Verify PreparedLatentMoE forwards reserve_sms into PreparedRoutedExperts and fails closed when undersized.
    seen_reserve: list[int] = []

    def fake_plan_execution(*, experts, capacity, **kwargs):
        seen_reserve.append(capacity.reserve_sms)
        return SimpleNamespace(
            capacity=capacity,
            request=lambda **kw: SimpleNamespace(**kw),
            scratch_specs=lambda: (),
        )

    monkeypatch.setattr(moe.fused_moe, "plan_execution", fake_plan_execution)
    monkeypatch.setattr(moe, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda tensor: None)
    seen_projections: list[dict[str, object]] = []

    def fake_prepare_projection(source, weight, output, *, session, name, workspace=None, activation_mode="quantized", **kwargs):
        seen_projections.append({"name": name, "workspace": workspace, "activation_mode": activation_mode})
        return SimpleNamespace(functional=lambda **f: None)

    monkeypatch.setattr(m5_moe, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_moe, "prepare_projection", fake_prepare_projection)
    monkeypatch.setattr(m5_moe, "PreparedRouter", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_moe, "PreparedTorchRMSNorm", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(
        m5_moe,
        "PreparedAllReduce",
        lambda *a, runtime=None, **kw: SimpleNamespace(
            single=runtime is None,
            runtime=runtime,
            plan=SimpleNamespace(name=kw.get("name", "ar")),
            functional=lambda **f: None,
        ),
    )

    moe_cfg = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=16,
        shared_intermediate_dim=32,
        routed_scale=1.0,
        renorm_strategy="NORMALIZED_SIGMOID",
        router_bias_space="score",
        expert_latent_rms_norm=True,
    )
    experts = SimpleNamespace(
        num_experts=8,
        has_csf_blocks=False,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        _impl=SimpleNamespace(w1_fp4=None, w2_fp4=None),
    )
    weights = SimpleNamespace(
        gate=torch.zeros((8, 32), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=torch.zeros((16, 32), dtype=torch.bfloat16),
        routed_expert_up_proj=torch.zeros((32, 16), dtype=torch.bfloat16),
        routed_expert_norm=torch.ones((16,), dtype=torch.bfloat16),
        experts=experts,
        shared_experts=SimpleNamespace(
            w1=torch.zeros((32 // world_size, 32), dtype=torch.bfloat16),
            w2=torch.zeros((32, 32 // world_size), dtype=torch.bfloat16),
        ),
    )
    scratch = m5_moe.LatentMoEScratch.allocate(4, 32, moe_cfg, "cpu", world_size=world_size)
    src = torch.zeros((4, 32), dtype=torch.bfloat16)
    layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch,
        session=SimpleNamespace(),
        name="m5.block3.moe",
        routed_workspace=workspaces.moe,
        shared_workspace=workspaces.main,
        reserve_sms=expected_reserve,
        runtime=runtime,
    )
    assert seen_reserve[-1] == expected_reserve
    assert {p["name"] for p in seen_projections} == {"m5.block3.moe.routed_down", "m5.block3.moe.routed_up"}
    for p in seen_projections:
        assert p["workspace"] is workspaces.moe
        assert p["activation_mode"] == "auto"
    if stream_overlap and world_size > 1:
        assert layer.shared_all_reduce is not None
        workspaces.moe.register_parallel(
            layer.shared_all_reduce.plan,
            layer.experts.plan,
            reserve_sms=expected_reserve,
        )
        with pytest.raises(ValueError, match="requires at least"):
            workspaces.moe.register_parallel(
                SimpleNamespace(name="larger_roce"),
                layer.experts.plan,
                reserve_sms=expected_reserve + 2,
            )


@pytest.mark.parametrize(
    ("stream_overlap", "mode", "device_type", "sm_count", "capability", "collective_sms", "expected"),
    [
        (False, "decode", "cuda", 188, None, 0, 0),
        (True, "prefill", "cuda", 188, None, 2, 2),
        (True, "decode", "cpu", 188, None, 0, 0),
        (True, "decode", "cuda", 188, None, 0, 47),
        (True, "decode", "cuda", 48, None, 0, 12),
        (True, "decode", "cuda", 48, (12, 0), 0, 12),
        (True, "decode", "cuda", 48, (12, 1), 0, 0),
        (True, "decode", "cuda", 48, (12, 1), 16, 16),
        (True, "decode", "cuda", 12, None, 0, 4),
        (True, "decode", "cuda", 48, None, 16, 16),
    ],
)
def test_mistral5_decoder_moe_reserve_sms_policy(
    monkeypatch, stream_overlap, mode, device_type, sm_count, capability, collective_sms, expected,
):
    from hyperflare_recipes.recipes.mistral5.decoder import _decoder_moe_reserve_sms

    props = (
        SimpleNamespace(multi_processor_count=sm_count)
        if capability is None
        else SimpleNamespace(multi_processor_count=sm_count, major=capability[0], minor=capability[1])
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: props,
    )
    device = torch.device(device_type, 0) if device_type == "cuda" else torch.device("cpu")
    got = _decoder_moe_reserve_sms(
        stream_overlap=stream_overlap,
        mode=mode,
        device=device,
        collective_sms=collective_sms,
    )
    assert got == expected
