# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and contract tests for borrowed Mistral 5 GDP benchmark state arenas."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import gc
import os
from threading import Event
from types import SimpleNamespace
import weakref

import pytest
import torch
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import FrozenMapping, MemoryRequirements, PreparationSession
from b12x.sequence._shared.tensors import require_paged_recurrent_state

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.fixtures.recurrent import (
    BenchmarkStateArena,
    _benchmark_state_key,
    benchmark_call as recurrent_benchmark_call,
    register_benchmark_state,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPRecords,
    GDPScratch,
    PreparedGDP,
    _gdp_benchmark_call,
    _prepare_gdp_binding,
    gdp_prefill_supports_fused_short_conv,
)
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool, PAGE_TOKENS
from hyperflare_recipes.recipes.mistral5.weights import GDPWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


def _tiny_mistral5_config() -> Mistral5Config:
    """Build a minimal 2-block (1 GDP + 1 Sparse MQA) Mistral 5 config with 128/64 GDP head dims."""
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 3,
            "head_dim": 128,
            "hidden_dim": 512,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 1024,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 512,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": 64,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )


def _make_vmm_like_pool(
    cfg: Mistral5Config,
    *,
    backed_slots: int,
    reserved_slots: int,
    pages: int = 4,
    device: torch.device | str = "cpu",
    world_size: int = 1,
    page_tokens: int = PAGE_TOKENS,
) -> Mistral5StatePool:
    """Create a Mistral5StatePool whose backing covers only ``backed_slots`` of ``reserved_slots`` rows."""
    shard = TensorParallelShard(0, world_size)
    full = Mistral5StatePool.for_model(
        cfg,
        slots=reserved_slots,
        pages=pages,
        device=device,
        shard=shard,
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
        page_tokens=page_tokens,
    )
    backing = full.reserved_backing[:backed_slots]
    memory_capacity = torch.tensor([backed_slots, pages], dtype=torch.int64, device=device)
    return replace(full, backing=backing, memory_capacity=memory_capacity)


def _make_gdp_args(
    recurrent_state: torch.Tensor,
    *,
    mode: str,
    tokens: int,
    seq_cap: int,
    max_width: int = 1,
    num_householder: int = 3,
    checkpoint_export: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Construct the operand dictionary passed to ``_gdp_benchmark_call`` / ``_prepare_gdp_binding``."""
    device = recurrent_state.device
    heads = int(recurrent_state.shape[1])
    value_dim = int(recurrent_state.shape[2])
    key_dim = int(recurrent_state.shape[3])
    args: dict[str, torch.Tensor | None] = {
        "q": torch.zeros((tokens, heads, key_dim), dtype=torch.bfloat16, device=device),
        "k": torch.zeros((tokens, heads, num_householder, key_dim), dtype=torch.bfloat16, device=device),
        "v": torch.zeros((tokens, heads, num_householder, value_dim), dtype=torch.bfloat16, device=device),
        "a": torch.zeros((tokens, heads), dtype=torch.float32, device=device),
        "b": torch.zeros((tokens, heads, num_householder), dtype=torch.float32, device=device),
        "A_log": torch.zeros((heads,), dtype=torch.float32, device=device),
        "dt_bias": torch.zeros((heads,), dtype=torch.float32, device=device),
        "recurrent_state": recurrent_state,
        "num_seqs": torch.zeros((1,), dtype=torch.int32, device=device),
        "num_tokens": torch.zeros((1,), dtype=torch.int32, device=device),
        "output": torch.zeros((tokens, heads, value_dim), dtype=torch.bfloat16, device=device),
    }
    if mode == "prefill":
        args["cu_seqlens"] = torch.zeros((seq_cap + 1,), dtype=torch.int32, device=device)
        args["initial_state_indices"] = torch.zeros((seq_cap,), dtype=torch.int64, device=device)
        args["final_state_indices"] = torch.zeros((seq_cap,), dtype=torch.int64, device=device)
        if checkpoint_export:
            args["checkpoint_state_indices"] = torch.zeros((seq_cap,), dtype=torch.int64, device=device)
            args["checkpoint_offsets"] = torch.zeros((seq_cap,), dtype=torch.int32, device=device)
    else:
        args["query_start_loc"] = torch.zeros((seq_cap + 1,), dtype=torch.int32, device=device)
        args["state_indices"] = torch.zeros((seq_cap,), dtype=torch.int64, device=device)
        if mode == "verify":
            records = GDPRecords.allocate(
                seq_cap,
                heads,
                max_width,
                device,
                num_householder=num_householder,
                key_head_dim=key_dim,
                value_head_dim=value_dim,
            )
            args["delta_cache"] = records.delta_cache
            args["k_cache"] = records.k_cache
            args["decay_cache"] = records.decay_cache
        else:
            args["final_state_indices"] = torch.zeros((seq_cap,), dtype=torch.int64, device=device)
    return args


def _fake_prepared_candidate(scratch_nbytes: int = 256, *, device: torch.device = torch.device("cpu")):
    spec = ScratchBufferSpec(name="gdp_scratch", shape=(scratch_nbytes,), dtype=torch.uint8, device=device)
    return SimpleNamespace(
        layout=SimpleNamespace(scratch_specs=lambda: (spec,)),
        bind=lambda **kwargs: SimpleNamespace(**kwargs),
        run=lambda binding, **opts: binding.output,
    )


def _patch_cpu_session_backend(monkeypatch: pytest.MonkeyPatch, *, on_trial=None, fail_on_prepare: bool = False):
    """Patch PreparationSession backend methods so RecordedPreparationSession runs deterministically on CPU."""
    from ignition.preparation import tuning as ignition_tuning

    monkeypatch.setattr(ignition_tuning, "_prepare_compiler_toolchain", lambda: None)
    monkeypatch.setattr(ignition_tuning, "declaration_key", lambda plan: id(plan))
    monkeypatch.setattr(ignition_tuning, "release_unused", lambda: None)
    monkeypatch.setattr(ignition_tuning, "tuning_limits", lambda ordinal, workers, **kw: (workers, 0))
    monkeypatch.setattr(ignition_tuning, "candidate_scratch_limit", lambda *args, **kw: 1 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "device", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def _init(self, *, device, namespace, **kwargs):
        self.autotune = kwargs["autotune"]
        self.prime = kwargs.get("prime", True)
        self.device = SimpleNamespace(ordinal=0)
        self.namespace = FrozenMapping(namespace)
        self._stop = Event()
        self.compile_workers = 0
        self.race_budget = kwargs.get("race_budget")
        self._scratch_limit = kwargs.get("scratch_limit")

    def _prepare(self, requests, *, autotune, **kwargs):
        if fail_on_prepare:
            for req in requests:
                if autotune and req.benchmark_call is not None:
                    trial = req.benchmark_call(req.plan)
                    if on_trial is not None:
                        on_trial(req, trial)
            raise RuntimeError("injected tuning failure")

        retained_trials = []
        for req in requests:
            if autotune and req.benchmark_call is not None:
                trial = req.benchmark_call(req.plan)
                retained_trials.append(trial)
                if on_trial is not None:
                    on_trial(req, trial)
            req.plan.selection = SimpleNamespace(source="tuned" if autotune else "default", config={"v_split": 32})

        def _close():
            retained_trials.clear()

        return SimpleNamespace(
            coverage={},
            cache_hits=0,
            benchmarked_candidates=len(retained_trials),
            restored_candidates=0,
            rejected_candidates=0,
            elapsed_seconds=0.01,
            parent_cute_compilations=0,
            parent_triton_compilations=0,
            close=_close,
        )

    def _envelope(self, requests):
        return MemoryRequirements.sequential(
            MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(name="workspace", shape=(256,), dtype=torch.uint8, device=torch.device("cpu")),
                ),
            )
            for _ in requests
        )

    monkeypatch.setattr(PreparationSession, "__init__", _init)
    monkeypatch.setattr(PreparationSession, "prepare", _prepare)
    monkeypatch.setattr(PreparationSession, "candidate_memory_envelope", _envelope)
    monkeypatch.setattr(PreparationSession, "is_cancelled", lambda self: False)
    monkeypatch.setattr(PreparationSession, "check_thread", lambda self: None)
    monkeypatch.setattr(PreparationSession, "configure_compile_workers", lambda self, count: None)
    monkeypatch.setattr(PreparationSession, "configure_scratch_limit", lambda self, limit: None)
    monkeypatch.setattr(PreparationSession, "synchronize", lambda self: None)
    monkeypatch.setattr(PreparationSession, "close", lambda self: None)


def _make_recorded_session(checkpoint: str = "test-mistral5-gdp-state") -> RecordedPreparationSession:
    return RecordedPreparationSession(
        device="cpu",
        checkpoint=checkpoint,
        workload_schema="test-mistral5-gdp-v1",
        numerical_policy="default",
        compile_workers=None,
        autotune_effort="default",
    )


@pytest.mark.parametrize("mode", ["prefill", "decode", "verify"])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_gdp_benchmark_borrows_registered_pool_with_exact_serving_strides_cpu(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    world_size: int,
) -> None:
    """Registered pool.reserved_backing is borrowed across TP1/TP2/TP4 + DCP with exact serving strides."""
    _patch_cpu_session_backend(monkeypatch)
    cfg = _tiny_mistral5_config()
    pool = _make_vmm_like_pool(
        cfg,
        backed_slots=6,
        reserved_slots=24,
        world_size=world_size,
        page_tokens=PAGE_TOKENS * world_size,
    )
    gdp_state = pool.gdp(0)
    assert _benchmark_state_key(pool.reserved_backing) == _benchmark_state_key(gdp_state.recurrent_state)
    assert _benchmark_state_key(pool.reserved_backing) == _benchmark_state_key(gdp_state.conv_state)

    seq_cap = 1 if mode == "prefill" else 4
    max_width = 4 if mode == "verify" else 1
    tokens = 32 if mode == "prefill" else seq_cap * max_width
    args = _make_gdp_args(
        gdp_state.recurrent_state,
        mode=mode,
        tokens=tokens,
        seq_cap=seq_cap,
        max_width=max_width,
    )

    session = _make_recorded_session(checkpoint=f"borrow-{mode}-tp{world_size}")
    register_benchmark_state(
        session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=pool.clear_for_preparation,
    )
    session._tune_status = "tuning"
    try:
        workspace = ScratchArena(torch.device("cpu"), overlap=False)
        workspace.reserve(512)
        calls = [
            _gdp_benchmark_call(
                _fake_prepared_candidate(size),
                args=args,
                session=session,
                name=f"{mode}.block0",
                mode=mode,
                max_width=max_width,
                workspace=workspace,
                run_options={"scale": 128**-0.5},
            )
            for size in (128, 256, 512)
        ]

        bench_args, arena, _, binding, _ = calls[0].owners
        bench_state = bench_args["recurrent_state"]
        assert isinstance(arena, BenchmarkStateArena)
        assert arena.borrowed_nbytes == pool.reserved_backing.nbytes
        assert arena.allocated_nbytes == 0
        assert bench_state.data_ptr() == pool.reserved_backing.data_ptr()
        assert bench_state.shape == gdp_state.recurrent_state.shape
        assert bench_state.shape[0] == 24
        assert bench_state.stride() == gdp_state.recurrent_state.stride()
        assert bench_state.stride(0) * bench_state.element_size() == pool.layout.row_bytes
        assert binding.recurrent_state is bench_state
        require_paged_recurrent_state(
            bench_state,
            shape=tuple(gdp_state.recurrent_state.shape),
            device=bench_state.device,
            dtype=torch.float32,
        )

        # Repeated candidate calls for the same request reuse the cached fixture and borrowed arena.
        assert all(call.owners[0] is bench_args for call in calls)
        assert all(call.owners[1] is arena for call in calls)

        # short_conv in the same session reuses the identical registered BenchmarkStateArena.
        conv_channels = int(gdp_state.conv_state.shape[1])
        conv_args = {
            "x": torch.zeros((tokens, conv_channels), dtype=torch.bfloat16),
            "conv_weight": torch.zeros((conv_channels, cfg.gdp.conv_kernel_size), dtype=torch.bfloat16),
            "query_start_loc": torch.zeros((seq_cap + 1,), dtype=torch.int32),
            "state_slot_ids": torch.full((seq_cap,), -1, dtype=torch.int64),
            "state_is_fresh": torch.zeros((seq_cap,), dtype=torch.bool),
            "num_accepted_tokens": torch.ones((seq_cap,), dtype=torch.int32),
            "num_seqs": torch.zeros((1,), dtype=torch.int32),
            "num_tokens": torch.zeros((1,), dtype=torch.int32),
            "conv_state": gdp_state.conv_state,
            "out": torch.zeros((tokens, conv_channels), dtype=torch.bfloat16),
        }
        conv_spec = ScratchBufferSpec(name="conv_scratch", shape=(128,), dtype=torch.uint8, device=torch.device("cpu"))
        conv_prepared = SimpleNamespace(bind=lambda **kw: SimpleNamespace(**kw), run=lambda bd: bd.out)
        conv_call = recurrent_benchmark_call(
            conv_prepared,
            arguments=conv_args,
            session=session,
            name=f"{mode}.block0.short_conv",
            mode="prefill" if mode == "prefill" else "decode",
            scratch_specs=lambda _: (conv_spec,),
            workspace=workspace,
            run_options={},
            binding_plan=SimpleNamespace(),
        )
        assert conv_call.owners[0].arena is arena
        assert conv_call.owners[0].args["conv_state"].data_ptr() == pool.reserved_backing.data_ptr()
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["prefill", "decode", "verify"])
def test_gdp_benchmark_zeroes_only_live_prefix_preserving_unbacked_rows_and_restores_pool_cpu(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Prefix-only zeroing never touches unbacked rows, drops arena before restore, and clears backed rows."""
    cfg = _tiny_mistral5_config()
    backed_slots = 6
    reserved_slots = 20
    pool = _make_vmm_like_pool(cfg, backed_slots=backed_slots, reserved_slots=reserved_slots)
    pool.reserved_backing.fill_(0x5A)
    for plane in pool.pages.values():
        plane.fill_(0x3C)

    gdp_state = pool.gdp(0)
    seq_cap = 1 if mode == "prefill" else 4
    max_width = 4 if mode == "verify" else 1
    tokens = 32 if mode == "prefill" else seq_cap * max_width
    expected_live_slots = seq_cap + 1
    args = _make_gdp_args(
        gdp_state.recurrent_state,
        mode=mode,
        tokens=tokens,
        seq_cap=seq_cap,
        max_width=max_width,
    )

    observed: dict[str, object] = {}

    def _on_trial(req, trial):
        bench_args, arena, _, binding, _ = trial.owners
        bench_state = bench_args["recurrent_state"]
        observed["bench_state_shape"] = tuple(bench_state.shape)
        observed["bench_state_ptr"] = bench_state.data_ptr()
        observed["arena_ref"] = weakref.ref(arena)

        assert trial.produce is not None
        assert trial.reset is not None
        assert trial.restore is not None

        # Validate b12x full-shape paged recurrent state contract.
        require_paged_recurrent_state(
            bench_state,
            shape=(reserved_slots, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim),
            device=bench_state.device,
            dtype=torch.float32,
        )

        # Every indexed slot must stay inside [0, expected_live_slots) < backed_slots.
        if mode == "prefill":
            assert bench_args["initial_state_indices"].tolist() == [0] * seq_cap
            assert bench_args["final_state_indices"].tolist() == list(range(1, seq_cap + 1))
        else:
            assert bench_args["state_indices"].tolist() == list(range(1, seq_cap + 1))
            if mode == "decode":
                assert bench_args["final_state_indices"].tolist() == list(range(1, seq_cap + 1))

        # Poison live prefix and output, then verify produce/reset/restore zero ONLY [0..live_slots).
        for hook in (trial.produce, trial.reset, trial.restore):
            bench_state[:expected_live_slots].fill_(float("nan"))
            trial.output.fill_(float("nan"))
            hook()
            assert torch.equal(bench_state[:expected_live_slots], torch.zeros_like(bench_state[:expected_live_slots]))
            assert not torch.isnan(bench_state[:expected_live_slots]).any()
            assert torch.equal(trial.output, torch.zeros_like(trial.output))
            # Rows beyond live_slots (including unbacked rows [backed_slots:]) must never be touched.
            assert torch.all(pool.reserved_backing[expected_live_slots:] == 0x5A)
            assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)

        # Simulate kernel writing non-zero values into backed prefix during benchmarking.
        bench_state[1:expected_live_slots].fill_(42.0)
        assert binding.recurrent_state is bench_state

    _patch_cpu_session_backend(monkeypatch, on_trial=_on_trial)
    session = _make_recorded_session(checkpoint=f"prefix-zero-{mode}")

    restore_events: list[bool] = []

    def _checked_restore() -> None:
        # Arena must be collected before restore zeroes the pool for graph capture.
        arena_ref = observed.get("arena_ref")
        assert arena_ref is not None and arena_ref() is None
        pool.clear_for_preparation()
        restore_events.append(True)

    register_benchmark_state(
        session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=_checked_restore,
    )
    workspace = ScratchArena(torch.device("cpu"), overlap=False)
    session.register_scratch(workspace)

    finalized: list[object] = []
    spec = ScratchBufferSpec(name="gdp_scratch", shape=(128,), dtype=torch.uint8, device=torch.device("cpu"))
    plan = SimpleNamespace(
        component_id=f"b12x.gdp_{mode}",
        contract=SimpleNamespace(config_payload=lambda cfg_val: SimpleNamespace(to_dict=lambda: dict(cfg_val))),
        layout=SimpleNamespace(scratch_specs=lambda: (spec,)),
        scratch_specs=lambda: (spec,),
        memory_requirements=lambda: MemoryRequirements(scratch=(spec,)),
        bind=lambda **kw: SimpleNamespace(**kw),
        run=lambda bd, **opts: bd.output,
        selection=None,
    )
    plan.request = lambda **kw: SimpleNamespace(plan=plan, dependencies=(), collective=None, retain_benchmark_call=False, **kw)

    _prepare_gdp_binding(
        plan,
        args,
        session=session,
        name=f"block0.gdp_{mode}",
        public_bind=lambda p, **kw: SimpleNamespace(plan=p, **kw),
        mode=mode,
        max_width=max_width,
        workspace=workspace,
        run_options={"scale": 128**-0.5},
        set_binding=finalized.append,
    )

    try:
        report = session.tune()
        assert observed["bench_state_shape"] == (reserved_slots, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim)
        assert observed["bench_state_ptr"] == pool.reserved_backing.data_ptr()
        assert report["borrowed_benchmark_bytes"] == pool.reserved_backing.nbytes
        assert report["allocated_shared_benchmark_bytes"] == 0
        assert restore_events == [True]

        # Backed continuation rows and KV pages are zeroed; unbacked rows remain untouched.
        assert not pool.backing.count_nonzero()
        assert all(not plane.count_nonzero() for plane in pool.pages.values())
        assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)

        # Finalized serving binding binds the real region-offset serving state, not offset-0 bench_state.
        assert len(finalized) == 1
        assert finalized[0].recurrent_state is gdp_state.recurrent_state
        assert finalized[0].recurrent_state.data_ptr() != pool.reserved_backing.data_ptr()
    finally:
        session.close()


@pytest.mark.parametrize("session_kind", ["recorded", "plain"])
@pytest.mark.parametrize("mode", ["prefill", "decode", "verify"])
def test_gdp_benchmark_fallback_allocates_private_arena_without_registration_cpu(
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
    mode: str,
) -> None:
    """Unregistered sessions fall back to a private strided arena without mutating serving state."""
    _patch_cpu_session_backend(monkeypatch)
    cfg = _tiny_mistral5_config()
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=6,
        pages=2,
        device="cpu",
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
    )
    pool.backing.fill_(13)
    gdp_state = pool.gdp(0)

    seq_cap = 1 if mode == "prefill" else 4
    max_width = 4 if mode == "verify" else 1
    tokens = 16 if mode == "prefill" else seq_cap * max_width
    args = _make_gdp_args(
        gdp_state.recurrent_state,
        mode=mode,
        tokens=tokens,
        seq_cap=seq_cap,
        max_width=max_width,
    )

    if session_kind == "recorded":
        session = _make_recorded_session(checkpoint=f"fallback-{mode}")
        session._tune_status = "tuning"
    else:
        session = SimpleNamespace()

    try:
        calls = [
            _gdp_benchmark_call(
                _fake_prepared_candidate(128),
                args=args,
                session=session,
                name=f"standalone.{mode}",
                mode=mode,
                max_width=max_width,
                workspace=None,
                run_options={},
            )
            for _ in range(3)
        ]
        bench_args, arena, _, _, = calls[0].owners
        bench_state = bench_args["recurrent_state"]
        assert isinstance(arena, BenchmarkStateArena)
        assert arena.borrowed_nbytes == 0
        assert arena.allocated_nbytes == arena.nbytes == pool.reserved_backing.nbytes
        assert bench_state.data_ptr() != pool.reserved_backing.data_ptr()
        assert bench_state.data_ptr() != gdp_state.recurrent_state.data_ptr()
        assert bench_state.shape == gdp_state.recurrent_state.shape
        assert bench_state.stride() == gdp_state.recurrent_state.stride()
        require_paged_recurrent_state(
            bench_state,
            shape=tuple(gdp_state.recurrent_state.shape),
            device=bench_state.device,
            dtype=torch.float32,
        )

        # In RecordedPreparationSession, repeated candidates reuse the cached private fixture.
        if session_kind == "recorded":
            assert all(call.owners[0] is bench_args and call.owners[1] is arena for call in calls)

        # Mutating and resetting bench_state leaves the caller's pool untouched.
        bench_state[1].fill_(99.0)
        calls[0].produce()
        calls[0].reset()
        calls[0].restore()
        assert torch.all(pool.backing == 13)

        # Contiguous standalone recurrent_state (such as Mistral5SpeculativeState) also works cleanly.
        contig_state = torch.full((6, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim), 7.0)
        contig_args = _make_gdp_args(
            contig_state,
            mode=mode,
            tokens=tokens,
            seq_cap=seq_cap,
            max_width=max_width,
        )
        contig_call = _gdp_benchmark_call(
            _fake_prepared_candidate(128),
            args=contig_args,
            session=session,
            name=f"standalone.contig.{mode}",
            mode=mode,
            max_width=max_width,
            workspace=None,
            run_options={},
        )
        c_args, c_arena, _, _ = contig_call.owners
        c_state = c_args["recurrent_state"]
        assert c_arena.allocated_nbytes == contig_state.nbytes
        assert c_state.data_ptr() != contig_state.data_ptr()
        assert c_state.shape == contig_state.shape and c_state.stride() == contig_state.stride()
        contig_call.produce()
        assert torch.all(contig_state == 7.0)
    finally:
        if session_kind == "recorded":
            session.close()


def test_gdp_benchmark_clamps_live_seqs_and_rejects_too_few_state_slots_cpu() -> None:
    """Small state pools clamp live_seqs within [1, state_slots - 1] and reject state_slots < 2."""
    plain_session = SimpleNamespace()

    # Decode with seq_cap=4, tokens=4, max_width=1, state_slots=3 -> live_seqs=2, live_tokens=2, slots=[1, 2, 0, 0].
    state_3 = torch.zeros((3, 4, 64, 128), dtype=torch.float32)
    dec_args = _make_gdp_args(state_3, mode="decode", tokens=4, seq_cap=4, max_width=1)
    dec_call = _gdp_benchmark_call(
        _fake_prepared_candidate(128),
        args=dec_args,
        session=plain_session,
        name="small.decode",
        mode="decode",
        max_width=1,
        workspace=None,
        run_options={},
    )
    d_args = dec_call.owners[0]
    assert int(d_args["num_seqs"].item()) == 2
    assert int(d_args["num_tokens"].item()) == 2
    assert d_args["query_start_loc"].tolist() == [0, 1, 2, 2, 2]
    assert d_args["state_indices"].tolist() == [1, 2, 0, 0]
    assert d_args["final_state_indices"].tolist() == [1, 2, 0, 0]
    assert int(d_args["state_indices"].max().item()) < state_3.shape[0]
    d_args["recurrent_state"].fill_(5.0)
    dec_call.produce()
    assert not d_args["recurrent_state"].count_nonzero()

    # Verify with seq_cap=4, tokens=16, max_width=4, state_slots=3 -> live_seqs=2, live_tokens=8, slots=[1, 2, 0, 0].
    ver_args = _make_gdp_args(state_3, mode="verify", tokens=16, seq_cap=4, max_width=4)
    ver_call = _gdp_benchmark_call(
        _fake_prepared_candidate(128),
        args=ver_args,
        session=plain_session,
        name="small.verify",
        mode="verify",
        max_width=4,
        workspace=None,
        run_options={},
    )
    v_args = ver_call.owners[0]
    assert int(v_args["num_seqs"].item()) == 2
    assert int(v_args["num_tokens"].item()) == 8
    assert v_args["query_start_loc"].tolist() == [0, 4, 8, 8, 8]
    assert v_args["state_indices"].tolist() == [1, 2, 0, 0]
    assert int(v_args["state_indices"].max().item()) < state_3.shape[0]

    # Prefill with seq_cap=4, tokens=32, state_slots=3 and checkpoint_export=True -> live_seqs=2, slots=[1, 2, 0, 0].
    pre_args = _make_gdp_args(state_3, mode="prefill", tokens=32, seq_cap=4, checkpoint_export=True)
    pre_call = _gdp_benchmark_call(
        _fake_prepared_candidate(128),
        args=pre_args,
        session=plain_session,
        name="small.prefill",
        mode="prefill",
        max_width=1,
        workspace=None,
        run_options={},
    )
    p_args = pre_call.owners[0]
    assert int(p_args["num_seqs"].item()) == 2
    assert int(p_args["num_tokens"].item()) == 32
    assert p_args["cu_seqlens"].tolist() == [0, 16, 32, 32, 32]
    assert p_args["initial_state_indices"].tolist() == [0, 0, 0, 0]
    assert p_args["final_state_indices"].tolist() == [1, 2, 0, 0]
    assert p_args["checkpoint_state_indices"].tolist() == [0, 0, 0, 0]
    assert p_args["checkpoint_offsets"].tolist() == [0, 0, 0, 0]

    # state_slots < 2 leaves no valid live slot above null slot 0 and must fail closed.
    state_1 = torch.zeros((1, 4, 64, 128), dtype=torch.float32)
    for mode in ("prefill", "decode", "verify"):
        bad_args = _make_gdp_args(state_1, mode=mode, tokens=1, seq_cap=1, max_width=1)
        with pytest.raises(ValueError, match="at least 2 slots"):
            _gdp_benchmark_call(
                _fake_prepared_candidate(128),
                args=bad_args,
                session=plain_session,
                name=f"too-small.{mode}",
                mode=mode,
                max_width=1,
                workspace=None,
                run_options={},
            )


def test_gdp_benchmark_owners_retain_arena_and_scratch_with_scratch_arena_workspace_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """benchmark_call retains trial owners alongside ScratchArena, while prepare_call retains only workspace."""
    _patch_cpu_session_backend(monkeypatch)
    cfg = _tiny_mistral5_config()
    pool = _make_vmm_like_pool(cfg, backed_slots=4, reserved_slots=12)
    args = _make_gdp_args(pool.gdp(0).recurrent_state, mode="prefill", tokens=16, seq_cap=1)
    workspace = ScratchArena(torch.device("cpu"), overlap=False)
    workspace.reserve(256)

    requests = []
    plan = SimpleNamespace(scratch_specs=lambda: _fake_prepared_candidate(128).layout.scratch_specs())
    plan.request = lambda **kw: SimpleNamespace(**kw)

    session = _make_recorded_session(checkpoint="owners-check")
    register_benchmark_state(
        session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=pool.clear_for_preparation,
    )
    monkeypatch.setattr(session, "declare", lambda reqs, **kw: requests.extend(reqs))
    _prepare_gdp_binding(
        plan,
        args,
        session=session,
        name="block0.gdp_prefill",
        public_bind=lambda p, **kw: SimpleNamespace(**kw),
        mode="prefill",
        max_width=1,
        workspace=workspace,
        run_options={},
        set_binding=lambda _: None,
    )
    session._tune_status = "tuning"
    try:
        candidate = _fake_prepared_candidate(128)
        prep_call = requests[0].prepare_call(candidate)
        bench_call = requests[0].benchmark_call(candidate)

        # prepare_call keeps only the ScratchArena via prime_owners (never pins arena/bench_args).
        assert prep_call.owners == (workspace,)

        # benchmark_call retains (bench_args, arena, scratch, binding, workspace).
        assert len(bench_call.owners) == 5
        assert isinstance(bench_call.owners[0], dict)
        assert isinstance(bench_call.owners[1], BenchmarkStateArena)
        assert isinstance(bench_call.owners[2], torch.Tensor)
        assert bench_call.owners[4] is workspace

        # With workspace=None, None is omitted from owners.
        no_ws_call = _gdp_benchmark_call(
            candidate,
            args=args,
            session=session,
            name="block0.gdp_prefill.no_ws",
            mode="prefill",
            max_width=1,
            workspace=None,
            run_options={},
        )
        assert len(no_ws_call.owners) == 4
        assert all(owner is not None for owner in no_ws_call.owners)
    finally:
        session.close()


def test_gdp_benchmark_restores_pool_on_session_failure_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuning failure still runs pool.clear_for_preparation on backed rows without touching unbacked rows."""
    cfg = _tiny_mistral5_config()
    backed_slots = 5
    reserved_slots = 16
    pool = _make_vmm_like_pool(cfg, backed_slots=backed_slots, reserved_slots=reserved_slots)
    pool.reserved_backing.fill_(0x5A)
    for plane in pool.pages.values():
        plane.fill_(0x3C)

    args = _make_gdp_args(pool.gdp(0).recurrent_state, mode="decode", tokens=2, seq_cap=2, max_width=1)

    def _dirty_live_rows(req, trial):
        trial.produce()
        trial.owners[0]["recurrent_state"][1:3].fill_(77.0)

    _patch_cpu_session_backend(monkeypatch, on_trial=_dirty_live_rows, fail_on_prepare=True)
    session = _make_recorded_session(checkpoint="failure-restore")
    register_benchmark_state(
        session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=pool.clear_for_preparation,
    )
    spec = ScratchBufferSpec(name="gdp_scratch", shape=(128,), dtype=torch.uint8, device=torch.device("cpu"))
    plan = SimpleNamespace(
        component_id="b12x.gdp_decode",
        contract=SimpleNamespace(config_payload=lambda cfg_val: SimpleNamespace(to_dict=lambda: dict(cfg_val))),
        layout=SimpleNamespace(scratch_specs=lambda: (spec,)),
        scratch_specs=lambda: (spec,),
        memory_requirements=lambda: MemoryRequirements(scratch=(spec,)),
        bind=lambda **kw: SimpleNamespace(**kw),
        run=lambda bd, **opts: bd.output,
        selection=None,
    )
    plan.request = lambda **kw: SimpleNamespace(plan=plan, dependencies=(), collective=None, retain_benchmark_call=False, **kw)
    _prepare_gdp_binding(
        plan,
        args,
        session=session,
        name="block0.gdp_decode",
        public_bind=lambda p, **kw: SimpleNamespace(**kw),
        mode="decode",
        max_width=1,
        workspace=None,
        run_options={},
        set_binding=lambda _: None,
    )

    with pytest.raises(RuntimeError, match="injected tuning failure"):
        session.tune()

    # session.tune()'s finally block must have restored backed rows and pages while leaving unbacked rows intact.
    assert not pool.backing.count_nonzero()
    assert all(not plane.count_nonzero() for plane in pool.pages.values())
    assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)
    session.close()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("registered", [True, False])
def test_prepared_gdp_borrowed_and_fallback_benchmark_call_cuda(
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
) -> None:
    """PreparedGDP benchmark calls borrow pool.reserved_backing or fall back cleanly with real b12x CUDA plans."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    from b12x.preparation.types import require_prepared

    device = torch.device("cuda", 0)
    cfg = _tiny_mistral5_config()
    gdp_cfg = cfg.gdp
    backed_slots = 6
    reserved_slots = 16
    pool = _make_vmm_like_pool(cfg, backed_slots=backed_slots, reserved_slots=reserved_slots, device=device)
    pool.reserved_backing.fill_(0x5A)
    for plane in pool.pages.values():
        plane.fill_(0x3C)
    gdp_state = pool.gdp(0)

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    scale = 0.02
    weights = GDPWeights(
        wqkv_gate=torch.randn((gdp_cfg.conv_dim + gdp_cfg.output_dim, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * scale,
        w_decay_beta=torch.randn((gdp_cfg.decay_dim + gdp_cfg.beta_dim, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * scale,
        wo=torch.randn((cfg.dim, gdp_cfg.output_dim), dtype=torch.bfloat16, device=device, generator=gen) * scale,
        conv1d=torch.randn((gdp_cfg.conv_dim, gdp_cfg.conv_kernel_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.2,
        A_log=torch.randn((gdp_cfg.n_v_heads,), dtype=torch.float32, device=device, generator=gen) * 0.2,
        dt_bias=torch.randn((gdp_cfg.n_v_heads,), dtype=torch.float32, device=device, generator=gen) * 0.2,
        o_norm=torch.ones((gdp_cfg.output_dim,), dtype=torch.bfloat16, device=device),
        q_dim=gdp_cfg.q_dim,
        k_dim=gdp_cfg.k_dim,
        v_dim=gdp_cfg.v_dim,
        output_dim=gdp_cfg.output_dim,
        local_heads=gdp_cfg.n_v_heads,
    )

    checked_ops: list[str] = []
    orig_prepare = PreparationSession.prepare

    def _spy_prepare(self_sess, requests, *args, **kwargs):
        result = orig_prepare(self_sess, requests, *args, **kwargs)
        for req in requests:
            if not req.name.endswith((".short_conv", ".gdp_prefill", ".gdp_decode", ".gdp_verify")):
                continue
            prepared = require_prepared(req.plan, req.plan.component_id, device)
            call = req.benchmark_call(prepared)
            assert call.produce is not None and call.reset is not None and call.restore is not None
            if req.name.endswith(".short_conv"):
                operands = call.owners[0]
                bench_tensor = operands.args["conv_state"]
                expected_template = gdp_state.conv_state
                live_slots = operands.state_rows
            else:
                bench_args, arena, _, _, _ = call.owners
                bench_tensor = bench_args["recurrent_state"]
                expected_template = gdp_state.recurrent_state
                live_slots = int(bench_args["num_seqs"].item()) + 1
                assert arena.borrowed_nbytes == (pool.reserved_backing.nbytes if registered else 0)
                assert arena.allocated_nbytes == (0 if registered else pool.reserved_backing.nbytes)
                if req.name.endswith(".gdp_prefill") and bench_args.get("conv_state") is not None:
                    bench_conv = bench_args["conv_state"]
                    assert bench_conv.shape == gdp_state.conv_state.shape
                    assert bench_conv.stride() == gdp_state.conv_state.stride()
                    if registered:
                        assert bench_conv.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()
                    else:
                        assert bench_conv.untyped_storage().data_ptr() != pool.reserved_backing.untyped_storage().data_ptr()

            assert bench_tensor.shape == expected_template.shape
            assert bench_tensor.stride() == expected_template.stride()
            if registered:
                assert bench_tensor.data_ptr() == pool.reserved_backing.data_ptr()
                pool.reserved_backing.fill_(0x5A)
            else:
                assert bench_tensor.data_ptr() != pool.reserved_backing.data_ptr()

            call.reset()
            call.produce()
            call.run()
            torch.cuda.synchronize(device)
            assert torch.isfinite(call.output).all()
            call.restore()
            torch.cuda.synchronize(device)

            if registered:
                assert torch.all(pool.reserved_backing[live_slots:] == 0x5A)
                assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)
            else:
                assert torch.all(pool.reserved_backing == 0x5A)
            checked_ops.append(req.name)
        return result

    monkeypatch.setattr(PreparationSession, "prepare", _spy_prepare)

    arena = ScratchArena(device, overlap=False)
    session = RecordedPreparationSession(
        device=device,
        checkpoint=f"test-mistral5-gdp-cuda-{int(registered)}",
        workload_schema="test-mistral5-gdp-cuda-v1",
        numerical_policy="default",
        compile_workers=None,
        autotune_effort="off",
    )
    try:
        session.__enter__()
        if registered:
            register_benchmark_state(
                session,
                pool.reserved_backing,
                storage=pool.reserved_backing,
                restore=pool.clear_for_preparation,
            )
        session.register_scratch(arena)

        meta_pre = GDPMetadata.allocate(1, device)
        meta_dec = GDPMetadata.allocate(4, device)
        meta_ver = GDPMetadata.allocate(4, device)
        scratch_pre = GDPScratch.allocate(32, cfg.dim, gdp_cfg, device)
        scratch_dec = GDPScratch.allocate(4, cfg.dim, gdp_cfg, device)
        scratch_ver = GDPScratch.allocate(16, cfg.dim, gdp_cfg, device)
        ver_records = GDPRecords.allocate(4, gdp_cfg.n_v_heads, 4, device)

        PreparedGDP(
            weights, gdp_cfg, torch.zeros((32, cfg.dim), dtype=torch.bfloat16, device=device),
            scratch_pre, gdp_state, meta_pre, mode="prefill", session=session, name="cuda.pre", workspace=arena,
        )
        PreparedGDP(
            weights, gdp_cfg, torch.zeros((4, cfg.dim), dtype=torch.bfloat16, device=device),
            scratch_dec, gdp_state, meta_dec, mode="decode", session=session, name="cuda.dec",
            max_width=1, workspace=arena,
        )
        PreparedGDP(
            weights, gdp_cfg, torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
            scratch_ver, gdp_state, meta_ver, mode="verify", session=session, name="cuda.ver",
            max_width=4, records=ver_records, workspace=arena,
        )

        report = session.tune()
        expected_ops = 5 if gdp_prefill_supports_fused_short_conv(gdp_cfg) else 6
        assert len(checked_ops) == expected_ops
        if registered:
            assert report["borrowed_benchmark_bytes"] == pool.reserved_backing.nbytes
            assert report["allocated_shared_benchmark_bytes"] == 0
            assert not pool.backing.count_nonzero()
            assert all(not plane.count_nonzero() for plane in pool.pages.values())
            assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)
        else:
            assert report["borrowed_benchmark_bytes"] == 0
            assert torch.all(pool.reserved_backing == 0x5A)
    finally:
        session.close()
        gc.collect()
        torch.cuda.empty_cache()
