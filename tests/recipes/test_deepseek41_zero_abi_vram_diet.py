# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for DeepSeek-V4.1 zero-ABI bootstrap VRAM diet hunks."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.recipes.deepseek41 import bootstrap


def test_dma_runtime_and_memop_sync_kwargs_gating() -> None:
    """_dma_runtime_kwargs and _dma_memop_sync_kwargs gate cleanly on target signature."""

    def _legacy_fn(group, device, *, max_tokens, hidden_size, ipc=None):
        pass

    class _LegacyCls:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
            pass

    class _ModernCls:
        def __init__(
            self,
            *,
            exchange_group,
            device,
            max_bytes,
            ipc=None,
            use_memop_sync: bool = False,
            sym_ag_fast_mode: int = 1,
        ):
            pass

    def _varkw_fn(*args, **kwargs):
        pass

    assert bootstrap._dma_runtime_kwargs(_legacy_fn, use_memop_sync=True, sym_ag_fast_mode=2) == {}
    assert bootstrap._dma_runtime_kwargs(_LegacyCls, use_memop_sync=True, sym_ag_fast_mode=2) == {}
    assert bootstrap._dma_memop_sync_kwargs(_LegacyCls, True) == {}

    assert bootstrap._dma_runtime_kwargs(_ModernCls, use_memop_sync=True, sym_ag_fast_mode=2) == {
        "use_memop_sync": True,
        "sym_ag_fast_mode": 2,
    }
    assert bootstrap._dma_memop_sync_kwargs(_ModernCls, False) == {"use_memop_sync": False}
    assert bootstrap._dma_runtime_kwargs(_varkw_fn, use_memop_sync=False, sym_ag_fast_mode=1) == {
        "use_memop_sync": False,
        "sym_ag_fast_mode": 1,
    }


def test_vocabulary_channels_uses_single_row_under_vp_and_trim_vocab_gather() -> None:
    """Under VP sampling + trim_vocab_gather=True, vocabulary_channels returns 1 row regardless of dspark/mtp_only."""
    policy_trim = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True)
    )
    policy_notrim = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=False, skip_draft_vocab_gather=False)
    )

    cfg_vp_non_mtp = SimpleNamespace(
        policy=policy_trim,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_non_mtp, sample_rows=64) == (1, False)

    cfg_vp_dspark = SimpleNamespace(
        policy=policy_trim,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_dspark, sample_rows=64) == (1, False)

    # Without policy, VP falls back to max(batch_capacities); with trim_vocab_gather=False, preserves sample_rows.
    cfg_vp_no_policy = SimpleNamespace(
        policy=None,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_no_policy, sample_rows=64) == (8, False)

    cfg_vp_no_trim = SimpleNamespace(
        policy=policy_notrim,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_no_trim, sample_rows=64) == (64, False)


def test_small_peer_slab_bytes_2mib_aligned() -> None:
    """_small_peer_slab_bytes stays 2 MiB-aligned."""
    policy = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True),
        prefill=SimpleNamespace(defer_cr_mlp1_mode="off", row_shard_weights=None),
        decode=SimpleNamespace(),
    )
    cfg = SimpleNamespace(
        policy=policy,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
        request_capacity=8,
        draft_block_size=8,
        decode_tokens=8,
        packed_prefill_max_tokens=128,
        row_shard_attention=False,
        prefill_chunk_size=512,
    )

    base_bytes = bootstrap._small_peer_slab_bytes(cfg, verification_samples=64, world=3)
    assert base_bytes % (2 << 20) == 0
    assert base_bytes >= (2 << 20)


def test_register_cublas_auxiliary_streams_trims_to_cublas_purposes_and_sets_skip_flag(monkeypatch) -> None:
    """_register_cublas_auxiliary_streams only registers ds41-index and dspark-context."""
    from hyperflare_recipes.components import side_streams

    requested_purposes: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        side_streams,
        "streams_on",
        lambda device, purposes: requested_purposes.append(tuple(purposes)) or ("streamA", "streamB"),
    )

    added: list[object] = []
    skip_setter_calls: list[bool] = []

    class _ModernSession:
        def add_auxiliary_streams(self, streams):
            added.append(streams)

        def set_skip_arena_aux_cublas_seed(self, flag: bool):
            skip_setter_calls.append(flag)

    policy_on = SimpleNamespace(decode=SimpleNamespace(index_side_stream=True))
    bootstrap._register_cublas_auxiliary_streams(_ModernSession(), torch.device("cpu"), policy=policy_on)
    assert requested_purposes[-1] == ("ds41-index", "dspark-context")
    assert added[-1] == ("streamA", "streamB")
    assert skip_setter_calls == [True]

    # Legacy flare 0.7.4 session lacking setter falls back to _skip_arena_aux_cublas_seed attribute.
    class _LegacySession:
        def add_auxiliary_streams(self, streams):
            added.append(streams)

    legacy = _LegacySession()
    bootstrap._register_cublas_auxiliary_streams(legacy, torch.device("cpu"), policy=policy_on)
    assert getattr(legacy, "_skip_arena_aux_cublas_seed", False) is True

    # When index_side_stream=False, skip flag is not set.
    legacy_off = _LegacySession()
    policy_off = SimpleNamespace(decode=SimpleNamespace(index_side_stream=False))
    bootstrap._register_cublas_auxiliary_streams(legacy_off, torch.device("cpu"), policy=policy_off)
    assert not hasattr(legacy_off, "_skip_arena_aux_cublas_seed")


def test_flush_examples_declaration_pools_supports_modern_and_flare_074_fallback(monkeypatch) -> None:
    """_flush_examples_declaration_pools flushes cleanly both with and without flush_declaration_pool."""

    class _FakePool:
        def __init__(self, tag: str):
            self.tag = tag
            self.pool = object()
            self.unbacked = False
            self.released = 0

        def release_backing(self):
            self.released += 1
            self.unbacked = True

    # 1. Legacy flare 0.7.4 path: flush_declaration_pool is None.
    monkeypatch.setattr(bootstrap, "flush_declaration_pool", None)
    p1 = _FakePool("p1")
    pools = [p1]
    examples: dict[object, object] = {
        ("declaration_tensor.pool_keys",): ("k1", "k2"),
        ("declaration_tensor.pool",): p1,
        ("declaration_tensor.pool_factory",): object(),
        ("declaration_tensor.pool_bytes",): 16 << 20,
        "k1": "v1",
        "k2": "v2",
        "keep": "v3",
    }

    def _new_pool():
        p = _FakePool("p2")
        pools.append(p)
        return p

    bootstrap._flush_examples_declaration_pools(examples, pools, next_pool_factory=_new_pool)
    assert "k1" not in examples and "k2" not in examples and examples["keep"] == "v3"
    assert examples[("declaration_tensor.pool_bytes",)] == 0
    assert p1.released == 1
    assert examples[("declaration_tensor.pool",)] is pools[-1]
    assert ("declaration_tensor.pool_factory",) in examples

    # Final flush drops pool_factory and releases all pools.
    bootstrap._flush_examples_declaration_pools(examples, pools)
    assert ("declaration_tensor.pool_factory",) not in examples
    assert ("declaration_tensor.pool",) not in examples
    assert pools[-1].released == 1

    # 2. Modern ignition path: delegates to flush_declaration_pool and releases prior pools.
    flush_calls: list[tuple[dict, object]] = []
    monkeypatch.setattr(
        bootstrap,
        "flush_declaration_pool",
        lambda ex, next_pool=None: flush_calls.append((ex, next_pool)),
    )
    pa = _FakePool("pa")
    pools2 = [pa]
    ex2: dict[object, object] = {}

    def _new_pool2():
        pb = _FakePool("pb")
        pools2.append(pb)
        return pb

    bootstrap._flush_examples_declaration_pools(ex2, pools2, next_pool_factory=_new_pool2)
    assert len(flush_calls) == 1 and flush_calls[0][1] is pools2[-1]
    assert pa.released == 1 and pools2[-1].released == 0

    bootstrap._flush_examples_declaration_pools(ex2, pools2)
    assert len(flush_calls) == 2 and flush_calls[1][1] is None
    assert pools2[-1].released == 1


def test_graph_instantiation_flags_and_import_isolation() -> None:
    """Graph flags return 9 (AUTO_FREE | USE_NODE_PRIORITY) and set_declaration_pool stays isolated."""
    for kind in ("prefill", "terminal_prefill", "decode", "speculative", "vision", None):
        assert bootstrap._graph_instantiation_flags_for_kind(kind) == 9

    # Verify independent import structure in bootstrap.py source.
    src = Path(inspect.getsourcefile(bootstrap)).read_text()
    tree = ast.parse(src)
    set_decl_try = None
    for node in tree.body:
        if isinstance(node, ast.Try):
            names = [
                alias.name
                for stmt in node.body
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "ignition.preparation.examples"
                for alias in stmt.names
            ]
            if "set_declaration_pool" in names:
                set_decl_try = names
                break
    assert set_decl_try == ["set_declaration_pool"], (
        f"set_declaration_pool must be imported independently of flush/retire helpers, got {set_decl_try}"
    )


def test_retire_declaration_pools_must_precede_examples_clear() -> None:
    """Calling retire_declaration_pools(examples) before examples.clear() retires tracked pools."""
    from ignition.preparation.examples import (
        retire_declaration_pools,
        set_declaration_pool,
    )

    retired_calls: list[bool] = []

    class FakePool:
        def retire(self, *, discard_unbacked: bool = False) -> None:
            retired_calls.append(discard_unbacked)

    examples: dict[str, object] = {}
    set_declaration_pool(examples, FakePool())
    retire_declaration_pools(examples)
    examples.clear()
    assert retired_calls == [True]

    # Contrast: clearing examples first drops metadata and retires nothing.
    retired_calls.clear()
    set_declaration_pool(examples, FakePool())
    examples.clear()
    retire_declaration_pools(examples)
    assert retired_calls == []


def test_continuation_backed_slots_tight_vs_default_contract() -> None:
    """Tight VRAM export backs 1 + slots + min(slots, snapshots) instead of 1 + 9*slots."""
    # C=16, D=7 (width=8 => execution_rows=128), snapshots=400 => state_rows=528
    assert bootstrap._continuation_backed_slots(
        528, slots=16, execution_rows=128, snapshots=400, tight_vram_export=False
    ) == 145
    assert bootstrap._continuation_backed_slots(
        528, slots=16, execution_rows=128, snapshots=400, tight_vram_export=True
    ) == 33
    # C=32, D=7 (width=8 => execution_rows=256), snapshots=400 => state_rows=656
    assert bootstrap._continuation_backed_slots(
        656, slots=32, execution_rows=256, snapshots=400, tight_vram_export=False
    ) == 289
    assert bootstrap._continuation_backed_slots(
        656, slots=32, execution_rows=256, snapshots=400, tight_vram_export=True
    ) == 65
    # Low snapshot budget clamps spare rows cleanly to available snapshots.
    assert bootstrap._continuation_backed_slots(
        130, slots=16, execution_rows=128, snapshots=2, tight_vram_export=True
    ) == 19


def test_speculative_preparation_scratch_pool_isolates_only_draft_scratch() -> None:
    """Optional scratch_pool isolates DraftScratch without capturing persistent RNG/generation/offset."""
    from hyperflare_recipes.components.dspark import (
        DSparkForwards,
        SpeculativePreparation,
    )

    events = []
    inside_pool = [False]

    class FakeScratchPool:
        def __enter__(self):
            inside_pool[0] = True
            events.append("enter_pool")
            return self

        def __exit__(self, *exc):
            inside_pool[0] = False
            events.append("exit_pool")
            return False

    class FakeDraftScratch:
        @staticmethod
        def allocate(*args, **kwargs):
            events.append(("draft_scratch_alloc", inside_pool[0]))
            return "draft_scratch_obj"

    weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace(experts=128, top_k=6)),
        shard=SimpleNamespace(world_size=2),
    )
    pool = SimpleNamespace(backing=torch.zeros((2, 4), dtype=torch.int8))
    requests = SimpleNamespace(capacity=4, generation=torch.zeros(4, dtype=torch.int64))
    sp = SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch="decoder_scratch",
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=None,
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=DSparkForwards(object, FakeDraftScratch, object, object, object),
        scratch_pool=FakeScratchPool(),
    )
    assert events == ["enter_pool", ("draft_scratch_alloc", True), "exit_pool"]
    assert sp.draft_scratch == "draft_scratch_obj"
    assert sp.rng is not None and sp.generation.shape == (4,) and sp.offset.shape == (4,)
    sp.release_examples()
    assert sp.scratch is None and sp.draft_scratch is None


def test_engram_chunk_rows_cache_and_staged_signature_isolation() -> None:
    """local512 engram_chunk_rows=512 is reflected in both staged _engram_obj_sig and forward_namespace."""
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _ALL_NS_EXCLUDE,
        _engram_obj_sig,
    )
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    eng0 = SimpleNamespace(chunk_rows=0)
    eng512 = SimpleNamespace(chunk_rows=512)
    assert _engram_obj_sig(eng0) != _engram_obj_sig(eng512)

    stub_weights = SimpleNamespace(steering=None, config=SimpleNamespace(decoder_start=20))
    pol_legacy = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=True)
    pol_local = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=True, trellismx_duo_layout="local512")
    ns_legacy = bootstrap.build_forward_namespace(stub_weights, pol_legacy)
    ns_local = bootstrap.build_forward_namespace(stub_weights, pol_local)
    assert "trellismx_duo_layout" not in ns_legacy
    assert "engram_chunk_rows" not in ns_legacy
    assert ns_local["trellismx_duo_layout"] == "local512"
    assert ns_local["engram_chunk_rows"] == 512
    assert not ns_local.keys() - set(_ALL_NS_EXCLUDE)
    # Vision/maintenance forwards exclude DUO layout keys so their compile cache stays shared.
    vision_excl = bootstrap.forward_namespace_exclude_for("vision")
    assert "trellismx_duo_layout" in vision_excl
    assert "engram_chunk_rows" in vision_excl


def test_shared_column_reads_caps_tight_trellismx_to_32mib(monkeypatch) -> None:
    """Tight-VRAM TrellisMX exports cap SharedColumnReads staging to 32 MiB."""
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    captured_caps: list[int] = []

    def fake_shared_reads(group, peer_storage, device, capacity):
        captured_caps.append(capacity)
        return SimpleNamespace(capacity=capacity)

    monkeypatch.setattr(ds_weights, "SharedColumnReads", fake_shared_reads)
    text_cfg = {"n_routed_experts": 128, "hidden_size": 5120, "moe_intermediate_size": 2304, "o_groups": 64, "o_lora_rank": 512}

    # Tight TrellisMX loader (e.g. trellismx_duo_layout='local512') caps staging at 32 MiB
    # for dense projections and bypasses shared_columns for DSpark draft MXFP4 experts (~382.5 MiB).
    tight_loader = ds_weights.DeepSeekWeightLoader.__new__(ds_weights.DeepSeekWeightLoader)
    tight_loader.peers = ("grp", "peer")
    tight_loader.shard = SimpleNamespace(world_size=2, rank=0)
    tight_loader.shared_columns = None
    tight_loader.config = SimpleNamespace(text={**text_cfg, "swiglu_limit": 7.0}, is_exl3=False)
    tight_loader.trellismx_source = object()
    tight_loader.expert_scale_compression = None
    tight_loader._expert_scale_scratch = None
    tight_loader.policy = DeepSeek41TP3Policy.resolve(
        world_size=2, trellismx=True, trellismx_duo_layout="local512"
    )
    tight_loader.device = torch.device("cpu")
    tight_loader._shared_reads()
    assert captured_caps[-1] == 32 << 20

    recorded_shared: list[object] = []

    def fake_load_mxfp4_experts(*args, **kwargs):
        recorded_shared.append(kwargs.get("shared_columns"))
        return "loaded_draft_experts"

    monkeypatch.setattr(tight_loader, "load_mxfp4_experts", fake_load_mxfp4_experts)
    assert tight_loader.load_experts(["mtp.0.experts"], (0, 1152), draft=True) == "loaded_draft_experts"
    assert recorded_shared[-1] is None

    # Standard (non-tight) TrellisMX loader retains full expert staging capacity (> 32 MiB).
    tmx_std_loader = ds_weights.DeepSeekWeightLoader.__new__(ds_weights.DeepSeekWeightLoader)
    tmx_std_loader.peers = ("grp", "peer")
    tmx_std_loader.shard = SimpleNamespace(world_size=2)
    tmx_std_loader.shared_columns = None
    tmx_std_loader.config = SimpleNamespace(text=text_cfg)
    tmx_std_loader.trellismx_source = object()
    tmx_std_loader.policy = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=True)
    tmx_std_loader.device = torch.device("cpu")
    tmx_std_loader._shared_reads()
    assert captured_caps[-1] > (32 << 20)

    # Non-TrellisMX loader keeps full expert staging capacity (> 32 MiB).
    std_loader = ds_weights.DeepSeekWeightLoader.__new__(ds_weights.DeepSeekWeightLoader)
    std_loader.peers = ("grp", "peer")
    std_loader.shard = SimpleNamespace(world_size=2)
    std_loader.shared_columns = None
    std_loader.config = SimpleNamespace(text=text_cfg)
    std_loader.trellismx_source = None
    std_loader.policy = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=False)
    std_loader.device = torch.device("cpu")
    std_loader._shared_reads()
    assert captured_caps[-1] > (32 << 20)


def _trellismx_layer(tag):
    runtime = SimpleNamespace(
        w13_stream=torch.tensor([tag, 1]),
        w2_stream=torch.tensor([tag, 2]),
        w13_sfb=torch.tensor([tag, 3]),
        w2_sfb=None,
    )
    prepared = SimpleNamespace(_trellismx_p8_runtime=runtime)
    return SimpleNamespace(experts=SimpleNamespace(experts=prepared))


def test_collect_dormant_trellismx_streams_selects_layers_past_active_prefix() -> None:
    layers = [_trellismx_layer(i) for i in range(24)]
    layers[22] = SimpleNamespace(experts=None)
    streams = bootstrap._collect_dormant_trellismx_streams(layers, active_prefix=21, pending_requests=())
    assert len(streams) == 6
    assert {int(t[0]) for t in streams} == {21, 23}
    assert bootstrap._collect_dormant_trellismx_streams(layers[:21], active_prefix=21, pending_requests=()) == []


def test_pending_trellismx_benchmark_keeps_late_layer_and_shared_planes_mapped() -> None:
    from functools import partial

    from hyperflare_recipes.fixtures.fused_moe import benchmark_call

    # 1. Homogeneous checkpoint: every layer 0..4 records the same workload query.
    #    Only the first representative (layer 0, in active_prefix) is protected, so
    #    suffix layers 2..4 hibernate during session.tune().
    homo_layers = [_trellismx_layer(i) for i in range(5)]
    homo_pending = {
        f"decode.layer{i}.experts": SimpleNamespace(
            plan=SimpleNamespace(component_id="moe.decode", query=("k3", 16)),
            benchmark_call=partial(benchmark_call, experts=homo_layers[i].experts.experts),
        )
        for i in range(5)
    }
    homo_streams = bootstrap._collect_dormant_trellismx_streams(
        homo_layers, active_prefix=2, pending_requests=homo_pending.values()
    )
    assert {int(t[0]) for t in homo_streams} == {2, 3, 4}

    # 2. Mixed-rate checkpoint: layer 4 introduces a distinct workload query and layer 2
    #    aliases layer 4's scale storage, while layer 3 aliases active-prefix layer 1.
    #    Only unaliased homogeneous suffix layer 5 hibernates pre-tune.
    layers = [_trellismx_layer(i) for i in range(6)]
    late = layers[4].experts.experts
    layers[2].experts.experts._trellismx_p8_runtime.w2_sfb = late._trellismx_p8_runtime.w13_sfb[1:]
    layers[3].experts.experts._trellismx_p8_runtime.w2_sfb = layers[1].experts.experts._trellismx_p8_runtime.w13_sfb[1:]
    pending = {
        f"decode.layer{i}.experts": SimpleNamespace(
            plan=SimpleNamespace(component_id="moe.decode", query=("k4" if i == 4 else "k3", 16)),
            benchmark_call=partial(benchmark_call, experts=layers[i].experts.experts),
        )
        for i in range(6)
    }
    streams = bootstrap._collect_dormant_trellismx_streams(layers, active_prefix=2, pending_requests=pending.values())
    assert [t.tolist() for t in streams] == [[5, 1], [5, 2], [5, 3]]

    # 3. Post-tune (pending cleared): active-prefix alias (layer 3) still stays protected,
    #    while non-aliased suffix layers (2, 4, 5) are eligible.
    pending.clear()
    streams = bootstrap._collect_dormant_trellismx_streams(layers, active_prefix=2, pending_requests=pending.values())
    assert {int(t[0]) for t in streams if t.numel() == 2} == {2, 4, 5}
