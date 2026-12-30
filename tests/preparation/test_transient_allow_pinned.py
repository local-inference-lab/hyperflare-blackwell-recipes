# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for direct CoreStorage.transient(allow_pinned=...) and strict-scope cleanup."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.fixtures import projection, qsa, varlen_attention


class _RecordingStorage:
    def __init__(self):
        self.calls: list[bool] = []

    @contextmanager
    def transient(self, *, allow_pinned: bool = False):
        self.calls.append(allow_pinned)
        yield


def _build_fixture_factory(kind: str, storage):
    if kind == "projection":
        source = torch.zeros(4, 16, dtype=torch.bfloat16)
        output = torch.zeros(4, 8, dtype=torch.float32)
        return projection.input_factory(source, output, storage=storage)
    if kind == "qsa":
        caps = SimpleNamespace(
            max_batch=1,
            max_seq_len=16,
            main_page_size=4,
            num_main_cache_pages=4,
            num_compressed_cache_pages=4,
            raw_ring_capacity=4,
            max_speculative_tokens=0,
        )
        binding = {
            "main_k_cache": torch.zeros((4, 4, 1, 8), dtype=torch.bfloat16),
            "main_v_cache": torch.zeros((4, 4, 1, 8), dtype=torch.bfloat16),
            "compressed_k_cache": torch.zeros((4, 4, 1, 8), dtype=torch.bfloat16),
            "raw_k_ring": torch.zeros((2, 4, 1, 8), dtype=torch.bfloat16),
            "main_block_table": torch.zeros((1, 4), dtype=torch.int32),
            "compressed_block_table": torch.zeros((1, 4), dtype=torch.int32),
            "raw_state_slot_ids": torch.zeros((1,), dtype=torch.int32),
            "raw_logical_positions": torch.zeros((2, 4), dtype=torch.int64),
            "raw_rope_positions": torch.zeros((2, 4, 1), dtype=torch.int64),
            "raw_interval_start_positions": torch.zeros((1,), dtype=torch.int32),
        }
        dynamic = {
            "query": torch.zeros((1, 1, 8), dtype=torch.bfloat16),
            "index_query": torch.zeros((1, 1, 8), dtype=torch.bfloat16),
            "raw_index_key": torch.zeros((1, 1, 8), dtype=torch.bfloat16),
            "request_ids": torch.zeros((1,), dtype=torch.int32),
            "query_positions": torch.zeros((1,), dtype=torch.int32),
            "rope_positions": torch.zeros((1, 1), dtype=torch.int32),
            "query_start_loc": torch.zeros((2,), dtype=torch.int32),
            "sequence_lengths": torch.zeros((1,), dtype=torch.int32),
            "num_accepted_tokens": torch.zeros((1,), dtype=torch.int32),
            "is_prefilling": torch.zeros((1,), dtype=torch.bool),
        }
        return qsa.input_factory(caps, binding, dynamic, storage=storage)
    if kind == "varlen_attention":
        q = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
        k = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
        v = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
        arguments = {
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": torch.tensor([0, 4], dtype=torch.int32),
            "max_seqlen_q": 4,
        }
        return varlen_attention.input_factory(arguments, storage=storage)
    raise AssertionError(f"unexpected fixture kind: {kind}")


@pytest.mark.parametrize("kind", ("projection", "qsa", "varlen_attention"))
def test_fixture_factories_pass_allow_pinned_true(kind):
    storage = _RecordingStorage()
    acquire = _build_fixture_factory(kind, storage)
    first = acquire()
    second = acquire()
    assert first is second
    assert storage.calls == [True]

    unscoped = _build_fixture_factory(kind, None)
    assert unscoped() is not None


@pytest.mark.parametrize("compression,expected_allow_pinned", [(None, False), ("csf", False)])
def test_step5_model_weights_load_keeps_transient_strict_with_or_without_csf(
    monkeypatch, compression, expected_allow_pinned
):
    from hyperflare_recipes.recipes.step5 import vision_weights, weights as step5_weights

    class _StubLoader:
        def __init__(self, manifest, device, *, shard, progress=None, mtp=True, expert_scale_compression=None):
            self.config = SimpleNamespace(hidden=4, layers=1, text={"num_nextn_predict_layers": 0})
            self.scale_scratch = () if expert_scale_compression is None else (torch.zeros(2),)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, extent=None):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

        def norm(self, name, width):
            return torch.zeros((width,), dtype=torch.bfloat16)

        def head(self, name):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

        def load_layer(self, index):
            return f"layer-{index}"

    bytes_seq = iter((1000, 4096))
    monkeypatch.setattr(step5_weights, "Step5WeightLoader", _StubLoader)
    monkeypatch.setattr(vision_weights.VisionWeights, "load", classmethod(lambda cls, loader: "vision"))
    monkeypatch.setattr(step5_weights, "allocated_tensor_bytes", lambda device: next(bytes_seq))

    shard = SimpleNamespace(partition=lambda width: (0, width))
    storage = _RecordingStorage()
    loaded = step5_weights.ModelWeights.load(
        object(),
        torch.device("cpu"),
        shard=shard,
        mtp=False,
        expert_scale_compression=compression,
        core_storage=storage,
    )
    assert loaded.layers == ("layer-0",)
    assert loaded.vision == "vision"
    assert loaded.allocated_bytes == 3096
    assert storage.calls == [expected_allow_pinned]


def test_muse_spark_model_weights_load_keeps_target_and_draft_strict(monkeypatch):
    from hyperflare_recipes.recipes.muse_spark import (
        draft_config,
        draft_weights,
        weights as muse_weights,
    )

    class _StubLoader:
        def __init__(self, manifest, device, *, shard, progress=None):
            self.config = SimpleNamespace(
                hidden=4,
                layers=1,
                draft="draft-cfg",
                vocabulary_partition=lambda s: (0, 2, 2),
            )
            self._sources = {"lm_head.weight": torch.zeros((2, 4), dtype=torch.bfloat16)}
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, extent=None):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

        def _copy(self, dst, src):
            dst.copy_(src)

        def load_layer(self, index):
            return f"layer-{index}"

    monkeypatch.setattr(muse_weights, "MuseSparkWeightLoader", _StubLoader)
    monkeypatch.setattr(muse_weights, "replace", lambda cfg, **kw: SimpleNamespace(**{**vars(cfg), **kw}))
    monkeypatch.setattr(draft_config.DraftConfig, "load", classmethod(lambda cls, snap, cfg: "draft-cfg"))
    monkeypatch.setattr(
        draft_weights.DraftWeights,
        "load",
        classmethod(lambda cls, snap, cfg, dev, shard, progress=None: "draft-weights"),
    )
    ms_bytes = iter((500, 2500))
    monkeypatch.setattr(muse_weights, "allocated_tensor_bytes", lambda device: next(ms_bytes))

    shard = SimpleNamespace(partition=lambda width: (0, width))
    storage = _RecordingStorage()
    loaded = muse_weights.ModelWeights.load(
        object(),
        torch.device("cpu"),
        shard=shard,
        core_storage=storage,
        draft_snapshot="/unused",
    )
    assert loaded.layers == ("layer-0",)
    assert loaded.draft == "draft-weights"
    assert loaded.allocated_bytes == 2000
    assert storage.calls == [False, False]


@pytest.mark.parametrize("compression,expected_calls", [(None, [False, False]), ("csf", [False, False])])
def test_minimax_m3_model_weights_load_keeps_transient_strict_with_or_without_csf(
    monkeypatch, compression, expected_calls
):
    from hyperflare_recipes.recipes.minimax_m3 import weights as mm_weights

    class _StubLoader:
        def __init__(self, manifest, device, *, shard, progress=None, expert_scale_compression=None):
            self.config = SimpleNamespace(
                hidden=4,
                vocabulary=2,
                layers=1,
                vocabulary_partition=lambda s: (0, 2, 2),
            )
            self._sources = {"language_model.lm_head.weight": torch.zeros((2, 4), dtype=torch.bfloat16)}
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, extent=None):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

        def norm(self, name, width):
            return torch.zeros((width,), dtype=torch.bfloat16)

        def _copy(self, dst, src):
            dst.copy_(src)

        def load_layer(self, index):
            return f"layer-{index}"

    monkeypatch.setattr(mm_weights, "MiniMaxWeightLoader", _StubLoader)
    monkeypatch.setattr(mm_weights, "allocated_tensor_bytes", lambda device: 0)
    monkeypatch.setattr(mm_weights, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

    shard = SimpleNamespace(partition=lambda width, alignment=1: (0, width))
    storage = _RecordingStorage()
    loaded = mm_weights.ModelWeights.load(
        object(),
        torch.device("cpu"),
        shard=shard,
        core_storage=storage,
        expert_scale_compression=compression,
        dspark=False,
        vision=False,
    )
    assert loaded.layers == ("layer-0",)
    assert storage.calls == expected_calls


def test_kimi31_tune_local_slots_releases_fixtures_before_transient_exit(monkeypatch):
    from hyperflare_recipes.recipes.kimi31 import slot_tuning

    trial_refs: list[weakref.ReferenceType] = []

    class _FakeTrial:
        def __init__(self, context, reduction, geometry, control, trials, name, *, defer_patterns=False):
            self.payload = torch.zeros((4, 4))
            trial_refs.append(weakref.ref(self))

    @contextmanager
    def _fake_trial_session(session, *, device, coordinator):
        yield SimpleNamespace(tune=lambda show_progress=False: None)

    monkeypatch.setattr(slot_tuning, "SlotTrial", _FakeTrial)
    monkeypatch.setattr(slot_tuning, "trial_session", _fake_trial_session)
    monkeypatch.setattr(slot_tuning, "_measure_batch", lambda fixtures, trials, cache_root: [{"ok": len(fixtures)}])

    observed = {}

    @contextmanager
    def strict_transient(*, allow_pinned: bool = False):
        observed["allow_pinned"] = allow_pinned
        yield
        observed["live_trials_on_exit"] = sum(ref() is not None for ref in trial_refs)

    registry = SimpleNamespace(
        slot_groups={"geom": [(SimpleNamespace(), SimpleNamespace(implementation="global"))]},
        context=SimpleNamespace(
            shards=SimpleNamespace(index=torch.zeros(1, device="cpu")),
            coordinator=SimpleNamespace(),
        ),
        reduction=None,
        cache_root="cache",
    )

    results = slot_tuning.tune_local_slots(registry, session=object(), transient=strict_transient)
    assert results == [{"ok": 1}]
    assert observed == {"allow_pinned": False, "live_trials_on_exit": 0}


def test_step5_and_muse_spark_immutable_weights_use_persistent_storage_while_scale_scratch_survives(monkeypatch):
    """Blocker #1: all 5 Step-5 and Muse Spark immutable checkpoint weights allocate via persistent helpers."""
    from hyperflare_recipes.recipes.muse_spark import weights as muse_weights
    from hyperflare_recipes.recipes.step5 import vision_weights as step5_vision
    from hyperflare_recipes.recipes.step5 import weights as step5_weights

    persistent_calls: list[str] = []

    def track_zeros(shape, *, dtype=None, device=None):
        persistent_calls.append(f"zeros:{tuple(shape)}")
        return torch.zeros(shape, dtype=dtype, device=device)

    def track_empty(shape, *, dtype=None, device=None):
        persistent_calls.append(f"empty:{tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)}")
        return torch.empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(step5_weights, "persistent_zeros", track_zeros)
    monkeypatch.setattr(step5_vision, "persistent_empty", track_empty)
    monkeypatch.setattr(muse_weights, "persistent_zeros", track_zeros)
    monkeypatch.setattr(muse_weights, "persistent_empty", track_empty)
    monkeypatch.setattr(step5_weights, "allocated_tensor_bytes", lambda _device: 0)
    monkeypatch.setattr(muse_weights, "allocated_tensor_bytes", lambda _device: 0)

    # 1. Step-5 lm_head uses persistent_zeros while mutable scale_scratch survives strict transient exit
    s_loader = step5_weights.Step5WeightLoader.__new__(step5_weights.Step5WeightLoader)
    s_loader.device = torch.device("cpu")
    s_loader.shard = SimpleNamespace()
    s_loader.config = SimpleNamespace(vocabulary=4, hidden=8, vocabulary_partition=lambda _s: (0, 4, 8))
    src_head = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
    s_loader._sources = {"lm_head.weight": src_head}
    s_loader._session = SimpleNamespace(flush=lambda: None)
    s_loader._copy = lambda dst, src: dst.copy_(src)
    s_head = s_loader.head("lm_head.weight")
    assert s_head.shape == (8, 8)
    assert torch.equal(s_head[:4], src_head)
    assert torch.all(s_head[4:] == 0)

    # Verify Step-5 ModelWeights.load retains mutable scale_scratch across strict transient exit
    class _Step5Stub:
        def __init__(self, manifest, device, *, shard, progress=None, mtp=True, expert_scale_compression=None):
            self.config = SimpleNamespace(hidden=8, layers=0, text={"num_nextn_predict_layers": 0})
            self.scale_scratch = (torch.ones(16, dtype=torch.uint8),)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, extent=None):
            return torch.zeros((4, 8), dtype=torch.bfloat16)

        def norm(self, name, width):
            return torch.ones(width, dtype=torch.float32)

        def head(self, name):
            return s_head

    monkeypatch.setattr(step5_weights, "Step5WeightLoader", _Step5Stub)
    monkeypatch.setattr(step5_vision.VisionWeights, "load", classmethod(lambda cls, loader: "stub-vision"))
    s_storage = _RecordingStorage()
    s_loaded = step5_weights.ModelWeights.load(
        object(),
        torch.device("cpu"),
        shard=SimpleNamespace(partition=lambda width: (0, width)),
        mtp=False,
        expert_scale_compression="csf",
        core_storage=s_storage,
    )
    assert s_storage.calls == [False]
    assert len(s_loaded.scale_scratch) == 1 and int(s_loaded.scale_scratch[0].sum()) == 16

    # 2. Step-5 VisionWeights QKV weight and bias use persistent_empty
    class _VisionSources(dict):
        def __missing__(self, key):
            return torch.ones((4, 4) if "weight" in key else (4,), dtype=torch.bfloat16)

    def _queue_vision_tensor(name, *, dtype=None, extent=None, temporary=False):
        del dtype, extent, temporary
        return torch.ones((4, 4) if "weight" in name else (4,), dtype=torch.bfloat16)

    v_loader = SimpleNamespace(
        device=torch.device("cpu"),
        shard=SimpleNamespace(partition=lambda width, alignment=1: (0, width)),
        config=SimpleNamespace(
            hidden=4,
            vision={"layers": 1, "width": 4, "heads": 1, "intermediate_size": 4, "output_hidden_size": 4},
        ),
        _sources=_VisionSources({
            "vision_model.transformer.resblocks.0.attn.in_proj_weight": torch.ones((12, 4), dtype=torch.bfloat16),
            "vision_model.transformer.resblocks.0.attn.in_proj_bias": torch.ones((12,), dtype=torch.bfloat16),
        }),
        _session=SimpleNamespace(flush=lambda: None),
        _copy=lambda dst, src: dst.copy_(src),
        _queue_tensor=_queue_vision_tensor,
        load_tensor=lambda name, extent=None: _queue_vision_tensor(name, extent=extent),
    )
    # Restore real VisionWeights.load for direct persistent_empty test
    monkeypatch.undo()
    monkeypatch.setattr(step5_vision, "persistent_empty", track_empty)
    monkeypatch.setattr(muse_weights, "persistent_zeros", track_zeros)
    monkeypatch.setattr(muse_weights, "persistent_empty", track_empty)
    monkeypatch.setattr(step5_weights, "allocated_tensor_bytes", lambda _device: 0)
    monkeypatch.setattr(muse_weights, "allocated_tensor_bytes", lambda _device: 0)
    vw = step5_vision.VisionWeights.load(v_loader)
    assert vw.layers[0]["qkv"][0].shape == (12, 4)
    assert vw.layers[0]["qkv"][1].shape == (12,)

    # 3. Muse Spark lm_head uses persistent_zeros under strict core_storage.transient()
    class _MuseStub:
        def __init__(self, manifest, device, *, shard, progress=None):
            self.config = SimpleNamespace(hidden=6, layers=0, vocabulary_partition=lambda _s: (0, 3, 6))
            self._sources = {"lm_head.weight": torch.ones((3, 6), dtype=torch.bfloat16)}
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, extent=None):
            return torch.zeros((3, 6), dtype=torch.bfloat16)

        def _copy(self, dst, src):
            dst.copy_(src)

    monkeypatch.setattr(muse_weights, "MuseSparkWeightLoader", _MuseStub)
    m_storage = _RecordingStorage()
    m_loaded = muse_weights.ModelWeights.load(
        object(),
        torch.device("cpu"),
        shard=SimpleNamespace(partition=lambda width: (0, width)),
        core_storage=m_storage,
    )
    assert m_storage.calls == [False]
    assert m_loaded.head.shape == (6, 6)

    # 4. Muse Spark BF16 experts use persistent_empty
    monkeypatch.undo()
    monkeypatch.setattr(muse_weights, "persistent_empty", track_empty)
    m_loader = muse_weights.MuseSparkWeightLoader.__new__(muse_weights.MuseSparkWeightLoader)
    m_loader.device = torch.device("cpu")
    m_loader.shard = SimpleNamespace(partition=lambda width, alignment=1: (0, width))
    m_loader.config = SimpleNamespace(
        text={"num_local_experts": 2, "moe_hidden_size": 4, "moe_intermediate_size": 4},
        expert_format=lambda _layer: "bf16",
    )
    prefix = f"{muse_weights.PREFIX}.layers.0.mlp.experts"
    m_loader._sources = {
        prefix + ".gate_up_proj": torch.ones((2, 8, 4), dtype=torch.bfloat16),
        prefix + ".down_proj": torch.ones((2, 4, 4), dtype=torch.bfloat16),
    }
    m_loader._session = SimpleNamespace(flush=lambda: None)
    m_loader._copy = lambda dst, src: dst.copy_(src)
    experts = m_loader.load_experts(0)
    assert experts.gate_up.shape == (2, 8, 4)
    assert experts.down.shape == (2, 4, 4)

    assert "zeros:(8, 8)" in persistent_calls   # Step-5 lm_head
    assert "empty:(12, 4)" in persistent_calls  # Step-5 vision QKV weight
    assert "empty:(12,)" in persistent_calls    # Step-5 vision QKV bias
    assert "zeros:(6, 6)" in persistent_calls   # Muse Spark lm_head
    assert "empty:(2, 8, 4)" in persistent_calls  # Muse Spark BF16 gate_up
    assert "empty:(2, 4, 4)" in persistent_calls  # Muse Spark BF16 down


def test_deepseek41_assemble_reference_binds_draft_heads_under_strict_transient(monkeypatch):
    """Should Fix #1: _assemble_reference_prepared_model enters strict transient() for draft-head binding."""
    from hyperflare_recipes.components import markov_sampling as markov_mod
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_boot

    class _StopAfterBind(RuntimeError):
        pass

    events: list[tuple[str, object]] = []

    class _TrackingStorage:
        def transient(self, *, allow_pinned: bool = False):
            events.append(("enter_transient", allow_pinned))

            class _Ctx:
                def __enter__(self_inner):
                    return None

                def __exit__(self_inner, *exc):
                    events.append(("exit_transient", allow_pinned))
                    return False

            return _Ctx()

    class _StubModel:
        def __init__(self):
            self.experts = SimpleNamespace(mover=None)
            self.delivery = object()
            self.draft = SimpleNamespace(markov_w2=SimpleNamespace(weight=torch.ones((4, 4), dtype=torch.bfloat16)))
            self.lm_head = SimpleNamespace(weight=torch.arange(16, dtype=torch.bfloat16).view(4, 4))
            self.draft_head = None
            self.target_head = None
            self.markov_head = None

        def bind_draft_heads(self, *, draft_head=None, target_head=None, markov_head=None):
            events.append(("bind_draft_heads", True))
            self.draft_head = draft_head
            self.target_head = target_head
            self.markov_head = markov_head

        def bind_low_latency_fp8_projections(self, **kwargs):
            raise _StopAfterBind("stop after strict draft-head binding")

    monkeypatch.setattr(vocab_mod, "mxfp8_draft_head", lambda w: w.clone() * 2)
    monkeypatch.setattr(markov_mod, "fp8_markov_head", lambda w: w.clone() * 3)
    from hyperflare_recipes.recipes.deepseek41 import reference_model as ref_model

    monkeypatch.setattr(ref_model, "_restore_reference_process_globals", lambda *_a, **_kw: None)

    storage = _TrackingStorage()
    model = _StubModel()
    cfg = SimpleNamespace(
        devices=(0,),
        dspark=True,
        draft_tokens=1,
        mtp_only=False,
        draft_head_quantization="mxfp8",
        markov_head_quantization="fp8",
        batch_capacities=(1,),
        speculative_shapes=(),
        packed_speculative_depth_shapes=(),
        kernel_cache=None,
    )
    with pytest.raises(_StopAfterBind):
        ds41_boot._assemble_reference_prepared_model(
            model,
            config=cfg,
            metadata_path=None,
            snapshot_name="test-snapshot",
            identity="test",
            session=object(),
            core_storage=storage,
            sequence=None,
            frame=None,
            weights_bytes=0,
            tier_bytes=0,
            compute_sm_count=0,
        )

    # Production _assemble_reference_prepared_model must enter & exit strict transient(allow_pinned=False)
    # around _bind_reference_draft_heads without wrapping serving setup in transient(allow_pinned=True).
    assert events == [
        ("enter_transient", False),
        ("bind_draft_heads", True),
        ("exit_transient", False),
    ]
    assert torch.equal(model.draft_head, model.lm_head.weight * 2)
    assert model.target_head is model.draft_head
    assert torch.equal(model.markov_head, model.draft.markov_w2.weight * 3)


def test_step5_decoder_layer_packs_qkvg_and_sparse_norms_while_keeping_mxfp8_gate_up_temporary(monkeypatch):
    """Blocker #1: retained BF16 qkvg and sparse-indexer norms allocate persistently; BF16 gate_up stays temporary."""
    from hyperflare_recipes.recipes.step5 import weights as step5_weights

    persistent_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    load_tensor_dtypes: list[tuple[str, torch.dtype | None]] = []
    quantize_inputs: list[tuple[int, tuple[int, ...]]] = []

    def track_empty(shape, *, dtype, device):
        persistent_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(step5_weights, "persistent_empty", track_empty)
    monkeypatch.setattr(
        step5_weights,
        "quantize_bf16_linear_as_mxfp8",
        lambda tensor: (quantize_inputs.append((tensor.data_ptr(), tuple(tensor.shape))), ("mxfp8", tensor.shape))[1],
    )

    loader = step5_weights.Step5WeightLoader.__new__(step5_weights.Step5WeightLoader)
    loader.device = torch.device("cpu")
    loader.shard = SimpleNamespace(
        partition=lambda width, alignment=1: (0, width),
        replicated_partition=lambda count: (0, count),
    )
    loader.config = SimpleNamespace(
        text={
            "hidden_size": 8,
            "intermediate_size": 8,
            "share_expert_dim": 8,
            "moe_layer_list": (),
        },
        sparse={"proxy_dim": 4, "sparse_indexer_num_heads": 2, "num_provider_groups": 2},
        attention=lambda layer: SimpleNamespace(heads=2, kv_heads=2, dimension=4, window=-1),
        projection_format=lambda prefix: "bf16",
    )
    attn = "model.layers.0.self_attn"
    mlp = "model.layers.0.mlp"
    loader._sources = {
        f"{attn}.q_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        f"{attn}.k_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        f"{attn}.v_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        f"{attn}.g_proj.weight": torch.ones((2, 8), dtype=torch.bfloat16),
        f"{attn}.sparse_indexer_q.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        f"{attn}.sparse_indexer_k.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        f"{attn}.sparse_indexer_z.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        f"{attn}.sparse_indexer_w.weight": torch.ones((2, 8), dtype=torch.float32),
        f"{attn}.sparse_indexer_q_norm.weight": torch.ones((4,), dtype=torch.float32),
        f"{attn}.sparse_indexer_k_norm.weight": torch.ones((4,), dtype=torch.float32),
        f"{attn}.sparse_indexer_k_norm.bias": torch.ones((4,), dtype=torch.float32),
        f"{attn}.q_norm.weight": torch.ones((4,), dtype=torch.float32),
        f"{attn}.k_norm.weight": torch.ones((4,), dtype=torch.float32),
        "model.layers.0.input_layernorm.weight": torch.ones((8,), dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((8,), dtype=torch.float32),
        f"{mlp}.gate_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
        f"{mlp}.up_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
    }
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._copy = lambda dst, src: dst.copy_(src.to(dst.dtype))
    loader.load_linear = lambda prefix, columns=None: torch.ones((8, 8), dtype=torch.bfloat16)

    def stub_load_tensor(name, *, dtype=None, extent=None, temporary=False):
        load_tensor_dtypes.append((name, dtype))
        src = loader._sources[name]
        return torch.ones(src.shape, dtype=src.dtype if dtype is None else dtype)

    loader.load_tensor = stub_load_tensor
    loader._queue_tensor = stub_load_tensor

    layer = loader.load_layer(0)
    # qkvg (8+8+8+2+8+4+4+2 = 44 rows) allocated persistently; gate_up (16 rows) kept temporary for MXFP8 conversion.
    assert persistent_calls == [((44, 8), torch.bfloat16)]
    assert layer.qkvg.shape == (44, 8)
    assert len(quantize_inputs) == 1 and quantize_inputs[0][1] == (16, 8)
    assert layer.mlp.gate_up == ("mxfp8", (16, 8))
    # Sparse indexer norms converted directly into BF16 persistent destination via load_tensor(..., dtype=bfloat16).
    sparse_calls = {name: dt for name, dt in load_tensor_dtypes if "sparse_indexer_" in name}
    assert sparse_calls == {
        f"{attn}.sparse_indexer_q_norm.weight": torch.bfloat16,
        f"{attn}.sparse_indexer_k_norm.weight": torch.bfloat16,
        f"{attn}.sparse_indexer_k_norm.bias": torch.bfloat16,
    }
    assert all(t.dtype == torch.bfloat16 for t in layer.indexer.values())


def test_mimo_v2_decoder_qkv_and_grouped_projections_use_persistent_storage(monkeypatch):
    """Blocker #2: MiMo V2 load_qkv (with zero-filled padding), load_linear_group, and allocated_bytes."""
    from hyperflare_recipes.recipes.mimo_v2 import weights as mimo_weights

    zeros_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    empty_calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def track_zeros(shape, *, dtype, device):
        zeros_calls.append((tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype, device=device)

    def track_empty(shape, *, dtype, device):
        empty_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(mimo_weights, "persistent_zeros", track_zeros)
    monkeypatch.setattr(mimo_weights, "persistent_empty", track_empty)

    loader = mimo_weights.MiMoWeightLoader.__new__(mimo_weights.MiMoWeightLoader)
    loader.device = torch.device("cpu")
    class _Shard:
        def __init__(self, rank=0, world=1):
            self.rank, self.world = rank, world

    loader.shard = _Shard()
    # Two chunks: first chunk has 100 real rows padded to 128; second chunk has 128 real rows padded to 128.
    chunks = (
        SimpleNamespace(weight_rows=(0, 100), scale_rows=(0, 1), padded_rows=128),
        SimpleNamespace(weight_rows=(100, 228), scale_rows=(1, 2), padded_rows=128),
    )
    loader.config = SimpleNamespace(
        text={"hidden_size": 128},
        qkv_chunks=lambda layer, shard: chunks,
        projection_format=lambda prefix: "block_fp8",
    )
    qkv_prefix = "model.layers.0.self_attn.qkv_proj"
    loader._sources = {
        qkv_prefix + ".weight": torch.ones((228, 128), dtype=torch.float8_e4m3fn),
        qkv_prefix + ".weight_scale_inv": torch.full((2, 1), 2.5, dtype=torch.float32),
        "p.gate_proj.weight": torch.ones((128, 128), dtype=torch.float8_e4m3fn),
        "p.gate_proj.weight_scale_inv": torch.full((1, 1), 3.0, dtype=torch.float32),
        "p.up_proj.weight": torch.full((128, 128), 2.0, dtype=torch.float8_e4m3fn),
        "p.up_proj.weight_scale_inv": torch.full((1, 1), 4.0, dtype=torch.float32),
    }
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._copy = lambda dst, src: dst.copy_(src)

    qkv = loader.load_qkv(0)
    assert qkv.values.shape == (256, 128)
    assert qkv.scales.shape == (2, 1)
    # Zero-filled QKV padding in rows 100..128 must be preserved.
    assert torch.all(qkv.values[:100].float() == 1.0)
    assert torch.all(qkv.values[100:128].float() == 0.0)
    assert torch.all(qkv.values[128:256].float() == 1.0)
    assert torch.all(qkv.scales == 2.5)

    grouped = loader.load_linear_group(("p.gate_proj", "p.up_proj"))
    assert grouped.values.shape == (256, 128)
    assert grouped.scales.shape == (2, 1)
    assert torch.all(grouped.values[:128].float() == 1.0)
    assert torch.all(grouped.values[128:256].float() == 2.0)
    assert grouped.scales.flatten().tolist() == [3.0, 4.0]

    assert ((256, 128), torch.float8_e4m3fn) in zeros_calls
    assert ((2, 1), torch.float32) in empty_calls
    assert ((256, 128), torch.float8_e4m3fn) in empty_calls

    # Mismatched projection widths must fail fast before persistent_empty allocates.
    loader._sources["p.bad_proj.weight"] = torch.ones((128, 256), dtype=torch.float8_e4m3fn)
    loader._sources["p.bad_proj.weight_scale_inv"] = torch.ones((1, 2), dtype=torch.float32)
    prior_empty_count = len(empty_calls)
    with pytest.raises(ValueError, match="matching input column widths"):
        loader.load_linear_group(("p.gate_proj", "p.bad_proj"))
    assert len(empty_calls) == prior_empty_count

    # Verify MiMo ModelWeights.load reports allocated_tensor_bytes delta (counting packed storage).
    from hyperflare_recipes.recipes.mimo_v2 import vision_weights as mimo_vision

    class _MiMoStub:
        def __init__(self, manifest, device, *, shard, progress=None):
            self.config = SimpleNamespace(layers=0, text={"vocab_size": 64})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensors(self, names):
            return tuple(torch.zeros((4, 4), dtype=torch.bfloat16) for _ in names)

        def load_tensor(self, name, extent=None):
            return torch.zeros((64, 4), dtype=torch.bfloat16)

    mimo_bytes = iter((128, 8320))
    monkeypatch.setattr(mimo_weights, "MiMoWeightLoader", _MiMoStub)
    monkeypatch.setattr(mimo_vision.VisionWeights, "load", classmethod(lambda cls, *a, **kw: "vision"))
    monkeypatch.setattr(mimo_weights, "allocated_tensor_bytes", lambda device: next(mimo_bytes))
    loaded = mimo_weights.ModelWeights.load(
        SimpleNamespace(snapshot=Path("/unused")),
        torch.device("cpu"),
        shard=SimpleNamespace(partition=lambda width, alignment=1: (0, width)),
        dflash=False,
    )
    assert loaded.allocated_bytes == 8192


def test_muse_spark_bf16_residual_gates_load_directly_as_fp32(monkeypatch):
    """Should Fix #2: Muse Spark residual gates request dtype=torch.float32 directly without transient .float()."""
    from hyperflare_recipes.recipes.muse_spark import weights as muse_weights

    requested: list[tuple[str, torch.dtype | None]] = []

    loader = muse_weights.MuseSparkWeightLoader.__new__(muse_weights.MuseSparkWeightLoader)
    loader.device = torch.device("cpu")
    loader.shard = SimpleNamespace(
        partition=lambda width, alignment=1: (0, width),
        replicated_partition=lambda count: (0, count),
    )
    loader.config = SimpleNamespace(
        text={"hidden_size": 8, "moe_hidden_size": 8},
        attention=lambda layer: SimpleNamespace(heads=2, kv_heads=2, key_dim=4),
    )

    class _NoFloatTensor(torch.Tensor):
        def float(self, *args, **kwargs):
            raise AssertionError("residual gate must be loaded directly as FP32 without calling .float()")

    def stub_load_tensor(name, *, dtype=None, extent=None, temporary=False):
        requested.append((name, dtype))
        if dtype is None:
            return torch.ones((8,), dtype=torch.bfloat16).as_subclass(_NoFloatTensor)
        return torch.ones((8,), dtype=dtype)

    loader.load_tensor = stub_load_tensor
    loader._queue_tensor = stub_load_tensor
    loader.load_linear_group = lambda prefixes, row_ranges=None: torch.zeros((4, 8), dtype=torch.bfloat16)
    loader.load_linear = lambda prefix, rows=None, columns=None: torch.zeros((4, 8), dtype=torch.bfloat16)
    loader.load_experts = lambda layer: "experts"

    layer = loader.load_layer(0)
    assert getattr(layer, "attention_gate").dtype == torch.float32
    assert getattr(layer, "feedforward_gate").dtype == torch.float32
    gate_reqs = {name: dt for name, dt in requested if "residual_gate" in name}
    assert gate_reqs == {
        f"{muse_weights.PREFIX}.layers.0.post_attention_residual_gate.gate": torch.float32,
        f"{muse_weights.PREFIX}.layers.0.post_feedforward_residual_gate.gate": torch.float32,
    }


def test_mimo_v2_vision_and_draft_weights_route_retained_tensors_persistently(monkeypatch, tmp_path):
    """MiMo V2 VisionWeights.load and DraftWeights.load keep retained tensors out of transient pools."""
    from hyperflare_recipes.recipes.mimo_v2 import draft_weights as mimo_draft
    from hyperflare_recipes.recipes.mimo_v2 import vision_weights as mimo_vision

    vision_loads: list[tuple[str, bool]] = []
    vision_cat_shapes: list[tuple[int, ...]] = []
    vision_copy_shapes: list[tuple[int, ...]] = []

    class _StubVisionLoader:
        def __init__(self, manifest, device, *, prefixes=None, progress=None, progress_label=None):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensors(self, names, *, extents=None, temporary=False):
            if extents is None:
                extents = (None,) * len(names)
            return tuple(
                self.load_tensor(name, extent=extent, temporary=temporary)
                for name, extent in zip(names, extents, strict=True)
            )

        def load_tensor(self, name, *, extent=None, temporary=False):
            vision_loads.append((name, temporary))
            if name == "visual.patch_embed.proj.weight":
                return torch.ones((1280, 3, 2, 16, 16), dtype=torch.bfloat16)
            if name.endswith(".attn.qkv.weight"):
                rows = extent[0].stop - extent[0].start
                return torch.ones((rows, 1280), dtype=torch.bfloat16)
            if name.endswith(".attn.qkv.bias"):
                return torch.ones((extent.stop - extent.start,), dtype=torch.bfloat16)
            if name.endswith(".attn.sinks"):
                return torch.ones((extent.stop - extent.start,), dtype=torch.bfloat16)
            if name.endswith(".mlp.gate_proj.weight") or name.endswith(".mlp.up_proj.weight"):
                return torch.ones((extent[0].stop - extent[0].start, 1280), dtype=torch.bfloat16)
            if name.endswith(".mlp.down_proj.weight"):
                return torch.ones((1280, extent[1].stop - extent[1].start), dtype=torch.bfloat16)
            if name.endswith(".mlp.gate_proj.bias") or name.endswith(".mlp.up_proj.bias"):
                return torch.ones((extent.stop - extent.start,), dtype=torch.bfloat16)
            if name.endswith(".attn.proj.weight"):
                return torch.ones((1280, extent[1].stop - extent[1].start), dtype=torch.bfloat16)
            if name.endswith(".merger.mlp.0.weight"):
                return torch.ones((extent[0].stop - extent[0].start, 5120), dtype=torch.bfloat16)
            if name.endswith(".merger.mlp.2.weight"):
                return torch.ones((1280, extent[1].stop - extent[1].start), dtype=torch.bfloat16)
            return torch.ones((1280,), dtype=torch.bfloat16)

    def track_vision_cat(tensors, dim=0):
        out = torch.cat(tensors, dim=dim)
        vision_cat_shapes.append(tuple(out.shape))
        return out

    def track_vision_copy(tensor):
        out = tensor.clone()
        vision_copy_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(mimo_vision, "DirectWeightLoader", _StubVisionLoader)
    monkeypatch.setattr(mimo_vision, "persistent_cat", track_vision_cat)
    monkeypatch.setattr(mimo_vision, "persistent_copy", track_vision_copy)

    shard = SimpleNamespace(
        partition=lambda width, alignment=1: (0, width),
        replicated_partition=lambda count: (0, count),
    )
    vision_cfg = {
        "hidden_size": 1280,
        "vision_config": {
            "hidden_size": 1280,
            "num_heads": 32,
            "num_key_value_heads": 8,
            "qk_channels": 64,
            "kv_channels": 64,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "patch_size": 16,
            "out_hidden_size": 1280,
            "hidden_act": "silu",
            "intermediate_size": 256,
            "depth": 1,
            "use_sink": True,
            "fullatt_block_indexes": [],
        },
    }
    vw = mimo_vision.VisionWeights.load(object(), vision_cfg, torch.device("cpu"), shard)
    assert vw.layers[0].qkv.shape == (3072, 1280)
    assert vw.layers[0].qkv_bias.shape == (3072,)
    assert vw.layers[0].sink.shape == (32,) and vw.layers[0].sink.dtype == torch.float32
    assert vw.layers[0].mlp.gate_up.shape == (512, 1280)
    assert vw.layers[0].gate_up_bias.shape == (512,)
    assert vision_cat_shapes == [(3072, 1280), (3072,), (512, 1280), (512,)]
    assert vision_copy_shapes == [(32,)]
    temp_names = {name for name, temporary in vision_loads if temporary}
    assert temp_names == {
        "visual.blocks.0.attn.qkv.weight",
        "visual.blocks.0.attn.qkv.bias",
        "visual.blocks.0.attn.sinks",
        "visual.blocks.0.mlp.gate_proj.weight",
        "visual.blocks.0.mlp.up_proj.weight",
        "visual.blocks.0.mlp.gate_proj.bias",
        "visual.blocks.0.mlp.up_proj.bias",
    }

    draft_loads: list[tuple[str, bool]] = []
    draft_cat_shapes: list[tuple[int, ...]] = []
    draft_empty_shapes: list[tuple[int, ...]] = []

    class _StubDraftLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            self.device = device
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _require_open(self):
            return None

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            if extent is None and not name.endswith(".attention_sink_bias") and not temporary:
                draft_loads.append((name, False))
                return torch.ones((64,), dtype=dtype or torch.bfloat16)
            return self.load_tensor(name, dtype=dtype, extent=extent, temporary=temporary)

        def load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            draft_loads.append((name, temporary))
            if name.endswith(".attention_sink_bias"):
                return torch.ones((extent.stop - extent.start,), dtype=dtype or torch.float32)
            rows = extent[0].stop - extent[0].start if extent[0].start is not None else 64
            cols = extent[1].stop - extent[1].start if extent[1].start is not None else 64
            return torch.ones((rows, cols), dtype=torch.bfloat16)

        def load_tensors(self, names, *, extents=None, temporary=False):
            if extents is None:
                extents = (None,) * len(names)
            return tuple(
                self.load_tensor(name, extent=extent, temporary=temporary)
                if extent is not None or temporary
                else (draft_loads.append((name, False)) or torch.ones((64,), dtype=torch.bfloat16))
                for name, extent in zip(names, extents, strict=True)
            )

    def track_draft_cat(tensors, dim=0):
        out = torch.cat(tensors, dim=dim)
        draft_cat_shapes.append(tuple(out.shape))
        return out

    def track_draft_empty(shape, dtype, device):
        draft_empty_shapes.append(tuple(shape))
        return torch.empty(shape, dtype=dtype, device=device)

    torch.save({"mask_token_id": 7, "embedding": torch.full((64,), 2.0, dtype=torch.bfloat16)}, tmp_path / "mask_embedding.pt")
    monkeypatch.setattr(mimo_draft, "inspect_indexed_checkpoint", lambda snapshot: object())
    monkeypatch.setattr(mimo_draft, "DirectWeightLoader", _StubDraftLoader)
    monkeypatch.setattr(mimo_draft, "persistent_cat", track_draft_cat)
    monkeypatch.setattr(mimo_draft, "persistent_empty", track_draft_empty)

    draft_cfg = SimpleNamespace(
        text={"hidden_size": 64, "intermediate_size": 128},
        attention=SimpleNamespace(heads=2, kv_heads=1, key_dim=16, value_dim=16, sinks=True),
        layers=1,
        noise_token=7,
    )
    dw = mimo_draft.DraftWeights.load(tmp_path, draft_cfg, torch.device("cpu"), shard)
    assert dw.layers[0].qkv.shape == (64, 64)
    assert dw.layers[0].mlp.gate_up.shape == (256, 64)
    assert dw.context_kv.shape == (32, 64)
    assert dw.mask_embedding.shape == (64,) and torch.all(dw.mask_embedding == 2.0)
    assert draft_cat_shapes == [(64, 64), (256, 64), (32, 64)]
    assert draft_empty_shapes == [(64,)]
    draft_temp_names = {name for name, temporary in draft_loads if temporary}
    assert draft_temp_names == {
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
    }


def test_retained_storage_context_delegates_to_active_core_storage(monkeypatch):
    """Shared retained_storage_context() enters CoreStorage.retained_storage() when active."""
    from hyperflare_recipes.components import weights as shared_weights

    events: list[str] = []

    class _FakeStorage:
        @contextmanager
        def retained_storage(self):
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    monkeypatch.setattr(shared_weights, "active_core_storage", lambda: None)
    with shared_weights.retained_storage_context():
        events.append("none-body")

    monkeypatch.setattr(shared_weights, "active_core_storage", lambda: _FakeStorage())
    with shared_weights.retained_storage_context():
        events.append("active-body")

    assert events == ["none-body", "enter", "active-body", "exit"]
