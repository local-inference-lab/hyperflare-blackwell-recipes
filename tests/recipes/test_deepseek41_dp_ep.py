# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 DP-Attention + EP-MoE (--dp-ep)."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from ignition import planning
from ignition.declaration import Checkpoint
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters

from hyperflare_recipes.components.collectives import (
    PreparedEpAllToAll,
    create_ep_all_to_all_runtime,
)
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.config import (
    EP_NUM_BANKS,
    dp_ep_collective_bytes,
    dp_ep_replicated_weights_bytes,
)
from hyperflare_recipes.recipes.deepseek41.decoder import (
    PreparedLayer,
    _choose_ep_strip_tokens,
)
from hyperflare_recipes.recipes.deepseek41.engram import Tables, _coalesce_row_ranges
from hyperflare_recipes.recipes.deepseek41.recipe import (
    EP_MAX_LOCAL_TOKENS,
    RECIPE,
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
)
from hyperflare_recipes.recipes.deepseek41.weights import ep_expert_indices


def test_dp_ep_parameters_defaults_validation_and_serialization(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    default = DeepSeek41Parameters()
    assert default.dp_ep is False
    assert default.ep_dispatch_codec == "mxfp8"
    assert default.ep_combine_codec == "bf16"
    assert default.ep_expert_layout == "interleaved"
    assert default.ep_hetero_recv_tokens == 0
    assert "dp_ep" not in default.to_dict()
    assert "ep_max_local_tokens" not in default.to_dict()
    assert default.effective_ep_max_local_tokens(4) == 0
    ctx = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    default_manifest_keys = {key for key, _, _ in default.manifest_parameters(ctx)}
    assert not (
        default_manifest_keys
        & {
            "dp_ep",
            "ep_dispatch_codec",
            "ep_combine_codec",
            "ep_expert_layout",
            "ep_hetero_recv_tokens",
            "ep_max_local_tokens",
        }
    )

    enabled = DeepSeek41Parameters(
        dp_ep=True,
        ep_dispatch_codec="mxfp8",
        ep_combine_codec="bf16",
        ep_expert_layout="contiguous",
        ep_hetero_recv_tokens=8192,
    )
    payload = enabled.to_dict(ctx)
    assert payload["dp_ep"] is True
    assert payload["ep_dispatch_codec"] == "mxfp8"
    assert payload["ep_combine_codec"] == "bf16"
    assert payload["ep_expert_layout"] == "contiguous"
    assert payload["ep_hetero_recv_tokens"] == 8192
    assert payload["ep_max_local_tokens"] == EP_MAX_LOCAL_TOKENS

    manifest_entries = {key: (scope, value) for key, scope, value in enabled.manifest_parameters(ctx)}
    assert manifest_entries["dp_ep"] == (ParameterScope.DEPLOYMENT, True)
    assert manifest_entries["ep_dispatch_codec"] == (ParameterScope.COMBINE, "mxfp8")
    assert manifest_entries["ep_combine_codec"] == (ParameterScope.COMBINE, "bf16")
    assert manifest_entries["ep_expert_layout"] == (ParameterScope.TARGET_WEIGHT, "contiguous")
    assert manifest_entries["ep_hetero_recv_tokens"] == (ParameterScope.DEPLOYMENT, 8192)
    assert manifest_entries["ep_max_local_tokens"] == (ParameterScope.DEPLOYMENT, EP_MAX_LOCAL_TOKENS)

    enabled_no_hetero = DeepSeek41Parameters(dp_ep=True)
    manifest_no_hetero = {
        key: (scope, value) for key, scope, value in enabled_no_hetero.manifest_parameters(ctx)
    }
    assert manifest_no_hetero["dp_ep"] == (ParameterScope.DEPLOYMENT, True)
    assert manifest_no_hetero["ep_combine_codec"] == (ParameterScope.COMBINE, "bf16")
    assert manifest_no_hetero["ep_max_local_tokens"] == (ParameterScope.DEPLOYMENT, EP_MAX_LOCAL_TOKENS)
    assert manifest_no_hetero["ep_hetero_recv_tokens"] == (ParameterScope.DEPLOYMENT, 0)

    enabled.validate(ctx)
    with pytest.raises(UsageError, match="--dp-ep is not supported at world size 3"):
        enabled.validate(
            ParameterContext(world_size=3, gpus=(SimpleNamespace(capability=(12, 0)),) * 3)
        )
    with pytest.raises(UsageError, match="SM103"):
        enabled.validate(
            ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(10, 3)),) * 4)
        )
    with pytest.raises(UsageError, match="--enable-offload cannot accompany --dp-ep"):
        DeepSeek41Parameters(
            dp_ep=True,
            tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
        ).validate(ctx)
    with pytest.raises(UsageError, match="--offload-extents-dir cannot accompany --dp-ep"):
        DeepSeek41Parameters(
            dp_ep=True,
            tiered_moe_offload=TieredMoeOffloadParameters(extents_dir="/tmp/extents"),
        ).validate(ctx)
    tmx_checkpoint = DeepSeek41Checkpoint(
        **{item.name: getattr(RECIPE.checkpoints[0], item.name) for item in fields(Checkpoint)},
        trellismx_sidecar_bytes=1 << 30,
    )
    with pytest.raises(UsageError, match="TrellisMX sidecar"):
        enabled.validate(
            ParameterContext(
                world_size=4,
                gpus=(SimpleNamespace(capability=(12, 0)),) * 4,
                checkpoint=tmx_checkpoint,
            )
        )
    with pytest.raises(ValueError, match="2/4/8 GPUs with --dp-ep"):
        PreparationConfig(parameters=enabled, devices=(0, 1, 2))
    with pytest.raises(ValueError, match="extents_dir cannot accompany dp_ep"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(
                dp_ep=True,
                tiered_moe_offload=TieredMoeOffloadParameters(extents_dir="/tmp/extents"),
            ),
            devices=(0, 1, 2, 3),
        )
    with pytest.raises(ValueError, match="TrellisMX sidecars cannot accompany dp_ep"):
        PreparationConfig(
            parameters=enabled,
            devices=(0, 1, 2, 3),
            trellismx_sidecar_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match="TrellisMX sidecars cannot accompany dp_ep"):
        from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

        DeepSeekWeightLoader(
            SimpleNamespace(snapshot=None, metadata_path=None),
            torch.device("cpu"),
            shard=TensorParallelShard(0, 4),
            trellismx_source=object(),
            dp_ep=True,
        )
    with pytest.raises(ValueError, match="lcm_shards cannot accompany dp_ep"):
        from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

        DeepSeekWeightLoader(
            SimpleNamespace(snapshot=None, metadata_path=None),
            torch.device("cpu"),
            shard=TensorParallelShard(0, 4),
            lcm_shards=12,
            trellismx_source=None,
            dp_ep=True,
        )

    # Multi-host, RoCE, and DFly2 rejections in DeepSeek41Parameters.validate() and PreparationConfig.
    with pytest.raises(UsageError, match="single-host PCIe"):
        DeepSeek41Parameters(dp_ep=True, multi_host=True).validate(ctx)
    with pytest.raises(UsageError, match="single-host PCIe"):
        DeepSeek41Parameters(dp_ep=True, roce_ring=True).validate(ctx)
    with pytest.raises(UsageError, match="single-host PCIe"):
        DeepSeek41Parameters(dp_ep=True, roce_chain=True).validate(ctx)
    with pytest.raises(UsageError, match="dfly2"):
        DeepSeek41Parameters(
            dp_ep=True,
            speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=5, method="dfly2"),
        ).validate(ctx)
    with pytest.raises(ValueError, match="single-host PCIe"):
        PreparationConfig(
            parameters=enabled,
            devices=(0, 0, 0, 0),
            hosts=("h0", "h1", "h2", "h3"),
        )
    with pytest.raises(ValueError, match="single-host PCIe"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dp_ep=True, roce_ring=True),
            devices=(0, 1, 2, 3),
        )
    with pytest.raises(ValueError, match="single-host PCIe"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dp_ep=True, multi_host=True),
            devices=(0, 1, 2, 3),
        )
    # Direct PreparationConfig defense-in-depth rejects incompatible flags even if parameter __post_init__ is bypassed.
    for bad_field, bad_value, match in (
        ("row_shard_prefill", True, "row_shard_prefill"),
        ("row_shard_attention", True, "row_shard_attention"),
        ("vocabulary_parallel_sampling", True, "vocabulary_parallel_sampling"),
    ):
        bypassed = object.__new__(DeepSeek41Parameters)
        for f in fields(DeepSeek41Parameters):
            object.__setattr__(bypassed, f.name, getattr(enabled, f.name))
        object.__setattr__(bypassed, bad_field, bad_value)
        if bad_field == "row_shard_attention":
            object.__setattr__(bypassed, "row_shard_prefill", True)
        with pytest.raises(ValueError, match=match):
            PreparationConfig(parameters=bypassed, devices=(0, 1, 2, 3))
    dfly_params = DeepSeek41Parameters(
        dp_ep=True,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=5,
            method="dfly2",
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
    )
    with pytest.raises(ValueError, match="DFly2 cannot accompany dp_ep"):
        PreparationConfig(parameters=dfly_params, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dfly2")

    with pytest.raises(ValueError, match="--ep-hetero-recv-tokens requires --dp-ep"):
        DeepSeek41Parameters(ep_hetero_recv_tokens=4096)
    with pytest.raises(ValueError, match="cannot be combined"):
        DeepSeek41Parameters(dp_ep=True, row_shard_prefill=True)
    with pytest.raises(ValueError, match="vocabulary-parallel"):
        DeepSeek41Parameters(dp_ep=True, vocabulary_parallel_sampling=True)
    with pytest.raises(ValueError, match="ep_dispatch_codec"):
        DeepSeek41Parameters(dp_ep=True, ep_dispatch_codec="mxfp4")
    with pytest.raises(ValueError, match="ep_combine_codec"):
        DeepSeek41Parameters(dp_ep=True, ep_combine_codec="fp4")
    with pytest.raises(ValueError, match="ep_expert_layout"):
        DeepSeek41Parameters(dp_ep=True, ep_expert_layout="random")


@pytest.mark.parametrize("total_experts", [384, 128])
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("layout", ["interleaved", "contiguous"])
def test_ep_expert_indices_partition_disjointly(total_experts: int, world: int, layout: str):
    shards = [ep_expert_indices(total_experts, r, world, layout) for r in range(world)]
    assert all(len(s) == total_experts // world for s in shards)
    union = [idx for s in shards for idx in s]
    assert sorted(union) == list(range(total_experts))
    if layout == "interleaved":
        assert shards[0][:3] == (0, world, 2 * world)
        assert shards[1][:3] == (1, world + 1, 2 * world + 1)
    else:
        per = total_experts // world
        assert shards[0][0] == 0 and shards[0][-1] == per - 1
        assert shards[1][0] == per and shards[1][-1] == 2 * per - 1


def test_choose_ep_strip_tokens_minimizes_strips_and_bounds_tails():
    assert _choose_ep_strip_tokens(64, 4096) == 64
    assert _choose_ep_strip_tokens(4096, 4096) == 4096
    assert _choose_ep_strip_tokens(8192, 4096) == 4096
    assert _choose_ep_strip_tokens(16384, 4096) == 4096
    assert _choose_ep_strip_tokens(6144, 4096) == 3072
    # Non-divisible 64-aligned and prime token counts stay at ceil(tokens / cap) strips instead of blowing up.
    assert _choose_ep_strip_tokens(16448, 4096) == 4096
    assert (16448 + 4096 - 1) // _choose_ep_strip_tokens(16448, 4096) == 5
    assert _choose_ep_strip_tokens(262336, 4096) == 4096
    assert (262336 + 4096 - 1) // _choose_ep_strip_tokens(262336, 4096) == 65
    assert _choose_ep_strip_tokens(4099, 4096) == 4096
    assert (4099 + 4096 - 1) // _choose_ep_strip_tokens(4099, 4096) == 2


def test_run_dp_ep_ffn_handles_padded_tail_strip_and_steering():
    class _FakeEpA2A:
        def __init__(self, strip_tokens: int):
            self.strip_tokens = strip_tokens
            self.dispatches: list[tuple[tuple[int, ...], torch.Tensor, torch.Tensor, int | None]] = []
            self.combines: list[int | None] = []
            self._live_cache: dict[int, torch.Tensor] = {}

        def live_count_tensor(self, count: int) -> torch.Tensor:
            return self._live_cache.setdefault(count, torch.tensor([count], dtype=torch.int32))

        def start_dispatch(self, norm_s, ids_s, weights_s, *, live_local=None, dependencies=()):
            self.dispatches.append(
                (tuple(norm_s.shape), ids_s.clone(), weights_s.clone(), None if live_local is None else int(live_local.item()))
            )
            return (norm_s, ids_s, weights_s, live_local)

        def finish_dispatch(self, pending, *, dependencies=()):
            norm_s, ids_s, weights_s, _ = pending
            return norm_s, None, ids_s, weights_s

        def combine(self, ep_out, *, addend=None, live_local=None):
            self.combines.append(None if live_local is None else int(live_local.item()))
            return ep_out + addend

    layer = object.__new__(PreparedLayer)
    layer.ep_strip_tokens = 4
    layer.ep_num_strips = 3  # 10 tokens -> strips of 4, 4, and padded tail 2
    layer.ep_a2a = _FakeEpA2A(4)
    layer.ep_tail_live = layer.ep_a2a.live_count_tensor(2)
    layer.shared = lambda x: x * 2.0
    layer.experts = lambda vals, ids, weights, a_scales=None: vals * 3.0

    norm = torch.arange(10 * 8, dtype=torch.float32).view(10, 8)
    ids = torch.full((10, 2), 7, dtype=torch.int32)
    weights = torch.full((10, 2), 0.5, dtype=torch.float32)

    out_with_live = layer._run_dp_ep_ffn(
        norm, ids, weights, live_local=torch.tensor([9], dtype=torch.int32)
    )
    assert out_with_live.shape == (10, 8)
    assert torch.equal(out_with_live, norm * 5.0)
    assert [d[0] for d in layer.ep_a2a.dispatches] == [(4, 8), (4, 8), (4, 8)]
    assert [d[3] for d in layer.ep_a2a.dispatches] == [4, 4, 1]
    assert layer.ep_a2a.combines == [4, 4, 1]
    # Tail strip padded rows [2:4] must carry -1 expert IDs and 0.0 routing weights.
    assert layer.ep_a2a.dispatches[2][1][2:].tolist() == [[-1, -1], [-1, -1]]
    assert layer.ep_a2a.dispatches[2][2][2:].tolist() == [[0.0, 0.0], [0.0, 0.0]]

    # When live_local is omitted, the tail strip must clamp to the cached persistent tail length (2), not strip width (4).
    layer.ep_a2a.dispatches.clear()
    layer.ep_a2a.combines.clear()
    out_default_live = layer._run_dp_ep_ffn(norm, ids, weights, live_local=None)
    assert out_default_live.shape == (10, 8)
    assert torch.equal(out_default_live, norm * 5.0)
    assert [d[3] for d in layer.ep_a2a.dispatches] == [None, None, 2]
    assert layer.ep_a2a.combines == [None, None, 2]

    # Steering token_scale pads cleanly on the tail strip without shape mismatch.
    steering_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    with patch(
        "hyperflare_recipes.recipes.deepseek41.decoder.steer_shared_expert",
        lambda shared_s, _steering, scale_s: (steering_calls.append((tuple(shared_s.shape), tuple(scale_s.shape))) or shared_s),
    ):
        out_steered = layer._run_dp_ep_ffn(
            norm, ids, weights, steering=object(), token_scale=torch.ones((10,), dtype=torch.float32)
        )
    assert out_steered.shape == (10, 8)
    assert steering_calls == [((4, 8), (4,)), ((4, 8), (4,)), ((4, 8), (4,))]


def test_prepared_ep_all_to_all_hetero_capacity_codecs_and_overlap_anchor():
    class _StubRuntime:
        world_size = 4
        max_local_tokens = 4096
        device = torch.device("cpu")

        def __init__(self, hidden_size: int = 5120, topk: int = 6, dtype: torch.dtype = torch.float8_e4m3fn):
            self._hidden_size = hidden_size
            self._topk = topk
            self._dtype = dtype

        def dispatch_buffers(self, max_ep_tokens: int):
            return _make_ep_dispatch_buffers(max_ep_tokens, self._hidden_size, self._topk, dtype=self._dtype)

    op_default = PreparedEpAllToAll(
        _StubRuntime(),
        max_local_tokens=64,
        hidden_size=5120,
        topk=6,
        max_ep_tokens=8192,
    )
    assert op_default.dispatch_codec == "mxfp8"
    assert op_default.max_ep_tokens == 8192
    assert op_default.uses_prequantized_scales is True
    assert op_default.ep_values.shape == (8192, 5120)
    assert op_default.ep_values.dtype == torch.float8_e4m3fn
    assert op_default.ep_scales.shape == (8192, 160)

    op_bf16 = PreparedEpAllToAll(
        _StubRuntime(dtype=torch.bfloat16),
        max_local_tokens=64,
        hidden_size=5120,
        topk=6,
        dispatch_codec="bf16",
    )
    assert op_bf16.max_ep_tokens == 256
    assert op_bf16.uses_prequantized_scales is False
    assert op_bf16.ep_values.dtype == torch.bfloat16
    assert op_bf16.ep_scales is None

    # Async start_dispatch must emit an order_barrier anchoring source against _token.
    fake_workspace = SimpleNamespace(overlap=True, auxiliary_stream=SimpleNamespace(cuda_stream=42))
    op_async = PreparedEpAllToAll(
        _StubRuntime(hidden_size=128, topk=2),
        max_local_tokens=8,
        hidden_size=128,
        topk=2,
        workspace=fake_workspace,
    )
    barriers: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    src = torch.empty((8, 128), dtype=torch.bfloat16)
    ids = torch.zeros((8, 2), dtype=torch.int32)
    wts = torch.ones((8, 2), dtype=torch.float32)
    with (
        patch("hyperflare_recipes.components.collectives._ep_dispatch_start", lambda *a: None),
        patch(
            "hyperflare_recipes.components.collectives.order_barrier",
            lambda anchor, deps: barriers.append((anchor, list(deps))),
        ),
    ):
        op_async.start_dispatch(src, ids, wts)
    assert len(barriers) == 1
    assert barriers[0][0] is src
    assert barriers[0][1] == [op_async._token]


def test_prepared_resume_uses_rank_local_world_size_when_runtime_absent():
    captured_worlds: list[int] = []

    class _FakeResumeState:
        def __init__(self, *args, world_size, **kwargs):
            captured_worlds.append(world_size)
            self.validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.hidden = torch.zeros((1, 16), dtype=torch.bfloat16)

        def functional(self):
            return self

    class _FakeOp:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        head=torch.zeros((32, 16), dtype=torch.bfloat16),
    )
    requests = SimpleNamespace(vocab_size=32)
    pool = SimpleNamespace(backing=torch.empty(0), last_hidden=torch.zeros((4, 16)))
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros((4,), dtype=torch.int32),
        row_generations=torch.zeros((4,), dtype=torch.int64),
        live_rows=torch.zeros((1,), dtype=torch.int32),
        request_state_rows=torch.zeros((4,), dtype=torch.int32),
    )

    with (
        patch("hyperflare_recipes.components.paged_resume.PreparedResumeState", _FakeResumeState),
        patch("hyperflare_recipes.components.paged_resume.PreparedAllReduce", _FakeOp),
        patch("hyperflare_recipes.components.paged_resume.PreparedVocabularyProjection", _FakeOp),
        patch("hyperflare_recipes.components.paged_resume.PreparedSampling", _FakeOp),
        patch("hyperflare_recipes.components.paged_resume.prepare_sampling_broadcast", lambda *a, **kw: None),
    ):
        PreparedResume(
            weights, requests, pool, inputs, None, None, None,
            rows=1, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="resume-dp-ep",
        )
        PreparedResume(
            weights, requests, pool, inputs, None, None, None,
            rows=1, runtime=object(), vocabulary_runtime=None,
            coordinator=None, session=None, name="resume-tp4",
        )
    assert captured_worlds == [1, 4]


def test_prepared_generation_handles_local_only_vocabulary_projection_and_preserves_gathered_broadcast():
    class _FakeLinear:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, **kwargs):
            return self

    class _FakeGather:
        def __init__(self, local_output, gathered, *, runtime, **kwargs):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    class _FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeSampling:
        def __init__(self, *args, **kwargs):
            self.broadcast = None

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeBatch:
        def __init__(self, rows: int, vocab: int):
            self.rows = rows
            self.requests = SimpleNamespace(vocab_size=vocab)
            self.validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.inputs = SimpleNamespace(
                row_slot_ids=torch.zeros((rows,), dtype=torch.int32),
                row_generations=torch.zeros((rows,), dtype=torch.int64),
                live_rows=torch.zeros((1,), dtype=torch.int32),
                sample_enabled=torch.ones((rows,), dtype=torch.bool),
            )
            self.metadata = SimpleNamespace()

        def functional(self):
            return self

    vocab_runtime = SimpleNamespace(world_size=4)
    broadcast_calls: list[object] = []

    def _record_broadcast(completion, *, runtime, **kwargs):
        broadcast_calls.append(runtime)
        completion.broadcast = runtime

    hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
    full_head = torch.zeros((32, 16), dtype=torch.bfloat16)
    sharded_head = torch.zeros((8, 16), dtype=torch.bfloat16)
    full_logits = torch.zeros((2, 32), dtype=torch.float32)
    sharded_local = torch.zeros((2, 8), dtype=torch.float32)

    with (
        patch("hyperflare_recipes.components.vocabulary.UnquantizedProjection", _FakeLinear),
        patch("hyperflare_recipes.components.vocabulary.PreparedAllGather", _FakeGather),
        patch("hyperflare_recipes.components.paged_generation.PreparedAllReduce", _FakeAllReduce),
        patch("hyperflare_recipes.components.paged_generation.PreparedSampling", _FakeSampling),
        patch("hyperflare_recipes.components.paged_generation.prepare_sampling_broadcast", _record_broadcast),
    ):
        local_head = PreparedVocabularyProjection(
            hidden,
            full_head,
            full_logits,
            full_logits,
            runtime=None,
            coordinator=None,
            session=None,
            name="dp_ep.head",
            gather=False,
        )
        assert local_head.local_only is True
        assert not hasattr(local_head, "gather")

        decoder_dp_ep = SimpleNamespace(
            head=local_head,
            scratch=SimpleNamespace(logits=full_logits),
            weights=SimpleNamespace(draft=None),
            auxiliary=None,
            pool=None,
            release_outputs=lambda: None,
        )
        gen_dp_ep = PreparedGeneration(
            decoder_dp_ep,
            _FakeBatch(2, 32),
            None,
            None,
            None,
            runtime=None,
            coordinator=None,
            session=None,
            name="terminal_prefill256.generation",
            workspace=None,
            sample=True,
        )
        assert gen_dp_ep.completion.broadcast is None
        assert broadcast_calls == []

        gathered_head = PreparedVocabularyProjection(
            hidden,
            sharded_head,
            sharded_local,
            full_logits,
            runtime=vocab_runtime,
            coordinator=None,
            session=None,
            name="tp4.head",
            gather=True,
        )
        assert gathered_head.local_only is False
        assert gathered_head.gather.runtime is vocab_runtime

        decoder_tp4 = SimpleNamespace(
            head=gathered_head,
            scratch=SimpleNamespace(logits=full_logits),
            weights=SimpleNamespace(draft=None),
            auxiliary=None,
            pool=None,
            release_outputs=lambda: None,
        )
        gen_tp4 = PreparedGeneration(
            decoder_tp4,
            _FakeBatch(2, 32),
            None,
            None,
            None,
            runtime=object(),
            coordinator=None,
            session=None,
            name="tp4-terminal_prefill256.generation",
            workspace=None,
            sample=True,
        )
        assert gen_tp4.completion.broadcast is vocab_runtime
        assert broadcast_calls == [vocab_runtime]


def test_prepared_resume_local_only_reuses_logits_skips_broadcast_and_rejects_sharded_head():
    class _FakeResumeState:
        def __init__(self, *args, world_size, **kwargs):
            self.validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
            self.hidden = torch.zeros((2, 16), dtype=torch.bfloat16)

        def functional(self):
            return self

    class _FakeLinear:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, **kwargs):
            return self

    class _FakeGather:
        def __init__(self, local_output, gathered, *, runtime, **kwargs):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    class _FakeOp:
        def __init__(self, *args, **kwargs):
            self.broadcast = None

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    proj_calls: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
    real_vocab_proj = PreparedVocabularyProjection

    def _recording_vocab_proj(source, weight, local_output, output, **kwargs):
        proj_calls.append((local_output, output, bool(kwargs.get("gather", True))))
        return real_vocab_proj(source, weight, local_output, output, **kwargs)

    broadcast_calls: list[object] = []

    def _record_broadcast(completion, *, runtime, **kwargs):
        broadcast_calls.append(runtime)
        completion.broadcast = runtime

    requests = SimpleNamespace(vocab_size=32)
    pool = SimpleNamespace(backing=torch.empty(0), last_hidden=torch.zeros((4, 16)))
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros((4,), dtype=torch.int32),
        row_generations=torch.zeros((4,), dtype=torch.int64),
        live_rows=torch.zeros((1,), dtype=torch.int32),
        request_state_rows=torch.zeros((4,), dtype=torch.int32),
    )
    full_weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        head=torch.zeros((32, 16), dtype=torch.bfloat16),
    )
    sharded_weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        head=torch.zeros((8, 16), dtype=torch.bfloat16),
    )
    vocab_runtime = SimpleNamespace(world_size=4)

    with (
        patch("hyperflare_recipes.components.vocabulary.UnquantizedProjection", _FakeLinear),
        patch("hyperflare_recipes.components.vocabulary.PreparedAllGather", _FakeGather),
        patch("hyperflare_recipes.components.paged_resume.PreparedResumeState", _FakeResumeState),
        patch("hyperflare_recipes.components.paged_resume.PreparedAllReduce", _FakeOp),
        patch("hyperflare_recipes.components.paged_resume.PreparedVocabularyProjection", _recording_vocab_proj),
        patch("hyperflare_recipes.components.paged_resume.PreparedSampling", _FakeOp),
        patch("hyperflare_recipes.components.paged_resume.prepare_sampling_broadcast", _record_broadcast),
    ):
        resume_local = PreparedResume(
            full_weights, requests, pool, inputs, None, None, None,
            rows=2, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="resume-dp-ep",
            logits_dtype=torch.float32, gather=False,
        )
        assert resume_local.projection.local_only is True
        assert not hasattr(resume_local.projection, "gather")
        assert resume_local.completion.broadcast is None
        assert broadcast_calls == []
        local_buf, out_buf, gather_flag = proj_calls[0]
        assert gather_flag is False
        assert local_buf is out_buf
        assert out_buf.shape == (2, 32)

        resume_tp = PreparedResume(
            sharded_weights, requests, pool, inputs, None, None, None,
            rows=2, runtime=object(), vocabulary_runtime=vocab_runtime,
            coordinator=None, session=None, name="resume2-tp4",
            logits_dtype=torch.float32, gather=True,
        )
        assert resume_tp.projection.local_only is False
        assert resume_tp.projection.gather.runtime is vocab_runtime
        assert resume_tp.completion.broadcast is vocab_runtime
        assert broadcast_calls == [vocab_runtime]
        local_tp, out_tp, gather_tp = proj_calls[1]
        assert gather_tp is True
        assert local_tp is not out_tp
        assert local_tp.shape == (2, 8)
        assert out_tp.shape == (2, 32)

        with pytest.raises(ValueError, match="full-vocabulary head weights"):
            PreparedResume(
                sharded_weights, requests, pool, inputs, None, None, None,
                rows=2, runtime=None, vocabulary_runtime=None,
                coordinator=None, session=None, name="bad-local-resume",
                logits_dtype=torch.float32, gather=False,
            )


def test_engram_tables_coalesce_contiguous_spans_for_dp_ep_and_preserve_tp_shards(tmp_path):
    from ignition.preparation.runtime_core import FileSource

    assert _coalesce_row_ranges(()) == ()
    assert _coalesce_row_ranges(((0, 10),)) == ((0, 10),)
    assert _coalesce_row_ranges(((0, 10), (10, 25), (25, 40))) == ((0, 40),)
    assert _coalesce_row_ranges(((0, 10), (10, 20), (30, 40), (40, 50))) == ((0, 20), (30, 50))

    primes = tuple(11 + 2 * i for i in range(24))
    offsets_l1 = []
    acc = 0
    for p in primes:
        offsets_l1.append(acc)
        acc += p
    total_rows = acc
    shard_path = tmp_path / "model-00001.safetensors"
    shard_path.write_bytes(b"\0" * (4096 + total_rows * 264))
    geometry = SimpleNamespace(
        layer_ids=(1,),
        num_embeddings=(total_rows,),
        offsets=(tuple(offsets_l1),),
        primes=(primes,),
        multipliers=(tuple(range(1, 25)),),
        compressed_vocab_size=128,
    )
    sources = {
        1: (
            FileSource(shard_path, 4096, total_rows * 256),
            FileSource(shard_path, 4096 + total_rows * 256, total_rows * 8),
        )
    }

    # Verify raw world==1 EmbeddingHeadPartition emits 24 adjacent intervals before coalescing.
    raw_dp = EmbeddingHeadPartition.for_rank(geometry.offsets[0], total_rows, 0, 1)
    assert len(raw_dp.source_rows) == 24

    tables_dp = Tables(
        geometry=geometry,
        token_map=tuple(range(64)),
        sources=sources,
        inputs={},
        mailboxes={},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(0, 1),
        row_mapping={},
        columns=torch.zeros(1, dtype=torch.int64),
    )
    meta_dp = tables_dp.export_metadata()
    table_dp = meta_dp["tables"][0]
    assert "shards" not in table_dp
    assert table_dp["weights"] == [
        {"path": str(shard_path), "offset": 4096, "nbytes": total_rows * 256}
    ]
    assert table_dp["scales"] == [
        {
            "path": str(shard_path),
            "offset": 4096 + total_rows * 256,
            "nbytes": total_rows * 8,
        }
    ]
    resident_dp = tables_dp.resident_catalog()["tables"][0]
    assert len(resident_dp["planes"][0]["segments"]) == 1
    assert resident_dp["planes"][0]["segments"][0] == {
        "path": str(shard_path),
        "offset": 4096,
        "nbytes": total_rows * 256,
    }
    assert len(resident_dp["planes"][1]["segments"]) == 1
    assert resident_dp["planes"][1]["segments"][0] == {
        "path": str(shard_path),
        "offset": 4096 + total_rows * 256,
        "nbytes": total_rows * 8,
    }

    # Multi-rank TP4 partitions have interleaved non-adjacent heads and stay unchanged.
    tables_tp = Tables(
        geometry=geometry,
        token_map=tuple(range(64)),
        sources=sources,
        inputs={},
        mailboxes={},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(1, 4),
        row_mapping={},
        columns=torch.zeros(1, dtype=torch.int64),
    )
    meta_tp = tables_tp.export_metadata()
    table_tp = meta_tp["tables"][0]
    assert "weights" not in table_tp and "scales" not in table_tp
    assert len(table_tp["shards"]) == 4
    expected_buckets = EmbeddingHeadPartition.lcm_buckets(geometry.offsets[0], total_rows, 4)
    for rank, (shard_meta, expected) in enumerate(zip(table_tp["shards"], expected_buckets, strict=True)):
        assert shard_meta["rank"] == rank
        assert len(shard_meta["weights"]) == len(expected.source_rows) == 6
        assert sum(seg["nbytes"] for seg in shard_meta["weights"]) == expected.rows * 256
        assert sum(seg["nbytes"] for seg in shard_meta["scales"]) == expected.rows * 8
    resident_tp = tables_tp.resident_catalog()["tables"][0]
    assert len(resident_tp["planes"][0]["segments"]) == len(expected_buckets[1].source_rows) == 6


def test_prepared_draft_dp_ep_shares_layer_examples_when_caller_omits_examples():
    from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft

    seen_examples: list[object] = []

    class _FakeLayer:
        def __init__(self, *args, examples=None, **kwargs):
            seen_examples.append(examples)

    class _FakeOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeRotary:
        def __init__(self, *args, **kwargs):
            pass

    scratch = SimpleNamespace(
        embedding=torch.zeros((4, 16), dtype=torch.bfloat16),
        hidden=torch.zeros((4, 16), dtype=torch.bfloat16),
        local_logits=torch.zeros((4, 32), dtype=torch.bfloat16),
        logits=torch.zeros((4, 32), dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((4,), dtype=torch.int64),
        positions=torch.zeros((4,), dtype=torch.int64),
        starts=torch.zeros((1,), dtype=torch.int64),
        live_counts=torch.zeros((2,), dtype=torch.int32),
        max_query_tokens=4,
    )
    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 4),
        embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
        head=torch.zeros((32, 16), dtype=torch.bfloat16),
        config=SimpleNamespace(text={}),
        draft=SimpleNamespace(layers=(object(), object()), draft_head=None),
    )
    ep_runtime = SimpleNamespace(world_size=4)

    with (
        patch("hyperflare_recipes.recipes.deepseek41.dspark.PreparedEmbedding", _FakeOp),
        patch("hyperflare_recipes.recipes.deepseek41.dspark.Rotary", _FakeRotary),
        patch("hyperflare_recipes.recipes.deepseek41.dspark.AttentionIndices", _FakeOp),
        patch("hyperflare_recipes.recipes.deepseek41.dspark.PreparedLayer", _FakeLayer),
        patch("hyperflare_recipes.recipes.deepseek41.dspark._link_fused_mhc_layers", lambda *a: None),
        patch("hyperflare_recipes.recipes.deepseek41.dspark.PreparedVocabularyProjection", _FakeOp),
        patch("hyperflare_recipes.recipes.deepseek41.dspark.register_finalizer", lambda *a: None),
    ):
        PreparedDraft(
            weights, scratch, metadata, None,
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name="draft-dp-ep", workspace=None, examples=None,
            dp_ep=True, ep_runtime=ep_runtime,
        )
        assert len(seen_examples) == 2
        assert isinstance(seen_examples[0], dict)
        assert seen_examples[0] is seen_examples[1]

        seen_examples.clear()
        caller_examples: dict = {}
        PreparedDraft(
            weights, scratch, metadata, None,
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name="draft-dp-ep-caller", workspace=None, examples=caller_examples,
            dp_ep=True, ep_runtime=ep_runtime,
        )
        assert seen_examples == [caller_examples, caller_examples]

        seen_examples.clear()
        PreparedDraft(
            weights, scratch, metadata, None,
            runtime=object(), vocabulary_runtime=None, coordinator=None, session=None,
            name="draft-tp", workspace=None, examples=None,
            dp_ep=False, ep_runtime=None,
        )
        assert seen_examples == [None, None]


@pytest.mark.parametrize(
    ("params", "world_size", "expected"),
    [
        # Default 4096 chunk size with or without hetero budget.
        (DeepSeek41Parameters(dp_ep=True), 4, 4096),
        (DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=8192), 4, 4096),
        # Larger prefill chunk size clamps to EP_MAX_LOCAL_TOKENS (8192 -> 2 strips).
        (DeepSeek41Parameters(dp_ep=True, prefill_chunk=8192, ep_hetero_recv_tokens=8192), 4, 4096),
        # Smaller prefill chunk size lowers the single-strip cap when hetero_local <= chunk.
        (DeepSeek41Parameters(dp_ep=True, prefill_chunk=2048, ep_hetero_recv_tokens=4096), 4, 2048),
        # Large ep_hetero_recv_tokens lifts per-rank cap by ceil(hetero / world_size).
        (DeepSeek41Parameters(dp_ep=True, prefill_chunk=1024, ep_hetero_recv_tokens=8192), 4, 2048),
        (DeepSeek41Parameters(dp_ep=True, prefill_chunk=1024, ep_hetero_recv_tokens=8192), 2, 4096),
        # Speculative decode_tokens lifts cap above a minimal prefill chunk size.
        (
            DeepSeek41Parameters(
                dp_ep=True,
                max_concurrency=32,
                prefill_chunk=64,
                speculation=SpeculationParameters(
                    draft_tokens=7,
                    max_draft_tokens=7,
                    token_capacity=256,
                    packed_verification=True,
                    draft_prefix_selection="gpu",
                    graph_budget=64,
                ),
            ),
            4,
            256,
        ),
        # Packed prefill remains bounded by prefill_chunk_size and EP_MAX_LOCAL_TOKENS.
        (DeepSeek41Parameters(dp_ep=True, max_concurrency=16, prefill_chunk=2048, packed_prefill=True), 4, 2048),
    ],
)
def test_dp_ep_max_local_tokens_matches_bootstrap_and_rebuild_manifest(
    params: DeepSeek41Parameters,
    world_size: int,
    expected: int,
    monkeypatch,
):
    from google.protobuf import json_format
    from ignition.preparation import rebuild_manifest
    from ignition.preparation import runtime_core_pb2 as proto

    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))

    gpus = (SimpleNamespace(capability=(12, 0)),) * world_size
    ctx = ParameterContext(world_size=world_size, gpus=gpus)
    assert params.effective_ep_max_local_tokens(world_size) == expected
    assert params.to_dict(ctx)["ep_max_local_tokens"] == expected

    manifest_entries = {key: (scope, value) for key, scope, value in params.manifest_parameters(ctx)}
    assert manifest_entries["ep_max_local_tokens"] == (ParameterScope.DEPLOYMENT, expected)

    config = PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    assert config.ep_max_local_tokens == expected

    # Strip boundary in decoder matches the declared ep_max_local_tokens cap.
    assert _choose_ep_strip_tokens(expected, expected) == expected
    assert _choose_ep_strip_tokens(expected * 2, expected) == expected

    plan = SimpleNamespace(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        parameters=params,
        gpus=gpus,
        world_size=world_size,
    )
    encoded = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True)
    wire_params = {entry["key"]: entry for entry in encoded["parameters"]}
    assert wire_params["ep_max_local_tokens"] == {
        "key": "ep_max_local_tokens",
        "scope": rebuild_manifest.SCOPE_DEPLOYMENT,
        "value": {"uint_value": expected},
    }
    assert "--ep-max-local-tokens" not in encoded["reproduction_args"]

    pb_manifest = proto.PreparationManifest()
    json_format.ParseDict(encoded, pb_manifest)
    pb_params = {entry.key: entry for entry in pb_manifest.parameters}
    assert pb_params["ep_max_local_tokens"].scope == proto.PREPARATION_PARAMETER_SCOPE_DEPLOYMENT
    assert pb_params["ep_max_local_tokens"].value.WhichOneof("value") == "uint_value"
    assert pb_params["ep_max_local_tokens"].value.uint_value == expected

    tp_plan = SimpleNamespace(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        parameters=DeepSeek41Parameters(),
        gpus=gpus,
        world_size=world_size,
    )
    tp_encoded = rebuild_manifest.from_plan(SimpleNamespace(directory=None), tp_plan, compiled_forwards=True)
    assert "ep_max_local_tokens" not in {entry["key"] for entry in tp_encoded["parameters"]}
    if world_size == 4:
        assert (
            PreparationConfig(parameters=DeepSeek41Parameters(), devices=tuple(range(world_size))).ep_max_local_tokens
            == 0
        )


def test_dp_ep_max_local_tokens_world_size_fallbacks():
    params = DeepSeek41Parameters(dp_ep=True, prefill_chunk=1024, ep_hetero_recv_tokens=8192)
    # Without world_size or gpus, falls back safely to non-hetero floor (never over-declares).
    assert params.effective_ep_max_local_tokens(None) == 1024
    assert params.to_dict()["ep_max_local_tokens"] == 1024
    bare_manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ParameterContext())}
    assert bare_manifest["ep_max_local_tokens"] == (ParameterScope.DEPLOYMENT, 1024)
    # Resolves world_size from context.gpus when context.world_size is None.
    gpu_ctx = ParameterContext(gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    gpu_manifest = {k: (s, v) for k, s, v in params.manifest_parameters(gpu_ctx)}
    assert gpu_manifest["ep_max_local_tokens"] == (ParameterScope.DEPLOYMENT, 2048)
    # Resolves world_size from self.tensor_parallel when context lacks world_size/gpus.
    tp_params = DeepSeek41Parameters(
        dp_ep=True, prefill_chunk=1024, ep_hetero_recv_tokens=8192, tensor_parallel=4
    )
    assert tp_params.to_dict()["ep_max_local_tokens"] == 2048


def test_dp_ep_planning_world_sizes_and_vram_accounting(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    def _sm120_gpus(count: int, total_gib: float = 95.5) -> tuple[planning.Gpu, ...]:
        total = int(total_gib * (1 << 30))
        free = total - (1 << 30)
        return tuple(
            planning.Gpu(i, "RTX PRO 6000", f"gpu-{i}", total, free, (12, 0))
            for i in range(count)
        )

    cp = RECIPE.checkpoints[0]
    dp_ep_default = replace(RECIPE.parameters, dp_ep=True)
    ctx_8 = ParameterContext(checkpoint=cp, gpus=_sm120_gpus(8))

    # filter_world_sizes admits (2, 4, 8) under --dp-ep and strips 8 for non-DP-EP topologies.
    assert dp_ep_default.filter_world_sizes(RECIPE.tensor_parallel, ctx_8) == (2, 4, 8)
    assert RECIPE.parameters.filter_world_sizes(RECIPE.tensor_parallel, ctx_8) == (3, 4, 6)
    offload = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    assert offload.filter_world_sizes(RECIPE.tensor_parallel, ctx_8) == (1, 2, 3, 4, 6)

    # 2-GPU DP-EP fits on 2x 192 GiB GPUs and reports an honest capacity shortfall on 2x 96 GiB (not "needs 4 GPUs").
    plan_2 = planning.plan(RECIPE, cp, _sm120_gpus(2, total_gib=192.0), selected=(0, 1), parameters=dp_ep_default)
    assert plan_2.world_size == 2
    assert plan_2.fits is True
    with pytest.raises(CapacityError, match="needs .* GiB weights"):
        planning.plan(RECIPE, cp, _sm120_gpus(2, total_gib=95.5), selected=(0, 1), parameters=dp_ep_default)

    from hyperflare_recipes.components.collectives import ep_all_to_all_supports_alias

    # 4-GPU DP-EP fits on 4x 96 GiB GPUs at both default c=32 and c=64 and accounts for replicated weights + EP slabs.
    tp4_plan = planning.plan(RECIPE, cp, _sm120_gpus(4), selected=(0, 1, 2, 3))
    dp4_plan = planning.plan(RECIPE, cp, _sm120_gpus(4), selected=(0, 1, 2, 3), parameters=dp_ep_default)
    assert dp4_plan.world_size == 4 and dp4_plan.fits is True
    expected_delta_4 = dp_ep_replicated_weights_bytes(4, speculation=True) + dp_ep_collective_bytes(
        4,
        max_local_tokens=dp_ep_default.effective_ep_max_local_tokens(4),
        draft_max_local_tokens=32 * 7,
        dispatch_codec="mxfp8",
        combine_codec="bf16",
        alias_draft=ep_all_to_all_supports_alias(),
    )
    assert dp4_plan.weights_bytes == tp4_plan.weights_bytes + expected_delta_4
    assert expected_delta_4 > (6 << 30)

    dp4_c64 = replace(dp_ep_default, max_concurrency=64)
    plan_4_c64 = planning.plan(RECIPE, cp, _sm120_gpus(4), selected=(0, 1, 2, 3), parameters=dp4_c64)
    assert plan_4_c64.world_size == 4 and plan_4_c64.fits is True

    # Automatic GPU selection on 4x 96 GiB GPUs skips unfitting world 2 and selects world 4.
    auto_4 = planning.plan(RECIPE, cp, _sm120_gpus(4), parameters=dp_ep_default)
    assert auto_4.world_size == 4

    # 8-GPU DP-EP plans and fits cleanly using modeled rank costs and DP-EP VRAM accounting.
    plan_8 = planning.plan(
        RECIPE, cp, _sm120_gpus(8), selected=tuple(range(8)), parameters=dp_ep_default
    )
    assert plan_8.world_size == 8 and plan_8.fits is True
    assert plan_8.weights_bytes == RECIPE.weights_bytes(cp, 8, RECIPE.parameters) + (
        dp_ep_replicated_weights_bytes(8, speculation=True)
        + dp_ep_collective_bytes(
            8,
            max_local_tokens=dp_ep_default.effective_ep_max_local_tokens(8),
            draft_max_local_tokens=32 * 7,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
            alias_draft=ep_all_to_all_supports_alias(),
        )
    )

    # Codec and speculation choices adjust DP-EP VRAM monotonically.
    mxfp8_combine = replace(dp_ep_default, ep_combine_codec="mxfp8")
    bf16_dispatch = replace(dp_ep_default, ep_dispatch_codec="bf16")
    no_spec = replace(dp_ep_default, speculation=None)
    assert RECIPE.weights_bytes(cp, 4, mxfp8_combine) < RECIPE.weights_bytes(cp, 4, dp_ep_default)
    assert RECIPE.weights_bytes(cp, 4, bf16_dispatch) > RECIPE.weights_bytes(cp, 4, dp_ep_default)
    assert RECIPE.weights_bytes(cp, 4, no_spec) < RECIPE.weights_bytes(cp, 4, dp_ep_default)

    # Verify EP slab accounting strictly covers b12x EpSlabLayout.build().total_slab_bytes when available.
    try:
        from b12x.comm.pcie._ep_a2a_cute import EpSlabLayout
    except ImportError:
        EpSlabLayout = None
    if EpSlabLayout is not None:
        for world in (2, 4, 8):
            for d_codec, c_codec in (("mxfp8", "bf16"), ("mxfp8", "mxfp8"), ("bf16", "bf16")):
                target_layout = EpSlabLayout.build(
                    world_size=world,
                    max_local_tokens=4096,
                    hidden_size=5120,
                    topk=6,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    num_banks=EP_NUM_BANKS,
                )
                draft_layout = EpSlabLayout.build(
                    world_size=world,
                    max_local_tokens=224,
                    hidden_size=5120,
                    topk=3,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    num_banks=EP_NUM_BANKS,
                )
                planned_ep = dp_ep_collective_bytes(
                    world,
                    max_local_tokens=4096,
                    draft_max_local_tokens=224,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    alias_draft=True,
                )
                planned_ep_default = dp_ep_collective_bytes(
                    world,
                    max_local_tokens=4096,
                    draft_max_local_tokens=224,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                )
                planned_ep_unaliased = dp_ep_collective_bytes(
                    world,
                    max_local_tokens=4096,
                    draft_max_local_tokens=224,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    alias_draft=False,
                )
                assert planned_ep_default == planned_ep_unaliased
                assert planned_ep > target_layout.total_slab_bytes
                assert planned_ep_unaliased > target_layout.total_slab_bytes + draft_layout.total_slab_bytes
                assert planned_ep < planned_ep_unaliased
                # Draft capacity exceeding target falls back to unaliased accounting automatically.
                oversized_draft = dp_ep_collective_bytes(
                    world,
                    max_local_tokens=256,
                    draft_max_local_tokens=512,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    alias_draft=True,
                )
                oversized_unaliased = dp_ep_collective_bytes(
                    world,
                    max_local_tokens=256,
                    draft_max_local_tokens=512,
                    dispatch_codec=d_codec,
                    combine_codec=c_codec,
                    alias_draft=False,
                )
                assert oversized_draft == oversized_unaliased


def test_create_ep_all_to_all_runtime_forwards_alias_from_when_supported(monkeypatch):
    from b12x.comm import pcie
    from hyperflare_recipes.components.collectives import (
        create_ep_all_to_all_runtime,
        ep_all_to_all_supports_alias,
    )

    calls = []

    class _AliasedEp:
        def __init__(
            self, group, device, *, max_local_tokens, hidden_size, local_experts,
            topk, dispatch_codec, combine_codec, expert_layout, num_banks, ipc=None,
            alias_from=None, alias_scratch=True,
        ):
            calls.append((alias_from, alias_scratch, max_local_tokens, topk))

    monkeypatch.setattr(pcie, "EpAllToAll", _AliasedEp, raising=False)
    assert ep_all_to_all_supports_alias() is True
    owner = create_ep_all_to_all_runtime(
        None, "cuda:0", max_local_tokens=2048, hidden_size=5120, local_experts=96,
        topk=6, num_banks=4,
    )
    create_ep_all_to_all_runtime(
        None, "cuda:0", max_local_tokens=1792, hidden_size=5120, local_experts=16,
        topk=3, num_banks=4, alias_from=owner,
    )
    assert calls == [(None, True, 2048, 6), (owner, True, 1792, 3)]

    legacy_calls = []

    class _LegacyEp:
        def __init__(
            self, group, device, *, max_local_tokens, hidden_size, local_experts,
            topk, dispatch_codec, combine_codec, expert_layout, num_banks, ipc=None,
        ):
            legacy_calls.append((max_local_tokens, topk))

    monkeypatch.setattr(pcie, "EpAllToAll", _LegacyEp, raising=False)
    assert ep_all_to_all_supports_alias() is False
    create_ep_all_to_all_runtime(
        None, "cuda:0", max_local_tokens=1792, hidden_size=5120, local_experts=16,
        topk=3, num_banks=4, alias_from=owner,
    )
    assert legacy_calls == [(1792, 3)]

    partial_calls = []

    class _PartialAliasEp:
        def __init__(
            self, group, device, *, max_local_tokens, hidden_size, local_experts,
            topk, dispatch_codec, combine_codec, expert_layout, num_banks, ipc=None,
            alias_from=None,
        ):
            partial_calls.append((alias_from, max_local_tokens, topk))

    monkeypatch.setattr(pcie, "EpAllToAll", _PartialAliasEp, raising=False)
    assert ep_all_to_all_supports_alias() is False
    create_ep_all_to_all_runtime(
        None, "cuda:0", max_local_tokens=1792, hidden_size=5120, local_experts=16,
        topk=3, num_banks=4, alias_from=owner,
    )
    assert partial_calls == [(None, 1792, 3)]


def test_bootstrap_draft_ep_alias_lifecycle_no_mtp_and_fail_closed(monkeypatch):
    """Verify --no-mtp guard, fail-closed is_aliased check, and aliased teardown/accounting."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_boot

    shard = SimpleNamespace(world_size=4)
    owner = SimpleNamespace(
        is_aliased=False,
        slab_bytes=1024,
        resets=0,
        zero_ranges=lambda: [("owner", 0, 1024)],
    )
    owner.reset_state = lambda: setattr(owner, "resets", owner.resets + 1)

    # 1a. --no-mtp (dspark=False, weights.config.draft=None) returns None.
    no_mtp_cfg = SimpleNamespace(
        dp_ep=True, dspark=False, draft_tokens=0, is_dfly2=False, request_capacity=32, draft_block_size=0,
        ep_dispatch_codec="mxfp8", ep_combine_codec="bf16", ep_expert_layout="interleaved",
    )
    no_mtp_weights = SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 5120, "num_experts_per_tok": 6}, draft=None))
    assert ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=no_mtp_cfg, weights=no_mtp_weights, shard=shard,
        ep_collective=owner, ep_max_local=2048, peer_storage=None,
    ) is None

    # 1b. --dp-ep --mtp-draft-tokens 0 (dspark=True, draft_tokens=0, non-None draft config) returns None.
    mtp_weights = SimpleNamespace(
        config=SimpleNamespace(
            text={"hidden_size": 5120, "num_experts_per_tok": 6},
            draft=SimpleNamespace(experts=128, top_k=3),
        )
    )
    zero_draft_cfg = SimpleNamespace(
        dp_ep=True, dspark=True, draft_tokens=0, is_dfly2=False, request_capacity=32, draft_block_size=0,
        ep_dispatch_codec="mxfp8", ep_combine_codec="bf16", ep_expert_layout="interleaved",
    )
    assert ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=zero_draft_cfg, weights=mtp_weights, shard=shard,
        ep_collective=owner, ep_max_local=2048, peer_storage=None,
    ) is None

    # 1c. dspark=True, draft_tokens=7, weights.config.draft=None hits the draft is None guard cleanly.
    mtp_cfg = SimpleNamespace(
        dp_ep=True, dspark=True, draft_tokens=7, is_dfly2=False, request_capacity=32, draft_block_size=7,
        ep_dispatch_codec="mxfp8", ep_combine_codec="bf16", ep_expert_layout="interleaved",
    )
    assert ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=mtp_cfg, weights=no_mtp_weights, shard=shard,
        ep_collective=owner, ep_max_local=2048, peer_storage=None,
    ) is None

    # 1d. Fallback to standalone emits a progress note and reports ep_draft_aliased=False.
    progress_notes = []
    standalone_draft = SimpleNamespace(is_aliased=False, slab_bytes=512)
    monkeypatch.setattr(ds_boot, "ep_all_to_all_supports_alias", lambda: False)
    monkeypatch.setattr(ds_boot, "create_ep_all_to_all_runtime", lambda *a, **kw: standalone_draft)
    got_standalone = ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=mtp_cfg, weights=mtp_weights, shard=shard,
        ep_collective=owner, ep_max_local=2048, peer_storage=None,
        progress=progress_notes.append,
    )
    assert got_standalone is standalone_draft
    assert ds_boot._ep_draft_aliased(got_standalone) is False
    assert ds_boot._ep_draft_aliased(None) is None
    assert len(progress_notes) == 1 and "standalone slab" in progress_notes[0]

    # 2. Aliasing-capable build that fails to set is_aliased=True must fail closed.
    monkeypatch.setattr(ds_boot, "ep_all_to_all_supports_alias", lambda: True)
    monkeypatch.setattr(
        ds_boot,
        "create_ep_all_to_all_runtime",
        lambda *a, **kw: SimpleNamespace(is_aliased=False, slab_bytes=512),
    )
    with pytest.raises(RuntimeError, match="is_aliased=False"):
        ds_boot._create_draft_ep_collective(
            None, "cuda:0", config=mtp_cfg, weights=mtp_weights, shard=shard,
            ep_collective=owner, ep_max_local=2048, peer_storage=None,
        )

    # 3. Successful alias engages is_aliased=True and skips duplicate reset/slab/zero_ranges,
    #    while ordering draft_ep_collective before owner in close_ep_runtimes and running barrier when group != None.
    aliased_draft = SimpleNamespace(
        is_aliased=True,
        slab_bytes=512,
        resets=0,
        zero_ranges=lambda: [("draft", 0, 512)],
    )
    aliased_draft.reset_state = lambda: setattr(aliased_draft, "resets", aliased_draft.resets + 1)
    monkeypatch.setattr(ds_boot, "create_ep_all_to_all_runtime", lambda *a, **kw: aliased_draft)
    got = ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=mtp_cfg, weights=mtp_weights, shard=shard,
        ep_collective=owner, ep_max_local=2048, peer_storage=None,
    )
    assert got is aliased_draft
    assert ds_boot._ep_draft_aliased(got) is True

    synced = []
    barriers = []
    sentinel_group = object()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: synced.append(dev))
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))
    ep_runtimes, close_ep_runtimes, ep_slab_bytes, ep_zero_ranges = ds_boot._finalize_ep_runtimes(
        owner, aliased_draft, device="cuda:0", group=sentinel_group,
    )
    assert ep_runtimes == (owner, aliased_draft)
    assert close_ep_runtimes == (aliased_draft, owner)
    assert owner.resets == 1
    assert aliased_draft.resets == 0
    assert synced == ["cuda:0"]
    assert barriers == [sentinel_group]
    assert ep_slab_bytes == 1024
    assert ep_zero_ranges == (("owner", 0, 1024),)


def test_can_alias_draft_ep_collective_and_recipe_planning_parity(monkeypatch):
    """Planner and bootstrap share one alias gate and honor installed b12x alias support."""
    from ignition.parameters import ParameterContext, SpeculationParameters
    from hyperflare_recipes.recipes.deepseek41.config import (
        DRAFT_DEFAULT_TOP_K,
        TEXT_GEOMETRY,
        can_alias_draft_ep_collective,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    assert can_alias_draft_ep_collective(max_local_tokens=2048, draft_max_local_tokens=1792) is False
    assert (
        can_alias_draft_ep_collective(
            max_local_tokens=2048, draft_max_local_tokens=1792, alias_supported=True,
        )
        is True
    )
    assert (
        can_alias_draft_ep_collective(
            max_local_tokens=2048, draft_max_local_tokens=0, alias_supported=True,
        )
        is False
    )
    assert (
        can_alias_draft_ep_collective(
            max_local_tokens=1024, draft_max_local_tokens=1792, alias_supported=True,
        )
        is False
    )
    assert (
        can_alias_draft_ep_collective(
            max_local_tokens=2048,
            draft_max_local_tokens=1792,
            target_topk=TEXT_GEOMETRY["num_experts_per_tok"],
            draft_topk=TEXT_GEOMETRY["num_experts_per_tok"] + 1,
            alias_supported=True,
        )
        is False
    )
    assert (
        can_alias_draft_ep_collective(
            max_local_tokens=2048,
            draft_max_local_tokens=1792,
            alias_supported=False,
        )
        is False
    )
    # Planner/bootstrap draft_ep_max_local_tokens parity across draft_tokens values {0, 5, 7}.
    from hyperflare_recipes.recipes.deepseek41.config import draft_ep_max_local_tokens
    from ignition.components.capacity import request_capacity
    for dt in (0, 5, 7):
        req_cap = request_capacity(64)
        assert draft_ep_max_local_tokens(req_cap, dt) == (0 if dt == 0 else min(req_cap * dt, 4096))
    # dp_ep_collective_bytes respects custom draft_topk through the shared helper.
    aliased = dp_ep_collective_bytes(
        4, max_local_tokens=2048, draft_max_local_tokens=1792, draft_topk=DRAFT_DEFAULT_TOP_K, alias_draft=True,
    )
    unaliased_topk = dp_ep_collective_bytes(
        4, max_local_tokens=2048, draft_max_local_tokens=1792, draft_topk=8, alias_draft=True,
    )
    assert unaliased_topk > aliased

    # recipe.adjust_weights_bytes queries ep_all_to_all_supports_alias() so planner
    # weights_bytes matches runtime when b12x predates alias_from.
    params = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency=64,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            packed_verification=True,
            token_capacity=2048,
            draft_prefix_selection="gpu",
        ),
    )
    ctx = ParameterContext(world_size=4)
    base_weights = 1 << 30
    monkeypatch.setattr(
        "hyperflare_recipes.components.collectives.ep_all_to_all_supports_alias",
        lambda: True,
    )
    bytes_aliased = params.adjust_weights_bytes(base_weights, ctx)
    monkeypatch.setattr(
        "hyperflare_recipes.components.collectives.ep_all_to_all_supports_alias",
        lambda: False,
    )
    bytes_unaliased = params.adjust_weights_bytes(base_weights, ctx)
    expected_draft_channel = (
        dp_ep_collective_bytes(
            4,
            max_local_tokens=params.effective_ep_max_local_tokens(4),
            draft_max_local_tokens=64 * 7,
            dispatch_codec=params.ep_dispatch_codec,
            combine_codec=params.ep_combine_codec,
            alias_draft=False,
        )
        - dp_ep_collective_bytes(
            4,
            max_local_tokens=params.effective_ep_max_local_tokens(4),
            draft_max_local_tokens=64 * 7,
            dispatch_codec=params.ep_dispatch_codec,
            combine_codec=params.ep_combine_codec,
            alias_draft=True,
        )
    )
    assert bytes_unaliased - bytes_aliased == expected_draft_channel > 0


def test_prepared_ep_all_to_all_rejects_mismatched_dispatch_buffer_shapes():
    """PreparedEpAllToAll fails closed if runtime returns wrong hidden/topk/scales shapes (e.g. unreshaped aliased owner)."""

    class _BadRuntime:
        def __init__(self, bufs):
            self.world_size = 4
            self.max_local_tokens = 64
            self.device = torch.device("cpu")
            self._bufs = bufs

        def dispatch_buffers(self, max_ep_tokens: int):
            return self._bufs

    max_ep = 4 * 16
    good = _make_ep_dispatch_buffers(max_ep, hidden_size=128, topk=3)
    # Matching shapes succeed.
    op = PreparedEpAllToAll(_BadRuntime(good), max_local_tokens=16, hidden_size=128, topk=3)
    assert op.ep_topk_ids.shape == (max_ep, 3)

    # Unreshaped owner topk=6 ids/weights on topk=3 draft runtime must fail closed.
    wrong_ids = (good[0], good[1], torch.zeros((max_ep, 6), dtype=torch.int32), good[3])
    with pytest.raises(ValueError, match="ep_topk_ids shape"):
        PreparedEpAllToAll(_BadRuntime(wrong_ids), max_local_tokens=16, hidden_size=128, topk=3)

    wrong_wts = (good[0], good[1], good[2], torch.zeros((max_ep, 6), dtype=torch.float32))
    with pytest.raises(ValueError, match="ep_topk_weights shape"):
        PreparedEpAllToAll(_BadRuntime(wrong_wts), max_local_tokens=16, hidden_size=128, topk=3)

    wrong_vals = (torch.zeros((max_ep, 256), dtype=torch.float8_e4m3fn), good[1], good[2], good[3])
    with pytest.raises(ValueError, match="ep_values shape"):
        PreparedEpAllToAll(_BadRuntime(wrong_vals), max_local_tokens=16, hidden_size=128, topk=3)

    wrong_scales = (good[0], torch.zeros((max_ep, 8), dtype=torch.uint8), good[2], good[3])
    with pytest.raises(ValueError, match="ep_scales shape"):
        PreparedEpAllToAll(_BadRuntime(wrong_scales), max_local_tokens=16, hidden_size=128, topk=3)


def test_prepared_ep_all_to_all_persistent_caching_priming_and_public_buffers():
    class _CountingRuntime:
        def __init__(self):
            self.world_size = 4
            self.max_local_tokens = 4096
            self.device = torch.device("cpu")
            self.prime_calls: list[bool] = []
            self._bufs: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]] = {}

        def dispatch_buffers(self, max_ep_tokens: int):
            return self._bufs.setdefault(max_ep_tokens, _make_ep_dispatch_buffers(max_ep_tokens))

        def prime(self, *, has_addend: bool = False):
            self.prime_calls.append(bool(has_addend))

    rt = _CountingRuntime()
    persistent_calls: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    from hyperflare_recipes.components import collectives as collectives_mod

    orig_empty = collectives_mod.persistent_empty
    orig_zeros = collectives_mod.persistent_zeros

    def _track_empty(shape, dtype, device, **kwargs):
        persistent_calls.append(("empty", tuple(shape), dtype))
        return orig_empty(shape, dtype, device, **kwargs)

    def _track_zeros(shape, dtype, device, **kwargs):
        persistent_calls.append(("zeros", tuple(shape), dtype))
        return orig_zeros(shape, dtype, device, **kwargs)

    with (
        patch.object(collectives_mod, "persistent_empty", _track_empty),
        patch.object(collectives_mod, "persistent_zeros", _track_zeros),
    ):
        ops = [
            PreparedEpAllToAll(rt, max_local_tokens=64, hidden_size=128, topk=2, has_addend=True)
            for _ in range(5)
        ]
        op_no_addend = PreparedEpAllToAll(
            rt, max_local_tokens=64, hidden_size=128, topk=2, has_addend=False
        )
        op_bf16_a = PreparedEpAllToAll(
            rt, max_local_tokens=64, hidden_size=128, topk=2, dispatch_codec="bf16"
        )
        op_bf16_b = PreparedEpAllToAll(
            rt, max_local_tokens=64, hidden_size=128, topk=2, dispatch_codec="bf16"
        )

    # Runtime is primed once per unique has_addend value and never monkey-patched.
    assert rt.prime_calls == [True, False]
    assert not hasattr(rt, "_flare_ep_channel_token")
    assert not hasattr(ops[0], "_release_refs")

    # Persistent token, default_live, fallback buffers, and lazy dummy_scale are shared across instances.
    assert all(op._token is ops[0]._token for op in ops)
    assert op_no_addend._token is ops[0]._token
    assert all(op._default_live is ops[0]._default_live for op in ops)
    assert all(op.ep_values is ops[0].ep_values for op in ops)
    assert all(op._dummy_scale is None for op in ops)
    assert op_bf16_a._dummy_scale is not None
    assert op_bf16_a._dummy_scale is op_bf16_b._dummy_scale
    assert persistent_calls  # all retained tensors allocated through persistent_empty/persistent_zeros

    # Dead aux_stream attribute fallback is removed: only auxiliary_stream enables async stream.
    ws_dead_attr = SimpleNamespace(overlap=True, aux_stream=SimpleNamespace(cuda_stream=99))
    op_sync = PreparedEpAllToAll(rt, max_local_tokens=8, hidden_size=128, topk=2, workspace=ws_dead_attr)
    assert op_sync.stream_handle == -1

    # Public dispatch_buffers(max_ep_tokens) accessor takes precedence over private runtime attributes.
    pub_vals = torch.empty((32, 128), dtype=torch.float8_e4m3fn)
    pub_scales = torch.empty((32, 4), dtype=torch.uint8)
    pub_ids = torch.full((32, 2), -1, dtype=torch.int32)
    pub_wts = torch.zeros((32, 2), dtype=torch.float32)

    class _PublicBufferRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def dispatch_buffers(self, max_ep_tokens: int):
            assert max_ep_tokens == 32
            return pub_vals, pub_scales, pub_ids, pub_wts

    op_pub = PreparedEpAllToAll(_PublicBufferRuntime(), max_local_tokens=8, hidden_size=128, topk=2)
    assert op_pub.ep_values is pub_vals
    assert op_pub.ep_scales is pub_scales
    assert op_pub.ep_topk_ids is pub_ids
    assert op_pub.ep_topk_weights is pub_wts


def test_create_ep_all_to_all_runtime_reports_clear_error_when_unavailable():
    from b12x.comm import pcie

    with (
        patch.object(pcie, "EpAllToAll", None, create=True),
        pytest.raises(RuntimeError, match="b12x.comm.pcie.EpAllToAll"),
    ):
        create_ep_all_to_all_runtime(
            None,
            torch.device("cpu"),
            max_local_tokens=64,
            hidden_size=5120,
            local_experts=96,
            topk=6,
            num_banks=EP_NUM_BANKS,
        )


def test_shared_speculative_components_have_no_dp_ep_flag_and_use_runtime_presence():
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.dspark import SpeculativePreparation
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    assert "dp_ep" not in inspect.signature(SpeculativePreparation.__init__).parameters

    seen_scratch_worlds: list[int] = []

    class _FakeDraftScratch:
        @staticmethod
        def allocate(tokens, samples, world, device, **kwargs):
            seen_scratch_worlds.append(world)
            return SimpleNamespace(tokens=tokens, world=world)

    class _FakeRequests:
        capacity = 4
        generation = torch.zeros((4,), dtype=torch.int64)

    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 4),
        config=SimpleNamespace(draft=SimpleNamespace(experts=128, top_k=3)),
    )
    pool = SimpleNamespace(backing=torch.empty(0))
    forwards = SimpleNamespace(
        decoder=None, scratch=_FakeDraftScratch, context=None, draft=None, markov=None
    )

    spec_local = SpeculativePreparation(
        weights, None, pool, _FakeRequests(), None, None,
        draft_tokens=7, completion=None, frame=None, sequence=None,
        session=None, workspace=None, runtime=None, vocabulary_runtime=None,
        markov_runtime=None, coordinator=None, forwards=forwards,
    )
    spec_tp = SpeculativePreparation(
        weights, None, pool, _FakeRequests(), None, None,
        draft_tokens=7, completion=None, frame=None, sequence=None,
        session=None, workspace=None, runtime=object(), vocabulary_runtime=None,
        markov_runtime=None, coordinator=None, forwards=forwards,
    )
    assert not hasattr(spec_local, "dp_ep")
    assert not hasattr(spec_tp, "dp_ep")
    assert seen_scratch_worlds == [1, 4]

    # PreparedParallelDraftRound derives batch_shard from collectives["runtime"] is None (no dp_ep attribute).
    seen_shards: list[TensorParallelShard] = []

    class _FakeBatch:
        validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
        validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)

        def functional(self):
            return self

    class _FakeOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    def _record_prepare_batch(*args, shard, **kwargs):
        seen_shards.append(shard)
        return _FakeBatch()

    def _make_owner(runtime):
        return SimpleNamespace(
            pool=pool,
            inputs=SimpleNamespace(page_tables=torch.zeros((4, 8), dtype=torch.int32)),
            requests=SimpleNamespace(vocab_size=32, capacity=4),
            completion=None,
            frame=torch.zeros((1,), dtype=torch.int32),
            sequence=torch.zeros((1,), dtype=torch.int64),
            rng=None,
            tables=None,
            scratch=SimpleNamespace(rows=lambda *a: None),
            draft_scratch=SimpleNamespace(rows=lambda *a: None),
            session=None,
            workspace=None,
            page_tokens=128,
            block_size=7,
            logit_offset=0,
            collectives={"runtime": runtime, "vocabulary_runtime": None, "coordinator": None},
            weights=SimpleNamespace(
                shard=TensorParallelShard(1, 4),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
            ),
            forwards=SimpleNamespace(
                decoder=None,
                context=None,
                draft=lambda *a, **kw: SimpleNamespace(
                    logit_shape=(4, 32), logit_dtype=torch.bfloat16, release_outputs=lambda: None
                ),
                markov=lambda *a, **kw: object(),
            ),
            markov_runtime=None,
            result_runtime=None,
            block_proposal_broadcast=True,
        )

    with (
        patch.object(parallel_draft, "prepare_batch", _record_prepare_batch),
        patch.object(parallel_draft, "PreparedAllReduce", _FakeOp),
    ):
        PreparedParallelDraftRound(_make_owner(runtime=None), 2, 4, "dp-ep.prop", proposal_only=True)
        PreparedParallelDraftRound(_make_owner(runtime=object()), 2, 4, "tp4.prop", proposal_only=True)
    assert seen_shards == [TensorParallelShard(0, 1), TensorParallelShard(1, 4)]


def test_prepared_ep_all_to_all_non_weakref_runtime_shares_state_via_session_or_raises():
    import gc
    import weakref

    from hyperflare_recipes.components import collectives as collectives_mod

    class _SlottedRuntime:
        __slots__ = ("_bufs", "device", "max_local_tokens", "prime_calls", "world_size")

        def __init__(self):
            self._bufs: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]] = {}
            self.world_size = 4
            self.max_local_tokens = 64
            self.device = torch.device("cpu")
            self.prime_calls: list[bool] = []

        def dispatch_buffers(self, max_ep_tokens: int):
            return self._bufs.setdefault(max_ep_tokens, _make_ep_dispatch_buffers(max_ep_tokens))

        def prime(self, *, has_addend: bool = False):
            self.prime_calls.append(bool(has_addend))

    class _Session:
        pass

    rt_a = _SlottedRuntime()
    rt_b = _SlottedRuntime()
    with pytest.raises(TypeError):
        weakref.ref(rt_a)

    # Without a weakrefable session, a non-weakrefable runtime must fail explicitly.
    with pytest.raises(TypeError, match="weakref"):
        PreparedEpAllToAll(rt_a, max_local_tokens=8, hidden_size=128, topk=2)
    with pytest.raises(TypeError, match="weakref"):
        PreparedEpAllToAll(rt_a, max_local_tokens=8, hidden_size=128, topk=2, session=object())
    assert rt_a.prime_calls == []

    # With a weakrefable session, layers share per-runtime state and distinct runtimes stay isolated.
    session = _Session()
    ops_a = [
        PreparedEpAllToAll(rt_a, max_local_tokens=8, hidden_size=128, topk=2, session=session)
        for _ in range(3)
    ]
    ops_a_bf16 = [
        PreparedEpAllToAll(
            rt_a, max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="bf16", session=session
        )
        for _ in range(2)
    ]
    ops_b = [
        PreparedEpAllToAll(rt_b, max_local_tokens=8, hidden_size=128, topk=2, session=session)
        for _ in range(2)
    ]

    assert rt_a.prime_calls == [True]
    assert rt_b.prime_calls == [True]
    assert all(op._token is ops_a[0]._token for op in ops_a + ops_a_bf16)
    assert all(op._default_live is ops_a[0]._default_live for op in ops_a)
    assert all(op.ep_values is ops_a[0].ep_values for op in ops_a)
    assert all(op.ep_scales is ops_a[0].ep_scales for op in ops_a)
    assert ops_a_bf16[0]._dummy_scale is ops_a_bf16[1]._dummy_scale
    assert ops_b[0]._token is ops_b[1]._token
    assert ops_b[0]._token is not ops_a[0]._token

    # Releasing the session drops the WeakKeyDictionary cache entry.
    assert session in collectives_mod._EP_SESSION_RUNTIME_STATE
    del ops_a, ops_a_bf16, ops_b, session
    gc.collect()
    assert len(collectives_mod._EP_SESSION_RUNTIME_STATE) == 0


def test_prepared_ep_all_to_all_mxfp8_rejects_missing_scales():
    vals_fp8 = torch.zeros((32, 128), dtype=torch.float8_e4m3fn)
    vals_bf16 = torch.zeros((32, 128), dtype=torch.bfloat16)
    ids = torch.full((32, 2), -1, dtype=torch.int32)
    wts = torch.zeros((32, 2), dtype=torch.float32)

    class _BadPublicRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def dispatch_buffers(self, max_ep_tokens: int):
            return vals_fp8[:max_ep_tokens], None, ids[:max_ep_tokens], wts[:max_ep_tokens]

    with pytest.raises(ValueError, match="scales"):
        PreparedEpAllToAll(
            _BadPublicRuntime(), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8"
        )

    class _Bf16PublicRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def dispatch_buffers(self, max_ep_tokens: int):
            return vals_bf16[:max_ep_tokens], None, ids[:max_ep_tokens], wts[:max_ep_tokens]

        def dispatch_wait(self, *, live_local_tokens, max_local_tokens, max_ep_tokens):
            # Even if scales is non-None on a bf16 runtime, wait must ignore it instead of copying into dummy_scale.
            return SimpleNamespace(
                values=vals_bf16[:max_ep_tokens],
                scales=torch.ones((max_ep_tokens, 4), dtype=torch.uint8),
                topk_ids=ids[:max_ep_tokens],
                topk_weights=wts[:max_ep_tokens],
            )

    op_bf16 = PreparedEpAllToAll(
        _Bf16PublicRuntime(), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="bf16"
    )
    assert op_bf16.ep_scales is None
    assert op_bf16._dummy_scale is not None
    pending_bf16 = (
        torch.zeros((8, 128), dtype=torch.bfloat16),
        torch.zeros((8, 2), dtype=torch.int32),
        torch.zeros((8, 2), dtype=torch.float32),
        op_bf16._default_live,
        op_bf16._token,
    )
    _, out_scales_bf16, _, _ = op_bf16.finish_dispatch(pending_bf16)
    assert out_scales_bf16 is None

    # Incomplete private attributes (_ep_scales=None) under mxfp8 fail closed instead of synthesizing fallback buffers.
    class _PartialPrivateRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")
        _ep_values = vals_fp8
        _ep_scales = None
        _ep_topk_ids = ids
        _ep_topk_weights = wts

    with pytest.raises(ValueError, match="scales"):
        PreparedEpAllToAll(
            _PartialPrivateRuntime(),
            max_local_tokens=8,
            hidden_size=128,
            topk=2,
            dispatch_codec="mxfp8",
        )

    # dispatch_wait copies into resolved runtime buffers when distinct pointers are returned and rejects scales=None under mxfp8.
    class _Mxfp8PublicWaitRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def __init__(self, wait_scales):
            self._bufs = _make_ep_dispatch_buffers(32)
            self._wait_scales = wait_scales

        def dispatch_buffers(self, max_ep_tokens: int):
            return tuple(None if t is None else t[:max_ep_tokens] for t in self._bufs)

        def dispatch_wait(self, *, live_local_tokens, max_local_tokens, max_ep_tokens):
            return SimpleNamespace(
                values=vals_fp8[:max_ep_tokens],
                scales=self._wait_scales,
                topk_ids=ids[:max_ep_tokens],
                topk_weights=wts[:max_ep_tokens],
            )

    expected_scales = torch.full((32, 4), 127, dtype=torch.uint8)
    op_copy = PreparedEpAllToAll(
        _Mxfp8PublicWaitRuntime(expected_scales),
        max_local_tokens=8,
        hidden_size=128,
        topk=2,
        dispatch_codec="mxfp8",
    )
    assert op_copy.ep_scales is not None
    assert op_copy.ep_scales.shape == (32, 4)
    assert op_copy.ep_scales.dtype == torch.uint8
    assert op_copy._dummy_scale is None
    pending_copy = (
        torch.zeros((8, 128), dtype=torch.bfloat16),
        torch.zeros((8, 2), dtype=torch.int32),
        torch.zeros((8, 2), dtype=torch.float32),
        op_copy._default_live,
        op_copy._token,
    )
    _, out_scales, _, _ = op_copy.finish_dispatch(pending_copy)
    assert out_scales is op_copy.ep_scales
    assert torch.equal(out_scales, expected_scales)

    op_missing_wait = PreparedEpAllToAll(
        _Mxfp8PublicWaitRuntime(None),
        max_local_tokens=8,
        hidden_size=128,
        topk=2,
        dispatch_codec="mxfp8",
    )
    pending_missing = (
        torch.zeros((8, 128), dtype=torch.bfloat16),
        torch.zeros((8, 2), dtype=torch.int32),
        torch.zeros((8, 2), dtype=torch.float32),
        op_missing_wait._default_live,
        op_missing_wait._token,
    )
    with pytest.raises(RuntimeError, match="scales"):
        op_missing_wait.finish_dispatch(pending_missing)


def test_dp_ep_admission_rejects_missing_pcie_ep_all_to_all():
    from b12x.comm import pcie

    gpus_4 = tuple(
        planning.Gpu(i, "RTX PRO 6000", f"gpu-{i}", int(95.5 * (1 << 30)), int(94.5 * (1 << 30)), (12, 0))
        for i in range(4)
    )
    ctx_4 = ParameterContext(world_size=4, gpus=gpus_4)
    dp_params = replace(RECIPE.parameters, dp_ep=True)

    with patch.object(pcie, "EpAllToAll", None, create=True):
        assert DeepSeek41Parameters._pcie_ep_all_to_all_available() is False
        with pytest.raises(UsageError, match="b12x.comm.pcie.EpAllToAll"):
            dp_params.validate(ctx_4)
        with pytest.raises(UsageError, match="b12x.comm.pcie.EpAllToAll"):
            planning.plan(RECIPE, RECIPE.checkpoints[0], gpus_4, selected=(0, 1, 2, 3), parameters=dp_params)
        with pytest.raises(ValueError, match="b12x.comm.pcie.EpAllToAll"):
            PreparationConfig(parameters=dp_params, devices=(0, 1, 2, 3))
        # Static topology errors continue to take precedence over the runtime probe.
        with pytest.raises(UsageError, match="world size 3"):
            dp_params.validate(
                ParameterContext(world_size=3, gpus=(SimpleNamespace(capability=(12, 0)),) * 3)
            )
        # Default TP mode is unaffected when EpAllToAll is unavailable.
        RECIPE.parameters.validate(ctx_4)
        PreparationConfig(parameters=RECIPE.parameters, devices=(0, 1, 2, 3))

    with patch.object(pcie, "EpAllToAll", object(), create=True):
        assert DeepSeek41Parameters._pcie_ep_all_to_all_available() is True
        dp_params.validate(ctx_4)
        PreparationConfig(parameters=dp_params, devices=(0, 1, 2, 3))


def test_prepared_ep_all_to_all_trimmed_surface_and_combine_execution():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _forward_factories
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft

    assert "combine_codec" not in inspect.signature(PreparedEpAllToAll.__init__).parameters
    assert "session" in inspect.signature(PreparedEpAllToAll.__init__).parameters
    assert "anchors" not in inspect.signature(PreparedEpAllToAll.start_dispatch).parameters
    combine_params = inspect.signature(PreparedEpAllToAll.combine).parameters
    assert "out" not in combine_params
    assert "dependencies" not in combine_params
    assert "ep_combine_codec" not in inspect.signature(PreparedLayer.__init__).parameters
    assert "ep_combine_codec" not in inspect.signature(PreparedDecoder.__init__).parameters
    assert "ep_combine_codec" not in inspect.signature(PreparedDraft.__init__).parameters
    assert "ep_combine_codec" not in inspect.signature(_forward_factories).parameters

    seen: list[tuple[tuple[int, ...], int, int, int]] = []

    class _CombineRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def dispatch_buffers(self, max_ep_tokens: int):
            return _make_ep_dispatch_buffers(max_ep_tokens)

        def combine(self, ep_out, *, out, addend, live_local_tokens, max_local_tokens, max_ep_tokens):
            n_live = int(live_local_tokens.item())
            seen.append((tuple(out.shape), n_live, max_local_tokens, max_ep_tokens))
            out[:n_live].copy_(ep_out[:n_live] + (0 if addend is None else addend[:n_live]))
            if n_live < max_local_tokens:
                out[n_live:max_local_tokens].zero_()

    op = PreparedEpAllToAll(_CombineRuntime(), max_local_tokens=8, hidden_size=128, topk=2)
    assert not hasattr(op, "combine_codec")
    ep_out = torch.full((32, 128), 2.0, dtype=torch.bfloat16)
    addend = torch.full((8, 128), 3.0, dtype=torch.bfloat16)
    result = op.combine(ep_out, addend=addend)
    assert result.shape == (8, 128)
    assert torch.equal(result, torch.full((8, 128), 5.0, dtype=torch.bfloat16))
    assert seen == [((8, 128), 8, 8, 32)]


def _parse_deepseek41_cli(argv: list[str], *, world_size: int | None = 4) -> tuple[argparse.Namespace, ParameterContext]:
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=world_size,
    )
    parser = argparse.ArgumentParser(exit_on_error=False)
    RECIPE.parameters.add_arguments(parser, ctx, include_multi_host=False)
    return parser.parse_args(argv), ctx


def test_dp_ep_rejects_ambiguous_max_concurrency_and_requires_per_rank_flag(tmp_path):
    from ignition.cli.config import Configuration
    from ignition.parameters import explicit_flags_from_args

    for argv in (
        ["--dp-ep", "--max-concurrency", "64"],
        ["--dp-ep", "--max-concurrency", "32"],
        ["--dp-ep", "--max-concurrency", "64", "--max-concurrency-per-rank", "64"],
    ):
        args, ctx = _parse_deepseek41_cli(argv)
        with pytest.raises(UsageError, match="--max-concurrency is ambiguous with --dp-ep"):
            RECIPE.parameters.resolve(args, None, RECIPE.checkpoints[0].alias, ctx)

    args_no_dpep, ctx = _parse_deepseek41_cli(["--max-concurrency-per-rank", "16"])
    with pytest.raises(UsageError, match="--max-concurrency-per-rank requires --dp-ep"):
        RECIPE.parameters.resolve(args_no_dpep, None, RECIPE.checkpoints[0].alias, ctx)

    for bad in ("0", "65"):
        args_bad, ctx = _parse_deepseek41_cli(["--dp-ep", "--max-concurrency-per-rank", bad])
        with pytest.raises(UsageError, match="--max-concurrency-per-rank .* 1 through 64"):
            RECIPE.parameters.resolve(args_bad, None, RECIPE.checkpoints[0].alias, ctx)

    # Config-file max_concurrency is also rejected unless --max-concurrency-per-rank is explicit.
    alias = RECIPE.checkpoints[0].alias
    for section, content in (
        (r"\[defaults\]", "[defaults]\nmax_concurrency = 64\n"),
        (r"\[models\.", f'[models."{alias}"]\nmax_concurrency = 64\n'),
    ):
        cfg_path = tmp_path / "flare.toml"
        cfg_path.write_text(content)
        cfg = Configuration.load(cfg_path)
        args_implicit, ctx = _parse_deepseek41_cli(["--dp-ep"])
        with pytest.raises(UsageError, match=f"{section}.*ambiguous with --dp-ep"):
            RECIPE.parameters.resolve(args_implicit, cfg, alias, ctx)

        args_override, ctx = _parse_deepseek41_cli(["--dp-ep", "--max-concurrency-per-rank", "16"])
        resolved = RECIPE.parameters.resolve(args_override, cfg, alias, ctx)
        assert resolved.dp_ep is True
        assert resolved.max_concurrency == 16
        assert resolved.max_concurrency_per_rank is None
        assert explicit_flags_from_args(args_override) == frozenset({"--dp-ep", "--max-concurrency-per-rank"})
        with patch.object(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", return_value=True):
            resolved.validate(replace(ctx, root=resolved, explicit_flags=explicit_flags_from_args(args_override)))

    # Omitting both CLI and config max_concurrency uses the recipe default (32/rank).
    empty_cfg_path = tmp_path / "empty.toml"
    empty_cfg_path.write_text("")
    args_default, ctx = _parse_deepseek41_cli(["--dp-ep"])
    resolved_default = RECIPE.parameters.resolve(args_default, Configuration.load(empty_cfg_path), alias, ctx)
    assert resolved_default.max_concurrency == 32
    assert resolved_default.max_concurrency_per_rank is None

    # Direct validate() preserves static CLI flag precedence even when EpAllToAll is unavailable.
    with (
        patch.object(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", return_value=False),
        pytest.raises(UsageError, match="--max-concurrency is ambiguous with --dp-ep"),
    ):
        DeepSeek41Parameters(dp_ep=True).validate(
            replace(ctx, root=DeepSeek41Parameters(dp_ep=True), explicit_flags=frozenset({"--max-concurrency"}))
        )


def test_dp_ep_max_concurrency_per_rank_python_and_subgroup_propagation():
    alias = RECIPE.checkpoints[0].alias
    args, ctx = _parse_deepseek41_cli(["--dp-ep", "--max-concurrency-per-rank", "2"])
    resolved = RECIPE.parameters.resolve(args, None, alias, ctx)
    assert resolved.max_concurrency == 2
    assert resolved.max_concurrency_per_rank is None
    assert resolved.vision is not None
    assert resolved.vision.effective_image_concurrency(resolved.max_concurrency) == 2
    args_img, ctx_img = _parse_deepseek41_cli(["--dp-ep", "--max-concurrency-per-rank", "2", "--image-concurrency", "4"])
    resolved_img = RECIPE.parameters.resolve(args_img, None, alias, ctx_img)
    with (
        patch.object(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", return_value=True),
        pytest.raises(UsageError, match="image-concurrency"),
    ):
        resolved_img.validate(replace(ctx_img, root=resolved_img))

    direct = DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=64)
    assert direct.max_concurrency == 64
    assert direct.max_concurrency_per_rank is None
    replaced = replace(RECIPE.parameters, dp_ep=True, max_concurrency_per_rank=48)
    assert replaced.max_concurrency == 48
    assert replaced.max_concurrency_per_rank is None
    updated = replace(replaced, max_concurrency=16)
    assert updated.max_concurrency == 16
    assert updated.max_concurrency_per_rank is None

    # Synthetic SimpleNamespace without recorded _explicit_flags still works and stays fail-closed.
    ns = SimpleNamespace(dp_ep=True, max_concurrency=None, max_concurrency_per_rank=24)
    ns_resolved = RECIPE.parameters.resolve(ns, None, alias, ctx)
    assert ns_resolved.max_concurrency == 24
    with pytest.raises(UsageError, match="--max-concurrency is ambiguous with --dp-ep"):
        RECIPE.parameters.resolve(SimpleNamespace(dp_ep=True, max_concurrency=24), None, alias, ctx)

    with pytest.raises(ValueError, match="--max-concurrency-per-rank requires --dp-ep"):
        DeepSeek41Parameters(dp_ep=False, max_concurrency_per_rank=16)
    for bad in (0, -4, 65, True):
        with pytest.raises(ValueError, match="max_concurrency_per_rank must be an integer"):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=bad)


def test_dp_ep_reproduction_args_roundtrip_and_tp_invariance(monkeypatch):
    from ignition.preparation import rebuild_manifest

    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")

    alias = RECIPE.checkpoints[0].alias
    args, ctx = _parse_deepseek41_cli(["--dp-ep", "--max-concurrency-per-rank", "64"])
    resolved = RECIPE.parameters.resolve(args, None, alias, ctx)

    arities = RECIPE.parameters.option_arities(ctx, include_multi_host=False)
    assert (arities["--max-concurrency-per-rank"].min_args, arities["--max-concurrency-per-rank"].max_args) == (1, 1)

    repro = resolved.reproduction_args(replace(ctx, root=resolved))
    assert "--max-concurrency" not in repro
    idx = repro.index("--max-concurrency-per-rank")
    assert repro[idx + 1] == "64"
    assert repro.count("--max-concurrency-per-rank") == 1

    reparsed, reparsed_ctx = _parse_deepseek41_cli(repro)
    roundtripped = RECIPE.parameters.resolve(reparsed, None, alias, reparsed_ctx)
    assert roundtripped.dp_ep is True
    assert roundtripped.max_concurrency == 64

    gpus = (SimpleNamespace(capability=(12, 0)),) * 4
    plan = SimpleNamespace(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        parameters=resolved,
        gpus=gpus,
        world_size=4,
    )
    encoded = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True)
    assert "--max-concurrency" not in encoded["reproduction_args"]
    assert "--max-concurrency-per-rank" in encoded["reproduction_args"]
    wire_keys = [entry["key"] for entry in encoded["parameters"]]
    assert "max_concurrency" in wire_keys
    assert "max_concurrency_per_rank" not in wire_keys
    assert "max_concurrency_per_rank" not in resolved.to_dict(ctx)

    # Default TP surface remains unchanged.
    tp_args, tp_ctx = _parse_deepseek41_cli(["--max-concurrency", "64"])
    tp_resolved = RECIPE.parameters.resolve(tp_args, None, alias, tp_ctx)
    assert tp_resolved.dp_ep is False
    assert tp_resolved.max_concurrency == 64
    tp_repro = tp_resolved.reproduction_args(replace(tp_ctx, root=tp_resolved))
    assert "--max-concurrency" in tp_repro
    assert "--max-concurrency-per-rank" not in tp_repro


def test_dp_ep_status_parts_report_fleet_and_per_rank_slots():
    params = replace(RECIPE.parameters, dp_ep=True, max_concurrency_per_rank=64, ep_hetero_recv_tokens=8192)
    parts_4 = params.status_parts(ParameterContext(root=params, defaults=RECIPE.parameters, world_size=4))
    assert "concurrency 64" not in parts_4
    assert "concurrency 256 fleet (64/rank)" in parts_4
    assert "DP4-EP4 · 4 independent KV pools" in parts_4
    assert "EP hetero-recv>=8192" in parts_4

    parts_unknown = params.status_parts(ParameterContext(root=params, defaults=RECIPE.parameters))
    assert "concurrency 64" not in parts_unknown
    assert "concurrency 64/rank" in parts_unknown
    assert "DP-Attn + EP-MoE" in parts_unknown

    tp_params = replace(RECIPE.parameters, dp_ep=False, max_concurrency=64)
    tp_parts = tp_params.status_parts(ParameterContext(root=tp_params, defaults=RECIPE.parameters, world_size=4))
    assert "concurrency 64" in tp_parts
    assert not any("DP4-EP4" in part or "fleet" in part for part in tp_parts)

    hetero_field = next(f for f in fields(DeepSeek41Parameters) if f.name == "ep_hetero_recv_tokens")
    assert "summed across all ranks" in hetero_field.metadata["ignition_param_spec"].help


def _make_ep_dispatch_buffers(
    max_ep_tokens: int,
    hidden_size: int = 128,
    topk: int = 2,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    vals = torch.zeros((max_ep_tokens, hidden_size), dtype=dtype)
    scales = torch.zeros((max_ep_tokens, hidden_size // 32), dtype=torch.uint8) if dtype == torch.float8_e4m3fn else None
    ids = torch.full((max_ep_tokens, topk), -1, dtype=torch.int32)
    wts = torch.zeros((max_ep_tokens, topk), dtype=torch.float32)
    return vals, scales, ids, wts


def test_dp_ep_runtime_capacity_fails_closed_when_missing_or_exceeded():
    from hyperflare_recipes.components import collectives as collectives_mod
    from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_mod

    cap_fn = collectives_mod.ep_runtime_max_local_tokens
    assert decoder_mod.ep_runtime_max_local_tokens is cap_fn
    assert cap_fn(SimpleNamespace(layout=SimpleNamespace(max_local_tokens=512))) == 512
    assert cap_fn(SimpleNamespace(max_local_tokens=256)) == 256
    assert cap_fn(SimpleNamespace(layout=SimpleNamespace(max_local_tokens=128), max_local_tokens=256)) == 128

    for bad_runtime in (
        SimpleNamespace(world_size=4),
        SimpleNamespace(layout=SimpleNamespace()),
        SimpleNamespace(layout=SimpleNamespace(max_local_tokens=0), max_local_tokens=256),
        SimpleNamespace(max_local_tokens=0),
        SimpleNamespace(max_local_tokens=-8),
        SimpleNamespace(max_local_tokens=True),
        SimpleNamespace(max_local_tokens="64"),
    ):
        with pytest.raises(ValueError, match="max_local_tokens"):
            cap_fn(bad_runtime)

    class _NoCapRuntime:
        world_size = 4
        device = torch.device("cpu")

        def dispatch_buffers(self, max_ep_tokens: int):
            return _make_ep_dispatch_buffers(max_ep_tokens)

    with pytest.raises(ValueError, match="max_local_tokens"):
        PreparedEpAllToAll(_NoCapRuntime(), max_local_tokens=8, hidden_size=128, topk=2)

    class _SmallCapRuntime(_NoCapRuntime):
        max_local_tokens = 8

    with pytest.raises(ValueError, match="exceeds runtime capacity"):
        PreparedEpAllToAll(_SmallCapRuntime(), max_local_tokens=16, hidden_size=128, topk=2)


def test_dp_ep_dispatch_buffers_fail_closed_without_fallback_buffers():
    from hyperflare_recipes.components import collectives as collectives_mod

    state_fields = {f.name for f in fields(collectives_mod._EpRuntimeState)}
    assert "fallback_buffers" not in state_fields

    class _BufferlessRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

    for codec in ("mxfp8", "bf16"):
        with pytest.raises(ValueError, match="dispatch_buffers"):
            PreparedEpAllToAll(_BufferlessRuntime(), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec=codec)

    vals_fp8, scales_fp8, ids, wts = _make_ep_dispatch_buffers(32)
    vals_bf16, _, _, _ = _make_ep_dispatch_buffers(32, dtype=torch.bfloat16)

    class _PrivateRuntime:
        def __init__(self, vals, scales):
            self.world_size = 4
            self.max_local_tokens = 8
            self.device = torch.device("cpu")
            self._ep_values = vals
            self._ep_scales = scales
            self._ep_topk_ids = ids
            self._ep_topk_weights = wts

    with pytest.raises(ValueError, match="scales"):
        PreparedEpAllToAll(_PrivateRuntime(vals_fp8, None), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8")

    op_fp8 = PreparedEpAllToAll(_PrivateRuntime(vals_fp8, scales_fp8), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8")
    assert op_fp8.ep_values.data_ptr() == vals_fp8.data_ptr()
    assert op_fp8.ep_scales is not None and op_fp8.ep_scales.data_ptr() == scales_fp8.data_ptr()

    op_bf16 = PreparedEpAllToAll(_PrivateRuntime(vals_bf16, None), max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="bf16")
    assert op_bf16.ep_values.data_ptr() == vals_bf16.data_ptr()
    assert op_bf16.ep_scales is None


def test_dp_ep_rejects_dependent_ep_options_without_dp_ep():
    alias = RECIPE.checkpoints[0].alias
    for flag, value in (
        ("--ep-dispatch-codec", "bf16"),
        ("--ep-dispatch-codec", "mxfp8"),
        ("--ep-combine-codec", "mxfp8"),
        ("--ep-combine-codec", "bf16"),
        ("--ep-expert-layout", "contiguous"),
        ("--ep-expert-layout", "interleaved"),
        ("--ep-hetero-recv-tokens", "4096"),
        ("--ep-hetero-recv-tokens", "0"),
        ("--max-concurrency-per-rank", "16"),
    ):
        args, ctx = _parse_deepseek41_cli([flag, value])
        with pytest.raises(UsageError, match=f"{flag} requires --dp-ep"):
            RECIPE.parameters.resolve(args, None, alias, ctx)
        with pytest.raises(UsageError, match=f"{flag} requires --dp-ep"):
            RECIPE.parameters.validate(replace(ctx, root=RECIPE.parameters, explicit_flags=frozenset({flag})))

    for kwargs, flag in (
        ({"ep_dispatch_codec": "bf16"}, "--ep-dispatch-codec"),
        ({"ep_combine_codec": "mxfp8"}, "--ep-combine-codec"),
        ({"ep_expert_layout": "contiguous"}, "--ep-expert-layout"),
        ({"ep_hetero_recv_tokens": 4096}, "--ep-hetero-recv-tokens"),
    ):
        with pytest.raises(ValueError, match=f"{flag} requires --dp-ep"):
            DeepSeek41Parameters(**kwargs)
        with pytest.raises(ValueError, match=f"{flag} requires --dp-ep"):
            replace(DeepSeek41Parameters(dp_ep=True, **kwargs), dp_ep=False)

    # Bare TP CLI invocation with no EP flags still resolves cleanly.
    empty_args, empty_ctx = _parse_deepseek41_cli([])
    assert RECIPE.parameters.resolve(empty_args, None, alias, empty_ctx).dp_ep is False


def test_dp_ep_manifest_uses_scope_none_without_strip_list():
    assert not hasattr(DeepSeek41Parameters, "_DP_EP_MANIFEST_FIELDS")
    dp_ep_fields = {
        "dp_ep",
        "max_concurrency_per_rank",
        "ep_dispatch_codec",
        "ep_combine_codec",
        "ep_expert_layout",
        "ep_hetero_recv_tokens",
    }
    for dc_field in fields(DeepSeek41Parameters):
        if dc_field.name in dp_ep_fields:
            assert dc_field.metadata["ignition_param_spec"].scope is ParameterScope.NONE

    ctx_tp = ParameterContext(root=RECIPE.parameters, defaults=RECIPE.parameters, world_size=4)
    tp_keys = {k for k, _, _ in RECIPE.parameters.manifest_parameters(ctx_tp)}
    assert tp_keys.isdisjoint(dp_ep_fields | {"ep_max_local_tokens"})

    dp_params = replace(
        RECIPE.parameters,
        dp_ep=True,
        ep_dispatch_codec="bf16",
        ep_combine_codec="mxfp8",
        ep_expert_layout="contiguous",
        ep_hetero_recv_tokens=4096,
    )
    ctx_dp = ParameterContext(root=dp_params, defaults=RECIPE.parameters, world_size=4)
    entries = dp_params.manifest_parameters(ctx_dp)
    active = list(dp_params._active_dp_ep_parameters(ctx_dp))
    assert entries[-len(active) :] == active
    repro = dp_params.reproduction_args(ctx_dp)
    assert ["--ep-dispatch-codec", "bf16"] == repro[repro.index("--ep-dispatch-codec") : repro.index("--ep-dispatch-codec") + 2]
    assert ["--ep-combine-codec", "mxfp8"] == repro[repro.index("--ep-combine-codec") : repro.index("--ep-combine-codec") + 2]
    assert ["--ep-expert-layout", "contiguous"] == repro[repro.index("--ep-expert-layout") : repro.index("--ep-expert-layout") + 2]


def test_dp_ep_session_runtime_state_clears_on_finalizer():
    import gc
    import weakref

    from hyperflare_recipes.components import collectives as collectives_mod

    class _Sentinel:
        pass

    class _SlottedRuntime:
        __slots__ = ("device", "max_local_tokens", "sentinel", "world_size")

        def __init__(self, sentinel):
            self.world_size = 4
            self.max_local_tokens = 8
            self.device = torch.device("cpu")
            self.sentinel = sentinel

        def dispatch_buffers(self, max_ep_tokens: int):
            return _make_ep_dispatch_buffers(max_ep_tokens)

    class _FinalizingSession:
        def __init__(self):
            self.finalizers: list = []

        def register_finalizer(self, callback):
            self.finalizers.append(callback)

    session = _FinalizingSession()
    sentinel = _Sentinel()
    sentinel_ref = weakref.ref(sentinel)
    runtime = _SlottedRuntime(sentinel)
    op = PreparedEpAllToAll(runtime, max_local_tokens=8, hidden_size=128, topk=2, session=session)
    assert session in collectives_mod._EP_SESSION_RUNTIME_STATE
    assert len(session.finalizers) == 1

    del op, runtime, sentinel
    gc.collect()
    assert sentinel_ref() is not None  # held until session finalizes

    for callback in session.finalizers:
        callback()
    gc.collect()
    assert session not in collectives_mod._EP_SESSION_RUNTIME_STATE
    assert sentinel_ref() is None


def test_dp_ep_hetero_recv_tokens_rejects_above_world_capacity():
    from b12x.comm import pcie

    sm120 = SimpleNamespace(capability=(12, 0))
    with patch.object(pcie, "EpAllToAll", object(), create=True):
        # Unresolved pre-selection context defers the world-size-dependent check.
        DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=16384).validate(
            ParameterContext(world_size=None, gpus=())
        )
        for world_size in (2, 4, 8):
            limit = world_size * EP_MAX_LOCAL_TOKENS
            params_ok = DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=limit)
            params_ok.validate(ParameterContext(world_size=world_size, gpus=(sm120,) * world_size))
            PreparationConfig(parameters=params_ok, devices=tuple(range(world_size)))

    for available in (True, False):
        ep_attr = object() if available else None
        with patch.object(pcie, "EpAllToAll", ep_attr, create=True):
            for world_size, over_limit in ((2, 8193), (2, 16384), (4, 16385), (4, 32768)):
                cap = world_size * EP_MAX_LOCAL_TOKENS
                params_bad = DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=over_limit)
                ctx = ParameterContext(world_size=world_size, gpus=(sm120,) * world_size)
                pattern = rf"--ep-hetero-recv-tokens \({over_limit}\) exceeds world_size \* {EP_MAX_LOCAL_TOKENS} \({cap}\)"
                with pytest.raises(UsageError, match=pattern):
                    params_bad.validate(ctx)
                with pytest.raises(ValueError, match=pattern):
                    PreparationConfig(parameters=params_bad, devices=tuple(range(world_size)))


def test_split_mhc_dp_ep_threads_ffn_sinkhorn_dependency_to_ep_dispatch():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components.mhc_overlap import (
        PendingMHCSinkhorn,
        SplitLaggedMHC,
    )

    events: list[str] = []
    dispatched_deps: list[tuple[torch.Tensor, ...]] = []
    combine_outputs: list[torch.Tensor] = []
    finished_with: list[tuple[PendingMHCSinkhorn, torch.Tensor]] = []
    pending_box: list[PendingMHCSinkhorn] = []

    class _FakeMHC:
        def post_y_norm(self, *args, pre_mix):
            x = args[0]
            residual = torch.zeros((x.shape[0], 4, x.shape[1]), dtype=x.dtype)
            return residual, x + 1.0, None, None

        def start_sinkhorn(self, residual, trigger, trigger2=None):
            events.append("start_sinkhorn")
            pending = PendingMHCSinkhorn(
                residual,
                torch.empty((1,), dtype=torch.float32),
                torch.empty((residual.shape[0], 4), dtype=torch.float32),
                torch.empty((residual.shape[0], 4), dtype=torch.float32),
                torch.empty((residual.shape[0], 4, 4), dtype=torch.float32),
            )
            pending_box.append(pending)
            return pending

        def finish_sinkhorn(self, pending, dependency):
            events.append("finish_sinkhorn")
            finished_with.append((pending, dependency))
            return pending.post_out, pending.comb_out, pending.pre_out

    class _FakeEpA2A:
        def start_dispatch(self, source, ids, weights, *, live_local=None, dependencies=()):
            events.append("start_dispatch")
            dispatched_deps.append(tuple(dependencies))
            return (source, ids, weights)

        def finish_dispatch(self, pending, *, dependencies=()):
            events.append("finish_dispatch")
            source, ids, weights = pending
            return source, None, ids, weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            events.append("combine")
            out = ep_out + addend
            combine_outputs.append(out)
            return out

        def live_count_tensor(self, count: int) -> torch.Tensor:
            return torch.tensor([count], dtype=torch.int32)

    layer = object.__new__(PreparedLayer)
    layer.engram = None
    layer.has_image_mask = False
    layer.has_valid_tokens = False
    layer.split_mhc = True
    layer.dp_ep = True
    layer.ep_num_strips = 1
    layer.attention_hc = None
    layer.ffn_hc = _FakeMHC()
    layer.attention = lambda norm, metadata, selection, **kw: (norm, (), selection)
    layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 4), dtype=torch.float32)
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
    )
    layer.ep_a2a = _FakeEpA2A()
    layer.shared = lambda norm: (events.append("shared") or norm * 2.0)
    layer.experts = lambda vals, ids, weights, a_scales=None: (events.append("experts") or vals * 3.0)
    layer.post = None

    x = torch.ones((4, 8), dtype=torch.bfloat16)
    res = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    post = torch.zeros((4, 4), dtype=torch.float32)
    comb = torch.zeros((4, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((4, 4), dtype=torch.float32)
    layer((x, res, post, comb), pre_mix, SimpleNamespace(), None, None, boundary=((res, post, comb, x), pre_mix))

    assert events == [
        "start_sinkhorn",
        "start_dispatch",
        "shared",
        "finish_dispatch",
        "experts",
        "combine",
        "finish_sinkhorn",
    ]
    assert len(pending_box) == 1
    assert len(dispatched_deps) == 1 and len(dispatched_deps[0]) == 1
    assert dispatched_deps[0][0] is pending_box[0].pre_out
    assert finished_with == [(pending_box[0], combine_outputs[0])]

    # Multi-strip path forwards caller dependencies to strip 0 and chains prev_out thereafter.
    layer.ep_num_strips = 2
    layer.ep_strip_tokens = 4
    layer.ep_tail_live = layer.ep_a2a.live_count_tensor(2)
    dispatched_deps.clear()
    combine_outputs.clear()
    sentinel = torch.zeros((6, 4), dtype=torch.float32)
    layer._run_dp_ep_ffn(
        torch.ones((6, 8), dtype=torch.bfloat16),
        torch.zeros((6, 2), dtype=torch.int32),
        torch.ones((6, 2), dtype=torch.float32),
        dependencies=(sentinel,),
    )
    assert len(dispatched_deps) == 2
    assert len(dispatched_deps[0]) == 1 and dispatched_deps[0][0] is sentinel
    assert len(dispatched_deps[1]) == 1 and dispatched_deps[1][0] is combine_outputs[0]

    # Trace real SplitLaggedMHC + PreparedEpAllToAll custom ops under FakeTensorMode to confirm FX edges
    # for both single-strip (4 tokens) and uneven padded-tail multi-strip (6 tokens, 2 strips of width 4).
    def _trace_split_mhc_dp_ep(total_tokens: int, strip_tokens: int):
        num_strips = (total_tokens + strip_tokens - 1) // strip_tokens
        tail_tokens = total_tokens - (num_strips - 1) * strip_tokens
        with FakeTensorMode():
            fx_layer = object.__new__(PreparedLayer)
            fx_layer.engram = None
            fx_layer.has_image_mask = False
            fx_layer.has_valid_tokens = False
            fx_layer.split_mhc = True
            fx_layer.dp_ep = True
            fx_layer.ep_num_strips = num_strips
            fx_layer.ep_strip_tokens = strip_tokens
            fx_layer.ep_tail_live = torch.empty((1,), dtype=torch.int32) if (num_strips > 1 and tail_tokens < strip_tokens) else None
            fx_layer.attention_hc = None
            fx_layer.post = None

            fx_mhc = object.__new__(SplitLaggedMHC)
            fx_mhc.partials_shape = (1,)
            fx_mhc.weights = SimpleNamespace(
                fn=torch.empty((8,), dtype=torch.float32),
                scale=torch.empty((3,), dtype=torch.float32),
                base=torch.empty((3,), dtype=torch.float32),
            )
            fx_mhc.rms_eps = 1e-6
            fx_mhc.hc_eps = 1e-6
            fx_mhc.sinkhorn_iters = 4
            fx_mhc.stream_handle = 17
            fx_mhc.post_y_norm = lambda att, r, p, c, pre_mix: (r, att, None, None)
            fx_layer.ffn_hc = fx_mhc

            fx_ep = object.__new__(PreparedEpAllToAll)
            fx_ep.handle = 1
            fx_ep.stream_handle = 17
            fx_ep.handoff_ev = SimpleNamespace(handle=2)
            fx_ep.done_ev = SimpleNamespace(handle=3)
            fx_ep.max_local_tokens = strip_tokens
            fx_ep.hidden_size = 8
            fx_ep.dispatch_codec = "bf16"
            fx_ep._default_live = torch.empty((1,), dtype=torch.int32)
            fx_ep._token = torch.empty((1,), dtype=torch.int32)
            fx_ep.ep_values = torch.empty((strip_tokens * 2, 8), dtype=torch.bfloat16)
            fx_ep.ep_scales = None
            fx_ep._dummy_scale = torch.empty((1,), dtype=torch.uint8)
            fx_ep.ep_topk_ids = torch.empty((strip_tokens * 2, 2), dtype=torch.int32)
            fx_ep.ep_topk_weights = torch.empty((strip_tokens * 2, 2), dtype=torch.float32)
            fx_layer.ep_a2a = fx_ep

            fx_ids = torch.empty((total_tokens, 2), dtype=torch.int32)
            fx_wts = torch.empty((total_tokens, 2), dtype=torch.float32)
            fx_layer.attention = lambda norm, metadata, selection, **kw: (norm, (), selection)
            fx_layer.router_projection = lambda norm: norm
            fx_layer.router = lambda logits, **kw: SimpleNamespace(ids=fx_ids, weights=fx_wts)
            fx_layer.shared = lambda norm: norm + 1.0
            fx_layer.experts = lambda vals, ids, weights, a_scales=None: vals * 2.0

            def _fn(a, r, p, c, m):
                inc, next_mix, _, _ = fx_layer((a, r, p, c), m, SimpleNamespace(), None, None, boundary=((r, p, c, a), m))
                return inc[0], next_mix

            return fx_ep._default_live, fx_layer.ep_tail_live, make_fx(_fn)(
                torch.empty((total_tokens, 8), dtype=torch.bfloat16),
                torch.empty((total_tokens, 4, 8), dtype=torch.bfloat16),
                torch.empty((total_tokens, 4), dtype=torch.float32),
                torch.empty((total_tokens, 4, 4), dtype=torch.float32),
                torch.empty((total_tokens, 4), dtype=torch.float32),
            )

    _, _, gm_single = _trace_split_mhc_dp_ep(4, 4)
    nodes_single = list(gm_single.graph.nodes)
    sink_single = [n for n in nodes_single if n.target == torch.ops.flare.start_mhc_fn_sinkhorn.default]
    disp_single = [n for n in nodes_single if n.target == torch.ops.flare.ep_dispatch_start.default]
    assert len(sink_single) == 1 and len(disp_single) == 1
    assert nodes_single.index(sink_single[0]) < nodes_single.index(disp_single[0])
    assert sink_single[0].args[7] in disp_single[0].args[5]

    default_live, tail_live, gm_multi = _trace_split_mhc_dp_ep(6, 4)
    nodes_multi = list(gm_multi.graph.nodes)
    sink_multi = [n for n in nodes_multi if n.target == torch.ops.flare.start_mhc_fn_sinkhorn.default]
    disp_multi = [n for n in nodes_multi if n.target == torch.ops.flare.ep_dispatch_start.default]
    comb_multi = [n for n in nodes_multi if n.target == torch.ops.flare.ep_combine.default]
    assert len(sink_multi) == 1 and len(disp_multi) == 2 and len(comb_multi) == 2
    assert (
        nodes_multi.index(sink_multi[0])
        < nodes_multi.index(disp_multi[0])
        < nodes_multi.index(comb_multi[0])
        < nodes_multi.index(disp_multi[1])
        < nodes_multi.index(comb_multi[1])
    )
    assert sink_multi[0].args[7] in disp_multi[0].args[5]
    assert comb_multi[0].args[4] in disp_multi[1].args[5]
    assert getattr(gm_multi, disp_multi[0].args[3].target) is default_live
    assert getattr(gm_multi, disp_multi[1].args[3].target) is tail_live


def test_ep_dispatch_wait_rejects_broadcastable_shape_mismatch():
    vals, scales, ids, wts = _make_ep_dispatch_buffers(32)

    class _MismatchedRuntime:
        world_size = 4
        max_local_tokens = 8
        device = torch.device("cpu")

        def __init__(self, *, values, scales):
            self._values = values
            self._scales = scales

        def dispatch_buffers(self, max_ep_tokens: int):
            return vals[:max_ep_tokens], scales[:max_ep_tokens], ids[:max_ep_tokens], wts[:max_ep_tokens]

        def dispatch_wait(self, *, live_local_tokens, max_local_tokens, max_ep_tokens):
            return SimpleNamespace(
                values=self._values,
                scales=self._scales,
                topk_ids=ids[:max_ep_tokens],
                topk_weights=wts[:max_ep_tokens],
            )

    for label, bad_values, bad_scales in (
        ("values", torch.zeros((1, 128), dtype=vals.dtype), scales),
        ("values", vals[:1], scales),
        ("scales", vals, torch.zeros((1, 4), dtype=scales.dtype)),
    ):
        op = PreparedEpAllToAll(
            _MismatchedRuntime(values=bad_values, scales=bad_scales),
            max_local_tokens=8,
            hidden_size=128,
            topk=2,
            dispatch_codec="mxfp8",
        )
        pending = (
            torch.zeros((8, 128), dtype=torch.bfloat16),
            torch.zeros((8, 2), dtype=torch.int32),
            torch.zeros((8, 2), dtype=torch.float32),
            op._default_live,
            op._token,
        )
        with pytest.raises(RuntimeError, match=rf"{label}.*shape"):
            op.finish_dispatch(pending)


def test_run_dp_ep_ffn_requires_preallocated_ep_tail_live():
    class _FakeEpA2A:
        def start_dispatch(self, source, ids, weights, *, live_local=None, dependencies=()):
            return (source, ids, weights)

        def finish_dispatch(self, pending, *, dependencies=()):
            source, ids, weights = pending
            return source, None, ids, weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            return ep_out + addend

        def live_count_tensor(self, count: int) -> torch.Tensor:
            return torch.tensor([count], dtype=torch.int32)

    layer = object.__new__(PreparedLayer)
    layer.ep_strip_tokens = 4
    layer.ep_num_strips = 2
    layer.ep_tail_live = None
    layer.ep_a2a = _FakeEpA2A()
    layer.shared = lambda x: x
    layer.experts = lambda vals, ids, weights, a_scales=None: vals

    with pytest.raises(RuntimeError, match="ep_tail_live"):
        layer._run_dp_ep_ffn(
            torch.zeros((6, 8), dtype=torch.float32),
            torch.zeros((6, 2), dtype=torch.int32),
            torch.ones((6, 2), dtype=torch.float32),
            live_local=None,
        )


def test_create_ep_all_to_all_runtime_defaults_num_banks_and_forwards_explicit():
    from b12x.comm import pcie

    seen: list[int] = []

    def _fake_ep(*args, **kwargs):
        seen.append(kwargs["num_banks"])
        return kwargs

    with patch.object(pcie, "EpAllToAll", _fake_ep, create=True):
        create_ep_all_to_all_runtime(
            None,
            torch.device("cpu"),
            max_local_tokens=64,
            hidden_size=5120,
            local_experts=96,
            topk=6,
        )
        create_ep_all_to_all_runtime(
            None,
            torch.device("cpu"),
            max_local_tokens=64,
            hidden_size=5120,
            local_experts=96,
            topk=6,
            num_banks=EP_NUM_BANKS + 1,
        )
    assert seen == [EP_NUM_BANKS, EP_NUM_BANKS + 1]
