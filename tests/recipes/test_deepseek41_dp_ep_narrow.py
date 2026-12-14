# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for dual-catalog DP-EP + narrow TP-Attention/EP-local-MoE preparation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from ignition import planning
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.parameters import DraftQuantizationParameters
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    NarrowCollectiveRuntimes,
    PreparationConfig,
    _narrow_collective_runtimes,
    _prepare_narrow_resume_catalog,
    narrow_batch_capacities,
    narrow_packed_speculative_shapes,
    narrow_prefill_capacities,
)
from hyperflare_recipes.recipes.deepseek41.config import (
    _dcp_all_gather_slab_bytes,
    dp_ep_narrow_collective_bytes,
    dp_ep_narrow_weights_bytes,
)
from hyperflare_recipes.recipes.deepseek41.decoder import (
    Scratch,
    filter_local_ep_routes,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
    NarrowDraftRepacks,
    NarrowLayerRepacks,
    NarrowWeights,
    _zero_offset_view,
)


def _spec(draft_tokens: int = 7, token_capacity: int = 256, graph_budget: int = 64) -> SpeculationParameters:
    return SpeculationParameters(
        draft_tokens=draft_tokens,
        max_draft_tokens=7,
        token_capacity=token_capacity,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=graph_budget,
    )


def test_dp_ep_narrow_parameters_validation_serialization_and_weight_budget(monkeypatch):
    ctx = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: False))
    with pytest.raises(UsageError, match="EpAllToAll"):
        DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=32,
            dp_ep_narrow_max_fleet_concurrency=32,
            speculation=_spec(),
        ).validate(ctx)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))

    default = DeepSeek41Parameters()
    assert default.dp_ep_narrow_max_fleet_concurrency == 0
    assert "dp_ep_narrow_max_fleet_concurrency" not in default.to_dict()
    assert "dp_ep_narrow_max_fleet_concurrency" not in {k for k, _, _ in default.manifest_parameters(ctx)}
    assert not hasattr(default, "dp_ep_narrow_lanes")

    dp_only = DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, speculation=_spec())
    assert "dp_ep_narrow_max_fleet_concurrency" not in dp_only.to_dict()
    assert "dp_ep_narrow_max_fleet_concurrency" not in {k for k, _, _ in dp_only.manifest_parameters(ctx)}

    dual = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency_per_rank=32,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(),
    )
    assert dual.to_dict(ctx)["dp_ep_narrow_max_fleet_concurrency"] == 32
    assert "dp_ep_narrow_lanes" not in dual.to_dict(ctx)
    assert dual.to_dict(ctx)["ep_max_local_tokens"] == dp_only.to_dict(ctx)["ep_max_local_tokens"]
    manifest = {k: (scope, val) for k, scope, val in dual.manifest_parameters(ctx)}
    assert manifest["dp_ep_narrow_max_fleet_concurrency"] == (ParameterScope.DEPLOYMENT, 32)
    assert "dp_ep_narrow_lanes" not in manifest
    assert manifest["ep_max_local_tokens"] == (
        ParameterScope.DEPLOYMENT,
        dp_only.effective_ep_max_local_tokens(4),
    )
    dual.validate(ctx)

    dual_hetero = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency_per_rank=32,
        ep_hetero_recv_tokens=8192,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(),
    )
    hetero_manifest = {k: (scope, val) for k, scope, val in dual_hetero.manifest_parameters(ctx)}
    assert hetero_manifest["dp_ep_narrow_max_fleet_concurrency"] == (ParameterScope.DEPLOYMENT, 32)
    assert hetero_manifest["ep_hetero_recv_tokens"] == (ParameterScope.DEPLOYMENT, 8192)
    assert hetero_manifest["ep_max_local_tokens"] == (
        ParameterScope.DEPLOYMENT,
        dual_hetero.effective_ep_max_local_tokens(4),
    )

    base_bytes = dp_only.adjust_weights_bytes(100_000_000_000, ctx)
    dual_bytes = dual.adjust_weights_bytes(100_000_000_000, ctx)
    expected_w4_weights = dp_ep_narrow_weights_bytes(4, speculation=True, draft_head_quantization=None)
    expected_w4_coll = dp_ep_narrow_collective_bytes(
        4,
        max_fleet_concurrency=32,
        prefill_chunk=dual.prefill_chunk,
        packed_prefill=dual.packed_prefill,
        speculation=True,
        widths=dual.speculation.widths,
        draft_tokens=dual.speculation.draft_tokens,
        token_capacity=dual.speculation.effective_token_capacity(32),
        graph_budget=dual.speculation.effective_graph_budget(32),
        vocabulary_parallel_sampling=True,
    )
    assert expected_w4_weights == 1_365_065_728
    assert expected_w4_coll == 287_913_728
    assert dual_bytes - base_bytes == expected_w4_weights + expected_w4_coll

    for dh_quant in ("nvfp4", "mxfp8"):
        dual_q = DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=32,
            dp_ep_narrow_max_fleet_concurrency=32,
            speculation=_spec(),
            draft_quantization=DraftQuantizationParameters(
                draft_head_quantization=dh_quant,
                draft_head_choices=("nvfp4", "mxfp8"),
                draft_body_choices=("mxfp8",),
                markov_head_choices=("nvfp4", "fp8"),
            ),
        )
        expected_q = dp_ep_narrow_weights_bytes(4, speculation=True, draft_head_quantization=dh_quant)
        assert dual_q.adjust_weights_bytes(100_000_000_000, ctx) - dual_bytes == expected_q - expected_w4_weights

    # World size 8 includes the 64-aligned padded BF16 target head copy (16,192 * 5,120 * 2 B).
    assert dp_ep_narrow_weights_bytes(8, speculation=True) == 863_750_144
    from b12x.comm.pcie.pcie_dcp_a2a import _staging_layout

    for world, rows, cols in ((2, 32, 258_560), (4, 32, 258_560), (4, 256, 2048), (8, 256, 259_072)):
        assert _dcp_all_gather_slab_bytes(world, rows, cols) == _staging_layout(
            signal_bytes=4096,
            world_size=world,
            max_batch_size=rows,
            total_heads=cols // 64,
            head_dim=64,
        ).slab_bytes

    with pytest.raises(ValueError, match="dp_ep_narrow_max_fleet_concurrency"):
        DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_narrow_max_fleet_concurrency=-1, speculation=_spec())
    with pytest.raises(ValueError, match="dp_ep_narrow_max_fleet_concurrency"):
        DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_narrow_max_fleet_concurrency=65, speculation=_spec())
    with pytest.raises(ValueError, match="dp_ep_narrow_max_fleet_concurrency"):
        DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_narrow_max_fleet_concurrency=True, speculation=_spec())
    with pytest.raises(ValueError, match="--dp-ep-narrow-max-fleet-concurrency requires --dp-ep"):
        DeepSeek41Parameters(dp_ep=False, max_concurrency=32, dp_ep_narrow_max_fleet_concurrency=16, speculation=_spec())
    with pytest.raises(ValueError, match="positive learned draft depth"):
        DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_narrow_max_fleet_concurrency=16, speculation=None)
    with pytest.raises(ValueError, match="positive learned draft depth"):
        DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=32,
            dp_ep_narrow_max_fleet_concurrency=16,
            speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7),
        )
    with pytest.raises(ValueError, match="cannot exceed per-rank concurrency"):
        DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=16,
            dp_ep_narrow_max_fleet_concurrency=32,
            speculation=_spec(),
        )
    mutated = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency_per_rank=32,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(),
    )
    object.__setattr__(mutated, "max_concurrency", 16)
    with pytest.raises(UsageError, match="cannot exceed per-rank concurrency"):
        mutated.validate(ctx)
    with pytest.raises(UsageError, match="--dp-ep is not supported at world size 3"):
        dual.validate(ParameterContext(world_size=3, gpus=(SimpleNamespace(capability=(12, 0)),) * 3))


def test_narrow_capacities_speculative_ladder_and_engram_ar_sizing(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    assert narrow_batch_capacities(1) == (1,)
    assert narrow_batch_capacities(8) == (1, 2, 4, 6, 8)
    assert narrow_batch_capacities(24) == (1, 2, 4, 6, 8, 16, 32)
    assert narrow_batch_capacities(32) == (1, 2, 4, 6, 8, 16, 32)
    assert narrow_batch_capacities(64) == (1, 2, 4, 6, 8, 16, 32, 64)
    for bad in (0, -4, 65, True):
        with pytest.raises(ValueError, match="max_fleet_concurrency"):
            narrow_batch_capacities(bad)

    assert narrow_prefill_capacities((256, 512, 1024, 1536, 2048, 3072, 4096), 4096) == (
        256, 512, 1024, 2048, 4096,
    )
    assert narrow_prefill_capacities((256, 512, 1024, 1536, 2048, 3072), 3072) == (
        256, 512, 1024, 2048, 3072,
    )

    shapes_32 = narrow_packed_speculative_shapes(32, 8, token_capacity=256, graph_budget=64)
    assert len(shapes_32) <= 28
    assert shapes_32 == tuple(sorted(set(shapes_32)))
    by_batch: dict[int, list[int]] = {}
    for batch, tokens in shapes_32:
        by_batch.setdefault(batch, []).append(tokens)
    assert set(by_batch) == {1, 2, 4, 6, 8, 16, 32}
    # Lower bounds stay aligned and skip unreachable batch + 1 rungs for batch >= 4.
    assert by_batch[1][0] == 2 and by_batch[1][-1] == 8
    assert by_batch[2][0] == 4 and by_batch[2][-1] == 16
    assert by_batch[4][0] == 12 and by_batch[4][-1] == 32
    assert by_batch[8][0] == 16 and by_batch[8][-1] == 64
    assert by_batch[16][0] == 32 and by_batch[16][-1] == 128
    assert by_batch[32][0] == 64 and by_batch[32][-1] == 256
    # All B=32 midpoints stay tile-aligned (multiples of 16) and include a ~4x midpoint.
    assert all(tok % 16 == 0 for tok in by_batch[32])
    assert any(112 <= tok <= 144 for tok in by_batch[32])

    params = DeepSeek41Parameters(
        max_concurrency_per_rank=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        packed_prefill=True,
        dp_ep=True,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(draft_tokens=7, token_capacity=256, graph_budget=64),
    )
    with patch("hyperflare_recipes.recipes.deepseek41.bootstrap._has_terminal_prefill_op", return_value=True):
        cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    assert cfg.dp_ep_narrow_enabled is True
    assert cfg.narrow_vocabulary_parallel_sampling is True
    assert cfg.narrow_max_batch == 32
    assert cfg.narrow_batch_capacities == (32, 16, 8, 6, 4, 2, 1)
    assert cfg.narrow_decode_tokens == 256
    assert cfg.narrow_packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    # 256-token graphs use local_full_projection (zero Engram AR), so 5x Engram AR sizing
    # scales only off actual shapes strictly below 256 (e.g. 192 -> 960, not 255 -> 1275).
    max_below_256 = max(
        t for t in (
            cfg.narrow_max_batch,
            *(tok for _, tok in cfg.narrow_packed_speculative_shapes),
            *cfg.narrow_prefill_capacities,
            *(packed for _, _, packed in cfg.narrow_packed_prefill_shapes),
        )
        if t < 256
    )
    assert cfg.narrow_pcie_all_reduce_tokens == max(cfg.narrow_all_reduce_tokens, 5 * max_below_256)
    assert cfg.narrow_pcie_all_reduce_tokens < 5 * 255

    # Defense in depth: PreparationConfig also rejects narrow limit > request_capacity.
    too_wide = DeepSeek41Parameters(
        max_concurrency_per_rank=16,
        max_concurrency_limit=64,
        dp_ep=True,
        dp_ep_narrow_max_fleet_concurrency=16,
        speculation=_spec(),
    )
    object.__setattr__(too_wide, "dp_ep_narrow_max_fleet_concurrency", 32)
    with pytest.raises(ValueError, match="cannot exceed prepared request capacity"):
        PreparationConfig(parameters=too_wide, devices=(0, 1, 2, 3))


def test_zero_offset_view_and_model_weights_for_narrow():
    parent = torch.arange(4 * 16, dtype=torch.bfloat16).view(4, 16)
    for r in range(4):
        view = _zero_offset_view(parent[r:r + 1])
        assert view.storage_offset() == 0
        assert view.shape == (1, 16)
        assert view.untyped_storage().nbytes() == 16 * 2
        assert view.data_ptr() == parent[r:r + 1].data_ptr()
        assert torch.equal(view, parent[r:r + 1])

    with pytest.raises(ValueError, match="contiguous"):
        _zero_offset_view(parent.t())

    vocab = 129280
    hidden = 8
    world = 4
    full_head = torch.arange(vocab * hidden, dtype=torch.bfloat16).view(vocab, hidden)
    full_sink = torch.arange(64, dtype=torch.float32)
    full_markov = RowScaledFP8MarkovWeight(
        values=torch.zeros((vocab, 64), dtype=torch.float8_e4m3fn),
        scale=torch.ones((vocab,), dtype=torch.float32),
    )
    shared_experts_sentinel = object()
    wide_engram_proj = object()
    wide_layer = LayerWeights(
        attention={"q_b": object(), "output": object(), "sink": full_sink},
        experts=ExpertWeights(
            router=torch.zeros((384, hidden)),
            correction=torch.zeros((384,)),
            experts=shared_experts_sentinel,
            shared=MLPWeights(object(), object()),
        ),
        residual={"attn_norm.weight": torch.ones((hidden,))},
        engram={"projection": wide_engram_proj, "weight": torch.ones((hidden,))},
    )
    repack_layer = NarrowLayerRepacks(
        output=object(),
        shared=MLPWeights(object(), object()),
        engram_projection=object(),
        q_b=object(),
    )
    wide_draft_layer = LayerWeights(
        attention={"q_b": object(), "output": object(), "sink": full_sink},
        experts=ExpertWeights(
            router=torch.zeros((32, hidden)),
            correction=torch.zeros((32,)),
            experts=object(),
            shared=MLPWeights(object(), object()),
        ),
        residual={"attn_norm.weight": torch.ones((hidden,))},
        engram=None,
    )
    repack_draft_layer = NarrowLayerRepacks(
        output=object(),
        shared=MLPWeights(object(), object()),
        engram_projection=None,
        q_b=object(),
    )
    steering_sentinel = object()
    fake_config = SimpleNamespace(text={"hidden_size": 5120})

    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        r0, r1 = shard.padded_partition(vocab, alignment=64)
        narrow_main = object()
        wide = ModelWeights(
            config=fake_config,
            shard=shard,
            embedding=torch.zeros((16, hidden)),
            norm=torch.ones((hidden,)),
            head=full_head,
            layers=(wide_layer,),
            draft=DSparkWeights(
                layers=(wide_draft_layer,),
                main_projection=object(),
                context_kv=object(),
                main_norm=torch.ones((hidden,)),
                norm=torch.ones((hidden,)),
                markov_embedding=torch.zeros((16, 4)),
                markov_head=full_markov,
                confidence_head=None,
                draft_head=full_head,
            ),
            allocated_bytes=1234,
            vision=None,
            replicated_attention=None,
            steering=steering_sentinel,
            narrow=NarrowWeights(
                layers=(repack_layer,),
                draft=NarrowDraftRepacks(
                    layers=(repack_draft_layer,),
                    main_projection=narrow_main,
                    markov_head=None,
                    draft_head=None,
                ),
                head=None,
            ),
        )
        narrow_vp = wide.for_narrow(vocabulary_parallel_sampling=True)
        assert narrow_vp.narrow is None
        assert narrow_vp.steering is steering_sentinel
        assert narrow_vp.head.shape == (r1 - r0, hidden)
        assert narrow_vp.head.storage_offset() == 0
        assert narrow_vp.head.data_ptr() == full_head[r0:r1].data_ptr()
        assert narrow_vp.layers[0].attention["sink"].shape == (16,)
        assert narrow_vp.layers[0].attention["sink"].storage_offset() == 0
        assert torch.equal(narrow_vp.layers[0].attention["sink"], full_sink[rank * 16:(rank + 1) * 16])
        assert narrow_vp.layers[0].experts.experts is shared_experts_sentinel
        assert narrow_vp.layers[0].experts.shared is repack_layer.shared
        assert narrow_vp.layers[0].engram["projection"] is repack_layer.engram_projection
        assert narrow_vp.layers[0].engram["projection_full_local"] is wide_engram_proj
        assert narrow_vp.draft.main_projection is narrow_main
        assert narrow_vp.draft.draft_head is narrow_vp.head
        assert isinstance(narrow_vp.draft.markov_head, RowScaledFP8MarkovWeight)
        assert narrow_vp.draft.markov_head.values.shape == (r1 - r0, 64)
        assert narrow_vp.draft.markov_head.values.storage_offset() == 0
        assert narrow_vp.draft.markov_head.scale.storage_offset() == 0

        # Non-VP narrow keeps full replicated markov_head (required by PreparedMarkov with runtime=None).
        narrow_non_vp = wide.for_narrow(vocabulary_parallel_sampling=False)
        assert narrow_non_vp.draft.markov_head is full_markov


@pytest.mark.parametrize("layout", ["interleaved", "contiguous"])
@pytest.mark.parametrize("total_experts", [384, 32])
def test_filter_local_ep_routes_interleaved_and_contiguous_int_and_tensor_rank(
    layout: str, total_experts: int
):
    world = 4
    per_rank = total_experts // world
    ids = torch.tensor(
        [[0, 1, 2, 3, total_experts - 1, -1], [4, 5, 31, per_rank, per_rank + 1, -1]],
        dtype=torch.int32,
    )
    weights = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]],
        dtype=torch.float32,
    )
    owned_counts = torch.zeros_like(ids)
    reconstructed_weights = torch.zeros_like(weights)
    for rank in range(world):
        ids_int, w_int = filter_local_ep_routes(
            ids, weights, rank=rank, world_size=world, total_experts=total_experts, layout=layout
        )
        ids_ten, w_ten = filter_local_ep_routes(
            ids,
            weights,
            rank=torch.tensor([rank], dtype=torch.int32),
            world_size=world,
            total_experts=total_experts,
            layout=layout,
        )
        assert torch.equal(ids_int, ids_ten)
        assert torch.equal(w_int, w_ten)
        valid = ids_ten >= 0
        assert bool(((ids_ten[valid] >= 0) & (ids_ten[valid] < per_rank)).all())
        assert bool((w_ten[~valid] == 0.0).all())
        # Padded -1 entries stay masked on every rank.
        assert bool((ids_ten[:, -1] == -1).all())
        assert bool((w_ten[:, -1] == 0.0).all())
        owned_counts += valid.to(torch.int32)
        reconstructed_weights += w_ten

    # Every non-negative global expert belongs to exactly one EP rank.
    assert torch.equal(owned_counts[:, :-1], torch.ones_like(owned_counts[:, :-1]))
    assert torch.equal(owned_counts[:, -1], torch.zeros_like(owned_counts[:, -1]))
    assert torch.allclose(reconstructed_weights[:, :-1], weights[:, :-1])


def test_prepare_narrow_resume_catalog_and_narrow_collective_sizing(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = DeepSeek41Parameters(
        max_concurrency_per_rank=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        packed_prefill=True,
        dp_ep=True,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(draft_tokens=7, token_capacity=256, graph_budget=64),
    )
    with patch("hyperflare_recipes.recipes.deepseek41.bootstrap._has_terminal_prefill_op", return_value=True):
        cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))

    added = []
    created_resumes = []

    class _FakeResume:
        def __init__(self, weights, requests, pool, inputs, completion, frame, sequence, **kwargs):
            created_resumes.append(kwargs)

    resume_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask")
    with patch("hyperflare_recipes.recipes.deepseek41.bootstrap.PreparedResume", _FakeResume):
        _prepare_narrow_resume_catalog(
            cfg,
            object(), object(), object(), object(), object(), object(), object(),
            runtime="rt-ar",
            vocabulary_runtime="rt-vocab",
            coordinator="coord",
            session="sess",
            workspace="arena",
            add=lambda *args, **kwargs: added.append((args, kwargs)),
            resume_inputs=resume_inputs,
        )

    assert [args[0] for args, _ in added] == [f"narrow-resume{c}" for c in cfg.narrow_batch_capacities]
    assert all(args[2] == "resume" and args[4] == 1 and kwargs["enabled"] is True for args, kwargs in added)
    assert all(
        r["runtime"] == "rt-ar"
        and r["vocabulary_runtime"] == "rt-vocab"
        and r["logits_dtype"] == torch.float32
        for r in created_resumes
    )

    # Verify _narrow_collective_runtimes sizes PCIe channels cleanly for VP narrow serving.
    calls: list[tuple[str, dict]] = []
    with (
        patch(
            "hyperflare_recipes.recipes.deepseek41.bootstrap.create_all_reduce_runtime",
            lambda g, d, **kw: calls.append(("ar", kw)) or ("ar", kw),
        ),
        patch(
            "hyperflare_recipes.recipes.deepseek41.bootstrap.create_dma_all_reduce_runtime",
            lambda g, d, **kw: calls.append(("dma", kw)) or ("dma", kw),
        ),
        patch(
            "hyperflare_recipes.recipes.deepseek41.bootstrap.create_all_gather_runtime",
            lambda g, d, **kw: calls.append(("ag", kw)) or ("ag", kw),
        ),
        patch(
            "hyperflare_recipes.recipes.deepseek41.bootstrap.create_result_broadcast_runtime",
            lambda g, d, **kw: calls.append(("rb", kw)) or ("rb", kw),
        ),
    ):
        rts = _narrow_collective_runtimes(
            cfg,
            group=None,
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage=None),
            verification_samples=32 * 8,
            max_prefill_samples=16,
            max_packed_prefill_tokens=2048,
        )
    assert isinstance(rts, NarrowCollectiveRuntimes)
    assert NarrowCollectiveRuntimes._fields == (
        "collective",
        "prefill",
        "vocabulary",
        "result",
        "draft_vocabulary",
        "context",
        "sampling",
        "logprob",
    )
    assert rts.collective[1]["max_tokens"] == cfg.narrow_pcie_all_reduce_tokens
    assert rts.prefill[1]["max_tokens"] == 4096
    assert rts.vocabulary[1]["max_rows"] == 32  # covers narrow-resume32 and narrow packed prefill
    assert rts.draft_vocabulary is None
    assert rts.sampling[1]["max_rows"] == 256 and rts.sampling[1]["columns"] == 64 * 4
    assert rts.logprob[1]["max_rows"] == 256 and rts.logprob[1]["columns"] == 512 * 4
    assert rts.context[1]["max_rows"] == 2048 and rts.context[1]["columns"] == 5120
    assert rts.result is not None

    # Disabled config returns an all-None NarrowCollectiveRuntimes.
    disabled_cfg = PreparationConfig(
        parameters=DeepSeek41Parameters(dp_ep=True, dp_ep_narrow_max_fleet_concurrency=0, speculation=_spec()),
        devices=(0, 1, 2, 3),
    )
    disabled_rts = _narrow_collective_runtimes(
        disabled_cfg,
        group=None,
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=None),
        verification_samples=0,
    )
    assert isinstance(disabled_rts, NarrowCollectiveRuntimes)
    assert disabled_rts == NarrowCollectiveRuntimes()
    assert disabled_rts == (None,) * 8


def test_scratch_allocate_with_shared_examples_and_no_engram():
    examples: dict = {}
    wide = Scratch.allocate(64, 16, 1, torch.device("cpu"), examples=examples)
    narrow = Scratch.allocate(64, 16, 4, torch.device("cpu"), examples=examples)
    assert wide.residual.data_ptr() == narrow.residual.data_ptr()
    assert wide.shared.gate_up.untyped_storage().data_ptr() == narrow.shared.gate_up.untyped_storage().data_ptr()
    assert wide.local_logits.untyped_storage().data_ptr() == narrow.local_logits.untyped_storage().data_ptr()

    suffix = Scratch.allocate(16, 4, 4, torch.device("cpu"), include_engram=False)
    assert suffix.engram is None
    sliced = suffix.rows(8, 2)
    assert sliced.engram is None
    assert sliced.residual.shape == (8, 4, 5120)
    assert sliced.hidden.shape == (2, 5120)


def test_dp_ep_narrow_planning_world_sizes_and_without_speculation(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    def _sm120_gpus(count: int, total_gib: float = 95.5) -> tuple[planning.Gpu, ...]:
        total = int(total_gib * (1 << 30))
        free = total - (1 << 30)
        return tuple(
            planning.Gpu(i, "RTX PRO 6000", f"gpu-{i}", total, free, (12, 0))
            for i in range(count)
        )

    cp = RECIPE.checkpoints[0]
    wide = replace(RECIPE.parameters, dp_ep=True)
    dual = replace(RECIPE.parameters, dp_ep=True, dp_ep_narrow_max_fleet_concurrency=32)

    cleared = dual.without_speculation()
    assert cleared.speculation is None
    assert cleared.dp_ep_narrow_max_fleet_concurrency == 0

    # 2x 96 GiB raises CapacityError (not ValueError inside without_speculation relief).
    with pytest.raises(CapacityError, match="needs .* GiB weights"):
        planning.plan(RECIPE, cp, _sm120_gpus(2, total_gib=95.5), selected=(0, 1), parameters=dual)

    for world, gib, conc in ((2, 192.0, 32), (4, 95.5, 32), (4, 95.5, 64), (8, 95.5, 64)):
        p_wide = replace(wide, max_concurrency=conc)
        p_dual = replace(dual, max_concurrency=conc)
        sel = tuple(range(world))
        plan_wide = planning.plan(RECIPE, cp, _sm120_gpus(world, total_gib=gib), selected=sel, parameters=p_wide)
        plan_dual = planning.plan(RECIPE, cp, _sm120_gpus(world, total_gib=gib), selected=sel, parameters=p_dual)
        expected_delta = dp_ep_narrow_weights_bytes(world, speculation=True) + dp_ep_narrow_collective_bytes(
            world,
            max_fleet_concurrency=32,
            prefill_chunk=p_dual.prefill_chunk,
            packed_prefill=p_dual.packed_prefill,
            speculation=True,
            widths=p_dual.speculation.widths,
            draft_tokens=p_dual.speculation.draft_tokens,
            token_capacity=p_dual.speculation.effective_token_capacity(conc),
            graph_budget=p_dual.speculation.effective_graph_budget(conc),
            vocabulary_parallel_sampling=(world in p_dual.vocabulary_parallel_world_sizes),
        )
        assert plan_dual.world_size == world and plan_dual.fits is True
        assert plan_dual.weights_bytes - plan_wide.weights_bytes == expected_delta

    auto_4 = planning.plan(RECIPE, cp, _sm120_gpus(4), parameters=dual)
    assert auto_4.world_size == 4 and auto_4.fits is True

    # World size 8 disables narrow VP sampling (vocabulary_parallel_world_sizes=(2, 4, 6)).
    cfg_8 = PreparationConfig(parameters=dual, devices=tuple(range(8)))
    assert cfg_8.dp_ep_narrow_enabled is True
    assert cfg_8.narrow_vocabulary_parallel_sampling is False

    # Inherited DP-EP rejections apply when narrow lanes are enabled.
    ctx_4 = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    for bad in (
        replace(dual, multi_host=True),
        replace(dual, roce_ring=True),
        replace(dual, roce_chain=True),
    ):
        with pytest.raises(UsageError, match="single-host PCIe GPUs"):
            bad.validate(ctx_4)
    dfly2_dual = replace(dual, speculation=replace(dual.speculation, method="dfly2", draft_tokens=5))
    with pytest.raises(UsageError, match="dfly2"):
        dfly2_dual.validate(ctx_4)


def test_dp_ep_narrow_max_fleet_concurrency_cli_status_and_per_rank_bound(monkeypatch):
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    alias = RECIPE.checkpoints[0].alias

    def _parse(argv: list[str]):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=RECIPE.parameters,
            defaults=RECIPE.parameters,
            gpus=(SimpleNamespace(capability=(12, 0)),) * 4,
            world_size=4,
        )
        parser = argparse.ArgumentParser(exit_on_error=False)
        RECIPE.parameters.add_arguments(parser, ctx, include_multi_host=False)
        return parser.parse_args(argv), ctx

    arities = RECIPE.parameters.option_arities(
        ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=RECIPE.parameters, defaults=RECIPE.parameters, world_size=4),
        include_multi_host=False,
    )
    assert "--dp-ep-narrow-max-fleet-concurrency" in arities
    assert "--dp-ep-narrow-lanes" not in arities

    # Legacy flag is rejected with no alias.
    with pytest.raises((argparse.ArgumentError, SystemExit)):
        _parse(["--dp-ep", "--max-concurrency-per-rank", "64", "--dp-ep-narrow-lanes", "32"])

    args, ctx = _parse(
        ["--dp-ep", "--max-concurrency-per-rank", "64", "--dp-ep-narrow-max-fleet-concurrency", "32", "--ep-hetero-recv-tokens", "8192"]
    )
    resolved = RECIPE.parameters.resolve(args, None, alias, ctx)
    assert resolved.max_concurrency == 64
    assert resolved.dp_ep_narrow_max_fleet_concurrency == 32
    resolved.validate(replace(ctx, root=resolved))

    repro = resolved.reproduction_args(replace(ctx, root=resolved))
    assert "--max-concurrency-per-rank" in repro and "--max-concurrency" not in repro
    idx = repro.index("--dp-ep-narrow-max-fleet-concurrency")
    assert repro[idx + 1] == "32"
    assert "--dp-ep-narrow-lanes" not in repro

    parts = resolved.status_parts(replace(ctx, root=resolved))
    assert "narrow TP<=32 fleet" in parts
    assert "concurrency 256 fleet (64/rank)" in parts
    assert "DP4-EP4 · 4 independent KV pools" in parts

    # Fleet narrow cap exceeding per-rank concurrency fails closed during CLI resolution.
    bad_args, bad_ctx = _parse(
        ["--dp-ep", "--max-concurrency-per-rank", "16", "--dp-ep-narrow-max-fleet-concurrency", "32"]
    )
    with pytest.raises(UsageError, match="cannot exceed per-rank concurrency"):
        RECIPE.parameters.resolve(bad_args, None, alias, bad_ctx)

    # Without --dp-ep, both positive and explicit zero values raise UsageError consistently.
    for value in ("32", "0"):
        no_dp_args, no_dp_ctx = _parse(["--dp-ep-narrow-max-fleet-concurrency", value])
        with pytest.raises(UsageError, match="--dp-ep-narrow-max-fleet-concurrency requires --dp-ep"):
            RECIPE.parameters.resolve(no_dp_args, None, alias, no_dp_ctx)
        with pytest.raises(UsageError, match="--dp-ep-narrow-max-fleet-concurrency requires --dp-ep"):
            RECIPE.parameters.validate(
                replace(no_dp_ctx, root=RECIPE.parameters, explicit_flags=frozenset({"--dp-ep-narrow-max-fleet-concurrency"}))
            )

    # Out-of-range values without --dp-ep still fail range validation before the --dp-ep check.
    for invalid in (-1, 65, True):
        with pytest.raises(ValueError, match="dp_ep_narrow_max_fleet_concurrency must be an integer in"):
            DeepSeek41Parameters(dp_ep=False, dp_ep_narrow_max_fleet_concurrency=invalid, speculation=_spec())
    assert ("dp_ep_narrow_max_fleet_concurrency", "--dp-ep-narrow-max-fleet-concurrency", 0) in DeepSeek41Parameters._DP_EP_DEPENDENT_OPTIONS


@pytest.mark.parametrize("dp_ep", [False, True])
def test_prepare_rank_post_tune_cleanup_without_narrow_catalog(monkeypatch, tmp_path, dp_ep: bool):
    import contextlib
    import json

    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs

    (tmp_path / "config.json").write_text(json.dumps({}))
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = DeepSeek41Parameters(
        dp_ep=dp_ep,
        max_concurrency=None if dp_ep else 2,
        max_concurrency_per_rank=2 if dp_ep else None,
        prefill_chunk=256,
        dp_ep_narrow_max_fleet_concurrency=0,
        speculation=None,
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    assert cfg.dp_ep_narrow_enabled is False

    seen_scratch_examples: list[object] = []

    class _FakeScratch:
        @staticmethod
        def allocate(*args, examples=None, **kwargs):
            seen_scratch_examples.append(examples)
            return SimpleNamespace(rows=lambda *a, **kw: SimpleNamespace())

    class _FakeTiered:
        packer = None
        shares_resident_slabs = False
        uses_canonical_w4a8_atoms = False

        @staticmethod
        def configure(*args, **kwargs):
            return _FakeTiered()

        def bind_weights(self, *args, **kwargs):
            pass

        def register_buffers(self, buffers):
            pass

        def close(self):
            pass

        def identity_fields(self):
            return {}

        def resources(self):
            return ()

        def close_resources(self):
            return ()

        def zero_ranges(self):
            return ()

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def register_benchmark_resource(self, *args, **kwargs):
            pass

        def register_scratch(self, arena):
            pass

        def tune(self, **kwargs):
            return {}

    class _ReachedCapture(RuntimeError):
        pass

    class _FakeArena:
        def __init__(self, *args, **kwargs):
            self.released = False

        def release_preparation(self):
            self.released = True

    arena_box: list[_FakeArena] = []

    def _make_arena(*args, **kwargs):
        arena = _FakeArena()
        arena_box.append(arena)
        return arena

    def _capture_forwards(*args, **kwargs):
        raise _ReachedCapture()

    fake_model_cfg = SimpleNamespace(
        text={"hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6, "candidate_source_layer_id": 20},
        decoder_start=None,
        draft=None,
    )
    fake_weights = SimpleNamespace(
        config=fake_model_cfg,
        allocated_bytes=0,
        vision=None,
        draft=None,
        steering=None,
        replicated_attention=None,
        narrow=None,
    )
    fake_tables = SimpleNamespace(
        buffers=dict,
        prefetch_mailboxes={},
        events=lambda: (),
        resident_catalog=lambda: None,
    )
    fake_pool = SimpleNamespace(
        backing=torch.zeros(1),
        memory_capacity=torch.tensor([1]),
        clear_for_preparation=lambda: None,
    )
    fake_requests = SimpleNamespace(grammar_mask=torch.zeros(1), pending_token=torch.zeros(1))
    fake_inputs = SimpleNamespace(buffers=dict)
    fake_admission = SimpleNamespace(__dataclass_fields__={})
    fake_commands = SimpleNamespace(buffers=dict)
    fake_completion = SimpleNamespace(buffers=dict, zero_ranges=lambda: (), nbytes=0)
    core_storage = SimpleNamespace(
        transient=lambda **kw: contextlib.nullcontext(),
        host_allocate=lambda *a, **kw: SimpleNamespace(device_view=torch.zeros(1), host_view=torch.zeros(1)),
        peer_storage=SimpleNamespace(owned={}),
        graph_pool=SimpleNamespace(id=0),
    )

    cpu = torch.device("cpu")
    monkeypatch.setattr(bs.torch, "device", lambda *a, **kw: cpu)
    monkeypatch.setattr(bs.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(bs.torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(bs.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bs.torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(bs, "inspect_indexed_checkpoint", lambda snap: SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=()))
    monkeypatch.setattr("hyperflare_recipes.components.model.validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment", _FakeTiered)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.trellismx_predictor_model_tag", lambda src: None)
    monkeypatch.setattr(bs, "ModelWeights", SimpleNamespace(load=lambda *a, **kw: fake_weights))
    monkeypatch.setattr(bs, "Tables", SimpleNamespace(prepare=lambda *a, **kw: fake_tables))
    monkeypatch.setattr(bs, "continuation_layout", lambda *a, **kw: SimpleNamespace(snapshot_capacity=lambda b: 1, row_bytes=16))
    monkeypatch.setattr(bs, "page_bytes", lambda cfg: 16)
    monkeypatch.setattr(bs, "virtual_device_memory", lambda *a, **kw: 1 << 30)
    monkeypatch.setattr(bs, "ContinuationPool", SimpleNamespace(allocate=lambda *a, **kw: fake_pool))
    monkeypatch.setattr(bs, "DeviceRequestState", SimpleNamespace(allocate=lambda *a, **kw: fake_requests))
    monkeypatch.setattr(bs, "BatchInputs", SimpleNamespace(allocate=lambda *a, **kw: fake_inputs))
    monkeypatch.setattr(bs, "AdmissionBuffers", SimpleNamespace(allocate=lambda *a, **kw: fake_admission))
    monkeypatch.setattr(bs, "StateCommands", SimpleNamespace(allocate=lambda *a, **kw: fake_commands))
    monkeypatch.setattr(bs, "CompletionOutputs", SimpleNamespace(allocate=lambda *a, **kw: fake_completion))
    monkeypatch.setattr(bs, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(bs, "_kv_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(bs, "_context_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(bs, "create_ep_all_to_all_runtime", lambda *a, **kw: SimpleNamespace(slab_bytes=0))
    monkeypatch.setattr(bs, "RecordedPreparationSession", _FakeSession)
    monkeypatch.setattr(bs, "ScratchArena", _make_arena)
    monkeypatch.setattr(bs, "Scratch", _FakeScratch)
    monkeypatch.setattr(bs, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(bs, "_forward_factories", lambda *a, **kw: (lambda *fa, **fkw: object(), lambda *fa, **fkw: object()))
    monkeypatch.setattr(bs, "Metadata", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(bs, "PreparedBatch", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedGeneration", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedResume", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedMaintenance", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "_prepare_speculation_catalog", lambda *a, **kw: None)
    monkeypatch.setattr(bs, "release_unused", lambda: None)
    monkeypatch.setattr(bs, "capture_forwards", _capture_forwards)
    monkeypatch.setattr(bs, "replace", lambda obj, **kw: obj)

    with pytest.raises(_ReachedCapture):
        bs.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=core_storage)

    assert seen_scratch_examples == [None, None]
    assert len(arena_box) == 1 and arena_box[0].released is True


def test_model_weights_load_skips_narrow_markov_head_without_narrow_vp(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.deepseek41 import weights as wmod

    loaded_padded: list[str] = []
    fake_cfg = SimpleNamespace(
        layers=0,
        text={"hidden_size": 16},
        draft=SimpleNamespace(layers=1),
        vision=None,
    )

    class _FakeLoader:
        block_size = (1, 32)

        def __init__(self, manifest, device, **kwargs):
            self._sources: dict = {}
            self.dp_ep_narrow = kwargs["dp_ep_narrow"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensors(self, names):
            return tuple(torch.zeros((4, 16), dtype=torch.bfloat16) for _ in names)

        def load_tensor(self, name):
            if name == "head.weight":
                return torch.zeros((129280, 16), dtype=torch.bfloat16)
            return torch.zeros((4, 16), dtype=torch.bfloat16)

        def load_padded_tensor(self, name, rows, temporary=False):
            loaded_padded.append(name)
            return torch.zeros((rows[1] - rows[0], 16), dtype=torch.bfloat16)

        def load_narrow_layer_repacks(self, i, layer, *, draft=False):
            return SimpleNamespace()

        def load_linear(self, name, rows=None):
            return SimpleNamespace()

    fake_draft = DSparkWeights(
        layers=(SimpleNamespace(),),
        main_projection=SimpleNamespace(),
        context_kv=None,
        main_norm=torch.ones(16),
        norm=torch.ones(16),
        markov_embedding=torch.zeros((4, 4)),
        markov_head=torch.zeros((129280, 16), dtype=torch.bfloat16),
        confidence_head=None,
        draft_head=None,
    )
    monkeypatch.setattr(wmod.ModelConfig, "load", classmethod(lambda cls, path: fake_cfg))
    monkeypatch.setattr(wmod, "DeepSeekWeightLoader", _FakeLoader)
    monkeypatch.setattr(wmod.DSparkWeights, "load", classmethod(lambda cls, *a, **kw: fake_draft))
    monkeypatch.setattr(wmod, "allocated_tensor_bytes", lambda dev: 0)
    monkeypatch.setattr(wmod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(wmod, "main_projection_partition", lambda *a, **kw: None)

    manifest = SimpleNamespace(metadata_path=tmp_path / "config.json")
    shard8 = TensorParallelShard(0, 8)
    loaded = ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=shard8,
        dspark=True,
        dp_ep=True,
        dp_ep_narrow=True,
        narrow_vocabulary_parallel_sampling=False,
    )
    assert loaded.narrow is not None
    assert loaded.narrow.head is not None
    assert loaded.narrow.draft is not None
    assert loaded.narrow.draft.markov_head is None
    assert loaded_padded == []

    loaded_vp = ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=shard8,
        dspark=True,
        dp_ep=True,
        dp_ep_narrow=True,
        narrow_vocabulary_parallel_sampling=True,
    )
    assert loaded_vp.narrow.draft.markov_head is not None
    assert loaded_padded == ["mtp.0.markov_head.head.weight"]


def test_narrow_review_guards_roce_moe_backends_hetero_cap_and_small_packed_prefill(monkeypatch):
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.moe_sm103 import Sm103Experts
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        OffloadedTrellisLayer,
    )

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = DeepSeek41Parameters(
        max_concurrency_per_rank=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        packed_prefill=True,
        dp_ep=True,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=_spec(),
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="single-host PCIe"):
        _narrow_collective_runtimes(
            cfg,
            group=None,
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=True),
            core_storage=SimpleNamespace(peer_storage=None),
            verification_samples=16,
        )

    for backend_cls in (Sm103Experts, OffloadedLayerScales, OffloadedTrellisLayer):
        fake_experts = object.__new__(backend_cls)
        if backend_cls is not Sm103Experts:
            object.__setattr__(fake_experts, "_is_offloaded_layer_scales", True)
        with pytest.raises(ValueError, match="ep_local_world_size"):
            PreparedRoutedExperts(None, fake_experts, ep_local_world_size=4)

    ctx2 = ParameterContext(world_size=2, gpus=(SimpleNamespace(capability=(12, 0)),) * 2)
    ctx4 = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=8192).validate(ctx2)
    with pytest.raises(UsageError, match="--ep-hetero-recv-tokens"):
        DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=8193).validate(ctx2)
    DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=16384).validate(ctx4)
    with pytest.raises(UsageError, match="--ep-hetero-recv-tokens"):
        DeepSeek41Parameters(dp_ep=True, ep_hetero_recv_tokens=16385).validate(ctx4)

    params_b2 = replace(params, dp_ep_narrow_max_fleet_concurrency=2)
    params_b1 = replace(params, dp_ep_narrow_max_fleet_concurrency=1)
    assert PreparationConfig(parameters=params_b2, devices=(0, 1, 2, 3)).narrow_packed_prefill_shapes == ((2, 128, 256),)
    assert PreparationConfig(parameters=params_b1, devices=(0, 1, 2, 3)).narrow_packed_prefill_shapes == ()


def test_prepare_rank_narrow_collective_slab_bytes_supports_mapping(monkeypatch, tmp_path):
    import contextlib
    import json
    from types import MappingProxyType

    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs

    (tmp_path / "config.json").write_text(json.dumps({}))
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency_per_rank=2,
        prefill_chunk=256,
        dp_ep_narrow_max_fleet_concurrency=0,
        speculation=None,
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    backing = {0x1000: 1024}

    sentinels = NarrowCollectiveRuntimes(
        collective="narrow-collective",
        prefill="narrow-prefill",
        vocabulary="narrow-vocabulary",
        result="narrow-result",
        draft_vocabulary="narrow-draft-vocabulary",
        context="narrow-context",
        sampling="narrow-sampling",
        logprob="narrow-logprob",
    )
    expected_resources = (
        "narrow-collective",
        "narrow-prefill",
        "narrow-vocabulary",
        "narrow-draft-vocabulary",
        "narrow-result",
        "narrow-sampling",
        "narrow-logprob",
        "narrow-context",
    )
    expected_close = (
        "narrow-sampling",
        "narrow-logprob",
        "narrow-result",
        "narrow-prefill",
        "narrow-context",
        "narrow-vocabulary",
        "narrow-draft-vocabulary",
        "narrow-collective",
    )
    assert sentinels.resources() == expected_resources
    assert sentinels.close_resources() == expected_close

    def _fake_narrow_collectives(*args, **kwargs):
        backing[0x2000] = 4096
        return sentinels

    class _FakeScratch:
        @staticmethod
        def allocate(*args, **kwargs):
            return SimpleNamespace(rows=lambda *a, **kw: SimpleNamespace())

    class _FakeTiered:
        packer = None
        shares_resident_slabs = False
        uses_canonical_w4a8_atoms = False

        @staticmethod
        def configure(*args, **kwargs):
            return _FakeTiered()

        def bind_weights(self, *args, **kwargs):
            pass

        def register_buffers(self, buffers):
            pass

        def close(self):
            pass

        def identity_fields(self):
            return {}

        def export_kwargs(self, **kwargs):
            return {}

        def resources(self):
            return ()

        def close_resources(self):
            return ()

        def zero_ranges(self):
            return ()

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def register_benchmark_resource(self, *args, **kwargs):
            pass

        def register_scratch(self, arena):
            pass

        def tune(self, **kwargs):
            return {}

        def freeze(self):
            pass

    fake_model_cfg = SimpleNamespace(
        text={"hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6, "candidate_source_layer_id": 20},
        decoder_start=None,
        draft=None,
    )
    fake_weights = SimpleNamespace(
        config=fake_model_cfg,
        allocated_bytes=0,
        vision=None,
        draft=None,
        steering=None,
        replicated_attention=None,
        narrow=None,
    )
    fake_tables = SimpleNamespace(
        sources=(),
        buffers=dict,
        prefetch_mailboxes={},
        events=lambda: (),
        resident_catalog=lambda: None,
    )
    fake_pool = SimpleNamespace(
        backing=torch.zeros(1),
        memory_capacity=torch.tensor([1]),
        clear_for_preparation=lambda: None,
    )
    core_storage = SimpleNamespace(
        transient=lambda **kw: contextlib.nullcontext(),
        host_allocate=lambda *a, **kw: SimpleNamespace(device_view=torch.zeros(1), host_view=torch.zeros(1)),
        peer_storage=SimpleNamespace(owned=MappingProxyType(backing)),
        graph_pool=SimpleNamespace(id=0),
    )

    cpu = torch.device("cpu")
    monkeypatch.setattr(bs.torch, "device", lambda *a, **kw: cpu)
    monkeypatch.setattr(bs.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(bs.torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(bs.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bs.torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(bs.torch.cuda, "memory_reserved", lambda dev=None: 0)
    monkeypatch.setattr(bs.torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(bs.torch.cuda, "mem_get_info", lambda dev=None: (0, 0))
    monkeypatch.setattr(bs, "inspect_indexed_checkpoint", lambda snap: SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=()))
    monkeypatch.setattr("hyperflare_recipes.components.model.validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment", _FakeTiered)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.trellismx_predictor_model_tag", lambda src: None)
    monkeypatch.setattr(bs, "ModelWeights", SimpleNamespace(load=lambda *a, **kw: fake_weights))
    monkeypatch.setattr(bs, "Tables", SimpleNamespace(prepare=lambda *a, **kw: fake_tables))
    monkeypatch.setattr(bs, "continuation_layout", lambda *a, **kw: SimpleNamespace(snapshot_capacity=lambda b: 1, row_bytes=16))
    monkeypatch.setattr(bs, "page_bytes", lambda cfg: 16)
    monkeypatch.setattr(bs, "virtual_device_memory", lambda *a, **kw: 1 << 30)
    monkeypatch.setattr(bs, "ContinuationPool", SimpleNamespace(allocate=lambda *a, **kw: fake_pool))
    monkeypatch.setattr(bs, "DeviceRequestState", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(grammar_mask=torch.zeros(1), pending_token=torch.zeros(1))))
    monkeypatch.setattr(bs, "BatchInputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict)))
    monkeypatch.setattr(bs, "AdmissionBuffers", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(__dataclass_fields__={})))
    monkeypatch.setattr(bs, "StateCommands", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict)))
    monkeypatch.setattr(bs, "CompletionOutputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict, zero_ranges=lambda: (), nbytes=0)))
    monkeypatch.setattr(bs, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(bs, "_narrow_collective_runtimes", _fake_narrow_collectives)
    monkeypatch.setattr(bs, "_kv_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(bs, "_context_gather_runtime", lambda *a, **kw: None)
    class _FakeEpRuntime:
        slab_bytes = 0

    monkeypatch.setattr(bs, "create_ep_all_to_all_runtime", lambda *a, **kw: _FakeEpRuntime())
    monkeypatch.setattr(bs, "RecordedPreparationSession", _FakeSession)
    monkeypatch.setattr(bs, "ScratchArena", lambda *a, **kw: SimpleNamespace(release_preparation=lambda: None, nbytes=0))
    monkeypatch.setattr(bs, "Scratch", _FakeScratch)
    monkeypatch.setattr(bs, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(bs, "_forward_factories", lambda *a, **kw: (lambda *fa, **fkw: object(), lambda *fa, **fkw: object()))
    monkeypatch.setattr(bs, "Metadata", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(bs, "PreparedBatch", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedGeneration", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedResume", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "PreparedMaintenance", lambda *a, **kw: object())
    monkeypatch.setattr(bs, "_prepare_speculation_catalog", lambda *a, **kw: None)
    monkeypatch.setattr(bs, "release_unused", lambda: None)
    captured: dict[str, object] = {}
    monkeypatch.setattr(bs, "capture_forwards", lambda *a, **kw: captured.update(kw) or ({}, {}))
    monkeypatch.setattr(bs, "verified_file_asset", lambda path: {})
    monkeypatch.setattr(bs, "prepare_frontend", lambda *a, **kw: {})
    monkeypatch.setattr(bs, "prepare_contract", lambda *a, **kw: {})
    monkeypatch.setattr(bs, "declare_weights", lambda *a, **kw: ())
    monkeypatch.setattr(bs, "storage_ranges", lambda *a, **kw: ())
    monkeypatch.setattr(bs, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(bs, "PreparedModel", lambda **kw: SimpleNamespace(**kw))

    model = bs.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=core_storage)
    assert model.memory_report["narrow_collective_slab_bytes"] == 4096
    assert captured["collective"] == "narrow-collective"
    sentinel_ids = {id(s) for s in sentinels}
    assert tuple(r for r in model.resources if id(r) in sentinel_ids) == expected_resources
    assert tuple(r for r in model.close_resources if id(r) in sentinel_ids) == expected_close


def test_narrow_catalog_sizing_shared_between_config_and_bootstrap(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41.config import NarrowCatalogSizing, narrow_catalog_sizing

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))

    params = DeepSeek41Parameters(
        dp_ep=True,
        max_concurrency_per_rank=64,
        dp_ep_narrow_max_fleet_concurrency=8,
        packed_prefill=True,
        prefill_chunk=4096,
        speculation=_spec(),
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    direct = narrow_catalog_sizing(
        max_fleet_concurrency=8,
        prefill_chunk=4096,
        packed_prefill=True,
        speculation=True,
        widths=params.speculation.widths,
        draft_tokens=params.speculation.draft_tokens,
        token_capacity=cfg.speculative_token_capacity,
        graph_budget=cfg.speculative_graph_budget,
    )
    assert isinstance(cfg.narrow_sizing, NarrowCatalogSizing)
    assert cfg.narrow_sizing == direct
    assert cfg.narrow_max_batch == direct.max_batch
    assert cfg.narrow_pcie_all_reduce_tokens == direct.pcie_all_reduce_tokens
    assert cfg.narrow_packed_prefill_shapes == direct.packed_prefill_shapes
    assert cfg.narrow_packed_speculative_shapes == direct.packed_speculative_shapes


def test_narrow_catalog_sizing_defaults_accept_none_graph_budget():
    from hyperflare_recipes.recipes.deepseek41.config import (
        dp_ep_narrow_collective_bytes,
        narrow_catalog_sizing,
    )

    default_sizing = narrow_catalog_sizing(max_fleet_concurrency=32, prefill_chunk=4096)
    explicit_sizing = narrow_catalog_sizing(max_fleet_concurrency=32, prefill_chunk=4096, graph_budget=24)
    assert default_sizing == explicit_sizing
    assert narrow_packed_speculative_shapes(32, 8, graph_budget=None) == narrow_packed_speculative_shapes(
        32, 8, graph_budget=24
    )
    none_budget_bytes = dp_ep_narrow_collective_bytes(
        4, max_fleet_concurrency=32, prefill_chunk=4096, widths=(1, 2, 3, 4, 5, 6, 7, 8),
        draft_tokens=7, token_capacity=128, graph_budget=None,
    )
    explicit_budget_bytes = dp_ep_narrow_collective_bytes(
        4, max_fleet_concurrency=32, prefill_chunk=4096, widths=(1, 2, 3, 4, 5, 6, 7, 8),
        draft_tokens=7, token_capacity=128, graph_budget=24,
    )
    assert none_budget_bytes == explicit_budget_bytes
    short_prefill_bytes = dp_ep_narrow_collective_bytes(
        4, max_fleet_concurrency=32, prefill_chunk=4096,
        prefill_capacities=(64, 128, 256),
        widths=(1, 2, 3, 4, 5, 6, 7, 8), draft_tokens=7, token_capacity=128,
    )
    assert short_prefill_bytes < explicit_budget_bytes
