# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA parity tests for Inkling 2 optimization pack paths."""

from dataclasses import dataclass, replace
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.row_shards import RowShards, row_sharding_fits
from hyperflare_recipes.parameters import DraftQuantizationParameters, OnlineMXFP8Parameters
from hyperflare_recipes.recipes.inkling2 import residual as inkling_residual
from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.inkling2.recipe import MINI_RECIPE, RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from tests.cli.test_planning import derive, gpu


CUDA_REQUIRED = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def test_row_shards_halo_and_tail_exchange_matches_contiguous():
    world, tokens, halo, columns = 4, 32, 3, 8
    full = torch.arange(tokens * columns, dtype=torch.bfloat16).reshape(tokens, columns)
    starts = torch.tensor([0, 0, 0], dtype=torch.int32)
    lengths = torch.tensor([5, 11, 16], dtype=torch.int32)
    qsl = torch.tensor([0, 5, 16, 32], dtype=torch.int32)
    requests = torch.cat([torch.full((int(n),), i, dtype=torch.int32) for i, n in enumerate(lengths)])
    positions = torch.cat([torch.arange(int(n), dtype=torch.int32) for n in lengths])
    meta = SimpleNamespace(
        starts=starts,
        lengths=lengths,
        query_start_loc=qsl,
        requests=requests,
        positions=positions,
        state_rows=torch.arange(3, dtype=torch.int32),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
    )

    shards = [RowShards.of(r, world, tokens, full.device, halo=halo) for r in range(world)]
    shard_metas = [s.metadata(meta) for s in shards]
    rows = tokens // world
    extended = []
    edges = []
    for r, (s, sm) in enumerate(zip(shards, shard_metas, strict=True)):
        ext = torch.zeros((halo + rows, columns), dtype=full.dtype)
        ext[halo:] = full[r * rows : (r + 1) * rows]
        extended.append(ext)
        edges.append(s.edges(ext, sm))

    exchanged = torch.stack(edges, dim=1).reshape(edges[0].shape[0], world * columns)
    expected_tails = torch.cat([
        full[int(qsl[i]) + max(int(lengths[i]) - halo, 0) : int(qsl[i + 1])]
        for i in range(len(lengths))
    ], dim=0)

    for r, (s, sm, ext) in enumerate(zip(shards, shard_metas, extended, strict=True)):
        tails = s.place_edges(ext, exchanged, sm)
        torch.testing.assert_close(tails, expected_tails)
        expected_halo = full[(r - 1) * rows + rows - halo : r * rows] if r > 0 else full[rows - halo : rows]
        torch.testing.assert_close(ext[:halo], expected_halo)


def test_row_shards_padded_chunk_with_zero_live_ranks_and_multistream_parity():
    """Verify row sharding when trailing ranks have live_count == 0 and on 3-stream global layers."""
    world, tokens, halo, columns = 4, 32, 3, 16
    rows = tokens // world
    # Only 10 live tokens out of 32: ranks 0 (8 live), 1 (2 live), 2 (0 live), 3 (0 live).
    live = 10
    lengths = torch.tensor([4, 6], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 10], dtype=torch.int32)
    requests = torch.zeros(tokens, dtype=torch.int32)
    requests[:4] = 0
    requests[4:10] = 1
    positions = torch.full((tokens,), -1, dtype=torch.int32)
    positions[:4] = torch.arange(4, dtype=torch.int32)
    positions[4:10] = torch.arange(6, dtype=torch.int32)
    meta = SimpleNamespace(
        starts=torch.tensor([0, 0], dtype=torch.int32),
        lengths=lengths,
        query_start_loc=qsl,
        requests=requests,
        positions=positions,
        state_rows=torch.tensor([0, 1], dtype=torch.int32),
        live_counts=torch.tensor([live], dtype=torch.int32),
    )

    gen = torch.Generator().manual_seed(17)
    sources = tuple(torch.randn(tokens, columns, generator=gen, dtype=torch.bfloat16) for _ in range(3))
    queries = torch.randn(3, columns, generator=gen, dtype=torch.float32) * (columns ** -0.5)
    norms = tuple(torch.ones(columns, dtype=torch.bfloat16) for _ in range(3))

    def reference_mix(srcs):
        stacked = torch.stack([s.float() for s in srcs], dim=0)  # [S, T, C]
        outputs = []
        for q, norm in zip(queries, norms, strict=True):
            scores = torch.einsum("stc,c->st", stacked, q).softmax(dim=0)
            mixed = torch.einsum("st,stc->tc", scores, stacked)
            inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            outputs.append((mixed * inv * norm.float()).to(torch.bfloat16))
        return outputs

    full_streams = reference_mix(sources)
    shards = [RowShards.of(r, world, tokens, torch.device("cpu"), halo=halo) for r in range(world)]
    shard_metas = [s.metadata(meta) for s in shards]
    assert [int(sm.live_count.item()) for sm in shard_metas] == [8, 2, 0, 0]

    # Run 3-stream mix independently on each rank's shard and gather back to full rows.
    gathered = [torch.empty_like(stream) for stream in full_streams]
    for r, s in enumerate(shards):
        local_sources = tuple(src[s.own_rows] for src in sources)
        local_streams = reference_mix(local_sources)
        for idx, ls in enumerate(local_streams):
            gathered[idx][r * rows : (r + 1) * rows] = ls
    for actual, expected in zip(gathered, full_streams, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Also verify edge/tail exchange preserves live request tails when trailing ranks are all padding.
    full_x = torch.randn(tokens, columns, generator=gen, dtype=torch.bfloat16)
    extended, edges = [], []
    for r, (s, sm) in enumerate(zip(shards, shard_metas, strict=True)):
        ext = torch.zeros((halo + rows, columns), dtype=torch.bfloat16)
        ext[halo:] = full_x[r * rows : (r + 1) * rows]
        extended.append(ext)
        edges.append(s.edges(ext, sm))
    exchanged = torch.stack(edges, dim=1).reshape(edges[0].shape[0], world * columns)
    expected_tails = torch.cat([full_x[1:4], full_x[7:10]], dim=0)
    for r, (s, sm, ext) in enumerate(zip(shards, shard_metas, extended, strict=True)):
        tails = s.place_edges(ext, exchanged, sm)
        torch.testing.assert_close(tails, expected_tails, rtol=0, atol=0)
        if r == 0:
            assert (sm.convolution.positions[:halo] == -1).all()
        else:
            torch.testing.assert_close(ext[:halo], full_x[r * rows - halo : r * rows], rtol=0, atol=0)


def test_row_sharding_fits_checks_edge_and_route_gather_capacity(monkeypatch):
    from hyperflare_recipes.components import row_shards as rs_mod

    class FakeRoceRuntime:
        def __init__(self, *, world_size=4, max_gather_bytes=1 << 20, max_shard_bytes=1 << 26):
            self.world_size = world_size
            self.max_gather_bytes = max_gather_bytes
            self.max_shard_bytes = max_shard_bytes

    monkeypatch.setattr(rs_mod, "_roce", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(
        rs_mod.PreparedReduceScatter, "fits",
        staticmethod(lambda rt, src, dst: src.numel() * src.element_size() <= rt.max_shard_bytes),
    )
    monkeypatch.setattr(
        rs_mod.PreparedGatherShards, "fits",
        staticmethod(lambda rt, src, dst: dst.numel() * dst.element_size() <= rt.max_shard_bytes
                     and src.shape[1] * src.element_size() % 16 == 0),
    )

    partial = torch.empty((2048, 4608), dtype=torch.bfloat16)
    rt_ok = FakeRoceRuntime(max_gather_bytes=4 * 1024 * 1024, max_shard_bytes=32 * 1024 * 1024)
    assert row_sharding_fits(rt_ok, partial, halo=3, minimum_rows=2048, requests=1, top_k=8)
    # Odd top_k is rejected for PreparedRouteGather (16-byte alignment).
    assert not row_sharding_fits(rt_ok, partial, halo=3, minimum_rows=2048, requests=1, top_k=7)
    # Tight max_gather_bytes rejects edge exchange even though partial fits.
    rt_small_gather = FakeRoceRuntime(max_gather_bytes=1024, max_shard_bytes=32 * 1024 * 1024)
    assert not row_sharding_fits(rt_small_gather, partial, halo=3, minimum_rows=2048, requests=1, top_k=8)
    # Below minimum_rows returns False.
    assert not row_sharding_fits(rt_ok, partial[:1024], halo=3, minimum_rows=2048, requests=1, top_k=8)


def test_draft_quantization_default_method_and_manifest_inheritance():
    context_none = ParameterContext(
        checkpoint=SimpleNamespace(alias="inkling-2-mini"),
        root=SimpleNamespace(speculation=SimpleNamespace(draft_tokens=7, method=None)),
    )
    # Explicit default_method="dspark" resolves method=None while preserving strict validation.
    params = DraftQuantizationParameters(
        draft_head_quantization="nvfp4",
        markov_head_quantization="fp8",
        draft_body_quantization="mxfp8",
        draft_head_choices=("nvfp4",),
        markov_head_choices=("fp8",),
        draft_body_choices=("mxfp8",),
        draft_body_methods=("dspark", "dflash2"),
        default_method="dspark",
    )
    params.validate(context_none)

    # Empty draft_body_methods fails closed rather than bypassing validation.
    empty_methods = replace(params, draft_body_methods=())
    with pytest.raises(UsageError, match="not supported"):
        empty_methods.validate(context_none)

    # Method outside draft_body_methods is rejected.
    restricted = DraftQuantizationParameters(
        draft_body_quantization="mxfp8",
        draft_body_choices=("mxfp8",),
        draft_body_methods=("dflash2",),
    )
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        restricted.validate(context_none)

    # OnlineMXFP8Parameters manifest inheritance works for Mini DFlash2 across both "all"
    # and "with-vocabulary-head" scopes, and does not emit draft_body_quantization for DSpark
    # (whose draft weights are controlled strictly by --draft-body-quantization).
    for scope in ("all", "with-vocabulary-head"):
        dflash2_params = replace(
            MINI_RECIPE.parameters,
            max_concurrency=8,
            speculation=replace(MINI_RECIPE.parameters.speculation, method="dflash2"),
            online_mxfp8=replace(MINI_RECIPE.parameters.online_mxfp8, enabled=True, scope=scope),
        )
        dflash2_plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=dflash2_params)
        dflash2_manifest = {
            k: (s, v) for k, s, v in dflash2_plan.parameters.manifest_parameters(dflash2_plan.parameter_context)
        }
        assert dflash2_manifest["speculation.draft_body_quantization"] == (ParameterScope.DRAFT_WEIGHT, "mxfp8")

        dspark_params = replace(
            MINI_RECIPE.parameters,
            max_concurrency=8,
            online_mxfp8=replace(MINI_RECIPE.parameters.online_mxfp8, enabled=True, scope=scope),
        )
        dspark_plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=dspark_params)
        dspark_manifest = {
            k: (s, v) for k, s, v in dspark_plan.parameters.manifest_parameters(dspark_plan.parameter_context)
        }
        assert "speculation.draft_body_quantization" not in dspark_manifest

    # Explicit --draft-body-quantization mxfp8 emits DRAFT_WEIGHT scope for DSpark.
    dspark_explicit = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(MINI_RECIPE.parameters.draft_quantization, draft_body_quantization="mxfp8"),
    )
    dspark_explicit_plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=dspark_explicit)
    dspark_explicit_manifest = {
        k: (s, v)
        for k, s, v in dspark_explicit_plan.parameters.manifest_parameters(dspark_explicit_plan.parameter_context)
    }
    assert dspark_explicit_manifest["speculation.draft_body_quantization"] == (ParameterScope.DRAFT_WEIGHT, "mxfp8")

    # Subset scopes not listed in inherit_draft_body_scopes do not inherit draft-body MXFP8.
    subset_ctx = ParameterContext(
        checkpoint=SimpleNamespace(alias="subset-model"),
        root=SimpleNamespace(speculation=SimpleNamespace(draft_tokens=7, method="dflash2")),
    )
    subset_online = OnlineMXFP8Parameters(
        enabled=True,
        scope="kda-input",
        supported_scopes=("all", "kda-input"),
    )
    subset_manifest = {k: (s, v) for k, s, v in subset_online.manifest_parameters(subset_ctx)}
    assert "speculation.draft_body_quantization" not in subset_manifest


def test_model_weights_load_online_mxfp8_scope_forwarding(monkeypatch):
    from hyperflare_recipes.components import dflash2_weights, vocabulary as vocab_mod
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2 import dflash, dspark_weights, weights as weights_mod

    assert "online_mxfp8" not in inspect.signature(dspark_weights.DraftWeights.load).parameters

    hidden, vocab = 64, 64

    @dataclass(frozen=True)
    class _FakeConfig:
        text: object
        draft: object = None

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, progress=None, vision=True,
                     attention_codec=None, expert_scale_compression=None):
            self.config = _FakeConfig(
                text=SimpleNamespace(layers=1, vocabulary=vocab, hidden=hidden, loop=None),
                draft=None,
            )
            self.scale_scratch = ()
            self.attention_codec = attention_codec
            self._sources = {
                "model.language_model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
                "lm_head.weight": torch.ones((vocab, hidden), dtype=torch.bfloat16),
            }
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _copy(self, dst, src):
            dst.copy_(src)

        def load_layer(self, index):
            return f"layer-{index}"

        def load_tensor(self, name):
            return torch.ones((hidden,), dtype=torch.bfloat16)

        def load_tensors(self, names):
            return tuple(self.load_tensor(name) for name in names)

    dflash_calls = []
    dspark_calls = []
    mxfp8_head_calls = []
    events = []

    monkeypatch.setattr(weights_mod, "InklingWeightLoader", _FakeLoader)
    monkeypatch.setattr(weights_mod, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype))
    monkeypatch.setattr(weights_mod, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(dflash, "load_config", lambda snapshot, text: SimpleNamespace(name="dflash"))
    def recording_loader(calls, name):
        def load(cls, *args, **kwargs):
            calls.append(kwargs)
            events.append("draft")
            return name
        return classmethod(load)

    def recording_head(head):
        mxfp8_head_calls.append(head)
        events.append("head")
        return ("mxfp8-head", head)

    monkeypatch.setattr(dflash2_weights.DraftWeights, "load", recording_loader(dflash_calls, "dflash-draft"))
    monkeypatch.setattr(dspark_weights.DraftWeights, "load", recording_loader(dspark_calls, "dspark-draft"))
    monkeypatch.setattr(vocab_mod, "mxfp8_draft_head", recording_head)

    manifest = SimpleNamespace(snapshot=Path("/tmp/fake-inkling"), tensors={})
    shard = TensorParallelShard(0, 1)

    q8_head_calls: list[dict] = []

    def fake_q8_head(weight, *, codec):
        events.append("head")
        q8_head_calls.append({"codec": codec, "shape": tuple(weight.shape)})
        return ("q8-head", tuple(weight.shape))

    monkeypatch.setattr(weights_mod, "quantize_bf16_linear_as", fake_q8_head)

    for online, scope, body, expected_dflash_mxfp8 in (
        (False, "all", None, False),
        (True, "all", None, True),
        (True, "with-vocabulary-head", None, True),
        (True, "q8", None, False),
        (True, "q8-head", None, False),
        (True, "q8-all", None, False),
        (False, "all", "mxfp8", True),
    ):
        dflash_calls.clear()
        mxfp8_head_calls.clear()
        q8_head_calls.clear()
        events.clear()
        loaded = weights_mod.ModelWeights.load(
            manifest, torch.device("cpu"), shard=shard, vision=False,
            speculative_method="dflash2", draft_snapshot=Path("/tmp/fake-dflash"),
            online_mxfp8=online, online_mxfp8_scope=scope, draft_body_quantization=body,
        )
        assert len(dflash_calls) == 1
        assert dflash_calls[0]["online_mxfp8"] is expected_dflash_mxfp8
        converted_mxfp8 = online and scope == "with-vocabulary-head"
        converted_q8 = online and scope in ("q8-head", "q8-all")
        assert (len(mxfp8_head_calls) == 1) is converted_mxfp8
        assert (len(q8_head_calls) == 1) is converted_q8
        assert (isinstance(loaded.unembedding, tuple) and loaded.unembedding[0] == "mxfp8-head") is converted_mxfp8
        assert (isinstance(loaded.unembedding, tuple) and loaded.unembedding[0] == "q8-head") is converted_q8
        # The target head is converted before the drafter reads its BF16 source.
        if converted_mxfp8 or converted_q8:
            assert events.index("head") < events.index("draft")

    for online, scope, body in (
        (False, "all", None),
        (True, "all", None),
        (True, "with-vocabulary-head", None),
        (True, "q8", None),
        (True, "q8-head", None),
        (True, "q8-all", None),
        (False, "all", "mxfp8"),
    ):
        dspark_calls.clear()
        mxfp8_head_calls.clear()
        q8_head_calls.clear()
        events.clear()
        loaded = weights_mod.ModelWeights.load(
            manifest, torch.device("cpu"), shard=shard, vision=False,
            speculative_method="dspark",
            online_mxfp8=online, online_mxfp8_scope=scope, draft_body_quantization=body,
        )
        assert len(dspark_calls) == 1
        assert "online_mxfp8" not in dspark_calls[0]
        assert dspark_calls[0]["draft_body_quantization"] == body
        converted_mxfp8 = online and scope == "with-vocabulary-head"
        converted_q8 = online and scope in ("q8-head", "q8-all")
        assert (len(mxfp8_head_calls) == 1) is converted_mxfp8
        assert (len(q8_head_calls) == 1) is converted_q8
        assert (isinstance(loaded.unembedding, tuple) and loaded.unembedding[0] == "mxfp8-head") is converted_mxfp8
        assert (isinstance(loaded.unembedding, tuple) and loaded.unembedding[0] == "q8-head") is converted_q8
        assert events == (["head", "draft"] if (converted_mxfp8 or converted_q8) else ["draft"])


def test_parallel_draft_round_propose_recurrent_precompute_variants():
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    b, w, block, hidden, vocab = 2, 4, 4, 8, 16
    device = torch.device("cpu")

    class _PrecomputeHiddenOnlyHead:
        """Matches PreparedSm103RecurrentProposalHead.step() (no ctx_proj, no **kwargs)."""

        def __init__(self):
            self.hid_calls = 0
            self.step_calls = 0

        def begin(self, context):
            return torch.zeros((context.shape[0], 4), dtype=torch.bfloat16, device=context.device)

        def precompute_hidden(self, hidden_steps):
            self.hid_calls += 1
            return hidden_steps + 1.0

        def step(self, state, previous, hidden, context, base, *,
                 hid_proj: torch.Tensor | None = None, out: torch.Tensor | None = None):
            assert hid_proj is not None
            assert out is not None
            self.step_calls += 1
            out.copy_(base + 1.0)
            return state, out

    class _PrecomputeBothHead:
        """Matches PreparedRecurrentProposalHead.step() with both precompute hooks."""

        def __init__(self):
            self.hid_calls = 0
            self.ctx_calls = 0
            self.step_calls = 0

        def begin(self, context):
            return torch.zeros((context.shape[0], 4), dtype=torch.bfloat16, device=context.device)

        def precompute_hidden(self, hidden_steps):
            self.hid_calls += 1
            return hidden_steps + 1.0

        def precompute_context(self, context):
            self.ctx_calls += 1
            return context + 2.0

        def step(self, state, previous, hidden, context, base, *,
                 hid_proj: torch.Tensor | None = None, ctx_proj: torch.Tensor | None = None,
                 out: torch.Tensor | None = None):
            assert hid_proj is not None
            assert ctx_proj is not None
            assert out is not None
            self.step_calls += 1
            out.copy_(base + 2.0)
            return state, out

    class _PlainRecurrentHead:
        """Minimal positional-only recurrent head without precompute hooks."""

        def __init__(self):
            self.step_calls = 0

        def begin(self, context):
            return torch.zeros((context.shape[0], 4), dtype=torch.bfloat16, device=context.device)

        def step(self, state, previous, hidden, context, base):
            self.step_calls += 1
            return state, base + 3.0

    class _FakeFullProposal:
        step_gated = False
        active_steps = w - 1

        def __init__(self):
            self.seen_steps = []

        def run_step(self, index, scores, drafts, *, pending, seeds, offsets, probabilities,
                     valid, tokens, tile_masses, token_limits):
            self.seen_steps.append((index, scores[:, index].clone()))
            drafts[:, index] = index + 5
            valid[:, index] = True

    def make_round(recurrent_head):
        rnd = object.__new__(PreparedParallelDraftRound)
        rnd.generate_proposals = True
        rnd.batch = b
        rnd.width = w
        rnd.operations = (None, (), None, None)
        rnd.vocabulary_parallel = True
        rnd.distribution_confidence = False
        rnd.draft_mass_shape = (b, w - 1, 1)
        rnd.probability_shape = (b, w - 1, vocab)
        rnd.shortlisted_selector = None
        rnd.selector = None
        rnd.markov = None
        rnd.proposal_block = None
        rnd.full_proposal = _FakeFullProposal()
        rnd.recurrent = recurrent_head
        rnd.validator = SimpleNamespace(
            validate=lambda: (None, None),
            begin=lambda validated, present=None: SimpleNamespace(
                lengths=torch.ones(b, dtype=torch.int32, device=device),
            ),
        )
        rnd.validation = lambda x: x
        rnd.draft = lambda meta: (
            torch.zeros((b * block, vocab), dtype=torch.bfloat16, device=device),
            None,
            {
                "hidden": torch.ones((b * block, hidden), dtype=torch.bfloat16, device=device),
                "recurrent_context": torch.ones((b, hidden), dtype=torch.bfloat16, device=device),
            },
        )
        rnd.owner = SimpleNamespace(
            block_size=block,
            logit_offset=0,
            weights=SimpleNamespace(
                shard=SimpleNamespace(world_size=1),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
            ),
            requests=SimpleNamespace(
                capacity=b,
                histogram=torch.zeros((b, 1), dtype=torch.int32, device=device),
                consumed_tokens=torch.zeros(b, dtype=torch.int64, device=device),
                pending_token=torch.tensor([3, 4], dtype=torch.int64, device=device),
                generation=torch.zeros(b, dtype=torch.int64, device=device),
                seed=torch.zeros(b, dtype=torch.int64, device=device),
                vocab_size=vocab,
            ),
            inputs=SimpleNamespace(
                row_slot_ids=torch.arange(b, dtype=torch.int32, device=device),
                query_lengths=torch.full((b,), w, dtype=torch.int32, device=device),
                request_state_rows=torch.arange(b, dtype=torch.int64, device=device).unsqueeze(1),
                page_tables=torch.zeros((b, 2), dtype=torch.int32, device=device),
                live_rows=torch.tensor([b], dtype=torch.int32, device=device),
            ),
            generation=torch.zeros(b, dtype=torch.int64, device=device),
            offset=torch.zeros(b, dtype=torch.int64, device=device),
        )
        return rnd

    probabilities = torch.zeros((b, w - 1, vocab), dtype=torch.float32, device=device)

    hid_only = _PrecomputeHiddenOnlyHead()
    rnd_hid = make_round(hid_only)
    prop_hid = rnd_hid.propose(advance_rng=False, probabilities=probabilities)
    assert hid_only.hid_calls == 1 and hid_only.step_calls == w - 1
    assert torch.equal(prop_hid.drafts, torch.tensor([[5, 6, 7], [5, 6, 7]]))
    assert all(torch.equal(step_scores, torch.ones((b, vocab), dtype=torch.bfloat16))
               for _, step_scores in rnd_hid.full_proposal.seen_steps)

    both = _PrecomputeBothHead()
    rnd_both = make_round(both)
    rnd_both.propose(advance_rng=False, probabilities=probabilities)
    assert both.hid_calls == 1 and both.ctx_calls == 1 and both.step_calls == w - 1
    assert all(torch.equal(step_scores, torch.full((b, vocab), 2.0, dtype=torch.bfloat16))
               for _, step_scores in rnd_both.full_proposal.seen_steps)

    plain = _PlainRecurrentHead()
    rnd_plain = make_round(plain)
    rnd_plain.propose(advance_rng=False, probabilities=probabilities)
    assert plain.step_calls == w - 1
    assert all(torch.equal(step_scores, torch.full((b, vocab), 3.0, dtype=torch.bfloat16))
               for _, step_scores in rnd_plain.full_proposal.seen_steps)


def test_row_shard_prefill_validation_and_csf_capability_guard(monkeypatch):
    # Mini TP1 rejects --row-shard-prefill at planning time and in PreparationConfig.
    mini_rs = replace(MINI_RECIPE.parameters, max_concurrency=8, row_shard_prefill=True)
    with pytest.raises(UsageError, match="--row-shard-prefill"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=mini_rs)
    with pytest.raises(ValueError, match="tensor parallelism"):
        PreparationConfig(devices=(0,), parameters=mini_rs)

    # Non-boolean row_shard_prefill raises TypeError.
    with pytest.raises(TypeError, match="row_shard_prefill"):
        replace(RECIPE.parameters, row_shard_prefill=1)

    # Small TP4 accepts --row-shard-prefill at planning time on SM120/SM121, rejects SM103,
    # and PreparationConfig requires multi-host RoCE topology.
    small_rs = replace(RECIPE.parameters, max_concurrency=8, row_shard_prefill=True)
    plan = derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3), parameters=small_rs)
    assert plan.parameters.row_shard_prefill is True
    with pytest.raises(UsageError, match="SM103"):
        derive(
            model=RECIPE,
            gpus=tuple(gpu(i, 95, capability=(10, 3)) for i in range(4)),
            selected=(0, 1, 2, 3),
            parameters=small_rs,
        )
    with pytest.raises(ValueError, match="multi-host RoCE"):
        PreparationConfig(devices=(0, 1, 2, 3), parameters=small_rs)
    cfg = PreparationConfig(devices=(0, 0, 0, 0), hosts=("h0", "h1", "h2", "h3"), parameters=small_rs)
    assert cfg.row_shard_prefill is True

    # Small CSF passes with the pinned b12x (which includes dual NVFP4 A4/A16 SiTU CSF)
    # and fails closed with a clear UsageError when b12x lacks support.
    small_csf = replace(
        RECIPE.parameters,
        max_concurrency=8,
        expert_scale_compression=replace(RECIPE.parameters.expert_scale_compression, encoding="csf"),
    )
    csf_plan = derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3), parameters=small_csf)
    assert csf_plan.parameters.expert_scale_compression.encoding == "csf"

    from b12x.moe import fused_moe as moe

    def fake_plan_weights(**kwargs):
        raise ValueError("CSF scale compression requires gated native MXFP4 A8/A16 or NVFP4 A4/A16")

    monkeypatch.setattr(moe, "plan_weights", fake_plan_weights)
    with pytest.raises(UsageError, match="does not support dual NVFP4 A4/A16 SiTU CSF"):
        derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3), parameters=small_csf)


def test_inkling_weight_loader_scale_scratch_and_export_zero_ranges():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2.weights import InklingWeightLoader
    from ignition.preparation.disposable import storage_ranges

    def make_loader(encoding, *, loop=None):
        loader = InklingWeightLoader.__new__(InklingWeightLoader)
        loader.expert_scale_compression = encoding
        loader.device = torch.device("cpu")
        loader.shard = TensorParallelShard(0, 4 if loop is None else 1)
        loader.config = SimpleNamespace(
            text=SimpleNamespace(
                experts=384,
                hidden=4608,
                intermediate=2304,
                loop=loop,
            )
        )
        return loader

    assert make_loader(None).scale_scratch == ()
    assert make_loader("csf", loop=SimpleNamespace()).scale_scratch == ()

    scratch = make_loader("csf").scale_scratch
    assert len(scratch) == 2
    assert tuple(scratch[0].shape) == (384, 1152, 288)
    assert tuple(scratch[1].shape) == (384, 4608, 36)
    assert all(t.dtype == torch.float8_e4m3fn for t in scratch)
    ranges = storage_ranges(scratch)
    assert len(ranges) == 2
    assert sum(length for _, length in ranges) == sum(t.nbytes for t in scratch)


def test_residual_mix_tracing_bypasses_triton_compile(monkeypatch):
    calls = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        calls.append((kernel, compiled, grid))

    monkeypatch.setattr(inkling_residual, "launch_triton", fake_launch)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    mix = inkling_residual.PreparedResidualMix.__new__(inkling_residual.PreparedResidualMix)
    mix.tokens = 4
    mix.hidden = 8
    mix.sources = 2
    mix.streams = 2
    mix.addend = False
    mix.eps = 1e-6
    mix.split_streams = False
    mix.compiled = None
    mix.fused_compiled = None
    mix.options = {}
    mix.queries = torch.zeros(2, 8)
    mix.norms = (torch.ones(8), torch.ones(8))
    mix._can_use_sm103_cuda = lambda *_: False

    def fail_prepare(_sample):
        raise AssertionError("_prepare_triton_kernels must not run while compiling")

    mix._prepare_triton_kernels = fail_prepare
    sources = (torch.zeros(4, 8), torch.zeros(4, 8))

    out_mix = mix.mix(sources)
    out_norm = mix(sources)
    assert len(out_mix) == 2 and len(out_norm) == 2
    assert len(calls) == 2
    assert calls[0][1] is None and calls[1][1] is None


@pytest.mark.parametrize("tokens,expected_mode", [(16, "a16"), (64, "a16"), (128, "a4")])
def test_routed_experts_resolves_single_capacity_a16_cutoff(monkeypatch, tokens, expected_mode):
    captured = {}
    route_check = {}

    class FakeFusedMoe:
        PreparedExperts = type("PreparedExperts", (), {})

        @staticmethod
        def ExecutionCapacity(**kwargs):
            return SimpleNamespace(**kwargs)

        @staticmethod
        def bind(*args, **kwargs):
            return SimpleNamespace()

        @staticmethod
        def supports_route_output(*args, **kwargs):
            route_check.update(kwargs)
            return False

        @staticmethod
        def plan_execution(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                scratch_specs=lambda: (
                    SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu"), nbytes=64),
                ),
                request=lambda **_: SimpleNamespace(spec=None),
            )

    monkeypatch.setattr("hyperflare_recipes.components.moe.fused_moe", FakeFusedMoe)
    monkeypatch.setattr("hyperflare_recipes.components.moe.declare", lambda *args, **kwargs: None)
    experts = SimpleNamespace(
        _impl=SimpleNamespace(nvfp4_csf=None),
        nvfp4_csf=None,
        has_csf_blocks=False,
        representation=None,
        num_experts=8,
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        plan=SimpleNamespace(
            activation=SimpleNamespace(
                a16_max_tokens=64,
                outer_scale="token",
                mode=SimpleNamespace(value="a4"),
            )
        ),
    )
    session = SimpleNamespace(declare=lambda reqs: None)
    source = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    ids = torch.zeros(tokens, 2, dtype=torch.int32)
    weights = torch.zeros(tokens, 2, dtype=torch.float32)
    output = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    route_output = torch.zeros(tokens, 2, 16, dtype=torch.bfloat16)

    PreparedRoutedExperts(
        source,
        experts,
        ids,
        weights,
        output,
        session=session,
        name="test-experts",
        route_output=route_output,
    )
    assert route_check["activation_mode"] == expected_mode
    assert captured["activation_mode"] == expected_mode


@pytest.mark.parametrize(
    "mode,tokens,expected_mode",
    [("prefill", 4096, "a4"), ("decode", 32, "a16"), ("verify", 64, "a16"), ("verify", 128, "a16")],
)
def test_inkling2_layer_build_experts_preserves_a16_verify_precision(monkeypatch, mode, tokens, expected_mode):
    from hyperflare_recipes.recipes.inkling2 import decoder as inkling_decoder

    captured = {}

    class FakeExperts:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", FakeExperts)
    layer = object.__new__(inkling_decoder.PreparedLayer)
    source = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    routes = SimpleNamespace(ids=torch.zeros(tokens, 2, dtype=torch.int32), weights=torch.ones(tokens, 2))
    weights = SimpleNamespace(experts=SimpleNamespace())

    layer._build_experts(
        source,
        weights,
        routes,
        tokens=tokens,
        mode=mode,
        session=SimpleNamespace(),
        workspace=None,
        name="layer0",
        example=lambda role, shape: torch.zeros(shape, dtype=torch.bfloat16),
    )
    assert captured["activation_mode"] == expected_mode

    # MXFP8 routed experts (plan.activation.mode == "a8") pass activation_mode=None across all modes.
    captured.clear()
    mxfp8_weights = SimpleNamespace(
        experts=SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(mode="a8")))
    )
    layer._build_experts(
        source,
        mxfp8_weights,
        routes,
        tokens=tokens,
        mode=mode,
        session=SimpleNamespace(),
        workspace=None,
        name="layer40",
        example=lambda role, shape: torch.zeros(shape, dtype=torch.bfloat16),
    )
    assert captured["activation_mode"] is None


@CUDA_REQUIRED
@torch.no_grad()
def test_widened_quantized_projection_and_prepared_logits_mxfp8_cuda():
    from hyperflare_recipes.components.vocabulary import (
        PreparedVocabularyProjection,
        WidenedQuantizedProjection,
        mxfp8_draft_head,
    )
    from hyperflare_recipes.recipes.inkling2.vocabulary import PreparedLogits
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(101)
    tokens, hidden, vocab, valid_vocab = 8, 256, 512, 490
    bf16_weight = (torch.randn((vocab, hidden), generator=gen, device=device) * 0.05).to(torch.bfloat16).contiguous()
    mxfp8_weight = mxfp8_draft_head(bf16_weight)
    x = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    text = SimpleNamespace(hidden=hidden, softcap=30.0, valid_vocabulary=valid_vocab)

    with RecordedPreparationSession(
        device=device, checkpoint="synthetic-widened-mxfp8",
        workload_schema="widened-logits", numerical_policy="mxfp8",
        autotune_effort="off", compile_workers=1,
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        out_fp32 = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
        widened = WidenedQuantizedProjection(x, mxfp8_weight, out_fp32, session=session, name="widened", workspace=arena)
        logits_op = PreparedLogits(mxfp8_weight, text, rank=0, tokens=tokens, session=session, name="logits", workspace=arena)
        # PreparedVocabularyProjection also routes FP32 local outputs through WidenedQuantizedProjection (used by InklingResume).
        resume_local = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
        resume_out = torch.empty((tokens, valid_vocab), dtype=torch.float32, device=device)
        vocab_proj = PreparedVocabularyProjection(
            x, mxfp8_weight, resume_local, resume_out,
            runtime=None, session=session, coordinator=None, name="resume_vocab", workspace=arena, gather=False,
        ).functional(session=session)
        session.tune(show_progress=False)

        raw_fp32 = widened(x)
        assert raw_fp32.dtype == torch.float32
        ref_raw = (x.float() @ bf16_weight.float().T)
        rel_err = (raw_fp32 - ref_raw).norm() / ref_raw.norm()
        assert rel_err < 0.04

        capped = logits_op(x)
        assert capped.dtype == torch.float32
        expected_capped = 30.0 * torch.tanh(raw_fp32 / 30.0)
        torch.testing.assert_close(capped[:, :valid_vocab], expected_capped[:, :valid_vocab], rtol=1e-5, atol=1e-5)
        assert torch.isneginf(capped[:, valid_vocab:]).all()

        resume_raw = vocab_proj(x)
        assert resume_raw.dtype == torch.float32
        torch.testing.assert_close(resume_raw, raw_fp32, rtol=0, atol=0)


@CUDA_REQUIRED
@torch.no_grad()
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_rotated_verify_ring_and_stage_tail_kv_parity_cuda(width):
    from hyperflare_recipes.recipes.inkling2.attention import (
        KV_DTYPE,
        _stage_tail_kv_kernel,
        rotated_verify_ring,
    )
    from hyperflare_recipes.recipes.inkling2.pool import PAGE_TOKENS
    from ignition.preparation.triton import launch_triton, prepare_triton

    device = torch.device("cuda:0")
    window = 1024
    ring = window + PAGE_TOKENS  # 1152 = 9 pages
    count = ring // PAGE_TOKENS
    kv_heads, head_dim = 2, 128
    row_elems = kv_heads * head_dim
    tail_pages = 2
    tail_cap = tail_pages * PAGE_TOKENS

    starts_list = [0, 125, 127, 128, 1020, 1024, 1148, 1152, 2300, 127]
    lengths_list = [width] * (len(starts_list) - 1) + [0]  # last row inactive
    batch = len(starts_list)
    state_rows = torch.arange(batch, dtype=torch.int32, device=device)
    starts = torch.tensor(starts_list, dtype=torch.int32, device=device)
    lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    qsl = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), lengths.cumsum(0, dtype=torch.int32)])
    max_tokens = int(qsl[-1].item())

    gen = torch.Generator(device=device).manual_seed(77 + width)
    key_rings = (torch.randn((batch, ring, kv_heads, head_dim), generator=gen, device=device) * 2.0).clamp(-448, 448).to(KV_DTYPE)
    val_rings = (torch.randn((batch, ring, kv_heads, head_dim), generator=gen, device=device) * 2.0).clamp(-448, 448).to(KV_DTYPE)
    cand_k = (torch.randn((max_tokens, kv_heads, head_dim), generator=gen, device=device) * 2.0).to(torch.bfloat16)
    cand_v = (torch.randn((max_tokens, kv_heads, head_dim), generator=gen, device=device) * 2.0).to(torch.bfloat16)

    meta = SimpleNamespace(state_rows=state_rows, starts=starts, lengths=lengths, query_start_loc=qsl)
    pages, seq_lens = rotated_verify_ring(meta, ring, window, count)
    assert pages.shape == (batch, count + 1)

    tail_key = torch.empty((batch * tail_pages, PAGE_TOKENS, kv_heads, head_dim), dtype=KV_DTYPE, device=device)
    tail_val = torch.empty_like(tail_key)
    opts = dict(
        RING_LEN=ring, RING_ROW_STRIDE=ring * row_elems, PAGE_LEN=PAGE_TOKENS,
        CAPACITY=tail_cap, ROW_ELEMS=row_elems, MAX_TOKENS=max_tokens, BLOCK_E=256,
    )
    args = (key_rings, val_rings, cand_k, cand_v, state_rows, starts, lengths, qsl, tail_key, tail_val)
    grid = (batch, tail_cap, 1)
    compiled = prepare_triton(_stage_tail_kv_kernel, args, grid, **opts).compiled
    launch_triton(_stage_tail_kv_kernel, compiled, args, grid, **opts)

    ring_pages = key_rings.view(batch * count, PAGE_TOKENS, kv_heads, head_dim)
    ring_v_pages = val_rings.view(batch * count, PAGE_TOKENS, kv_heads, head_dim)

    for b in range(batch):
        st = starts_list[b]
        ln = lengths_list[b]
        if ln == 0:
            assert int(seq_lens[b].item()) == 0
            assert (tail_key[b * tail_pages : (b + 1) * tail_pages].float() == 0).all()
            continue
        first_page = max(st - window + 1, 0) // PAGE_TOKENS
        base_pos = first_page * PAGE_TOKENS
        total_len = st + ln - base_pos
        assert int(seq_lens[b].item()) == total_len
        tail_start_page = (total_len - ln) // PAGE_TOKENS
        assert tail_start_page <= count
        # Verify every logical token position in [base_pos, st + ln) resolves to the exact K/V.
        for offset in range(total_len):
            pos = base_pos + offset
            logical_page = offset // PAGE_TOKENS
            page_slot = offset % PAGE_TOKENS
            if logical_page < tail_start_page:
                phys_page = int(pages[b, logical_page].item())
                got_k = ring_pages[phys_page, page_slot]
                got_v = ring_v_pages[phys_page, page_slot]
            else:
                tail_idx = b * tail_pages + (logical_page - tail_start_page)
                got_k = tail_key[tail_idx, page_slot]
                got_v = tail_val[tail_idx, page_slot]
            if pos < st:
                exp_k = key_rings[b, pos % ring]
                exp_v = val_rings[b, pos % ring]
            else:
                tok = int(qsl[b].item()) + (pos - st)
                exp_k = cand_k[tok].float().clamp(-448.0, 448.0).to(KV_DTYPE)
                exp_v = cand_v[tok].float().clamp(-448.0, 448.0).to(KV_DTYPE)
            assert torch.equal(got_k.view(torch.uint8), exp_k.view(torch.uint8))
            assert torch.equal(got_v.view(torch.uint8), exp_v.view(torch.uint8))


@CUDA_REQUIRED
@torch.no_grad()
@pytest.mark.parametrize("dynamic_heads", [0, 4])
def test_causal_convolution_forward_and_commit_parity_cuda(dynamic_heads):
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution

    device = torch.device("cuda:0")
    batch, channels, width = 4, 256, 4
    gen = torch.Generator(device=device).manual_seed(55 + dynamic_heads)
    if dynamic_heads:
        weight = torch.randn((width, channels), generator=gen, device=device, dtype=torch.bfloat16)
        dynamic = torch.randn((batch, dynamic_heads, width), generator=gen, device=device, dtype=torch.bfloat16)
    else:
        weight = torch.randn((channels, width), generator=gen, device=device, dtype=torch.bfloat16)
        dynamic = None

    hist_ref = torch.randn((batch, width - 1, channels), generator=gen, device=device, dtype=torch.bfloat16)
    hist_fused = hist_ref.clone()
    x = torch.randn((batch, channels), generator=gen, device=device, dtype=torch.bfloat16)
    add0 = torch.randn((batch, channels), generator=gen, device=device, dtype=torch.bfloat16)
    add1 = torch.randn((batch, channels), generator=gen, device=device, dtype=torch.bfloat16)

    # Row 2 is inactive (length == 0).
    lengths = torch.tensor([1, 1, 0, 1], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2, 2, 3], dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        starts=torch.tensor([5, 0, 3, 2], dtype=torch.int32, device=device),
        lengths=lengths,
        query_start_loc=qsl,
        state_rows=torch.arange(batch, dtype=torch.int32, device=device),
        requests=torch.tensor([0, 1, 3, 0], dtype=torch.int32, device=device),
        positions=torch.tensor([5, 0, 2, -1], dtype=torch.int32, device=device),
    )

    conv_ref = PreparedCausalConvolution(weight, hist_ref, dynamic_heads=dynamic_heads)
    conv_fused = PreparedCausalConvolution(weight, hist_fused, dynamic_heads=dynamic_heads)

    ref_out, prev = conv_ref(x, meta, dynamic=dynamic, addend0=add0, addend1=add1)
    conv_ref.commit(prev, x, meta)
    fused_out = conv_fused.forward_and_commit(x, meta, dynamic=dynamic, addend0=add0, addend1=add1)

    torch.testing.assert_close(fused_out[:3], ref_out[:3], rtol=0, atol=0)
    torch.testing.assert_close(hist_fused, hist_ref, rtol=0, atol=0)


@CUDA_REQUIRED
@torch.no_grad()
@pytest.mark.parametrize("batch,depth", [(1, 7), (4, 4), (4, 1)])
@pytest.mark.parametrize("head_mode", ["bf16", "fp8", "mxfp8", "nvfp4"])
def test_recurrent_proposal_split_weights_and_quantized_heads_cuda(batch, depth, head_mode):
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.recurrent_proposal import (
        PreparedRecurrentProposalHead,
        corrected_logits,
        recurrent_gate,
    )
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.inkling2.dspark_weights import RecurrentWeights
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(303)
    hidden, rank, vocab, local = 128, 256, 513, 576

    def values(*shape, denom=32):
        return (torch.randint(-2, 3, shape, generator=gen, device=device).float() / denom).to(torch.bfloat16)

    w_state = values(3 * rank, 2 * rank)
    w_hid_bf16 = values(3 * rank, hidden)
    w_ctx_bf16 = values(3 * rank, hidden)
    bias = values(3 * rank).float()
    head_bf16 = values(local, rank)
    head_bias = values(local)
    emb = values(vocab, rank)
    ctx_norm = torch.ones(hidden, dtype=torch.bfloat16, device=device)

    use_mxfp8_ctx = head_mode == "mxfp8"
    w_hid = quantize_bf16_linear_as_mxfp8(w_hid_bf16) if use_mxfp8_ctx else persistent_copy(w_hid_bf16)
    w_ctx = quantize_bf16_linear_as_mxfp8(w_ctx_bf16) if use_mxfp8_ctx else persistent_copy(w_ctx_bf16)
    if head_mode == "bf16":
        head_w = persistent_copy(head_bf16)
    elif head_mode == "fp8":
        head_w = fp8_markov_head(head_bf16)
    elif head_mode == "mxfp8":
        head_w = mxfp8_draft_head(head_bf16)
    else:
        head_w = nvfp4_draft_head(head_bf16)

    recurrent = RecurrentWeights(
        embedding=persistent_copy(emb),
        state_weight=persistent_copy(w_state),
        hidden_weight=w_hid,
        context_weight=w_ctx,
        bias=persistent_copy(bias),
        head=head_w,
        head_bias=persistent_copy(head_bias),
        context_norm=persistent_copy(ctx_norm),
        softcap=30.0,
    )
    # Verify both split weights are registered in RecurrentWeights's @weight_container for --reuse-weights.
    declared = declare_weights({"recurrent": recurrent}, components=("recurrent",))
    declared_names = {name for name, *_ in declared_views(declared)}
    assert any("hidden_weight" in name for name in declared_names)
    assert any("context_weight" in name for name in declared_names)

    features = values(batch, depth, hidden, denom=8)
    context = values(batch, hidden, denom=8)
    base = values(batch, depth, local, denom=2)
    pending = torch.arange(batch, dtype=torch.int64, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint=f"synthetic-rec-{head_mode}-{batch}x{depth}",
        workload_schema="recurrent-split", numerical_policy=head_mode,
        autotune_effort="off", compile_workers=1,
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        head = PreparedRecurrentProposalHead(
            recurrent, pending, session=session, name="rec", workspace=arena, max_steps=depth,
        )
        assert not hasattr(head, "_ctx_buf")
        session.tune(show_progress=False)

        scores = torch.empty((batch, depth, local), dtype=torch.bfloat16, device=device)
        states = torch.empty((batch, depth, rank), dtype=torch.bfloat16, device=device)

        def run():
            state = head.begin(context)
            ctx_proj = head.precompute_context(context)
            hid_proj_all = head.precompute_hidden(features.transpose(0, 1).contiguous())
            prev = pending
            for step in range(depth):
                state, logits = head.step(
                    state, prev, features[:, step].contiguous(), context, base[:, step],
                    hid_proj=hid_proj_all[step], ctx_proj=ctx_proj, out=scores[:, step],
                )
                states[:, step].copy_(state)
                prev = logits[:, :vocab].argmax(dim=-1)

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run()
        allocated = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == allocated

        # Compare against exact double-precision BF16 reference.
        ref_state = torch.zeros((batch, rank), dtype=torch.bfloat16, device=device)
        prev = pending
        for step in range(depth):
            dyn = torch.cat((ref_state, emb[prev]), dim=-1)
            raw = (
                dyn.double() @ w_state.double().T
                + features[:, step].double() @ w_hid_bf16.double().T
                + context.double() @ w_ctx_bf16.double().T
                + bias.double()
            ).float()
            ref_state, latent = recurrent_gate(raw, ref_state)
            corr = (latent.double() @ head_bf16.double().T + head_bias.double()).bfloat16()
            ref_scores = corrected_logits(base[:, step], corr, 30.0)
            if head_mode == "bf16":
                assert torch.equal(states[:, step], ref_state)
                assert torch.equal(scores[:, step], ref_scores)
            else:
                assert torch.isfinite(scores[:, step]).all()
                rel = (scores[:, step].float() - ref_scores.float()).norm() / ref_scores.float().norm().clamp_min(1e-6)
                tol = 0.02 if head_mode == "fp8" else (0.04 if head_mode == "mxfp8" else 0.12)
                assert rel < tol, f"{head_mode} step={step} rel={rel.item():.4f}"
            prev = scores[:, step, :vocab].argmax(dim=-1)
