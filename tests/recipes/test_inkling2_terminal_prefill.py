# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 TerminalPrefill catalog split, contract, and non-terminal decoder parity."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.recipes.inkling2 import bootstrap, contract, decoder as inkling_decoder
from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, Scratch
from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopDecoder
from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
from ignition.components.capacity import prefill_capacities
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import AdmissionBuffers
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


@pytest.mark.parametrize("capacities,has_op,expected", [
    (prefill_capacities(8192), True, (512, 1024, 2048, 4096, 6144, 8192)),
    (prefill_capacities(4096), True, (512, 1024, 2048, 3072, 4096)),
    (prefill_capacities(512), True, (512,)),
    ((128, 256), True, ()),
    ((64, 128), True, ()),
    (prefill_capacities(8192), False, ()),
    ((), True, ()),
])
def test_terminal_prefill_capacities_selection(capacities, has_op, expected):
    terminal = bootstrap._terminal_prefill_capacities(capacities, has_terminal_op=has_op)
    assert terminal == expected
    if terminal:
        assert max(c for c in capacities if c not in terminal) == 256


@pytest.mark.parametrize("cls", [PreparedDecoder, PreparedLoopDecoder])
@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_non_sampling_decoder_rejects_decode_and_verify(cls, mode):
    with pytest.raises(ValueError, match="non-sampling decoders require prefill"):
        cls(None, None, None, None, None, mode=mode, session=None, name="bad", workspace=None,
            runtime=None, vocabulary_runtime=None, coordinator=None, sample=False)


def test_contract_emits_terminal_prefill_operation():
    if not hasattr(p, "TERMINAL_PREFILL"):
        pytest.skip("requires TERMINAL_PREFILL protobuf operation")
    text = SimpleNamespace(
        layers=6, heads=48, kv_heads=8, head_dim=128, hidden=4608, window=1024,
        convolution_width=4, local=lambda layer: layer != 5, global_layers=(5,),
    )
    geometry = RankGeometry.of(text, 4)
    capacity, prefill, vocab = 2, 128, 200058
    pool = ContinuationPool.allocate(text, geometry, capacity + 1, 2, "cpu")
    inputs = BatchInputs.allocate(prefill, 2, "cpu", capacity=capacity)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=vocab, capacity=capacity)
    buffers = dict(
        inputs.buffers(),
        **StateCommands.allocate("cpu", capacity=capacity).buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        **CompletionOutputs.allocate((2, capacity, 24), device="cpu").buffers(),
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros((capacity, (vocab + 31) // 32), dtype=torch.int32),
    )
    fields = (*inputs.buffers(), "sampling_grammar_mask")
    signatures = {
        "prefill8192": GraphSignature("prefill", 1, 8192, fields, speculation_enabled=True),
        "terminal_prefill8192": GraphSignature("terminal_prefill", 1, 8192, fields, speculation_enabled=True),
    }
    doc = contract.prepare(signatures, buffers, pool, vocabulary=vocab, vision=False, drafting=False)
    by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    assert by_name["prefill8192"]["kind"] == p.PREFILL
    assert by_name["terminal_prefill8192"]["kind"] == p.TERMINAL_PREFILL
    assert {entry["source"] for entry in by_name["terminal_prefill8192"]["inputs"]} == {
        entry["source"] for entry in by_name["prefill8192"]["inputs"]
    }
    assert by_name["terminal_prefill8192"]["pending_token"] is not None


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("drafting", [False, True])
@torch.no_grad()
def test_multi_chunk_non_terminal_plus_terminal_matches_full_prefill(sharded, drafting, monkeypatch):
    """Non-terminal chunk 0 + terminal chunk 1 equals two full chunks bit-for-bit, with and without drafting."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    row_shards = pytest.importorskip("hyperflare_recipes.components.row_shards")
    PreparedStack = getattr(inkling_decoder, "PreparedStack", None)
    if PreparedStack is None:
        pytest.skip("requires PreparedStack from row-shards branch")
    row_shards_fixture = pytest.importorskip("tests.recipes.test_inkling2_row_shards_cuda")
    Attention, EdgeGather, Experts = row_shards_fixture.Attention, row_shards_fixture.EdgeGather, row_shards_fixture.Experts
    GLOBAL_LAYERS, GatherShards, Group = row_shards_fixture.GLOBAL_LAYERS, row_shards_fixture.GatherShards, row_shards_fixture.Group
    HALO, LAYERS, RESIDUAL_BLOCK = row_shards_fixture.HALO, row_shards_fixture.LAYERS, row_shards_fixture.RESIDUAL_BLOCK
    RankRuntime, ReduceScatter, TAPS, TOP_K = row_shards_fixture.RankRuntime, row_shards_fixture.ReduceScatter, row_shards_fixture.TAPS, row_shards_fixture.TOP_K
    _stack_weights = row_shards_fixture._stack_weights

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(inkling_decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(inkling_decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, experts = 4, 256, 512, 64
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(20261125)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    init_history = {
        (layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
        for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")
    }
    chunk0_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    chunk1_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    m = Metadata.allocate(tokens, 1, 1, device)
    group = Group(world)

    def build_pair(need_chunk0_output, session, arena, examples, tag):
        ranks = []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            marker = SimpleNamespace(rank=rank, seen=None)
            weights = SimpleNamespace(
                config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)),
                draft=marker if drafting else None,
                layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
                output_query=shared["output_query"], final_norm=shared["final_norm"],
            )
            histories = {}
            pool = SimpleNamespace(
                memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
                history=lambda layer, name, h=histories: h.setdefault((layer, name), init_history[layer, name].clone()),
            )
            rows = route_gather = None
            if sharded:
                shards = row_shards.RowShards.of(rank, world, tokens, device, halo=HALO)
                collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
                rows = row_shards.RowShardCollectives(shards, hidden, requests=1, name=f"{tag}.r{rank}.rows", **collective)
                route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"{tag}.r{rank}.routes", **collective)
            chunk0 = PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"{tag}.r{rank}.c0", examples=examples,
                rows=rows, route_gather=route_gather, need_output=need_chunk0_output,
            )
            chunk1 = PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"{tag}.r{rank}.c1", examples=examples,
                rows=rows, route_gather=route_gather, need_output=True,
            )
            ranks.append((chunk0, chunk1, histories))
        return ranks

    with RecordedPreparationSession(device=device, checkpoint="inkling2-terminal-prefill-test",
            workload_schema="inkling2-terminal-prefill", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        full_ranks = build_pair(True, session, arena, examples, "full")
        split_ranks = build_pair(False, session, arena, examples, "split")
        session.tune()

        # Verify output_mix construction contract on non-terminal chunk 0.
        for chunk0, chunk1, _ in split_ranks:
            if drafting:
                assert chunk0.need_output and chunk0.output_mix is not None
            else:
                assert not chunk0.need_output and chunk0.output_mix is None
            assert chunk1.need_output and chunk1.output_mix is not None

        def run_sequence(ranks):
            # Chunk 0: full 256-token non-terminal chunk starting at position 0.
            m.set(torch.tensor([0], device=device), torch.tensor([tokens], dtype=torch.int32, device=device),
                  torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
                  torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
            src0 = torch.where((m.positions >= 0)[:, None], chunk0_rows, 0)
            group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
            out0 = group.run([lambda s=c0: s(src0, m) for c0, _, _ in ranks])
            kinds0 = list(group.kinds[0])

            # Chunk 1: partial 190-token terminal chunk continuing at position 256.
            m.set(torch.tensor([tokens], device=device), torch.tensor([190], dtype=torch.int32, device=device),
                  torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
                  torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
            src1 = torch.where((m.positions >= 0)[:, None], chunk1_rows, 0)
            group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
            out1 = group.run([lambda s=c1: s(src1, m) for _, c1, _ in ranks])
            return out0, kinds0, out1

        full_out0, full_kinds0, full_out1 = run_sequence(full_ranks)
        split_out0, split_kinds0, split_out1 = run_sequence(split_ranks)

    # Check chunk 0 collective savings and non-terminal outputs.
    if sharded and not drafting:
        assert split_kinds0.count(f"gather_shards{hidden}") == full_kinds0.count(f"gather_shards{hidden}") - 1
    else:
        assert split_kinds0 == full_kinds0

    for rank in range(world):
        split_norm0, split_taps0, _ = split_out0[rank]
        full_norm0, full_taps0, _ = full_out0[rank]
        if drafting:
            assert torch.equal(split_norm0, full_norm0)
            assert len(split_taps0) == len(TAPS)
            for got, want in zip(split_taps0, full_taps0, strict=True):
                assert torch.equal(got, want)
        else:
            assert split_norm0 is None and split_taps0 == []

        # Terminal chunk 1 final hidden, taps, and all layer convolution histories must be bit-exact.
        split_norm1, split_taps1, _ = split_out1[rank]
        full_norm1, full_taps1, _ = full_out1[rank]
        assert torch.equal(split_norm1, full_norm1)
        for got, want in zip(split_taps1, full_taps1, strict=True):
            assert torch.equal(got, want)
        for key, value in split_ranks[rank][2].items():
            assert torch.equal(value, full_ranks[rank][2][key])


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("drafting", [False, True])
@torch.no_grad()
def test_prepared_decoder_non_sampling_omits_head_and_gather(drafting, monkeypatch):
    """PreparedDecoder(sample=False) skips PreparedLogits and vocab gather while preserving DSpark taps."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    row_shards_fixture = pytest.importorskip("tests.recipes.test_inkling2_row_shards_cuda")
    Attention, Experts, GLOBAL_LAYERS = row_shards_fixture.Attention, row_shards_fixture.Experts, row_shards_fixture.GLOBAL_LAYERS
    HALO, LAYERS, RESIDUAL_BLOCK = row_shards_fixture.HALO, row_shards_fixture.LAYERS, row_shards_fixture.RESIDUAL_BLOCK
    TAPS, TOP_K, _stack_weights = row_shards_fixture.TAPS, row_shards_fixture.TOP_K, row_shards_fixture._stack_weights

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(inkling_decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(inkling_decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))

    tokens, hidden, experts, vocab = 128, 512, 64, 256
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(77)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, convolution_width=HALO + 1,
        vocabulary=vocab, valid_vocabulary=vocab - 8, softcap=30.0,
        local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    marker = SimpleNamespace(rank=0, seen=None)
    weights = SimpleNamespace(
        rank=0, world=1,
        config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)),
        draft=marker if drafting else None,
        embedding=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        embedding_norm=1 + torch.randn((hidden,), generator=generator).to(device, torch.bfloat16) * 0.1,
        head=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
        output_query=shared["output_query"], final_norm=shared["final_norm"],
    )
    init_history = {
        (layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
        for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")
    }
    def make_pool():
        histories = {}
        return histories, SimpleNamespace(
            memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
            history=lambda layer, name, h=histories: h.setdefault((layer, name), init_history[layer, name].clone()),
        )

    m = Metadata.allocate(tokens, 1, 1, device)
    scratch = Scratch(
        torch.zeros((1, text.valid_vocabulary), dtype=torch.float32, device=device),
        torch.zeros((1, vocab), dtype=torch.float32, device=device),
        tokens,
    )
    with RecordedPreparationSession(device=device, checkpoint="inkling2-decoder-non-sample",
            workload_schema="inkling2-decoder-non-sample", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        full_hist, full_pool = make_pool()
        nosamp_hist, nosamp_pool = make_pool()
        full_dec = PreparedDecoder(weights, None, scratch, m, full_pool, mode="prefill", session=session,
            name="full", workspace=arena, runtime=None, vocabulary_runtime=None, coordinator=None,
            examples=examples, sample=True)
        nosamp_dec = PreparedDecoder(weights, None, scratch, m, nosamp_pool, mode="prefill", session=session,
            name="nosamp", workspace=arena, runtime=None, vocabulary_runtime=None, coordinator=None,
            examples=examples, sample=False)
        session.tune()

        assert full_dec.logits is not None and full_dec.gather is not None and full_dec.head is not None
        assert nosamp_dec.logits is None and nosamp_dec.gather is None and nosamp_dec.head is None
        assert (nosamp_dec.stack.output_mix is not None) is drafting

        tok = torch.randint(0, vocab - 8, (1, tokens), generator=generator, dtype=torch.int64).to(device)
        m.set(torch.tensor([0], device=device), torch.tensor([97], dtype=torch.int32, device=device),
              torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
              tok, torch.tensor([1], device=device))
        full_hidden, full_logits, full_aux, _ = full_dec(m)
        ns_hidden, ns_logits, ns_aux, _ = nosamp_dec(m)

    assert full_hidden is not None and full_logits is not None
    assert ns_hidden is None and ns_logits is None
    if drafting:
        assert torch.equal(ns_aux, full_aux)
    else:
        assert ns_aux is None and full_aux is None
    for key, value in nosamp_hist.items():
        assert torch.equal(value, full_hist[key])


@pytest.mark.parametrize(
    "sample,drafting,compact_logits",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_sharded_prefill_decoder_wiring_all_sample_draft_modes(
    monkeypatch, sample, drafting, compact_logits
):
    """Verify PreparedDecoder row-sharded tap/row_reduce wiring and 4-rank sampled_hidden parity on CPU."""
    from hyperflare_recipes.components.row_shards import RowShards
    from hyperflare_recipes.recipes.inkling2 import decoder as inkling_decoder
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, ResidualState, Scratch

    world, tokens, hidden, vocab = 4, 256, 32, 64
    local_rows = tokens // world
    taps = (0, 1)
    gather_calls = []
    row_reduce_names = []

    class _StubAllReduce:
        def __init__(self, src, dst, *, name, **kwargs):
            del src, dst, kwargs
            self.name = name
            if name.endswith(".row_reduce"):
                row_reduce_names.append(name)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return x

    class _StubRows:
        def __init__(self, shards, width, **kwargs):
            del width, kwargs
            self.shards = shards

        def scatter(self, x):
            return x.index_select(0, self.shards.own_rows)

        def gather(self, local):
            gather_calls.append(local.shape[0])
            return local.repeat(world, 1)

    class _StubLayer(torch.nn.Module):
        def __init__(self, layer_index, *args, **kwargs):
            super().__init__()
            self.layer_index = layer_index

        def forward(self, state, m, shard=None):
            del m, shard
            return ResidualState((*state.blocks, state.partial), state.partial + float(self.layer_index + 1)), None

    class _StubIdentity:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return x

    class _StubMix:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, sources):
            return (sources[-1] * 2.0,)

    class _StubLogits:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x):
            return x.float()

    monkeypatch.setattr(inkling_decoder, "row_sharding_fits", lambda *a, **kw: True)
    monkeypatch.setattr(inkling_decoder, "PreparedChunkedAllReduce", _StubAllReduce)
    monkeypatch.setattr(inkling_decoder, "RowShardCollectives", _StubRows)
    monkeypatch.setattr(inkling_decoder, "PreparedRouteGather", _StubIdentity)
    monkeypatch.setattr(inkling_decoder, "PreparedLayer", _StubLayer)
    monkeypatch.setattr(inkling_decoder, "PreparedTorchRMSNorm", _StubIdentity)
    monkeypatch.setattr(inkling_decoder, "PreparedResidualMix", _StubMix)
    monkeypatch.setattr(inkling_decoder, "PreparedLogits", _StubLogits)
    monkeypatch.setattr(inkling_decoder, "PreparedAllGather", _StubIdentity)
    monkeypatch.setattr(inkling_decoder, "reduction_dtype", lambda _rt: torch.bfloat16)

    text = SimpleNamespace(
        hidden=hidden,
        vocabulary=vocab,
        valid_vocabulary=vocab,
        convolution_width=4,
        experts_per_token=8,
        residual_block=1,
        eps=1e-6,
    )
    gen = torch.Generator().manual_seed(42)
    embed = (torch.randn((vocab, hidden), generator=gen) * 0.25).bfloat16()
    tok_ids = torch.randint(0, vocab, (1, tokens), generator=gen, dtype=torch.int64)

    decoders = []
    for rank in range(world):
        weights = SimpleNamespace(
            rank=rank,
            world=world,
            config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=taps)),
            draft=SimpleNamespace() if drafting else None,
            embedding=embed,
            embedding_norm=torch.ones(hidden, dtype=torch.bfloat16),
            head=torch.zeros((vocab // world, hidden), dtype=torch.bfloat16),
            layers=[SimpleNamespace(), SimpleNamespace()],
            output_query=torch.zeros(1, hidden),
            final_norm=torch.ones(hidden, dtype=torch.bfloat16),
        )
        m = Metadata.allocate(tokens, 1, 2, torch.device("cpu"))
        scratch = Scratch(
            torch.zeros((1, vocab), dtype=torch.float32),
            torch.zeros((1, vocab // world), dtype=torch.float32),
            tokens,
        )
        dec = PreparedDecoder(
            weights, None, scratch, m, SimpleNamespace(reserved_backing=torch.zeros(1)),
            mode="prefill", session=SimpleNamespace(), name=f"p256.r{rank}", workspace=None,
            runtime=SimpleNamespace(), vocabulary_runtime=None, coordinator=None,
            vocabulary_parallel=compact_logits, compact_logits=compact_logits,
            sample=sample, row_shard_prefill=True,
        )
        decoders.append(dec)

    expect_sharded_taps = drafting and not compact_logits
    expect_row_reduce = (not compact_logits) and (sample or drafting)
    assert len(row_reduce_names) == (world if expect_row_reduce else 0)
    for dec in decoders:
        assert dec.sharded_taps is expect_sharded_taps
        assert (dec.row_reduce is not None) is expect_row_reduce
        if drafting:
            assert dec.auxiliary.shape == (local_rows if expect_sharded_taps else tokens, len(taps), hidden)
        else:
            assert dec.auxiliary is None

    # Execute PreparedDecoder.__call__ across all 4 ranks with a shared all-reduce closure
    # and check shard-boundary sample indices across all 4 ranks.
    for sample_idx in (0, local_rows - 1, local_rows, tokens - 1):
        gather_calls.clear()
        m = Metadata.allocate(tokens, 1, 2, torch.device("cpu"))
        m.set(
            torch.tensor([0]),
            torch.tensor([sample_idx + 1], dtype=torch.int32),
            torch.tensor([1]),
            torch.zeros((1, 2), dtype=torch.int32),
            tok_ids,
            torch.tensor([1]),
        )
        if expect_row_reduce:
            partials = []
            for r, dec in enumerate(decoders):
                dec.row_reduce = lambda x, _r=r: partials.append((_r, x)) or x

        outputs = [dec(m) for dec in decoders]
        if not (sample or drafting):
            assert all(o[:3] == (None, None, None) for o in outputs)
            assert gather_calls == []
        elif expect_sharded_taps:
            # Zero full-chunk gathers inside PreparedDecoder.__call__ (PreparedContext does 5, vs 8 total).
            assert gather_calls == []
            for r, (_, _, aux, _) in enumerate(outputs):
                assert aux.shape == (local_rows, len(taps) + 1, hidden)
        if sample and not compact_logits:
            # Verify summed local masked picks match the exact full normalized row at sample_idx.
            summed = torch.stack([p for _, p in partials], dim=0).sum(dim=0)
            full_norm = ((embed[tok_ids[0]] + 1.0) + 2.0) * 2.0
            assert torch.equal(summed, full_norm[m.sample_indices])
            # Verify non-compact -no-mtp terminal prefill also avoided gathering normalized.
            if not drafting:
                assert gather_calls == []


def test_bootstrap_sharded_context_factory_forwarding():
    """Verify bootstrap._resolve_context_factory forwards sharded kwargs only to sharded DSpark prefill."""
    from hyperflare_recipes.recipes.inkling2.bootstrap import _resolve_context_factory

    def base_dspark_ctx(*args, **kwargs):
        return kwargs

    def base_dflash2_ctx(weights, auxiliary, metadata, pool, *, session, name, workspace=None, examples=None):
        return (name, examples)

    rows = SimpleNamespace(shards=SimpleNamespace(rows=64, tokens=256, world=4))
    row_reduce = lambda x: x
    dec_sharded = SimpleNamespace(sharded_taps=True, rows=rows, row_reduce=row_reduce, reduction_dtype=torch.bfloat16)
    dec_plain = SimpleNamespace(sharded_taps=False, rows=None, row_reduce=None, reduction_dtype=torch.bfloat16)

    wrapped = _resolve_context_factory(
        base_dspark_ctx, mode="prefill", speculative_method="dspark", decoder=dec_sharded, enabled=True
    )
    assert wrapped() == dict(row_shards=rows, row_reduce=row_reduce, row_reduce_dtype=torch.bfloat16)

    # Decode, non-sharded, disabled, and dflash2 must NOT attach sharded kwargs.
    assert (
        _resolve_context_factory(
            base_dspark_ctx, mode="decode", speculative_method="dspark", decoder=dec_sharded, enabled=True
        )
        is base_dspark_ctx
    )
    assert (
        _resolve_context_factory(
            base_dspark_ctx, mode="prefill", speculative_method="dspark", decoder=dec_plain, enabled=True
        )
        is base_dspark_ctx
    )
    assert (
        _resolve_context_factory(
            base_dspark_ctx, mode="prefill", speculative_method="dspark", decoder=dec_sharded, enabled=False
        )
        is None
    )
    df_factory = _resolve_context_factory(
        base_dflash2_ctx, mode="prefill", speculative_method="dflash2", decoder=dec_sharded, enabled=True
    )
    assert df_factory is base_dflash2_ctx
    assert df_factory(None, None, None, None, session=None, name="df") == ("df", None)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("row_reduce_dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_sharded_dspark_context_matches_replicated_and_cuts_gathers(row_reduce_dtype):
    """Sharded DSpark mix_features produces bit-identical KV/RNN state across BF16/FP32 reduce, boundaries, and inactive rows."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components import row_shards
    from hyperflare_recipes.recipes.inkling2 import dspark

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world, tokens, hidden, n_taps, n_draft = 4, 256, 256, 8, 5
    local_rows = tokens // world
    kv_heads_per_rank, head_dim, window, page_tokens = 2, 64, 32, 128
    generator = torch.Generator().manual_seed(1207)

    aux_full = (torch.randn((tokens, n_taps, hidden), generator=generator) * 0.25).to(device, torch.bfloat16)
    alpha = (torch.randn((n_draft + 1, n_taps), generator=generator) * 0.3).to(device, torch.float32)
    context_norms = [torch.ones(hidden, dtype=torch.bfloat16, device=device) for _ in range(n_draft)]
    key_norms = [torch.ones(head_dim, dtype=torch.bfloat16, device=device) for _ in range(n_draft)]
    recurrent_norm = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    context_kvs = [
        (torch.randn((2 * kv_heads_per_rank * head_dim, hidden), generator=generator) * 0.05).to(device, torch.bfloat16)
        for _ in range(n_draft)
    ]

    m = Metadata.allocate(tokens, 1, 4, device)
    page_ids = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)

    draft_cfg = SimpleNamespace(
        window=window, kv_heads=kv_heads_per_rank * world, head_dim=head_dim, theta=10000.0,
        local_layers=(0, 1, 3, 4), text={"rms_norm_eps": 1e-6},
    )
    draft_weights = SimpleNamespace(
        alpha=alpha,
        recurrent=SimpleNamespace(context_norm=recurrent_norm),
        layers=[SimpleNamespace(context_kv=context_kvs[i], context_key_norm=key_norms[i],
                                context_norm=context_norms[i]) for i in range(n_draft)],
    )

    sentinel = torch.full((3, hidden), 3.25, dtype=torch.bfloat16, device=device)

    def make_pool():
        local_k = {i: torch.zeros((3, window, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
                   for i in (0, 1, 3, 4)}
        local_v = {i: torch.zeros_like(local_k[i]) for i in (0, 1, 3, 4)}
        global_k = torch.zeros((4, page_tokens, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
        global_v = torch.zeros_like(global_k)
        rnn = sentinel.clone()
        def reserved(name):
            if name == "draft.rnn_context":
                return rnn
            idx, role = name.removeprefix("draft").split(".")
            return local_k[int(idx)] if role == "key" else local_v[int(idx)]
        return SimpleNamespace(
            reserved_region=reserved,
            key=lambda i, draft=False: global_k,
            value=lambda i, draft=False: global_v,
            local_k=local_k, local_v=local_v, global_k=global_k, global_v=global_v, rnn=rnn,
        )

    import threading
    barrier = threading.Barrier(world)
    gathers = [None] * world
    reduces = [None] * world
    counts_log = [[] for _ in range(world)]

    class _MockRows:
        def __init__(self, rank, shards):
            self.rank, self.shards = rank, shards

        def gather(self, local_tensor):
            counts_log[self.rank].append("gather")
            gathers[self.rank] = local_tensor
            barrier.wait()
            out = torch.cat(gathers, dim=0)
            barrier.wait()
            return out

    class _MockReduce:
        def __init__(self, rank):
            self.rank = rank

        def __call__(self, local_tensor):
            assert local_tensor.dtype == row_reduce_dtype
            counts_log[self.rank].append("all_reduce")
            reduces[self.rank] = local_tensor
            barrier.wait()
            out = torch.stack(reduces, dim=0).sum(dim=0)
            barrier.wait()
            return out

    with RecordedPreparationSession(device=device, checkpoint=f"inkling2-sharded-dspark-{row_reduce_dtype}",
            workload_schema="inkling2-sharded-dspark", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        ref_pools, sharded_pools = [], []
        ref_ctxs, sharded_ctxs = [], []
        for rank in range(world):
            weights = SimpleNamespace(
                config=SimpleNamespace(text={"hidden_size": hidden}, draft=draft_cfg),
                draft=draft_weights,
                shard=SimpleNamespace(world_size=world),
            )
            rp, sp = make_pool(), make_pool()
            ref_pools.append(rp)
            sharded_pools.append(sp)
            ref_ctxs.append(dspark.PreparedContext(
                weights, aux_full, m, rp, session=session, name=f"ref.r{rank}", workspace=arena,
            ).functional())
            shards = row_shards.RowShards.of(rank, world, tokens, device, halo=3)
            rows = _MockRows(rank, shards)
            aux_shard = aux_full.index_select(0, shards.own_rows)
            sharded_ctxs.append((
                dspark.PreparedContext(
                    weights, aux_shard, m, sp, session=session, name=f"sh.r{rank}",
                    workspace=arena, row_shards=rows, row_reduce=_MockReduce(rank),
                    row_reduce_dtype=row_reduce_dtype,
                ).functional(),
                aux_shard,
            ))
        session.tune()

        # Cover inactive row (0), rank-0 start (1), rank-0 end (local_rows),
        # rank-1 start (local_rows + 1), mid-chunk (193), and final token (tokens).
        for count in (0, 1, local_rows, local_rows + 1, 193, tokens):
            for log in counts_log:
                log.clear()
            for pool in (*ref_pools, *sharded_pools):
                pool.global_k.zero_()
                pool.global_v.zero_()
                pool.rnn.copy_(sentinel)
                for i in (0, 1, 3, 4):
                    pool.local_k[i].zero_()
                    pool.local_v[i].zero_()
            m.set(torch.tensor([0], device=device), torch.tensor([count], dtype=torch.int32, device=device),
                  torch.tensor([1], device=device), page_ids,
                  torch.ones((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))

            for rank in range(world):
                ref_ctxs[rank](aux_full, m.lengths, m)
            torch.cuda.synchronize()

            errors = []
            def run_rank(r):
                try:
                    ctx, ax = sharded_ctxs[r]
                    ctx(ax, m.lengths, m)
                except BaseException as exc:
                    errors.append(exc)
            threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(world)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors
            torch.cuda.synchronize()

            assert counts_log[0].count("gather") == n_draft
            assert counts_log[0].count("all_reduce") == 1

            for rank in range(world):
                rp, sp = ref_pools[rank], sharded_pools[rank]
                assert torch.equal(sp.global_k, rp.global_k), f"count={count} rank={rank} global_k mismatch"
                assert torch.equal(sp.global_v, rp.global_v), f"count={count} rank={rank} global_v mismatch"
                assert torch.equal(sp.rnn, rp.rnn), f"count={count} rank={rank} rnn_context mismatch"
                if count == 0:
                    assert torch.equal(sp.rnn, sentinel), "inactive row must not overwrite rnn_context"
                for i in (0, 1, 3, 4):
                    assert torch.equal(sp.local_k[i], rp.local_k[i]), f"count={count} rank={rank} L{i} local_k"
                    assert torch.equal(sp.local_v[i], rp.local_v[i]), f"count={count} rank={rank} L{i} local_v"
