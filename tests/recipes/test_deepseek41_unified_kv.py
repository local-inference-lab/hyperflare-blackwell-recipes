# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 GPU weight layout contracts exercised with CPU tensors."""

import math
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import blockscaled, wo_projection
from b12x.quantization import mxfp8
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    weight_payload_declaration,
)

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.tiered_moe_offload import OffloadedLayerScales
from hyperflare_recipes.recipes.deepseek41 import decoder, staged
from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices, Rotary
from hyperflare_recipes.recipes.deepseek41.attention_gather import (
    PreparedAttentionGather,
    _assemble,
    _physical_planes,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _preparation_identity_payload,
    _weight_gather_runtime,
)
from hyperflare_recipes.recipes.deepseek41.config import (
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
    ModelConfig,
    replicated_attention_bytes,
    token_embedding_rows,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.weights import (
    ModelWeights,
    annotate_deepseek41_weights,
)
from tests.components.test_external_stream_anchoring import (
    _has_dep_path,
    _make_concurrent_gather_shards,
    _make_concurrent_reduce_scatter,
    _trace_storage_dag,
)
from tests.components.test_row_shard_collectives import _FakeDmaAllReduce, prepared_dma as prepared_dma


def _partition(table, world, rank, atoms):
    rows = token_embedding_rows(len(table), world, atoms)
    local = table.new_zeros(rows, table.shape[1])
    source = table[rank * rows:(rank + 1) * rows]
    local[:len(source)].copy_(source)
    return local


@pytest.mark.parametrize("world", [2, 3, 4, 6])
@pytest.mark.parametrize("live", [0, 7, 10])
def test_token_owners_reconstruct_live_rows_and_zero_inactive_rows(world, live):
    table = torch.arange(53 * 8).reshape(53, 8).bfloat16() + 1
    ids = torch.tensor([52, 0, 15, 14, 19, 20, 52, 29, 30, 1], dtype=torch.int32)
    ids[live:] = -1
    contributions = []
    for rank in range(world):
        local = _partition(table, world, rank, 12)

        def lookup(*, token_ids, num_rows, local=local):
            # The device lookup reads only the live prefix, and accepts only local IDs.
            result = local.new_zeros(len(token_ids), local.shape[1])
            count = num_rows.item()
            result[:count] = local.index_select(0, token_ids[:count])
            return result

        op = decoder._VocabEmbedding(lookup, contributions.append, torch.tensor([rank * len(local)], dtype=ids.dtype),
                                     len(local), len(table))
        op(token_ids=ids, num_rows=torch.tensor([live], dtype=torch.int32))
    parts = torch.stack(contributions)
    assert (parts.ne(0).any(-1).sum(0) == (torch.arange(len(ids)) < live)).all()
    expected = table.new_zeros(len(ids), table.shape[1])
    expected[:live] = table[ids[:live]]
    assert torch.equal(parts.sum(0), expected)


def test_proposal_only_prefetch_requires_a_replicated_embedding():
    scales = OffloadedLayerScales(*(torch.ones(1) for _ in range(4)), 1, 8, 8)
    scales.bind_runtime(SimpleNamespace(supports_early_embed_prefetch=True))
    weights = SimpleNamespace(layers=(scales,), embedding=torch.ones(16, 8), replicated_embedding=False)
    proposal = object.__new__(PreparedParallelDraftRound)
    proposal.batch, proposal.width = 1, 4
    proposal.proposal_only, proposal.decoder = True, None
    proposal.owner = SimpleNamespace(target_weights=weights)
    assert proposal._early_embed_prefetcher is None
    weights.replicated_embedding = True
    assert callable(proposal._early_embed_prefetcher)
    # Legacy weight objects without replicated_embedding retain global-lookup prefetch.
    legacy_weights = SimpleNamespace(layers=(scales,), embedding=torch.ones(16, 8))
    proposal.owner = SimpleNamespace(target_weights=legacy_weights)
    assert callable(proposal._early_embed_prefetcher)


@pytest.mark.parametrize("shared", [False, True])
def test_embedding_preparation_binds_rank_offset_and_shares_only_declaration_storage(monkeypatch, shared):
    table = torch.arange(53 * 8).view(53, 8).bfloat16()
    ids = torch.tensor([0, 45, 52], dtype=torch.int32)
    output = torch.empty((3, 8), dtype=table.dtype)
    weights = ModelWeights(ModelConfig({"vocab_size": 53}, {}), TensorParallelShard(3, 4),
                           _partition(table, 4, 3, 12), torch.ones(8), torch.ones(8, 8), (), None, 0,
                           shard_embed_tokens=True)
    for runtime in (None, SimpleNamespace(world_size=3)):
        with pytest.raises(ValueError, match="TP reduction channel"):
            decoder.prepare_token_embedding(weights, ids, output, runtime=runtime, coordinator=None,
                                            session=None, name="embedding")

    class Lookup:
        def __init__(self, weight, *args, **kwargs):
            self.weight = weight

        def functional(self, **kwargs):
            return lambda *, token_ids, num_rows: self.weight.index_select(0, token_ids)

    # Model the other three ranks' contribution at the collective boundary.
    peer = table[ids].clone()
    peer[1:] = 0
    monkeypatch.setattr(decoder, "PreparedEmbedding", Lookup)
    destinations = []

    def reduction(source, destination, **kwargs):
        assert destination.data_ptr() != source.data_ptr()
        destinations.append(destination)
        return SimpleNamespace(functional=lambda **kwargs: peer.add)

    monkeypatch.setattr(decoder.collectives, "PreparedChunkedAllReduce", reduction)
    examples = {} if shared else None
    runtime = SimpleNamespace(world_size=4)
    op = decoder.prepare_token_embedding(weights, ids, output, runtime=runtime, coordinator=None,
                                         session=None, name="prefill.embedding", examples=examples)
    decoder.prepare_token_embedding(weights, ids[:1], output[:1], runtime=runtime, coordinator=None,
                                    session=None, name="draft.embedding", examples=examples)
    assert (destinations[0].data_ptr() == destinations[1].data_ptr()) is shared
    assert destinations[1].shape == (1, 8)
    assert torch.equal(op(token_ids=ids), table[ids])

    # Both forward forms must clamp image sentinels against the global table.
    model = object.__new__(decoder.PreparedDecoder)
    model.weights, model.embedding = weights, op
    injected = []
    model.vision = SimpleNamespace(inject=lambda metadata, values: injected.append(values))
    metadata = SimpleNamespace(token_ids=torch.tensor([-1, 45, 53], dtype=ids.dtype), live_counts=torch.tensor([3, 1]))
    (residual,), _ = staged._unpack_embed_incoming(model, metadata)
    assert torch.equal(injected[0], table[ids])
    assert torch.equal(residual[:, 0], table[ids])
    with pytest.raises((IndexError, RuntimeError), match="out of range|out of bounds"):
        op(token_ids=torch.tensor([53], dtype=ids.dtype))

    # Padded-tail out-of-vocab IDs (e.g. 53..55 on rank 3 with 14 rows starting at 42) must never be marked owned.
    seen_safe = []
    seen_masked = []

    def inspect_lookup(*, token_ids, num_rows=None):
        seen_safe.append(token_ids.clone())
        return torch.ones((len(token_ids), 8), dtype=table.dtype)

    tail_op = decoder._VocabEmbedding(
        inspect_lookup, lambda values: seen_masked.append(values.clone()) or values,
        torch.tensor([42], dtype=ids.dtype), 14, 53,
    )
    tail_op(token_ids=torch.tensor([-1, 52, 53, 55], dtype=ids.dtype))
    assert seen_safe[0].tolist() == [-1, 10, -1, -1]
    assert seen_masked[0][0].eq(0).all()
    assert seen_masked[0][1].eq(1).all()
    assert seen_masked[0][2].eq(0).all()
    assert seen_masked[0][3].eq(0).all()

    # TP1 unified exports also pad the vocabulary table to an LCM multiple; padded tail IDs must still fail OOV.
    tp1_table = torch.cat([table, torch.zeros((3, 8), dtype=table.dtype)], dim=0)
    tp1_weights = SimpleNamespace(
        embedding=tp1_table,
        shard=TensorParallelShard(0, 1),
        shard_embed_tokens=True,
        config=SimpleNamespace(text={"vocab_size": 53}),
    )
    tp1_op = decoder.prepare_token_embedding(
        tp1_weights, ids, torch.empty(3, 8, dtype=table.dtype),
        runtime=None, coordinator=None, session=None, name="embed.tp1", examples={},
    )
    assert isinstance(tp1_op, decoder._VocabEmbedding) and tp1_op.reduce is None
    assert torch.equal(tp1_op(token_ids=torch.tensor([0, 52], dtype=ids.dtype)), table[[0, 52]])
    with pytest.raises((IndexError, RuntimeError), match="out of range|out of bounds"):
        tp1_op(token_ids=torch.tensor([53], dtype=ids.dtype))


@pytest.mark.parametrize("world,rows", [(1, 129288), (3, 43096), (4, 32322), (6, 21548)])
def test_embedding_rank_bytes_include_only_canonical_padding(world, rows):
    assert token_embedding_rows(129280, world, 12) == rows
    assert rows * world == 129288
    assert token_embedding_rows(129280, world, None) == math.ceil(129280 / world)


@pytest.mark.parametrize("invalid", [0, -12, True, 6, "12"])
def test_embedding_rejects_incompatible_atoms(invalid):
    with pytest.raises(ValueError, match="lcm_shards"):
        token_embedding_rows(129280, 4, invalid)


@pytest.mark.parametrize("world", [3, 4])
def test_unified_attention_planning_and_reproduction(world):
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1], world_size=world,
                               command="export", lcm_shards=12, defaults=RECIPE.parameters)
    params = replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True,
                     zero_rep_attention=True, shard_embed_tokens=True)
    params.validate(context)
    prepared = PreparationConfig(parameters=params, devices=tuple(range(world)), lcm_shards=12)
    policy = params.resolve_policy(context)
    assert not prepared.policy.memory.embed_host and not policy.memory.embed_host
    assert not policy.memory.embed_rows and not policy.memory.shard_host_embed
    assert not policy.decode.overlap_host_embed
    with pytest.raises(ValueError, match="single host"):
        PreparationConfig(parameters=params, devices=tuple(range(world)), hosts=("a",) * (world - 1) + ("b",))
    base = RECIPE.base_weights_bytes(context.checkpoint, world, params.speculation)
    automatic = replace(params, zero_rep_attention=False)
    from hyperflare_recipes.recipes.deepseek41.attention_gather import weight_gather_slab_bytes

    slab = weight_gather_slab_bytes(world)
    assert automatic.adjust_weights_bytes(base, context) - params.adjust_weights_bytes(base, context) == (
        (0 if world == 3 else replicated_attention_bytes(world)) - slab
    )
    unsharded = replace(params, shard_embed_tokens=False)
    default_memory = unsharded.resolve_policy(context).memory
    assert default_memory.embed_host == (world == 3)
    assert policy.memory == replace(default_memory, embed_host=False, embed_rows=False, shard_host_embed=False)
    table_bytes = 129280 * 5120 * 2
    padding = token_embedding_rows(129280, world, 12) * 5120 * 2 - table_bytes // world
    assert params.adjust_weights_bytes(base, context) - unsharded.adjust_weights_bytes(base, context) == (
        padding + (table_bytes if world == 3 else 0))
    assert params.adjust_weights_bytes(base, context) < base
    assert {"--zero-rep-attention", "--shard-embed-tokens"} <= set(params.reproduction_args(context))
    assert ("shard_embed_tokens", ParameterScope.TARGET_WEIGHT, True) in params.manifest_parameters(context)
    assert all(key != "shard_embed_tokens" for key, _, _ in RECIPE.parameters.manifest_parameters(context))
    with pytest.raises(UsageError, match="row-shard-attention"):
        replace(params, row_shard_attention=False).validate(context)
    with pytest.raises(ValueError, match="row_shard_attention"):
        PreparationConfig(parameters=replace(params, row_shard_attention=False), devices=tuple(range(world)))


@pytest.mark.parametrize("world", [3, 4])
def test_unified_resident_and_offload_use_same_embedding_but_only_resident_gathers(world, tmp_path):
    params = replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True,
                     zero_rep_attention=True, shard_embed_tokens=True,
                     tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True))
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1], world_size=world,
                               command="export", lcm_shards=12)
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert resident.parameters._uses_canonical_resident_csf(context)
    assert resident.parameters.zero_rep_attention and resident.parameters.row_shard_attention
    assert not offload.parameters.zero_rep_attention and not offload.parameters.row_shard_attention
    assert "--zero-rep-attention" in offload.strip_flags
    # Shared extents disable automatic gathering even at TP3. The explicit
    # deployment option eliminates the full replica charge minus the persistent DMA ring slab.
    base = RECIPE.base_weights_bytes(context.checkpoint, world, params.speculation)
    replicated = replace(resident.parameters, zero_rep_attention=False)
    from hyperflare_recipes.recipes.deepseek41.attention_gather import weight_gather_slab_bytes

    assert replicated.adjust_weights_bytes(base, context) - resident.parameters.adjust_weights_bytes(base, context) == (
        replicated_attention_bytes(world) - weight_gather_slab_bytes(world)
    )
    for entry in (resident, offload):
        assert entry.parameters.shard_embed_tokens and "--shard-embed-tokens" not in entry.strip_flags


def test_embedding_and_attention_layouts_have_distinct_preparation_identities():
    defaults = _preparation_identity_payload({}, [], world_size=4)
    assert "embedding_rows" not in defaults and "zero_rep_attention" not in defaults
    assert _preparation_identity_payload({}, [], world_size=4, embedding_rows=32320) == dict(defaults, embedding_rows=32320)
    assert _preparation_identity_payload({}, [], world_size=4, embedding_rows=32322, zero_rep_attention=True) == dict(
        defaults, embedding_rows=32322, zero_rep_attention=True)


def test_sharded_embedding_rejects_sm103_and_gather_rejects_multi_host():
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1,
                               gpus=(SimpleNamespace(index=0, capability=(10, 3)),))
    with pytest.raises(UsageError, match="shard-embed-tokens"):
        replace(RECIPE.parameters, shard_embed_tokens=True).validate(context)
    with pytest.raises(UsageError, match="single host"):
        replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True, zero_rep_attention=True,
                multi_host=True).validate(replace(context, world_size=4, gpus=()))


def _attention(groups):
    # Two WO-B tile rows distinguish joining along K from concatenating rank buffers.
    generator = torch.Generator().manual_seed(91)

    def data(*shape, dtype):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator).view(dtype)

    def operand(m, k, count=1):
        values = data(count, m, k, dtype=torch.float8_e4m3fn)
        compact = data(count, m, k // 32, dtype=torch.float8_e8m0fnu)
        mma = data(count, m // 128, k // 128, 32, 4, 4, dtype=torch.float8_e8m0fnu)
        return mxfp8.MXFP8Rows(values[0] if count == 1 else values.permute(1, 2, 0),
                               compact, mma.permute(3, 4, 1, 5, 2, 0))

    q = blockscaled.MXFP8LinearWeight(operand(groups * 128, 128), 128, 128, groups * 128)
    out = wo_projection.Weights(operand(128, 128, groups), operand(256, groups * 128), groups, 128, 128, 256)
    return {"q_b": q, "output": out, "sink": torch.arange(groups * 8, dtype=torch.float32)}


@pytest.mark.usefixtures("prepared_dma")
def test_attention_template_without_examples_is_not_retained():
    gather = PreparedAttentionGather(_attention(2), 8, runtime=_FakeDmaAllReduce(), session=None,
                                     coordinator=None, name="encoder", examples=None)
    first = gather.template(None)
    assert first["output_full"].groups == 8
    assert torch.equal(first["sink_full"], torch.zeros(64))
    first["sink_full"].fill_(1)
    assert not gather.template(None)["sink_full"].any()
    examples = {}
    assert gather.template(examples) is gather.template(examples)
    shard = _attention(2)
    shard["q_b"] = replace(shard["q_b"], weight=replace(shard["q_b"].weight, scale_rows=None))
    trimmed = PreparedAttentionGather(shard, 8, runtime=_FakeDmaAllReduce(), session=None,
                                      coordinator=None, name="encoder", examples=examples)
    assert trimmed.template(examples)["q_b_full"].weight.scale_rows is None
    assert gather.template(examples)["q_b_full"].weight.scale_rows is not None

    def signature(op):
        return staged._layer_structural_signature(
            SimpleNamespace(attention_plane_gather=op), in_mode="carry", out_mode="carry"
        )

    assert signature(trimmed) != signature(gather) != signature(None)


@pytest.mark.parametrize("local", [2, 4])
def test_gather_rejects_incorrect_tp3_group_count(local):
    with pytest.raises(ValueError, match="local attention groups"):
        PreparedAttentionGather(_attention(local), 8, runtime=_FakeDmaAllReduce(world=3), session=None,
                                coordinator=None, name="encoder", examples=None)


@pytest.mark.usefixtures("prepared_dma")
@pytest.mark.parametrize("pipelined_attn_hc", [False, True])
def test_lowered_encoder_gathers_follow_both_halves_without_serializing_kv(pipelined_attn_hc):
    runtime = _FakeDmaAllReduce(max_bytes=96 << 10)
    reduce = _make_concurrent_reduce_scatter()
    examples = {}
    inputs = decoder.ShardAttentionInputs(torch.zeros(1), torch.zeros(1), {})

    class EncoderLayer(decoder.PreparedLayer):
        def __init__(self, index):
            self.index = index
            self.row_shard_dma = True
            self.pipelined_attn_hc = bool(index and pipelined_attn_hc)
            self.p2p_kv_gather = False
            self.cr_kv_gather_0 = _make_concurrent_gather_shards(shape=(8, 8))
            self.cr_kv_gather_1 = _make_concurrent_gather_shards(shape=(8, 8))
            self.attention_plane_gather = PreparedAttentionGather(
                _attention(2), 8, runtime=runtime, session=None, coordinator=None,
                name=f"encoder.{index}", examples=examples)

        def _run_row_shard_dma(self, incoming, *args, shard_inputs, **kwargs):
            weights = shard_inputs.weights
            # KV comes from QKV-A, independent of the gathered query projection.
            wv_a_sh = incoming[0] + 1
            q_a = wv_a_sh + weights["q_b_full"].weight.values[:2, :8].bfloat16()
            b = reduce.finish(incoming[1], wv_a_sh) if self.pipelined_attn_hc else incoming[1]
            pending_a = self.cr_kv_gather_0.start(wv_a_sh, clone=False, anchors=(b,))
            wv_b_sh = b + 1
            kv_a = self.cr_kv_gather_0.finish(pending_a, wv_b_sh)
            pending_b = self.cr_kv_gather_1.start(wv_b_sh, dependencies=(kv_a,), clone=False, anchors=(kv_a,))
            sink = weights["sink_full"][:8].bfloat16()
            wo = weights["output_full"].wo_b.values[:8, :8].bfloat16()
            a = (q_a.repeat(4, 1) + kv_a + sink) @ wo
            kv_b = self.cr_kv_gather_1.finish(pending_b, a)
            return (a, (wv_b_sh.repeat(4, 1) + kv_b + sink) @ wo), None, None, None

    layers = [EncoderLayer(i) for i in range(3)]
    with pytest.raises(ValueError, match="shard inputs"):
        layers[0]((), None, None, None, None)

    def forward():
        incoming = tuple(torch.ones(2, 8, dtype=torch.bfloat16) for _ in range(2))
        for layer in layers:
            (a, b), _, _, _ = layer(incoming, None, None, None, None, shard_inputs=inputs)
            if layer is not layers[-1]:
                first = reduce.finish(reduce.start(a, clone=False), b)
                pending = reduce.start(b, dependencies=(first,), clone=False, anchors=(first,))
                incoming = first, pending if pipelined_attn_hc else reduce.finish(pending, first)
        return a, b

    ops, names, edges = _trace_storage_dag(forward)
    assert "flare::snapshot" not in ops
    gathers = [i for i, name in enumerate(names) if name == "flare::pcie_gather_shards_dep"]
    per_layer = len(tuple(layers[0].attention_plane_gather.plans()))
    assert per_layer > 10 and len(gathers) == len(layers) * per_layer
    assert all(_has_dep_path(edges, a, b) for a, b in zip(gathers, gathers[1:]))
    forks = [i for i, name in enumerate(names) if name == "flare::start_gather_shards"]
    joins = [i for i, name in enumerate(names) if name == "flare::join_gather_shards"]
    assert len(forks) == len(joins) == 2 * len(layers)
    for i in range(len(layers)):
        last = gathers[(i + 1) * per_layer - 1]
        assert not _has_dep_path(edges, last, forks[2 * i])
        assert _has_dep_path(edges, joins[2 * i], forks[2 * i + 1])
        assert _has_dep_path(edges, last, joins[2 * i + 1])
    starts = [i for i, name in enumerate(names) if name == "flare::start_reduce_scatter"]
    finishes = [i for i, name in enumerate(names) if name == "flare::join_reduce_scatter"]
    assert len(starts) == len(finishes) == 2 * (len(layers) - 1)
    for i in range(1, len(layers)):
        first = gathers[i * per_layer]
        assert _has_dep_path(edges, starts[2 * i - 1], first)
        assert _has_dep_path(edges, finishes[2 * i - 1], first) == (not pipelined_attn_hc)


def _gather_config(*, overlap=True):
    params = replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True,
                     zero_rep_attention=True, stream_overlap=replace(RECIPE.parameters.stream_overlap, enabled=overlap))
    return PreparationConfig(parameters=params, devices=tuple(range(4)))


@pytest.mark.parametrize("invalid", ["schedule", "q_b", "output", "wo_a", "wo_b", "sink", "truncated"])
def test_gather_requires_complete_mxfp8_encoder_but_not_decoder(invalid):
    config = ModelConfig(dict(QUALIFIED_ENCODER_SCHEDULE), {})
    attention = _attention(2)
    layers = [SimpleNamespace(attention=attention) for _ in range(config.decoder_start)]
    weights = SimpleNamespace(config=config, layers=[*layers, SimpleNamespace(attention={})])
    assert decoder._can_gather_encoder_attention(weights, config.decoder_start)
    if invalid == "schedule":
        config.text["candidate_source_layer_id"] = 14
    elif invalid == "truncated":
        weights.layers = layers[:-1]
    elif invalid == "sink":
        layers[-1].attention = dict(attention, sink=None)
    elif invalid in ("wo_a", "wo_b"):
        layers[-1].attention = dict(attention, output=replace(attention["output"], **{invalid: torch.ones(1)}))
    else:
        layers[-1].attention = {**attention, invalid: torch.ones(1)}
    assert not decoder._can_gather_encoder_attention(weights, config.decoder_start)
    with pytest.raises(ValueError, match="every encoder layer"):
        _weight_gather_runtime(_gather_config(), weights, None, "cpu", coordinator=SimpleNamespace(spans_hosts=False),
                               prefill_collective=None, ipc=None)


@pytest.mark.usefixtures("prepared_dma")
def test_weight_ring_requires_single_host_dma():
    config = ModelConfig(dict(QUALIFIED_ENCODER_SCHEDULE), {})
    weights = SimpleNamespace(config=config, layers=[SimpleNamespace(attention=_attention(2))] * config.decoder_start)
    with pytest.raises(ValueError, match="single-host PCIe DMA"):
        _weight_gather_runtime(_gather_config(), weights, None, "cpu", coordinator=SimpleNamespace(spans_hosts=False),
                               prefill_collective=object(), ipc=None)
    with pytest.raises(ValueError, match="single-host PCIe DMA"):
        _weight_gather_runtime(_gather_config(), weights, None, "cpu", coordinator=SimpleNamespace(spans_hosts=True),
                               prefill_collective=_FakeDmaAllReduce(), ipc=None)
    disabled = PreparationConfig(
        parameters=replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True, zero_rep_attention=False),
        devices=tuple(range(4)),
    )
    assert _weight_gather_runtime(disabled, weights, None, "cpu", coordinator=SimpleNamespace(spans_hosts=False),
                                  prefill_collective=object(), ipc=None) is None


@pytest.mark.usefixtures("prepared_dma")
def test_weight_ring_rejected_without_stream_overlap_or_dma_capacity():
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1], world_size=4,
                               command="export", lcm_shards=12, defaults=RECIPE.parameters)
    no_overlap_params = replace(
        RECIPE.parameters,
        row_shard_prefill=True,
        row_shard_attention=True,
        zero_rep_attention=True,
        stream_overlap=replace(RECIPE.parameters.stream_overlap, enabled=False),
    )
    with pytest.raises(UsageError, match="stream overlap"):
        no_overlap_params.validate(context)
    with pytest.raises(ValueError, match="stream overlap"):
        _gather_config(overlap=False)
    small_chunk_params = replace(
        RECIPE.parameters,
        row_shard_prefill=True,
        row_shard_attention=True,
        zero_rep_attention=True,
        prefill_chunk=512,
    )
    with pytest.raises(UsageError, match="DMA row-sharded prefill capacity"):
        small_chunk_params.validate(context)
    with pytest.raises(ValueError, match="DMA row-sharded prefill capacity"):
        PreparationConfig(
            parameters=small_chunk_params,
            devices=tuple(range(4)),
        )
    tp3_context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1], world_size=3,
                                   command="export", lcm_shards=12, defaults=RECIPE.parameters)
    tp3_small = replace(small_chunk_params, prefill_chunk=1024)
    with pytest.raises(UsageError, match="DMA row-sharded prefill capacity"):
        tp3_small.validate(tp3_context)
    with pytest.raises(ValueError, match="DMA row-sharded prefill capacity"):
        PreparationConfig(parameters=tp3_small, devices=tuple(range(3)))
    tp3_ok = replace(small_chunk_params, prefill_chunk=1536)
    tp3_ok.validate(tp3_context)
    PreparationConfig(parameters=tp3_ok, devices=tuple(range(3)))


def test_roce_uses_replicated_attention_even_with_weight_runtime(monkeypatch):
    from .test_deepseek41_row_shard_prefill import _build_roce_decoder_for_eligibility

    prepared, _, layers, _, _ = _build_roce_decoder_for_eligibility(
        monkeypatch, overlap=False, weight_runtime=SimpleNamespace(world_size=4))
    assert prepared.row_shard_roce_attn and not prepared.row_shard_attention
    assert all(layer.replicated_attention is prepared.weights.replicated_attention[layer.index] for layer in layers)


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("compact_q,compact_wo", [(True, True), (False, False), (False, True)])
def test_encoder_gather_preserves_fp8_scale_tiles_and_trims_tp3_padding(world, compact_q, compact_wo):
    local = math.ceil(8 / world)
    reference = _attention(world * local)
    q, out = reference["q_b"], reference["output"]
    shards = []
    for rank in range(world):
        group = slice(rank * local, (rank + 1) * local)
        row = slice(group.start * 128, group.stop * 128)
        query = replace(q.weight, values=q.weight.values[row], scale_rows=q.weight.scale_rows[:, row],
                        scale_mma=q.weight.scale_mma[:, :, group])
        a = replace(out.wo_a, values=out.wo_a.values[:, :, group], scale_rows=out.wo_a.scale_rows[group],
                    scale_mma=out.wo_a.scale_mma[..., group])
        b = replace(out.wo_b, values=out.wo_b.values[:, row].contiguous(),
                    scale_rows=out.wo_b.scale_rows[:, :, group.start * 4:group.stop * 4].contiguous(),
                    scale_mma=out.wo_b.scale_mma[:, :, :, :, group].permute(5, 2, 4, 0, 1, 3)
                    .contiguous().permute(3, 4, 1, 5, 2, 0))
        shards.append({"q_b": replace(q, weight=query, out_features=local * 128),
                       "output": replace(out, groups=local, wo_a=a, wo_b=b),
                       "sink": reference["sink"][group.start * 8:group.stop * 8]})
    for attention in [reference, *shards]:
        if not compact_q:
            query = attention["q_b"]
            attention["q_b"] = replace(query, weight=replace(query.weight, scale_rows=None))
        if not compact_wo:
            wo = attention["output"]
            attention["output"] = replace(wo, wo_a=replace(wo.wo_a, scale_rows=None), wo_b=replace(wo.wo_b, scale_rows=None))
    planes = [torch.stack([p.view(torch.bfloat16) for p in parts]).view(parts[0].dtype)
              for parts in zip(*map(_physical_planes, shards), strict=True)]
    full = _assemble(shards[0], planes, 8)
    assert full["q_b_full"].out_features == 1024
    assert full["output_full"].groups == 8
    assert torch.equal(full["sink_full"], torch.arange(64))
    rebuilt = {"q_b": full["q_b_full"], "output": full["output_full"], "sink": full["sink_full"]}
    for i, (got, original) in enumerate(zip(_physical_planes(rebuilt), _physical_planes(reference), strict=True)):
        assert got.is_contiguous()
        expected = original[tuple(slice(0, size) for size in got.shape)]
        assert got.numel() * world * local == original.numel() * 8, i
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), i


@pytest.mark.parametrize("atoms,worlds", [(4, (1, 2, 4)), (6, (2, 3, 6)), (12, (1, 3, 4, 6))])
def test_declared_embedding_atoms_match_checkpoint_hashes(atoms, worlds):
    config = ModelConfig({**TEXT_GEOMETRY, "hidden_size": 8}, {})
    vocab = config.text["vocab_size"]
    table = torch.arange(vocab * 8).remainder(65521).short().view(torch.bfloat16).reshape(vocab, 8)
    atom_rows = math.ceil(vocab / atoms)
    padded = torch.nn.functional.pad(table, (0, 0, 0, atom_rows * atoms - vocab))
    expected = [sha256(t.view(torch.uint8).numpy()).digest() for t in padded.chunk(atoms)]
    for world in worlds:
        hashes = {}
        for rank in range(world):
            local = _partition(table, world, rank, atoms)
            model = ModelWeights(config, TensorParallelShard(rank, world), local, torch.ones(8),
                                 torch.ones(8, 8), (), None, 0, shard_embed_tokens=True)
            annotate_deepseek41_weights(model, lcm_shards=atoms)
            declaration = declare_weights(model, components=("embedding", "norm", "head"))
            views = weight_payload_declaration(declaration)["views"]
            partitions = {v["name"].split(".")[-1]: v["partition"] for v in views}
            assert partitions["norm"]["kind"] == "replicated"
            spec = partitions["embedding"]
            assert spec["kind"] == "partitioned" and spec["lcm_shards"] == atoms
            raw = local.view(torch.uint8).numpy().tobytes()
            for part in spec["parts"]:
                index = part["shard_index"]
                assert index not in hashes and part["outer_rows"] == part["inner_count"] == 1
                start = part["byte_offset"]
                hashes[index] = sha256(raw[start:start + part["atom_row_bytes"]]).digest()
        assert hashes == dict(enumerate(expected))


def test_noncanonical_local_extent_is_not_labelled_as_shared():
    config = ModelConfig({**TEXT_GEOMETRY, "hidden_size": 8}, {})
    model = ModelWeights(config, TensorParallelShard(0, 4), torch.zeros(32320, 8), torch.ones(8),
                         torch.ones(8, 8), (), None, 0, shard_embed_tokens=True)
    with pytest.raises(ValueError, match="canonical LCM"):
        annotate_deepseek41_weights(model, lcm_shards=12)


@pytest.mark.parametrize("compressed", [False, True])
def test_analytical_rotary_frequencies_do_not_scale_with_context(compressed):
    config = ModelConfig({
        "rope_theta": 10000, "compress_rope_theta": 160000, "max_position_embeddings": 1048576,
        "rope_scaling": {"original_max_position_embeddings": 8192, "factor": 16, "beta_fast": 32, "beta_slow": 1},
    }, {})
    rotary = Rotary(config, "cpu")
    base = 160000 if compressed else 10000
    expected = []
    for pair in range(32):
        frequency = base ** (-pair / 32)
        if compressed:
            fast = math.floor(32 * math.log(8192 / (64 * math.pi), base))
            slow = math.ceil(32 * math.log(8192 / (2 * math.pi), base))
            ramp = min(1, max(0, (pair - fast) / (slow - fast)))
            frequency *= 1 - ramp + ramp / 16
        expected.append(frequency)
    torch.testing.assert_close(rotary.frequencies[compressed], torch.tensor(expected), rtol=2e-6, atol=0)
    indices = object.__new__(AttentionIndices)
    indices.angles = {}
    indices.position = torch.tensor([0, 8191, 8192, 1048575, -1])
    angles = indices.rotary_angles(rotary, compressed=compressed)
    assert angles.split and angles.values.shape == (5, 64)
    assert angles.frequencies is rotary.frequencies[compressed]
    assert indices.rotary_angles(rotary, compressed=compressed) is angles
    angles.functional()
    assert angles.values is None and angles.positions is None


class _AotGatherStageLayer(decoder.PreparedLayer):
    def __init__(self, sink_offset: float, *, runtime, examples):
        self.row_shard_dma = True
        self.pipelined_attn_hc = False
        attn = _attention(2)
        attn["sink"] = attn["sink"] + sink_offset
        self.attention_plane_gather = PreparedAttentionGather(
            attn, 8, runtime=runtime, session=None, coordinator=None,
            name=f"layer_{int(sink_offset)}", examples=examples,
        )

    def _run_row_shard_dma(self, incoming, *args, shard_inputs, **kwargs):
        w = shard_inputs.weights
        out = incoming[0] + w["sink_full"][: incoming[0].shape[-1]].to(incoming[0].dtype)
        return (out, incoming[1]), None, None, None


class _AotGatherWrapper:
    def __init__(self, layer, shard_inputs):
        self.layer = layer
        self.shard_inputs = shard_inputs

    def __call__(self, a, b):
        out, *_ = self.layer((a, b), None, None, None, None, shard_inputs=self.shard_inputs)
        return out[0], out[1]


@pytest.mark.usefixtures("prepared_dma")
def test_attention_plane_gather_aot_rebinds_distinct_layers_without_binding_mismatch():
    """Blocker 1: PreparedAttentionGather.__call__ traces zero layer-index scalars across AOT rebinding."""
    from ignition.preparation.aot import aot_forward

    runtime = _FakeDmaAllReduce(max_bytes=96 << 10)
    examples = {}
    inputs = decoder.ShardAttentionInputs(torch.zeros(1), torch.zeros(1), {})

    layer_a = _AotGatherStageLayer(0.0, runtime=runtime, examples=examples)
    layer_b = _AotGatherStageLayer(5.0, runtime=runtime, examples=examples)
    assert staged._layer_structural_signature(layer_a, in_mode="carry", out_mode="carry") == (
        staged._layer_structural_signature(layer_b, in_mode="carry", out_mode="carry")
    )
    inc = (torch.ones((2, 8), dtype=torch.bfloat16), torch.ones((2, 8), dtype=torch.bfloat16))
    w_a, w_b = _AotGatherWrapper(layer_a, inputs), _AotGatherWrapper(layer_b, inputs)
    compiled = aot_forward(w_a, example_args=inc, options={"compile_threads": 1, "max_autotune": False})
    assert compiled.guard_check(w_a, inc)
    assert compiled.guard_check(w_b, inc)
    got_a = compiled(w_a, inc)
    got_b = compiled(w_b, inc)
    ref_a = w_a(*inc)
    ref_b = w_b(*inc)
    assert torch.equal(got_a[0], ref_a[0]) and torch.equal(got_b[0], ref_b[0])
    assert not torch.equal(got_a[0], got_b[0])


def test_monolithic_encoder_boundary_builds_and_passes_shard_inputs():
    """Blocker 2: _RowShardMonolithicEncoderBoundaryStage builds and passes shard_inputs to encoder layers."""
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionGeometry

    tokens, half, shard_toks = 16, 8, 4
    seen_shard_inputs = []

    class _CheckLayer:
        has_image_mask = False

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            seen_shard_inputs.append(kwargs.get("shard_inputs"))
            return incoming, pre_mix, None, selection

    class _FakeTableRequests:
        def __call__(self, m):
            return None

        def commit(self, *a):
            return None

    class _FakeSuffixLayer:
        has_image_mask = False
        attention = SimpleNamespace(selectors=[None])

        def boundary(self, incoming, pre_mix, metadata, indices, selector):
            s_meta = SimpleNamespace(
                token_ids=torch.zeros(4, dtype=torch.int64),
                sample_indices=torch.zeros(1, dtype=torch.int64),
                query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
                state_rows=torch.zeros(1, dtype=torch.int64),
                starts=torch.zeros(1, dtype=torch.int64),
                lengths=torch.tensor([4], dtype=torch.int32),
                requests=torch.zeros(4, dtype=torch.int64),
                positions=torch.arange(4, dtype=torch.int64),
                page_table=torch.zeros((1, 2), dtype=torch.int32),
                token_page_table=torch.zeros((4, 2), dtype=torch.int32),
                live_counts=torch.tensor([4, 1], dtype=torch.int32),
                max_query_tokens=4,
                steering_scale=None,
            )
            suffix = SimpleNamespace(
                metadata=s_meta,
                live=torch.ones(4, dtype=torch.bool),
                replay_start=torch.zeros(1, dtype=torch.int64),
            )
            z = torch.zeros((4, 8), dtype=torch.bfloat16)
            return suffix, (z.unsqueeze(1).expand(4, 4, 8).clone(), torch.zeros(4, 4), torch.zeros(4, 4, 4), z), torch.zeros(4, 4)

    geom = AttentionGeometry(
        window_slots=torch.zeros((tokens,), dtype=torch.int64),
        window_indices=torch.zeros((tokens, 2), dtype=torch.int32),
        window_lengths=torch.ones((tokens,), dtype=torch.int32),
        window_page_size=128,
        position=torch.arange(tokens, dtype=torch.int64),
        angles={(0, 0): torch.zeros((tokens, 4), dtype=torch.bfloat16)},
        ratios={},
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        requests=torch.zeros(tokens, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        steering_scale=None,
    )
    fake_dec = SimpleNamespace(
        weights=SimpleNamespace(config=SimpleNamespace(decoder_start=1)),
        layers=[_CheckLayer(), _FakeSuffixLayer()],
        row_shard_attention=True,
        row_shard_dma=True,
        shard_rows_a=torch.arange(0, shard_toks),
        shard_rows_b=torch.arange(half, half + shard_toks),
        shard_tokens=shard_toks,
        half_tokens=half,
        world_size=2,
        table_requests=_FakeTableRequests(),
        engram_consumers={},
        ffn_engram_overlaps={},
        ffn_proj_weight_overlaps={},
        ffn_engram_blk0_prefetches={},
        engram_projects={},
        window_metadata=lambda m: geom,
        suffix_window_metadata=lambda m, replay_start=None: geom,
        aux_layers=(),
        embedding=lambda *, token_ids, num_rows=None: torch.zeros((tokens, 8), dtype=torch.bfloat16),
        host_rows=None,
        vision=None,
        glue_pass2=False,
        shard_host_rows=False,
    )
    fake_dec._embed_incoming = lambda m: (
        (torch.zeros((shard_toks, 4, 8), dtype=torch.bfloat16), torch.zeros((shard_toks, 4, 8), dtype=torch.bfloat16)),
        (torch.zeros((shard_toks, 4)), torch.zeros((shard_toks, 4))),
        torch.zeros((tokens, 8), dtype=torch.bfloat16),
    )
    fake_gen = SimpleNamespace(
        decoder=fake_dec,
        sample=False,
        batch=SimpleNamespace(
            validate=lambda: (None, None),
            begin=lambda v, present=None: meta,
            finish=lambda m: None,
            requests=SimpleNamespace(grammar_delivery=None),
        ),
        validation=lambda v: v,
    )
    stage = staged._RowShardMonolithicEncoderBoundaryStage.__new__(staged._RowShardMonolithicEncoderBoundaryStage)
    stage.gen = fake_gen
    stage._publish_grammar = False
    stage.suffix_carry_layout = SimpleNamespace(allocate=lambda dev: (), tokens=4, hidden=8)
    stage.suffix_meta_layout = SimpleNamespace(fields=(), has_steering_scale=False)
    stage.suffix_geom_layout = SimpleNamespace(has_image_mask=False, ratio_ids=(), angle_keys=(), has_angles=False)
    stage.suffix_has_selection = False
    stage.suffix_has_candidates = False
    stage.suffix_has_aux = False
    orig_pack_meta = staged._pack_metadata
    orig_pack_geom = staged._pack_geometry
    try:
        staged._pack_metadata = lambda m, layout: ()
        staged._pack_geometry = lambda g, im, layout: ()
        stage()
    finally:
        staged._pack_metadata = orig_pack_meta
        staged._pack_geometry = orig_pack_geom
    assert len(seen_shard_inputs) == 1
    assert isinstance(seen_shard_inputs[0], decoder.ShardAttentionInputs)
    assert seen_shard_inputs[0].window_indices[0].shape == (shard_toks, 2)
    assert seen_shard_inputs[0].window_indices[1].shape == (shard_toks, 2)


def test_encoder_only_sharded_embedding_keeps_compact_suffix_runtime(monkeypatch):
    """Blocker 3: encoder_only=True with rs_only_dma + compact suffix_runtime binds embedding reduction to suffix_runtime."""
    from .test_deepseek41_row_shard_prefill import _FakeDmaRuntime, _build_decoder_for_eligibility

    rs_only_dma = _FakeDmaRuntime(world_size=3, max_bytes=64 << 20)
    rs_only_dma.all_reduce_capable = False
    compact_limit = 128 * 5120 * 2
    compact_oneshot = SimpleNamespace(
        world_size=3,
        all_reduce_capable=True,
        max_bytes=compact_limit,
        should_allreduce=lambda tensor: tensor.nbytes <= compact_limit,
    )
    assert not decoder._runtime_accepts(compact_oneshot, torch.empty((3072, 5120), dtype=torch.bfloat16))
    bound_reduces = []

    class FakeChunkedAllReduce:
        def __init__(self, source, output, *, runtime, **kwargs):
            if not getattr(runtime, "all_reduce_capable", True):
                raise ValueError("reduce-scatter-only runtime cannot perform chunked all-reduce")
            self.runtime = runtime
            self.chunk_rows = max(1, runtime.max_bytes // (source.shape[-1] * source.element_size()))
            bound_reduces.append(self)

        def functional(self, **kwargs):
            return self

        def __call__(self, tensor):
            chunks = tensor.split(self.chunk_rows, dim=0)
            assert all(self.runtime.should_allreduce(c) for c in chunks)
            return torch.cat(chunks, dim=0)

    monkeypatch.setattr(decoder.collectives, "PreparedChunkedAllReduce", FakeChunkedAllReduce)
    orig_init = decoder.PreparedDecoder.__init__

    def wrapped_init(self, weights, *args, **kwargs):
        weights.shard_embed_tokens = True
        weights.replicated_embedding = False
        weights.embedding = torch.zeros((43096, 5120), dtype=torch.bfloat16)
        weights.config.text = {**weights.config.text, "vocab_size": 129280}
        kwargs["suffix_runtime"] = compact_oneshot
        return orig_init(self, weights, *args, **kwargs)

    monkeypatch.setattr(decoder.PreparedDecoder, "__init__", wrapped_init)
    dec, _, _, _, _ = _build_decoder_for_eligibility(
        monkeypatch,
        tokens=3072,
        world_size=3,
        runtime=rs_only_dma,
        encoder_only=True,
        row_shard_prefill=True,
    )
    assert dec.row_shard_dma is True
    assert dec.packing is None
    assert isinstance(dec.embedding, decoder._VocabEmbedding)
    assert len(bound_reduces) == 1
    assert bound_reduces[0].runtime is compact_oneshot
    assert bound_reduces[0].chunk_rows == 128
    out = dec.embedding(token_ids=torch.zeros((3072,), dtype=torch.int32))
    assert out.shape == (3072, 5120)

    # When the prefill DMA runtime supports all-reduce (e.g. SM120 TP4 resident),
    # sharded prefill embeddings bind to the larger prefill runtime instead of fragmenting
    # onto the smaller compact suffix_runtime.
    ar_dma = _FakeDmaRuntime(world_size=4, max_bytes=64 << 20)
    ar_dma.all_reduce_capable = True
    compact_tp4 = SimpleNamespace(
        world_size=4,
        all_reduce_capable=True,
        max_bytes=compact_limit,
        should_allreduce=lambda tensor: tensor.nbytes <= compact_limit,
    )
    bound_reduces.clear()

    def wrapped_init_tp4(self, weights, *args, **kwargs):
        weights.shard_embed_tokens = True
        weights.replicated_embedding = False
        weights.embedding = torch.zeros((32322, 5120), dtype=torch.bfloat16)
        weights.config.text = {**weights.config.text, "vocab_size": 129280}
        kwargs["suffix_runtime"] = compact_tp4
        return orig_init(self, weights, *args, **kwargs)

    monkeypatch.setattr(decoder.PreparedDecoder, "__init__", wrapped_init_tp4)
    dec_tp4, _, _, _, _ = _build_decoder_for_eligibility(
        monkeypatch,
        tokens=4096,
        world_size=4,
        runtime=ar_dma,
        encoder_only=True,
        row_shard_prefill=True,
    )
    assert dec_tp4.row_shard_dma is True
    assert isinstance(dec_tp4.embedding, decoder._VocabEmbedding)
    assert len(bound_reduces) == 1
    assert bound_reduces[0].runtime is ar_dma
    assert bound_reduces[0].chunk_rows == 6553


def test_zero_rep_attention_cli_rejects_single_host_roce():
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[1],
        world_size=4,
        command="export",
        lcm_shards=12,
        defaults=RECIPE.parameters,
    )
    for roce_kw in ({"roce_ring": True}, {"roce_chain": True}):
        params = replace(
            RECIPE.parameters,
            row_shard_prefill=True,
            row_shard_attention=True,
            zero_rep_attention=True,
            **roce_kw,
        )
        with pytest.raises(UsageError, match="zero-rep-attention"):
            params.validate(context)
