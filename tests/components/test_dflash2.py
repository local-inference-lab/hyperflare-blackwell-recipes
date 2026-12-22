# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 proposal scratch for attention widths distinct from model hidden widths."""

from dataclasses import replace
from types import SimpleNamespace
import copy

import pytest
import torch

from hyperflare_recipes.components.dflash2 import DraftScratch, _draft_templates
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.parallel import TensorParallelShard


@pytest.mark.parametrize('world', [1, 2, 4, 8])
def test_non_square_attention_scratch_and_proposal_views(world):
    config = SimpleNamespace(block_size=8,
        text=dict(hidden_size=5120, intermediate_size=12288, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16)),
        attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000000., 2048))
    shard = TensorParallelShard(0, world)
    scratch = DraftScratch.allocate(config, shard, 32, 'meta')
    templates = _draft_templates(config, shard, scratch, 'meta')
    assert scratch.logit_shape == (32, 128)
    assert templates.embedding.shape == (32, 5120)
    assert templates.local_embedding.shape == (32, 5120 // world)
    assert templates.query.shape == templates.attended.shape == (32, 32 // world, 128)
    assert templates.key.shape == templates.value.shape == (32, 8 // world, 128)
    assert templates.qkv.shape == (32, 6144 // world)
    assert templates.partial.shape == templates.output.shape == (32, 5120)
    assert templates.window_key.shape == (68, 128, 8 // world, 128)
    assert templates.window_value.shape == (68, 128, 8 // world, 128)
    assert templates.local_logits.shape == (32, 128 if world == 1 else 64)
    assert templates.local_logits.dtype == torch.bfloat16
    view = scratch.rows(8, 8)
    view_templates = _draft_templates(config, shard, view, 'meta')
    assert view.logit_shape == (8, 128)
    assert view_templates.query.shape == (8, 32 // world, 128)
    assert view_templates.embedding.shape == (8, 5120)
    assert view_templates.window_key.shape == (17, 128, 8 // world, 128)
    assert view_templates.convolution["before"].shape == (8, 5120)
    assert scratch.scratch_tensors() == view.scratch_tensors() == ()
    with pytest.raises(ValueError, match='complete proposal blocks'):
        scratch.rows(7, 7)


@pytest.mark.parametrize("width", [8, 13, 16])
def test_effective_block_preserves_checkpoint_and_scratch_fields(width):
    config = SimpleNamespace(block_size=8,
        text=dict(hidden_size=5120, intermediate_size=17408, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16)),
        attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000000., 2048))
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, width, "meta", block_size=width)
    view = scratch.rows(width, width)
    templates = _draft_templates(config, shard, view, "meta")
    assert config.block_size == 8
    assert view.block_size == width
    assert templates.query.shape == (width, 32, 128)
    assert templates.window_key.shape[0] == 17
    assert templates.mlp.intermediate.shape == (width, 17408)
    assert templates.local_logits.shape == (width, 128)
    assert templates.gathered_logits.dtype == torch.bfloat16
    assert view.scratch_tensors() == ()


@pytest.mark.parametrize("model", ["dense", "flash"])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_checkpoint_geometry_drives_shared_context_storage(model, world):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config, draft_context_specs
    from hyperflare_recipes.recipes.qwen38.draft_config import EXPECTED
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import PROFILE

    profile = EXPECTED if model == "flash" else PROFILE
    text = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
        dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
        use_sliding_window=True, is_causal=False, rms_norm_eps=1e-6, sliding_window=2048,
        layer_types=["sliding_attention"] * 5) | copy.deepcopy(profile)
    hidden, layers = (2560, 48) if model == "flash" else (5120, 64)
    config = DFlash2Config.from_dict(text, target_hidden=hidden, target_vocabulary=248320,
        target_layers=layers, expected=profile)
    shard = TensorParallelShard(0, world)
    config.validate_shard(shard)
    regions = dict((name, (shape, dtype)) for name, shape, dtype in draft_context_specs(config, shard))
    assert set(regions) == {f"draft{i}.{part}" for i in range(5) for part in ("key", "value")}
    assert set(regions.values()) == {((2048, 8 // world, 128), torch.float8_e4m3fn)}
    scratch = DraftScratch.allocate(config, shard, 8, "meta")
    templates = _draft_templates(config, shard, scratch, "meta")
    assert scratch.hidden_size == hidden
    assert templates.embedding.shape == (8, hidden)
    assert templates.query.shape == (8, 32 // world, 128)
    assert templates.local_embedding.shape == (8, hidden // world)
    assert templates.qkv.shape == (8, 6144 // world)
    with pytest.raises(ValueError, match="does not match the target"):
        DFlash2Config.from_dict(text, target_hidden=hidden, target_vocabulary=248320,
            target_layers=layers + 1, expected=profile)


KEY, VALUE, WINDOW = 8, 4, 2048


def _context(compact):
    """A draft context whose projections are identities and whose writer records its inputs."""
    from hyperflare_recipes.components.dflash2 import PreparedContext

    written = []
    context = object.__new__(PreparedContext)
    context.compact, context.window = compact, WINDOW
    context.kv_heads, context.key_dim, context.value_dim = 1, KEY, VALUE
    context.project = context.gather = context.norm = context.project_kv = lambda value: value
    context.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
    context.layers = [(lambda value: value, lambda key, value, slots: written.append((key, value, slots)))]
    return context, written


def _chunk_metadata(chunk, three_axis):
    from hyperflare_recipes.components.paged_batch import Metadata

    metadata = Metadata.allocate(chunk, 1, 1, "cpu")
    metadata.set(torch.zeros(1, dtype=torch.int64), torch.full((1,), chunk, dtype=torch.int32),
        torch.ones(1, dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int32),
        torch.arange(chunk, dtype=torch.int64).reshape(1, chunk), torch.ones(1, dtype=torch.int32))
    if three_axis:
        positions = metadata.positions
        return replace(metadata, rotary_positions=torch.stack(
            (positions + 7, positions + 100, positions + 200), dim=1))
    return metadata


@pytest.mark.parametrize("chunk", [1024, 2560, 4096])
@pytest.mark.parametrize("metadata_type", ["paged", "plain", "three_axis"])
def test_context_rotates_and_places_retained_tokens(chunk, metadata_type):
    """Non-compact chunks write every token; compact chunks keep the trailing window.

    Each written row rotates at its own position: the token index for plain or
    paged metadata (even when a recipe-specific ``rope_positions`` attribute is
    present) and the temporal column when ``rotary_positions`` is supplied.
    """
    from hyperflare_recipes.components.dflash2 import _rotary

    compact = chunk > WINDOW
    rows = WINDOW if compact else chunk
    three_axis = metadata_type == "three_axis"
    metadata = _chunk_metadata(chunk, three_axis)
    if metadata_type == "plain":
        metadata = SimpleNamespace(positions=metadata.positions, starts=metadata.starts,
            requests=metadata.requests, state_rows=metadata.state_rows,
            query_start_loc=metadata.query_start_loc, rope_positions="recipe-specific")
    counts = torch.tensor([chunk], dtype=torch.int32)
    auxiliary = torch.randn((rows, KEY + VALUE), generator=torch.Generator().manual_seed(2)).bfloat16()
    context, written = _context(compact)
    context(auxiliary, counts, metadata)
    (key, value, slots), = written
    retained = torch.arange(chunk - rows, chunk)
    assert slots.tolist() == (WINDOW + retained.remainder(WINDOW)).tolist()
    source = auxiliary[:, :KEY].view(rows, 1, KEY)
    assert torch.equal(key, _rotary(source, retained + 7 if three_axis else retained, context.inverse))
    if compact:
        assert not torch.equal(key, _rotary(source, torch.arange(rows), context.inverse))
    assert torch.equal(value, auxiliary[:, KEY:].view(rows, 1, VALUE))


class _TensorWriter:
    def __init__(self, key, value, slots):
        self.key, self.value, self.slots = key, value, slots

    def __call__(self, key, value, slots):
        self.key.copy_(key)
        self.value.copy_(value)
        self.slots.copy_(slots)


class _ContextForward:
    def __init__(self, context, auxiliary, counts, metadata):
        self.context, self.auxiliary, self.counts, self.metadata = context, auxiliary, counts, metadata

    def __call__(self):
        self.context(self.auxiliary, self.counts, self.metadata)


def _execute_forward(forward):
    forward()


@pytest.mark.parametrize("chunk", [1024, 4096])
def test_context_aot_guards_match_across_tp_ranks(chunk):
    """AOT-compiled PreparedContext guards must not depend on TensorParallelShard.rank."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedContext

    compact = chunk > WINDOW
    rows = WINDOW if compact else chunk
    geometry = DraftAttentionGeometry(4, 2, KEY, VALUE, KEY, 10000., WINDOW)

    def build(rank):
        shard = TensorParallelShard(rank, 2)
        _, kv_heads = geometry.local(shard)
        out_key = torch.zeros((rows, kv_heads, KEY), dtype=torch.bfloat16)
        out_value = torch.zeros((rows, kv_heads, VALUE), dtype=torch.bfloat16)
        out_slots = torch.full((rows,), -1, dtype=torch.int64)
        context = object.__new__(PreparedContext)
        context.compact, context.window = compact, WINDOW
        context.kv_heads, context.key_dim, context.value_dim = kv_heads, KEY, VALUE
        context.weights = SimpleNamespace(shard=shard, config=SimpleNamespace(draft=SimpleNamespace(attention=geometry)))
        context.project = context.gather = context.norm = context.project_kv = lambda value: value
        context.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
        context.layers = [(lambda value: value, _TensorWriter(out_key, out_value, out_slots))]
        auxiliary = torch.randn((rows, kv_heads * (KEY + VALUE)),
                                generator=torch.Generator().manual_seed(11 + rank)).bfloat16()
        counts = torch.tensor([chunk], dtype=torch.int32)
        metadata = _chunk_metadata(chunk, three_axis=False)
        return _ContextForward(context, auxiliary, counts, metadata), (out_key, out_value, out_slots)

    rank0_forward, _ = build(0)
    rank1_forward, (out_key, out_value, out_slots) = build(1)
    compiled = torch.compile(
        _execute_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((rank0_forward,), {}))
    assert compiled.guard_check(rank0_forward)
    assert compiled.guard_check(rank1_forward)

    rank1_forward()
    expected_key, expected_value, expected_slots = out_key.clone(), out_value.clone(), out_slots.clone()
    out_key.zero_()
    out_value.zero_()
    out_slots.fill_(-1)

    compiled(rank1_forward)
    assert torch.equal(out_key, expected_key)
    assert torch.equal(out_value, expected_value)
    assert torch.equal(out_slots, expected_slots)


class _FixedGather:
    def __init__(self, output):
        self.output = output

    def __call__(self, packet):
        return self.output


class _ShortlistForward:
    def __init__(self, draft, local_logits, out_u, out_i):
        self.draft, self.local_logits, self.out_u, self.out_i = draft, local_logits, out_u, out_i

    def __call__(self):
        u, i = self.draft._shortlist_from_local_logits(self.local_logits)
        self.out_u.copy_(u)
        self.out_i.copy_(i)


@pytest.mark.parametrize("vocab,local_vocab", [(256, 128), (250, 128)])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_distributed_shortlist_matches_full_topk_and_aot_guards_match_across_tp_ranks(vocab, local_vocab, softcap):
    """Distributed local top-k shortlist matches full-vocab top-k and shares AOT guards across TP ranks."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, world = 2, 4, 16, 2
    tokens = batch * block
    gen = torch.Generator().manual_seed(173 + vocab)
    full_bf16 = torch.randn((tokens, vocab), generator=gen).bfloat16()
    padded = torch.zeros((tokens, local_vocab * world), dtype=torch.bfloat16)
    padded[:, :vocab] = full_bf16
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def local_packet(rank):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 0.5, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        captured = []
        draft.shortlist_gather = lambda pkt: (captured.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1]
        draft._shortlist_from_local_logits(shards[rank])
        return captured[0]

    packets = [local_packet(r) for r in range(world)]
    gathered_packet = torch.cat(packets, dim=-1)

    def build_forward(rank):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 0.5, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = _FixedGather(gathered_packet)
        out_u = torch.empty((batch, block, top_k), dtype=torch.float32)
        out_i = torch.empty((batch, block, top_k), dtype=torch.int64)
        return _ShortlistForward(draft, shards[rank].contiguous(), out_u, out_i), (out_u, out_i)

    f0, (u0, i0) = build_forward(0)
    f1, (u1, i1) = build_forward(1)
    compiled = torch.compile(
        _execute_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((f0,), {}))
    assert compiled.guard_check(f0)
    assert compiled.guard_check(f1)
    compiled(f0)
    compiled(f1)
    assert torch.equal(u0, u1) and torch.equal(i0, i1)

    ref_scores = full_bf16.float() * 0.5
    if softcap is not None:
        ref_scores = (ref_scores / softcap).tanh() * softcap
    ref_u, _ = ref_scores.topk(top_k, dim=-1, sorted=True)
    got_u, order = u0.view(tokens, top_k).sort(dim=-1, descending=True)
    got_i = i0.view(tokens, top_k).gather(-1, order)
    assert torch.equal(got_u, ref_u)
    assert torch.equal(ref_scores.gather(-1, got_i), got_u)
    # Every selected token ID within a row must be distinct and in-bounds.
    for row in range(tokens):
        assert len(set(got_i[row].tolist())) == top_k
        assert int(got_i[row].min()) >= 0 and int(got_i[row].max()) < vocab


@pytest.mark.parametrize("multiplier,softcap,vocab,local_vocab", [
    (-0.5, None, 250, 128),
    (-0.5, 20.0, 250, 128),
    (0.0, None, 250, 128),
    (1.0, 5.0, 132, 128),
])
def test_distributed_shortlist_masks_padded_columns_for_nonmonotonic_and_softcap(
        multiplier, softcap, vocab, local_vocab):
    """Padded out-of-vocabulary columns never win top-k under negative/zero scaling or softcap."""
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, world = 2, 4, 16, 2
    tokens = batch * block
    gen = torch.Generator().manual_seed(293 + vocab)
    # Shift logits negative so softcapped padded -inf (-softcap) would beat real logits if unmasked.
    full_bf16 = (torch.randn((tokens, vocab), generator=gen) - 20.0).bfloat16()
    padded = torch.full((tokens, local_vocab * world), 10.0, dtype=torch.bfloat16)
    padded[:, :vocab] = full_bf16
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = multiplier, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        captured = []
        draft = make_draft(rank, lambda pkt, c=captured: (c.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1])
        draft._shortlist_from_local_logits(shards[rank])
        packets.append(captured[0])
    gathered_packet = torch.cat(packets, dim=-1)
    got_u, got_i = make_draft(0, _FixedGather(gathered_packet))._shortlist_from_local_logits(shards[0])

    ref_scores = full_bf16.float() * multiplier
    if softcap is not None:
        ref_scores = (ref_scores / softcap).tanh() * softcap
    ref_u, _ = ref_scores.topk(top_k, dim=-1, sorted=True)
    sorted_u, order = got_u.view(tokens, top_k).sort(dim=-1, descending=True)
    sorted_i = got_i.view(tokens, top_k).gather(-1, order)
    assert torch.equal(sorted_u, ref_u)
    for row in range(tokens):
        assert int(sorted_i[row].min()) >= 0 and int(sorted_i[row].max()) < vocab
        assert len(set(sorted_i[row].tolist())) == top_k
    assert torch.equal(ref_scores.gather(-1, sorted_i), sorted_u)


@pytest.mark.parametrize("selector", [
    None,
    SimpleNamespace(top_k=65, score_shortlist=lambda *args: None),
    SimpleNamespace(top_k=16),
])
def test_parallel_draft_rejects_shortlist_output_without_direct_shortlist(selector):
    """shortlist_only draft output fails during preparation when direct shortlist scoring is unavailable."""
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from ignition.components.sampling import DeviceRequestState

    device = torch.device("cpu")
    state = DeviceRequestState.allocate(device, vocab_size=128, capacity=2)
    round_op = object.__new__(PreparedParallelDraftRound)
    round_op.operations = None
    round_op.vocabulary_parallel = False
    round_op.proposal_only = True
    round_op.generate_proposals = True
    round_op.batch, round_op.width = 1, 2
    round_op.name = "test"
    round_op.draft = SimpleNamespace(shortlist_output=True)
    round_op.selector = selector
    round_op.shortlisted_selector = selector
    round_op.markov = None
    round_op.draft_inputs = torch.zeros((1, 2), dtype=torch.int64, device=device)
    round_op.drafts = torch.zeros((1, 1), dtype=torch.int64, device=device)
    round_op.logits = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    round_op.seed = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.offset = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.sampled = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.owner = SimpleNamespace(
        requests=state,
        weights=SimpleNamespace(draft=SimpleNamespace()),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(2, dtype=torch.int32, device=device),
            row_generations=torch.zeros(2, dtype=torch.int64, device=device),
            live_rows=torch.zeros(1, dtype=torch.int32, device=device),
            query_lengths=torch.ones(2, dtype=torch.int32, device=device),
        ),
    )
    with pytest.raises(ValueError, match="direct shortlist proposal scoring"):
        round_op.prepare()


def test_score_shortlist_clamps_padded_out_of_bounds_ids():
    """Padded out-of-vocabulary shortlist IDs do not index past successor weights and score as -inf."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, vocab, local_vocab, world, rank_dim = 2, 2, 16, 100, 64, 2, 8
    tokens = batch * block
    gen = torch.Generator().manual_seed(411)
    # Row 0 has only 4 finite real logits and row 1 is entirely -inf, so padded columns (id >= vocab)
    # tie at -inf and enter the merged top-k shortlist.
    padded = torch.full((tokens, local_vocab * world), -torch.inf, dtype=torch.bfloat16)
    padded[0, :4] = torch.tensor([1.5, -0.5, 2.0, 0.25], dtype=torch.bfloat16)
    padded[2, :2] = torch.tensor([0.75, -1.25], dtype=torch.bfloat16)
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 1.0, None
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        captured = []
        draft = make_draft(rank, lambda pkt, c=captured: (c.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1])
        draft._shortlist_from_local_logits(shards[rank])
        packets.append(captured[0])
    unary, ids = make_draft(0, _FixedGather(torch.cat(packets, dim=-1)))._shortlist_from_local_logits(shards[0])
    assert bool((ids >= vocab).any())

    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    predecessor = torch.tensor([3, 7], dtype=torch.int64)
    # Include an explicit negative ID as well as padded IDs >= vocab.
    ids_with_neg = ids.clone()
    ids_with_neg[1, 1, 0] = -1
    got = selector.score_shortlist(predecessor, 1, features, unary, ids_with_neg)

    row_ids = ids_with_neg[:, 1]
    in_bounds = (row_ids >= 0) & (row_ids < vocab)
    assert bool((~in_bounds).any())
    assert torch.all(got[~in_bounds] == -torch.inf)
    coded = selector.weights["predecessor"][predecessor] * features[:, 1]
    for b_idx in range(batch):
        for k_idx in range(top_k):
            if in_bounds[b_idx, k_idx]:
                tok = int(row_ids[b_idx, k_idx])
                expected = unary[b_idx, 1, k_idx] + torch.dot(
                    selector.weights["successor"][tok], coded[b_idx]
                ).float()
                assert torch.equal(got[b_idx, k_idx], expected)


def test_parallel_draft_prepare_binds_2d_shortlist_scores_example(monkeypatch):
    """Direct shortlist preparation binds a contiguous 2D score example matching score_shortlist output."""
    from hyperflare_recipes.components import draft_sampling, parallel_draft
    from ignition.components.sampling import DeviceRequestState

    device = torch.device("cpu")
    batch, width, block, top_k, vocab = 2, 3, 8, 12, 128
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    bound = []

    class FakeProposal:
        def __init__(self, *args, **kwargs):
            pass

        def bind_shortlist_scores(self, scores, ids):
            bound.append((tuple(scores.shape), tuple(scores.stride()), tuple(ids.shape), tuple(ids.stride())))

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(parallel_draft, "PreparedDraftDistribution", FakeProposal)
    monkeypatch.setattr(parallel_draft, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    round_op = object.__new__(parallel_draft.PreparedParallelDraftRound)
    round_op.operations = None
    round_op.vocabulary_parallel = False
    round_op.proposal_only = True
    round_op.generate_proposals = True
    round_op.batch, round_op.width = batch, width
    round_op.name = "test"
    round_op.draft = SimpleNamespace(shortlist_output=True)
    selector = SimpleNamespace(top_k=top_k, score_shortlist=lambda *args: None)
    round_op.selector = round_op.shortlisted_selector = selector
    round_op.markov = None
    round_op.context = None
    round_op.full_proposal = None
    round_op.proposal_block = None
    round_op.validator = SimpleNamespace(functional=lambda: None)
    round_op.validation = SimpleNamespace(functional=lambda **kwargs: None)
    round_op.draft.release_outputs = lambda: None
    round_op.draft_inputs = torch.zeros((batch, block), dtype=torch.int64, device=device)
    round_op.drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
    round_op.logits = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
    round_op.seed = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.offset = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.sampled = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.owner = SimpleNamespace(
        requests=state,
        session=None,
        logit_offset=1,
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        weights=SimpleNamespace(draft=SimpleNamespace()),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(batch, dtype=torch.int32, device=device),
            row_generations=torch.zeros(batch, dtype=torch.int64, device=device),
            live_rows=torch.zeros(1, dtype=torch.int32, device=device),
            query_lengths=torch.full((batch,), width, dtype=torch.int32, device=device),
        ),
    )
    round_op.prepare()
    assert len(bound) == width - 1
    for score_shape, score_stride, id_shape, id_stride in bound:
        assert score_shape == (batch, top_k)
        assert score_stride == (top_k, 1)
        assert id_shape == (batch, top_k)
        assert id_stride == (block * top_k, 1)
    kernel = draft_sampling._draft_shortlist_score_candidates
    assert {"candidate_stride", "score_stride", "id_stride"}.issubset(set(kernel.do_not_specialize))


def _valid_dflash2_dict():
    from hyperflare_recipes.recipes.qwen38.draft_config import EXPECTED

    return dict(
        model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
        dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
        use_sliding_window=True, is_causal=False, layer_types=["sliding_attention"] * 5,
    ) | copy.deepcopy(EXPECTED)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.__setitem__("is_causal", 0), "decoder arithmetic"),
    (lambda d: d.__setitem__("use_sliding_window", 1), "decoder arithmetic"),
    (lambda d: d.__setitem__("attention_bias", 0), "decoder arithmetic"),
    (lambda d: d.__setitem__("attention_dropout", False), "decoder arithmetic"),
    (lambda d: d.__setitem__("dflash_config", None), "dflash_config mapping"),
    (lambda d: d.__setitem__("max_position_embeddings", 0), "max_position_embeddings"),
    (lambda d: d.__setitem__("max_position_embeddings", True), "max_position_embeddings"),
    (lambda d: d.__setitem__("sliding_window", 4), "block_size must not exceed sliding_window"),
    (lambda d: d["dflash_config"].__setitem__("conv_kernel_size", 9), "conv_kernel_size must not exceed block_size"),
    (lambda d: d["dflash_config"].__setitem__("conv_kernel_size", 0), "positive conv_kernel_size"),
    (lambda d: d["dflash_config"].__setitem__("conv_kernel_size", 2.0), "positive conv_kernel_size"),
    (lambda d: d["dflash_config"].__setitem__("conv_group_size", 3), "conv_group_size must divide hidden_size"),
    (lambda d: d["dflash_config"].__setitem__("selector_rank", 0), "positive selector_rank"),
    (lambda d: d["dflash_config"].__setitem__("selector_top_k", 0), "positive selector_top_k"),
    (lambda d: d["dflash_config"].__setitem__("mask_token_id", True), "mask token"),
    (lambda d: d.__setitem__("output_multiplier", True), "output transform"),
    (lambda d: d.__setitem__("input_embedding_scale", 2.0), "input embedding scale"),
    (lambda d: d["dflash_config"].__setitem__("input_embedding_scale", 0.5), "input embedding scale"),
    (lambda d: d.__setitem__("input_embedding_scale", True), "input embedding scale"),
])
def test_dflash2_config_enforces_window_conv_context_and_scale_contracts(mutate, match):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = _valid_dflash2_dict()
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        DFlash2Config.from_dict(raw, target_hidden=2560, target_vocabulary=248320,
                                target_layers=48, expected={})


def test_dflash2_config_exposes_conv_and_validates_context():
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = _valid_dflash2_dict()
    config = DFlash2Config.from_dict(raw, target_hidden=2560, target_vocabulary=248320,
                                     target_layers=48, expected={})
    assert (config.conv_kernel_size, config.conv_group_size) == (2, 16)
    assert config.conv_channels == 2 * 2 * 2560 // 16
    assert config.max_position_embeddings == 262144
    config.validate_context(262144)
    with pytest.raises(ValueError, match="max_position_embeddings 262,144"):
        config.validate_context(262145)


def test_draft_convolution_geometry_follows_config():
    from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution

    config = SimpleNamespace(
        block_size=8,
        text=dict(
            hidden_size=256, intermediate_size=512, vocab_size=128,
            dflash_config=dict(conv_kernel_size=3, conv_group_size=32),
        ),
        attention=DraftAttentionGeometry(4, 2, 64, 64, 64, 10000., 64),
    )
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, 8, "cpu")
    templates = _draft_templates(config, shard, scratch, "cpu")
    expected_channels = 2 * 3 * 256 // 32
    assert expected_channels != 4 * 256 // 16
    assert templates.convolution["coefficients"].shape == (8, expected_channels)

    # Missing or non-positive dflash_config convolution keys fail fast without default substitution.
    for bad_text, match in (
        (dict(hidden_size=256, intermediate_size=512, vocab_size=128), "dflash_config mapping"),
        (dict(hidden_size=256, intermediate_size=512, vocab_size=128,
              dflash_config=dict(conv_group_size=32)), "positive conv_kernel_size"),
        (dict(hidden_size=256, intermediate_size=512, vocab_size=128,
              dflash_config=dict(conv_kernel_size=3)), "positive conv_group_size"),
    ):
        bad_cfg = SimpleNamespace(block_size=8, text=bad_text, attention=config.attention)
        with pytest.raises(ValueError, match=match):
            _draft_templates(bad_cfg, shard, scratch, "cpu")

    source = torch.zeros((8, 256), dtype=torch.bfloat16)
    weights = {
        "base": torch.zeros((2, 3, 256), dtype=torch.bfloat16),
        "projection": torch.zeros((expected_channels, 256), dtype=torch.bfloat16),
    }
    bad_buffers = {
        "coefficients": torch.zeros((8, expected_channels - 1), dtype=torch.bfloat16),
        "before": torch.zeros((8, 256), dtype=torch.bfloat16),
        "after": torch.zeros((8, 256), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="dynamic convolution buffer coefficients"):
        PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                   session=None, name="conv", buffers=bad_buffers)
    for key, shape in (
        ("coefficients", (8, expected_channels, 1)),
        ("before", (4, 256)),
        ("after", (8, 128)),
    ):
        buffers = {
            "coefficients": torch.zeros((8, expected_channels), dtype=torch.bfloat16),
            "before": torch.zeros((8, 256), dtype=torch.bfloat16),
            "after": torch.zeros((8, 256), dtype=torch.bfloat16),
        }
        buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=f"dynamic convolution buffer {key}"):
            PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                       session=None, name="conv", buffers=buffers)

    # Distributed convolution checks divisibility against the configured 48-channel width and local buffer shape.
    valid_buffers = {
        "coefficients": torch.zeros((8, expected_channels), dtype=torch.bfloat16),
        "before": torch.zeros((8, 256), dtype=torch.bfloat16),
        "after": torch.zeros((8, 256), dtype=torch.bfloat16),
    }
    for world_size in (5, 32):
        with pytest.raises(ValueError, match="divisible by tensor-parallel world size"):
            PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                       session=None, name="conv", buffers=dict(valid_buffers),
                                       runtime=SimpleNamespace(world_size=world_size))
    bad_local = dict(valid_buffers, local_coefficients=torch.zeros((8, expected_channels // 2 - 1), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dynamic convolution buffer local_coefficients"):
        PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                   session=None, name="conv", buffers=bad_local,
                                   runtime=SimpleNamespace(world_size=2))


def test_dflash2_preparation_rejects_block_exceeding_sliding_window():
    from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
    from ignition.components.sampling import DeviceRequestState

    draft = SimpleNamespace(
        block_size=8,
        text=dict(hidden_size=64, intermediate_size=128, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16)),
        attention=DraftAttentionGeometry(2, 1, 32, 32, 32, 10000., 4),
    )
    weights = SimpleNamespace(config=SimpleNamespace(draft=draft), shard=TensorParallelShard(0, 1))
    pool = SimpleNamespace(backing=torch.zeros((2, 16), dtype=torch.uint8))
    requests = DeviceRequestState.allocate("cpu", vocab_size=128, capacity=2)
    with pytest.raises(ValueError, match="exceed the draft sliding window"):
        DFlash2Preparation(weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                           page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                           workspace=None, verification_width=4, block_size=8)

    wide_conv = SimpleNamespace(
        block_size=4,
        text=dict(hidden_size=64, intermediate_size=128, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=3, conv_group_size=16)),
        attention=DraftAttentionGeometry(2, 1, 32, 32, 32, 10000., 64),
    )
    wide_weights = SimpleNamespace(config=SimpleNamespace(draft=wide_conv), shard=TensorParallelShard(0, 1))
    with pytest.raises(ValueError, match="cover the draft convolution kernel size"):
        DFlash2Preparation(wide_weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                           page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                           workspace=None, verification_width=2, block_size=2)
    # Verification-only width=1 builds no draft module and permits block_size=1.
    width_one = DFlash2Preparation(wide_weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                                   page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                                   workspace=None, verification_width=1, block_size=1)
    assert width_one.block_size == 1

    missing_conv = SimpleNamespace(
        block_size=4,
        text=dict(hidden_size=64, intermediate_size=128, vocab_size=128),
        attention=DraftAttentionGeometry(2, 1, 32, 32, 32, 10000., 64),
    )
    missing_weights = SimpleNamespace(config=SimpleNamespace(draft=missing_conv), shard=TensorParallelShard(0, 1))
    with pytest.raises(ValueError, match="dflash_config mapping"):
        DFlash2Preparation(missing_weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                           page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                           workspace=None, verification_width=2, block_size=4)


def test_candidate_selector_clamps_out_of_bounds_predecessor():
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector

    batch, block, top_k, vocab, rank_dim = 3, 2, 4, 16, 8
    gen = torch.Generator().manual_seed(73)
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    selector.projected = features
    unary = torch.randn((batch, block, top_k), generator=gen, dtype=torch.float32)
    ids = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]]] * batch, dtype=torch.int64)
    predecessor = torch.tensor([-1, 5, vocab], dtype=torch.int64)

    scored = selector.score_shortlist(predecessor, 1, features, unary, ids)
    assert torch.all(scored[0] == -torch.inf)
    assert torch.all(scored[2] == -torch.inf)
    coded = selector.weights["predecessor"][5] * features[1, 1]
    expected_mid = unary[1, 1] + torch.matmul(selector.weights["successor"][ids[1, 1]], coded).float()
    assert torch.equal(scored[1], expected_mid)

    logits = torch.zeros((batch, vocab), dtype=torch.float32)
    selector._correct(logits, predecessor, 1, unary[:, 1], ids[:, 1])
    assert torch.all(logits[0] == -torch.inf)
    assert torch.all(logits[2] == -torch.inf)
    assert torch.equal(logits[1, ids[1, 1]], expected_mid)

    functional = selector._functional_correct(
        torch.zeros((batch, vocab), dtype=torch.float32), predecessor, 1, features[:, 1], unary[:, 1], ids[:, 1]
    )
    assert torch.equal(functional, logits)

    # Valid boundary tokens (0 and vocab - 1) must not be clobbered by colliding out-of-range IDs.
    mixed_ids = torch.tensor([
        [0, -1, vocab - 1, vocab],       # valid 0 followed by -1, valid vocab-1 followed by vocab
        [-1, 5, vocab, 7],               # no valid token 0; invalid entries must leave column 0 at -inf
        [vocab, 0, -2, 3],               # invalid before valid 0, then another invalid
    ], dtype=torch.int64)
    valid_pred = torch.tensor([2, 4, 6], dtype=torch.int64)
    mixed_unary = torch.tensor([
        [1.25, 9.0, -0.75, 8.0],
        [7.0, 2.5, 6.0, -1.5],
        [5.0, 0.5, 4.0, 1.0],
    ], dtype=torch.float32)
    mixed_logits = torch.zeros((batch, vocab), dtype=torch.float32)
    selector._correct(mixed_logits, valid_pred, 1, mixed_unary, mixed_ids)
    mixed_func = selector._functional_correct(
        torch.zeros((batch, vocab), dtype=torch.float32), valid_pred, 1, features[:, 1], mixed_unary, mixed_ids
    )
    assert torch.equal(mixed_logits, mixed_func)
    for row in range(batch):
        row_coded = selector.weights["predecessor"][valid_pred[row]] * features[row, 1]
        expected_row = torch.full((vocab,), -torch.inf, dtype=torch.float32)
        for col in range(top_k):
            tok = int(mixed_ids[row, col])
            if 0 <= tok < vocab:
                expected_row[tok] = mixed_unary[row, col] + torch.dot(
                    selector.weights["successor"][tok], row_coded
                ).float()
        assert torch.equal(mixed_logits[row], expected_row)


def test_prepared_draft_logit_slice_signature_and_validation(monkeypatch):
    """PreparedDraft exposes logit_slice while legacy Kimi and Muse Spark wrappers omit it."""
    from functools import partial
    from hyperflare_recipes.components import dflash2
    from hyperflare_recipes.components.parallel_draft import _draft_accepts_param
    from hyperflare_recipes.recipes.kimi31.dflash import PreparedDraft as KimiDFlashDraft
    from hyperflare_recipes.recipes.muse_spark.dflash import PreparedDraft as MuseDFlashDraft

    assert _draft_accepts_param(partial(dflash2.PreparedDraft, shortlist_only=True), "logit_slice") is True
    assert _draft_accepts_param(partial(KimiDFlashDraft, shortlist_only=False), "logit_slice") is False
    assert _draft_accepts_param(partial(MuseDFlashDraft), "logit_slice") is False

    batch, block, hidden, vocab = 2, 8, 64, 128
    config = SimpleNamespace(
        block_size=block,
        text=dict(hidden_size=hidden, intermediate_size=128, vocab_size=vocab, rms_norm_eps=1e-6,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=16)),
        attention=DraftAttentionGeometry(4, 2, 32, 32, 32, 10000., 64),
    )
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, batch * block, "cpu")
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=config),
        shard=shard,
        draft=SimpleNamespace(
            layers=(),
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            selector={
                "projection": torch.zeros((16, hidden), dtype=torch.bfloat16),
                "predecessor": torch.zeros((vocab, 16), dtype=torch.bfloat16),
                "successor": torch.zeros((vocab, 16), dtype=torch.bfloat16),
            },
        ),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(batch, dtype=torch.int64),
        token_ids=torch.zeros(batch * block, dtype=torch.int64),
        live_counts=torch.tensor([batch * block, batch], dtype=torch.int32),
        sample_indices=torch.arange(batch * block, dtype=torch.int64),
    )
    for bad_slice in ((0, 0), (-1, 2), (1, block + 1), (4, 4), (5, 2), (True, 3), (1, False), (1.0, 3), [1, 3], (1,)):
        with pytest.raises(ValueError, match="logit_slice"):
            dflash2.PreparedDraft(
                weights, scratch, metadata, pool=None,
                runtime=None, vocabulary_runtime=None, embedding_runtime=None,
                coordinator=None, session=None, name="bad", workspace=None,
                embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
                head=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
                output_multiplier=1.0, final_logit_softcapping=None,
                shortlist_only=True, logit_slice=bad_slice,
            )

    short_indices = SimpleNamespace(**{**vars(metadata), "sample_indices": torch.arange(batch * block - 1)})
    with pytest.raises(ValueError, match="sample indices"):
        dflash2.PreparedDraft(
            weights, scratch, short_indices, pool=None,
            runtime=None, vocabulary_runtime=None, embedding_runtime=None,
            coordinator=None, session=None, name="bad.indices", workspace=None,
            embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
            head=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
            output_multiplier=1.0, final_logit_softcapping=None,
            shortlist_only=True, logit_slice=(1, 6),
        )


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("shortlist_only", [True, False])
@pytest.mark.parametrize("batch,width", [(1, 2), (1, 6), (1, 8), (3, 6), (4, 8)])
def test_prepared_draft_init_sizes_head_shortlist_and_selector_to_logit_slice(
    monkeypatch, world, shortlist_only, batch, width
):
    """Pre-sliced PreparedDraft declares head, shortlist gather, and selector for batch*(width-1) rows."""
    from hyperflare_recipes.components import dflash2

    block, hidden, vocab, top_k, rank_dim = 8, 64, 128, 16, 32
    config = SimpleNamespace(
        block_size=block,
        text=dict(hidden_size=hidden, intermediate_size=128, vocab_size=vocab, rms_norm_eps=1e-6,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=top_k)),
        attention=DraftAttentionGeometry(4, 2, 32, 32, 32, 10000., 64),
    )
    shard = TensorParallelShard(0, world)
    scratch = DraftScratch.allocate(config, shard, batch * block, "cpu")
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=config),
        shard=shard,
        draft=SimpleNamespace(
            layers=(),
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            selector={
                "projection": torch.zeros((rank_dim, hidden), dtype=torch.bfloat16),
                "predecessor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16),
                "successor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16),
            },
        ),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(batch, dtype=torch.int64),
        token_ids=torch.zeros(batch * block, dtype=torch.int64),
        live_counts=torch.tensor([batch * block, batch], dtype=torch.int32),
        sample_indices=torch.arange(batch * block, dtype=torch.int64),
    )

    recorded = {}

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeVocabProj:
        def __init__(self, source, weight, local_output, output, **kwargs):
            recorded["head"] = (tuple(source.shape), tuple(local_output.shape), tuple(output.shape))

        def functional(self, **kwargs):
            return self

    class FakeAllGather:
        def __init__(self, send, gathered, **kwargs):
            recorded["shortlist_gather"] = (tuple(send.shape), tuple(gathered.shape))

        def functional(self, **kwargs):
            return self

    class FakeSelector:
        def __init__(self, hidden_in, weights_in, *, top_k, **kwargs):
            recorded["selector"] = tuple(hidden_in.shape)
            self.top_k = top_k

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dflash2, "PreparedShardedEmbedding", FakeEmbedding)
    monkeypatch.setattr(dflash2, "PreparedVocabularyProjection", FakeVocabProj)
    monkeypatch.setattr(dflash2, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(dflash2, "PreparedCandidateSelector", FakeSelector)

    active = width - 1
    expected_rows = batch * active
    draft = dflash2.PreparedDraft(
        weights, scratch, metadata, pool=None,
        runtime=None, vocabulary_runtime=None, embedding_runtime=None,
        coordinator=None, session=None, name="sliced", workspace=None,
        embedding=torch.zeros((vocab, hidden // world), dtype=torch.bfloat16),
        head=torch.zeros((scratch.local_vocabulary_size, hidden), dtype=torch.bfloat16),
        output_multiplier=1.0, final_logit_softcapping=None,
        shortlist_only=shortlist_only,
        shortlist_runtime=object() if (shortlist_only and world > 1) else None,
        logit_slice=(1, width),
    )
    assert draft.logit_slice == (1, width)
    assert draft.logit_pre_sliced is True
    assert draft.selector_pre_sliced is True
    assert draft.logit_shape == (expected_rows, vocab)
    assert draft.local_logit_shape == (expected_rows, scratch.local_vocabulary_size)
    assert recorded["head"][0] == (expected_rows, hidden)
    assert recorded["head"][1] == (expected_rows, scratch.local_vocabulary_size)
    assert recorded["selector"] == (batch, active, hidden)
    if shortlist_only and world > 1:
        assert recorded["shortlist_gather"][0][0] == expected_rows
        assert recorded["shortlist_gather"][1][0] == expected_rows

    # Unspecified logit_slice preserves full-block shapes for legacy callers.
    recorded.clear()
    unsliced = dflash2.PreparedDraft(
        weights, scratch, metadata, pool=None,
        runtime=None, vocabulary_runtime=None, embedding_runtime=None,
        coordinator=None, session=None, name="unsliced", workspace=None,
        embedding=torch.zeros((vocab, hidden // world), dtype=torch.bfloat16),
        head=torch.zeros((scratch.local_vocabulary_size, hidden), dtype=torch.bfloat16),
        output_multiplier=1.0, final_logit_softcapping=None,
        shortlist_only=shortlist_only,
        shortlist_runtime=object() if (shortlist_only and world > 1) else None,
    )
    assert unsliced.logit_slice is None
    assert unsliced.logit_pre_sliced is False
    assert unsliced.selector_pre_sliced is False
    assert unsliced.logit_shape == (batch * block, vocab)
    assert recorded["head"][0] == (batch * block, hidden)
    assert recorded["selector"] == (batch, block, hidden)


@pytest.mark.parametrize("width", [2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("shortlist_only", [True, False])
@pytest.mark.parametrize("active_mask", [(True,), (True, False, True), (False, True, False), (False, False)])
def test_prepared_draft_sliced_forward_matches_unsliced_with_inactive_rows(width, shortlist_only, active_mask):
    """Pre-sliced forward matches unsliced [1:width] outputs exactly, including inactive-row sample indirection."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.dflash2 import PreparedDraft, _norm
    from hyperflare_recipes.components.paged_batch import Metadata

    batch, block, hidden, vocab, top_k, rank_dim = len(active_mask), 8, 32, 96, 16, 12
    gen = torch.Generator().manual_seed(700 + width * 17 + batch * 3 + int(shortlist_only))
    embed_table = torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16)
    norm_weight = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16)
    head_weight = torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16)
    sel_proj = torch.randn((rank_dim, hidden), generator=gen, dtype=torch.bfloat16)
    sel_pred = torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16)
    sel_succ = torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16)

    draft_inputs = torch.randint(0, vocab, (batch, block), generator=gen, dtype=torch.int64)
    lengths = torch.tensor([block if live else 0 for live in active_mask], dtype=torch.int32)
    starts = torch.arange(10, 10 + batch, dtype=torch.int64)
    state_rows = torch.arange(1, batch + 1, dtype=torch.int64)
    pages = torch.zeros((batch, 1), dtype=torch.int32)
    live_rows = torch.tensor([sum(active_mask)], dtype=torch.int32)
    metadata = Metadata.pack(
        starts, lengths, state_rows, pages, draft_inputs, live_rows,
        token_capacity=batch * block, sample_count=batch * block,
    )

    def make_draft(logit_slice):
        calls = {}
        draft = object.__new__(PreparedDraft)
        draft.layers = ()
        draft.block_size = block
        draft.hidden_size = hidden
        draft.vocabulary_size = vocab
        draft.top_k = top_k
        draft.world_size = 1
        draft.shortlist_output = shortlist_only
        draft.shortlist_gather = None
        draft.shortlist_cols = 0
        draft.vocab_offset = torch.tensor(0, dtype=torch.int32)
        draft.multiplier = 1.0
        draft.softcap = None
        draft.logit_slice = logit_slice
        draft.logit_pre_sliced = logit_slice is not None
        draft.selector_pre_sliced = logit_slice is not None
        # Add position-dependent variation so wrong sample_indices indirection cannot match by chance.
        pos_bias = torch.randn((batch * block, hidden), generator=torch.Generator().manual_seed(91), dtype=torch.bfloat16)
        draft.embedding = lambda *, token_ids, num_rows: embed_table[token_ids] + pos_bias
        rms = _norm(norm_weight, 1e-6)

        def timed_norm(x):
            calls["norm_rows"] = x.shape[0]
            return rms(x)

        def timed_head(x):
            calls["head_rows"] = x.shape[0]
            return torch.nn.functional.linear(x, head_weight)

        selector = object.__new__(PreparedCandidateSelector)
        selector.functional_mode = True
        selector.top_k = top_k
        selector.weights = {"projection": sel_proj, "predecessor": sel_pred, "successor": sel_succ}

        def timed_sel_proj(x):
            calls["selector_rows"] = x.shape[0]
            return torch.nn.functional.linear(x, sel_proj)

        selector.projection = timed_sel_proj
        draft.norm = timed_norm
        draft.head = timed_head
        draft.selector = selector
        return draft, calls

    full_draft, full_calls = make_draft(None)
    sliced_draft, sliced_calls = make_draft((1, width))

    full_hidden, full_out, full_feat = full_draft.forward(metadata)
    sliced_hidden, sliced_out, sliced_feat = sliced_draft.forward(metadata)

    active = width - 1
    assert full_calls == {"norm_rows": batch * block, "head_rows": batch * block, "selector_rows": batch * block}
    assert sliced_calls == {"norm_rows": batch * active, "head_rows": batch * active, "selector_rows": batch * active}
    assert torch.equal(sliced_hidden, full_hidden.view(batch, block, hidden)[:, 1:width].reshape(-1, hidden))
    assert torch.equal(sliced_feat, full_feat[:, 1:width])
    if shortlist_only:
        full_u, full_ids = full_out
        sliced_u, sliced_ids = sliced_out
        assert sliced_u.shape == (batch, active, top_k)
        assert sliced_ids.shape == (batch, active, top_k)
        # Compare top-k sets sorted by descending unary value and ascending ID.
        for b_idx in range(batch):
            for step in range(active):
                fu, fi = full_u[b_idx, step + 1], full_ids[b_idx, step + 1]
                su, si = sliced_u[b_idx, step], sliced_ids[b_idx, step]
                assert torch.equal(su.sort(descending=True).values, fu.sort(descending=True).values)
                assert sorted(zip(su.tolist(), si.tolist())) == sorted(zip(fu.tolist(), fi.tolist()))
    else:
        assert torch.equal(sliced_out, full_out.view(batch, block, vocab)[:, 1:width].reshape(-1, vocab))


@pytest.mark.parametrize("width", [2, 6, 8])
@pytest.mark.parametrize("shortlist_only", [True, False])
@pytest.mark.parametrize("active_mask", [(True, False, True), (False, True, False)])
def test_parallel_draft_round_pre_sliced_shortlist_parity_and_strides(monkeypatch, width, shortlist_only, active_mask):
    """PreparedParallelDraftRound binds compact shortlist strides and produces identical proposals when pre-sliced."""
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.dflash2 import PreparedDraft, _norm
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from ignition.components.sampling import DeviceRequestState

    batch, block, hidden, vocab, top_k, rank_dim = len(active_mask), 8, 32, 96, 16, 12
    gen = torch.Generator().manual_seed(1100 + width * 19 + int(shortlist_only))
    embed_table = torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16)
    pos_bias = torch.randn((batch * block, hidden), generator=gen, dtype=torch.bfloat16)
    norm_weight = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16)
    head_weight = torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16)
    sel_proj = torch.randn((rank_dim, hidden), generator=gen, dtype=torch.bfloat16)
    sel_pred = torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16)
    sel_succ = torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16)

    def run_round(use_slice):
        bound_strides = []
        step_trace = []

        class FakeSampler:
            def __init__(self, *args, prefix_offset=0, **kwargs):
                self.prefix_offset = prefix_offset
                self.has_shortlist_scores = False
                self.has_source_logits = False
                self.layout = {"probabilities": ((batch, 1, vocab), torch.float32), "valid": ((batch, 1), torch.bool)}

            def bind_shortlist_scores(self, scores, ids):
                self.has_shortlist_scores = True
                bound_strides.append((tuple(scores.shape), tuple(scores.stride()), tuple(ids.shape), tuple(ids.stride())))

            def prepare(self):
                pass

            def functional(self, **kwargs):
                return self

            def run(self, scratch, proposal_logits, *, shortlist_ids=None, shortlist_scores=None,
                    sampled=None, **kwargs):
                step_trace.append((self.prefix_offset, shortlist_scores.clone(), shortlist_ids.clone()))
                best = shortlist_scores.argmax(dim=-1, keepdim=True)
                sampled.copy_(shortlist_ids.gather(1, best).squeeze(1))
                scratch["valid"].fill_(True)
                scratch["probabilities"].zero_()
                scratch["probabilities"][:, 0].scatter_(1, sampled[:, None], 1.0)
                return scratch["probabilities"]

        monkeypatch.setattr(parallel_draft, "PreparedDraftDistribution", FakeSampler)
        monkeypatch.setattr(parallel_draft, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            parallel_draft,
            "prepare_batch",
            lambda *args, **kwargs: SimpleNamespace(
                validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
                validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
                functional=lambda: None,
                validate=lambda: (torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
                                  torch.tensor(active_mask, dtype=torch.bool)),
                begin=lambda values, present=None: SimpleNamespace(
                    lengths=torch.tensor([1 if live else 0 for live in active_mask], dtype=torch.int32)
                ),
            ),
        )
        class FakeAllReduce:
            def __init__(self, *args, **kwargs):
                pass

            def functional(self, **kwargs):
                return self

            def __call__(self, x):
                return x

        monkeypatch.setattr(parallel_draft, "PreparedAllReduce", FakeAllReduce)

        requests = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=batch)
        for row in range(batch):
            requests.consumed_tokens[row] = 5 + row
            requests.pending_token[row] = 3 + row * 7
            requests.generation[row] = 1
            requests.seed[row] = 42 + row

        inputs = SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            row_generations=torch.ones(batch, dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
            query_lengths=torch.full((batch,), width, dtype=torch.int32),
            request_state_rows=torch.arange(1, batch + 1, dtype=torch.int64)[:, None],
            page_tables=torch.zeros((batch, 1), dtype=torch.int32),
        )

        def build_draft(*args, logit_slice=None, **kwargs):
            draft = object.__new__(PreparedDraft)
            draft.layers = ()
            draft.block_size = block
            draft.hidden_size = hidden
            draft.vocabulary_size = vocab
            draft.top_k = top_k
            draft.world_size = 1
            draft.shortlist_output = shortlist_only
            draft.shortlist_gather = None
            draft.shortlist_cols = 0
            draft.vocab_offset = torch.tensor(0, dtype=torch.int32)
            draft.multiplier = 1.0
            draft.softcap = None
            draft.logit_slice = logit_slice
            draft.logit_pre_sliced = logit_slice is not None
            draft.selector_pre_sliced = logit_slice is not None
            positions = block if logit_slice is None else logit_slice[1] - logit_slice[0]
            draft.logit_shape = (batch * positions, vocab)
            draft.logit_dtype = torch.float32
            draft.local_logit_shape = (batch * positions, vocab)
            draft.local_logit_dtype = torch.bfloat16
            draft.embedding = lambda *, token_ids, num_rows: embed_table[token_ids] + pos_bias
            draft.norm = _norm(norm_weight, 1e-6)
            draft.head = lambda x: torch.nn.functional.linear(x, head_weight)
            selector = object.__new__(PreparedCandidateSelector)
            selector.functional_mode = True
            selector.top_k = top_k
            selector.weights = {"projection": sel_proj, "predecessor": sel_pred, "successor": sel_succ}
            selector.projection = lambda x: torch.nn.functional.linear(x, sel_proj)
            draft.selector = selector
            return draft

        if use_slice:
            draft_factory = build_draft
        else:
            def draft_factory(*args, **kwargs):
                return build_draft(*args, logit_slice=None, **kwargs)

        owner = SimpleNamespace(
            requests=requests,
            inputs=inputs,
            pool=SimpleNamespace(backing=torch.empty(0)),
            weights=SimpleNamespace(
                shard=TensorParallelShard(0, 1),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=vocab - 1)),
                draft=SimpleNamespace(),
            ),
            collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
            session=None,
            workspace=None,
            page_tokens=64,
            block_size=block,
            logit_offset=1,
            markov_runtime=None,
            draft_scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t)),
            generation=torch.ones(batch, dtype=torch.int64),
            offset=torch.zeros(batch, dtype=torch.int64),
            forwards=SimpleNamespace(decoder=None, context=None, draft=draft_factory, markov=None),
        )
        round_op = PreparedParallelDraftRound(owner, batch, width, "test.slice", proposal_only=True)
        round_op.prepare()
        probs = torch.empty((batch, width - 1, vocab), dtype=torch.float32)
        proposal = round_op.propose(probabilities=probs)
        return bound_strides, step_trace, proposal.drafts, proposal.valid, probs

    full_strides, full_trace, full_drafts, full_valid, full_probs = run_round(False)
    sliced_strides, sliced_trace, sliced_drafts, sliced_valid, sliced_probs = run_round(True)

    assert len(full_strides) == len(sliced_strides) == width - 1
    for _, _, _, id_stride in full_strides:
        assert id_stride == (block * top_k, 1)
    for _, _, _, id_stride in sliced_strides:
        assert id_stride == ((width - 1) * top_k, 1)

    assert torch.equal(sliced_drafts, full_drafts)
    assert torch.equal(sliced_valid, full_valid)
    assert torch.equal(sliced_probs, full_probs)
    for (f_idx, f_scores, f_ids), (s_idx, s_scores, s_ids) in zip(full_trace, sliced_trace, strict=True):
        assert f_idx == s_idx
        for b_idx in range(batch):
            assert sorted(zip(s_scores[b_idx].tolist(), s_ids[b_idx].tolist())) == sorted(
                zip(f_scores[b_idx].tolist(), f_ids[b_idx].tolist())
            )


def test_distributed_shortlist_pre_sliced_aot_guards_match_across_tp_ranks():
    """Pre-sliced distributed shortlist with odd active rows shares AOT guards across TP ranks."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, width, top_k, vocab, local_vocab, world = 1, 8, 6, 16, 256, 128, 2
    active = width - 1  # Odd row count M = 5
    gen = torch.Generator().manual_seed(1409)
    full_bf16 = torch.randn((batch * active, vocab), generator=gen).bfloat16()
    shards = full_bf16.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.logit_slice = (1, width)
        draft.logit_pre_sliced = True
        draft.selector_pre_sliced = True
        draft.multiplier, draft.softcap = 1.0, None
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        captured = []
        draft = make_draft(rank, lambda pkt, c=captured: (c.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1])
        draft._shortlist_from_local_logits(shards[rank])
        packets.append(captured[0])
    gathered_packet = torch.cat(packets, dim=-1)

    def build(rank):
        draft = make_draft(rank, _FixedGather(gathered_packet))
        out_u = torch.empty((batch, active, top_k), dtype=torch.float32)
        out_i = torch.empty((batch, active, top_k), dtype=torch.int64)
        return _ShortlistForward(draft, shards[rank].contiguous(), out_u, out_i), (out_u, out_i)

    f0, (u0, i0) = build(0)
    f1, (u1, i1) = build(1)
    compiled = torch.compile(
        _execute_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((f0,), {}))
    assert compiled.guard_check(f0)
    assert compiled.guard_check(f1)
    compiled(f0)
    compiled(f1)
    assert torch.equal(u0, u1) and torch.equal(i0, i1)
    assert u0.shape == (batch, active, top_k) and i0.shape == (batch, active, top_k)


def test_parallel_draft_rejects_selector_pre_sliced_without_logit_pre_sliced(monkeypatch):
    """PreparedParallelDraftRound rejects selector_pre_sliced=True when logit_pre_sliced is False."""
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from ignition.components.sampling import DeviceRequestState

    batch, width, block, vocab = 2, 4, 8, 64
    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: SimpleNamespace(
            validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce", lambda *args, **kwargs: SimpleNamespace())

    def bad_draft(*args, logit_slice=None, **kwargs):
        return SimpleNamespace(
            logit_pre_sliced=False,
            selector_pre_sliced=True,
            selector=SimpleNamespace(prepare_shortlists=lambda *a, **kw: None, top_k=16),
            shortlist_output=False,
            release_outputs=lambda: None,
        )

    owner = SimpleNamespace(
        requests=DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=batch),
        inputs=SimpleNamespace(page_tables=torch.zeros((batch, 1), dtype=torch.int32)),
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(
            shard=TensorParallelShard(0, 1),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=vocab - 1)),
            draft=SimpleNamespace(),
        ),
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        session=None,
        workspace=None,
        page_tokens=64,
        block_size=block,
        logit_offset=1,
        markov_runtime=None,
        draft_scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t)),
        forwards=SimpleNamespace(decoder=None, context=None, draft=bad_draft, markov=None),
    )
    with pytest.raises(ValueError, match="pre-sliced selector features require pre-sliced draft logits"):
        PreparedParallelDraftRound(owner, batch, width, "bad.selector.flag", proposal_only=True)


def test_selector_after_correction_softcap_and_valid_vocab_mask():
    """Post-correction softcap applies after selector addition while preserving -inf for masked/OOB IDs."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector

    batch, block, top_k, vocab, valid_vocab, rank_dim = 2, 2, 4, 32, 28, 8
    gen = torch.Generator().manual_seed(77)
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.post_softcap = 30.0
    selector.valid_vocabulary = valid_vocab
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    predecessor = torch.tensor([1, 2], dtype=torch.int64)
    unary = torch.tensor([[[10.0, -5.0, -torch.inf, 2.0]] * block, [[40.0, 1.0, 0.0, 5.0]] * block], dtype=torch.float32)
    ids = torch.tensor([[[3, 4, 5, 29]] * block, [[6, 7, -1, 27]] * block], dtype=torch.int64)
    got = selector.score_shortlist(predecessor, 1, features, unary, ids)
    # Index 2 of row 0 has unary=-inf (must stay -inf, NOT -30.0); index 3 of row 0 has id=29 >= valid_vocab (must be -inf).
    assert got[0, 2] == -torch.inf
    assert got[0, 3] == -torch.inf
    assert got[1, 2] == -torch.inf
    coded = selector.weights["predecessor"][predecessor] * features[:, 1]
    for b_idx, k_idx in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 3)):
        tok = int(ids[b_idx, 1, k_idx])
        raw = unary[b_idx, 1, k_idx] + torch.dot(selector.weights["successor"][tok], coded[b_idx]).float()
        expected = 30.0 * torch.tanh(raw / 30.0)
        assert torch.allclose(got[b_idx, k_idx], expected, atol=1e-6)


def test_selector_correct_and_functional_correct_mask_valid_vocabulary():
    """_correct and _functional_correct mask padded vocabulary IDs >= valid_vocabulary to -inf."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector

    batch, block, top_k, vocab, valid_vocab, rank_dim = 2, 2, 4, 32, 28, 8
    gen = torch.Generator().manual_seed(91)
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.post_softcap = 30.0
    selector.valid_vocabulary = valid_vocab
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    selector.projected = features
    predecessor = torch.tensor([1, 2], dtype=torch.int64)
    unary = torch.tensor([[10.0, -5.0, -torch.inf, 2.0], [40.0, 1.0, 0.0, 5.0]], dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 29], [6, 7, 30, 27]], dtype=torch.int64)

    inplace_logits = torch.zeros((batch, vocab), dtype=torch.float32)
    selector._correct(inplace_logits, predecessor, 1, unary, ids)
    functional_logits = selector._functional_correct(
        torch.zeros((batch, vocab), dtype=torch.float32), predecessor, 1, features[:, 1], unary, ids
    )
    assert torch.equal(inplace_logits, functional_logits)
    assert torch.all(inplace_logits[:, valid_vocab:] == -torch.inf)
    assert inplace_logits[0, 5] == -torch.inf
    coded = selector.weights["predecessor"][predecessor] * features[:, 1]
    for b_idx, k_idx in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 3)):
        tok = int(ids[b_idx, k_idx])
        raw = unary[b_idx, k_idx] + torch.dot(selector.weights["successor"][tok], coded[b_idx]).float()
        expected = 30.0 * torch.tanh(raw / 30.0)
        assert torch.allclose(inplace_logits[b_idx, tok], expected, atol=1e-6)


def test_prepared_draft_logit_shape_agrees_with_valid_vocabulary_when_not_shortlist_only(monkeypatch):
    """PreparedDraft aligns logit_shape, vocabulary_size, and forward() output width when valid_vocabulary < vocab_size."""
    from hyperflare_recipes.components import dflash2
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.components.parallel import TensorParallelShard

    vocab, valid_vocab, hidden, block, tokens, top_k = 128, 100, 64, 4, 8, 4
    cfg = DFlash2Config({
        "hidden_size": hidden,
        "intermediate_size": 128,
        "num_hidden_layers": 0,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "sliding_window": 16,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "dflash_config": {
            "block_size": block,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_top_k": top_k,
            "mask_token_id": 0,
            "target_layer_ids": [0],
        },
    })
    shard = TensorParallelShard(0, 1)
    scratch = dflash2.DraftScratch.allocate(cfg, shard, tokens, block_size=block)
    assert scratch.logit_shape == (tokens, vocab)

    class _FakeEmbedding:
        def __init__(self, table, *args, **kwargs):
            self.table = table

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return self.table[token_ids]

    class _FakeHead:
        def __init__(self, hidden_t, head, *args, **kwargs):
            self.head = head

        def functional(self, **kwargs):
            return self

        def __call__(self, hidden_t):
            return torch.nn.functional.linear(hidden_t, self.head)

    class _FakeSelector:
        def __init__(self, hidden_t, weights, *, top_k, session, name, post_softcap=None, valid_vocabulary=None):
            self.top_k = top_k
            self.post_softcap = post_softcap
            self.valid_vocabulary = valid_vocabulary

        def functional(self, **kwargs):
            return self

        def prepare_features(self, hidden_t):
            return hidden_t

    monkeypatch.setattr(dflash2, "PreparedShardedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(dflash2, "PreparedVocabularyProjection", _FakeHead)
    monkeypatch.setattr(dflash2, "PreparedCandidateSelector", _FakeSelector)

    embedding = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    head = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=cfg),
        shard=shard,
        draft=SimpleNamespace(
            layers=(),
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            selector={},
        ),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(tokens // block, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
    )
    draft = dflash2.PreparedDraft(
        weights, scratch, metadata, None,
        runtime=None, vocabulary_runtime=None, embedding_runtime=None,
        coordinator=None, session=None, name="test", workspace=None,
        embedding=embedding, head=head, output_multiplier=1.0,
        final_logit_softcapping=30.0, shortlist_only=False,
        selector_softcap_mode="after_correction", valid_vocabulary=valid_vocab,
    )
    assert draft.vocabulary_size == valid_vocab
    assert draft.logit_shape == (tokens, valid_vocab)
    assert draft.selector.valid_vocabulary == valid_vocab
    _, logits, _ = draft.forward(metadata)
    assert tuple(logits.shape) == draft.logit_shape == (tokens, valid_vocab)


def test_dflash2_config_final_norm_tap_and_selector_softcap_validation():
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    expected = {
        "hidden_size": 2304,
        "intermediate_size": 6912,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 201024,
        "num_target_layers": 48,
        "rms_norm_eps": 1e-6,
        "sliding_window": 2048,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "mask_token_id": 200056,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    raw = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 5,
        **expected,
        "dflash_config": dict(expected["dflash_config"]),
    }
    cfg = DFlash2Config.from_dict(
        raw, target_hidden=2304, target_vocabulary=201024, target_layers=48,
        expected=expected, allow_final_norm_tap=True,
    )
    assert cfg.is_causal is False
    assert cfg.final_logit_softcapping == 30.0
    assert cfg.selector_softcap_mode == "after_correction"
    assert cfg.target_layers == (5, 23, 41, 48)

    with pytest.raises(ValueError, match="distinct ordered decoder indices"):
        DFlash2Config.from_dict(
            raw, target_hidden=2304, target_vocabulary=201024, target_layers=48,
            expected=expected, allow_final_norm_tap=False,
        )

    bad_taps = {**raw, "dflash_config": {**raw["dflash_config"], "target_layer_ids": [5, 23, 41, 47]}}
    bad_expected = {**expected, "dflash_config": {**expected["dflash_config"], "target_layer_ids": [5, 23, 41, 47]}}
    with pytest.raises(ValueError, match="distinct ordered decoder indices"):
        DFlash2Config.from_dict(
            bad_taps, target_hidden=2304, target_vocabulary=201024, target_layers=48,
            expected=bad_expected, allow_final_norm_tap=True,
        )

    bad_mode = {**raw, "dflash_config": {**raw["dflash_config"], "selector_softcap_mode": "invalid"}}
    bad_mode_expected = {**expected, "dflash_config": {**expected["dflash_config"], "selector_softcap_mode": "invalid"}}
    with pytest.raises(ValueError, match="selector softcap mode"):
        DFlash2Config.from_dict(
            bad_mode, target_hidden=2304, target_vocabulary=201024, target_layers=48,
            expected=bad_mode_expected, allow_final_norm_tap=True,
        )


def test_fused_selector_walk_guards_post_softcap_and_invalid_valid_vocabulary(monkeypatch):
    """Fused selector walk declines post_softcap and non-positive/boolean valid_vocabulary while accepting narrowed positive valid_vocabulary."""
    from hyperflare_recipes.components import draft_sampling

    succ_vocab, rank_dim = 64, 16
    weights = {
        "projection": torch.zeros((rank_dim, 32), dtype=torch.bfloat16),
        "predecessor": torch.zeros((succ_vocab, rank_dim), dtype=torch.bfloat16),
        "successor": torch.zeros((succ_vocab, rank_dim), dtype=torch.bfloat16),
    }
    monkeypatch.setattr(draft_sampling, "_selector_and_requests_ok", lambda w, r: (torch.device("cpu"), rank_dim))

    selector = SimpleNamespace(top_k=16, weights=weights, post_softcap=None, valid_vocabulary=succ_vocab)
    assert draft_sampling.can_prepare_fused_selector_walk(selector, 2, 4, None) is True
    assert draft_sampling.can_prepare_fused_selector_walk(
        SimpleNamespace(top_k=16, weights=weights, post_softcap=30.0, valid_vocabulary=succ_vocab), 2, 4, None
    ) is False
    assert draft_sampling.can_prepare_fused_selector_walk(
        SimpleNamespace(top_k=16, weights=weights, post_softcap=None, valid_vocabulary=succ_vocab - 1), 2, 4, None
    ) is True
    for bad_vocab in (0, -1, True):
        assert draft_sampling.can_prepare_fused_selector_walk(
            SimpleNamespace(top_k=16, weights=weights, post_softcap=None, valid_vocabulary=bad_vocab), 2, 4, None
        ) is False

    requests = SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64))
    batch, depth, support = 2, 4, 16
    block_state = {
        key: torch.zeros(shape, dtype=dtype)
        for key, (shape, dtype) in draft_sampling.PreparedDraftBlockBroadcast.broadcast_layout(
            batch, depth, support_width=draft_sampling.DRAFT_CANDIDATES, compact=False,
        ).items()
    }
    walk_args = (
        weights,
        torch.zeros((batch, depth, rank_dim), dtype=torch.bfloat16),
        torch.zeros((batch, depth, support), dtype=torch.float32),
        torch.zeros((batch, depth, support), dtype=torch.int64),
        torch.zeros((batch,), dtype=torch.int64),
        requests,
        torch.zeros((batch,), dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.tensor([batch], dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch,), dtype=torch.int64),
        block_state,
    )
    assert draft_sampling.can_fused_selector_draft_walk(
        *walk_args, post_softcap=None, valid_vocabulary=succ_vocab
    ) is True
    assert draft_sampling.can_fused_selector_draft_walk(
        *walk_args, post_softcap=30.0, valid_vocabulary=succ_vocab
    ) is False
    assert draft_sampling.can_fused_selector_draft_walk(
        *walk_args, post_softcap=None, valid_vocabulary=succ_vocab - 1
    ) is True
    for bad_vocab in (0, -1, True):
        assert draft_sampling.can_fused_selector_draft_walk(
            *walk_args, post_softcap=None, valid_vocabulary=bad_vocab
        ) is False



def test_resolve_draft_snapshot_keeps_readable_local_directory(tmp_path, monkeypatch):
    from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    def fail_download(*args, **kwargs):
        raise AssertionError("snapshot_download must not run when draft files exist locally")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    resolved = resolve_draft_snapshot(
        tmp_path,
        repository="org/draft",
        revision="deadbeef",
        rank=1,
        hosts=("host0", "host1"),
    )
    assert resolved == tmp_path


@pytest.mark.parametrize(
    ("rank", "hosts"),
    [
        (0, ("host0", "host1")),
        (1, None),
        (1, ("host0", "host0")),
        (1, ("host0", "host0", "host1", "host1")),
    ],
    ids=["rank0-multihost", "peer-singlehost", "peer-same-host-tuple", "peer-shares-rank0-host"],
)
def test_resolve_draft_snapshot_does_not_fetch_for_rank0_or_same_host(
    tmp_path, monkeypatch, rank, hosts
):
    from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot

    missing = tmp_path / "absent-on-rank0"

    def fail_download(*args, **kwargs):
        raise AssertionError("snapshot_download must not run on rank 0 or same-host peers")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    resolved = resolve_draft_snapshot(
        missing,
        repository="org/draft",
        revision="deadbeef",
        rank=rank,
        hosts=hosts,
    )
    assert resolved == missing


def test_resolve_draft_snapshot_requires_rank_keyword(tmp_path):
    from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot

    with pytest.raises(TypeError):
        resolve_draft_snapshot(tmp_path, repository="org/draft", revision="deadbeef")


def test_resolve_draft_snapshot_fetches_pinned_revision_and_forwards_peer_cache_dir(
    tmp_path, monkeypatch
):
    from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot

    rank0_only = tmp_path / "mnt-usb-on-rank0"
    peer_local = tmp_path / "peer-hf-cache"
    peer_local.mkdir()
    peer_hub_env = str(tmp_path / "peer-env-hub")
    explicit_cache = tmp_path / "explicit-cache"
    calls = []

    def fake_download(repo, *, revision, cache_dir, allow_patterns):
        calls.append((repo, revision, cache_dir, allow_patterns))
        return str(peer_local)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_env)

    resolved_env = resolve_draft_snapshot(
        rank0_only,
        repository="incoai/Qwen3.8-Flash-Next-DFlash2",
        revision="a22a1744e85c17364dcc54a6a420af7135d4c7f6",
        rank=1,
        hosts=("boot-0", "boot-1"),
    )
    resolved_explicit = resolve_draft_snapshot(
        rank0_only,
        repository="incoai/Qwen3.8-Flash-Next-DFlash2",
        revision="a22a1744e85c17364dcc54a6a420af7135d4c7f6",
        rank=2,
        hosts=("boot-0", "boot-0", "boot-1", "boot-1"),
        cache_dir=explicit_cache,
    )
    assert resolved_env == peer_local
    assert resolved_explicit == peer_local
    assert calls == [
        (
            "incoai/Qwen3.8-Flash-Next-DFlash2",
            "a22a1744e85c17364dcc54a6a420af7135d4c7f6",
            peer_hub_env,
            ("config.json", "model.safetensors"),
        ),
        (
            "incoai/Qwen3.8-Flash-Next-DFlash2",
            "a22a1744e85c17364dcc54a6a420af7135d4c7f6",
            explicit_cache,
            ("config.json", "model.safetensors"),
        ),
    ]


def test_resolve_draft_snapshot_fetches_when_peer_directory_missing_weights(tmp_path, monkeypatch):
    from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    peer_local = tmp_path / "complete"
    peer_local.mkdir()

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: str(peer_local))
    resolved = resolve_draft_snapshot(
        partial,
        repository="org/draft",
        revision="abc123",
        rank=2,
        hosts=("boot-0", "boot-1", "boot-2"),
    )
    assert resolved == peer_local


def test_resolve_draft_snapshot_accepts_sharded_index_when_allowed(tmp_path, monkeypatch):
    import json
    from hyperflare_recipes.components.draft_snapshot import (
        has_draft_checkpoint_files,
        resolve_draft_snapshot,
    )

    sharded = tmp_path / "sharded_draft"
    sharded.mkdir()
    (sharded / "config.json").write_text("{}")
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
    )
    # Missing referenced shard file must be rejected even with allow_sharded=True.
    assert not has_draft_checkpoint_files(sharded, allow_sharded=True)

    # Corrupt index JSON or empty weight_map must also be rejected.
    corrupt = tmp_path / "corrupt_draft"
    corrupt.mkdir()
    (corrupt / "config.json").write_text("{}")
    (corrupt / "model.safetensors.index.json").write_text("{not-json")
    assert not has_draft_checkpoint_files(corrupt, allow_sharded=True)

    empty_map = tmp_path / "empty_map_draft"
    empty_map.mkdir()
    (empty_map / "config.json").write_text("{}")
    (empty_map / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    assert not has_draft_checkpoint_files(empty_map, allow_sharded=True)

    # Adding the referenced shard completes the sharded checkpoint.
    (sharded / "model-00001-of-00002.safetensors").write_text("")
    assert has_draft_checkpoint_files(sharded, allow_sharded=True)
    assert not has_draft_checkpoint_files(sharded, allow_sharded=False)

    calls = []
    downloaded = tmp_path / "downloaded_draft"
    downloaded.mkdir()
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: calls.append((repo, kw)) or str(downloaded),
    )

    assert (
        resolve_draft_snapshot(
            sharded,
            repository="org/draft",
            revision="rev1",
            rank=1,
            hosts=("spark-0", "spark-1"),
            allow_sharded=True,
        )
        == sharded
    )
    assert calls == []

    # Default allow_sharded=False still requires model.safetensors and falls back to download.
    assert (
        resolve_draft_snapshot(
            sharded,
            repository="org/draft",
            revision="rev1",
            rank=1,
            hosts=("spark-0", "spark-1"),
        )
        == downloaded
    )
    assert len(calls) == 1


def test_resolve_draft_snapshot_embedded_vs_hub_peer_guards(tmp_path, monkeypatch):
    import json
    from hyperflare_recipes.components.draft_snapshot import (
        SHARDED_DRAFT_ALLOW_PATTERNS,
        resolve_draft_snapshot,
    )

    rank0_only = tmp_path / "rank0_only" / "draft"
    peer_subdir = tmp_path / "peer_model" / "dfly2"
    peer_subdir.mkdir(parents=True)
    (peer_subdir / "config.json").write_text("{}")
    (peer_subdir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}})
    )
    (peer_subdir / "model-00001-of-00001.safetensors").write_text("")

    calls = []
    peer_downloaded = tmp_path / "peer_hub_draft"
    peer_downloaded.mkdir()
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: calls.append((repo, kw)) or str(peer_downloaded),
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "peer_cache"))

    # When rank 0 used an embedded local_subdir (expect_local_subdir=True), peer resolves
    # its own local_subdir without downloading.
    resolved_local = resolve_draft_snapshot(
        rank0_only,
        repository="org/dfly2",
        revision="rev2",
        rank=1,
        hosts=("spark-0", "spark-1"),
        allow_patterns=SHARDED_DRAFT_ALLOW_PATTERNS,
        allow_sharded=True,
        local_subdir=peer_subdir,
        expect_local_subdir=True,
    )
    assert resolved_local == peer_subdir
    assert calls == []

    # When expect_local_subdir=True but peer lacks a valid local_subdir, fail fast instead of
    # silently downloading a potentially different Hub checkpoint.
    missing_subdir = tmp_path / "peer_model" / "missing_dfly2"
    with pytest.raises(FileNotFoundError, match="embedded draft checkpoint"):
        resolve_draft_snapshot(
            rank0_only,
            repository="org/dfly2",
            revision="rev2",
            rank=1,
            hosts=("spark-0", "spark-1"),
            allow_patterns=SHARDED_DRAFT_ALLOW_PATTERNS,
            allow_sharded=True,
            local_subdir=missing_subdir,
            expect_local_subdir=True,
        )
    assert calls == []

    # When rank 0 resolved the pinned Hub revision (expect_local_subdir=False), peer MUST NOT
    # let a stale local_subdir shadow Hub; it downloads the pinned (repository, revision).
    resolved_remote = resolve_draft_snapshot(
        rank0_only,
        repository="org/dfly2",
        revision="rev2",
        rank=1,
        hosts=("spark-0", "spark-1"),
        allow_patterns=SHARDED_DRAFT_ALLOW_PATTERNS,
        allow_sharded=True,
        local_subdir=peer_subdir,
        expect_local_subdir=False,
    )
    assert resolved_remote == peer_downloaded
    assert calls == [
        (
            "org/dfly2",
            {
                "revision": "rev2",
                "cache_dir": str(tmp_path / "peer_cache"),
                "allow_patterns": SHARDED_DRAFT_ALLOW_PATTERNS,
            },
        )
    ]


def test_dflash2_geometry_import_stays_lightweight():
    import subprocess
    import sys

    code = (
        "import sys; "
        "import hyperflare_recipes.components.dflash2_geometry as g; "
        "assert hasattr(g, 'resolve_draft_snapshot'); "
        "assert 'hyperflare_recipes.components.weights' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_resolve_draft_snapshot_repo_subdir(tmp_path, monkeypatch):
    from hyperflare_recipes.components.draft_snapshot import (
        SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        prefix_draft_allow_patterns,
        resolve_draft_snapshot,
    )

    assert prefix_draft_allow_patterns(SINGLE_FILE_DRAFT_ALLOW_PATTERNS, None) == SINGLE_FILE_DRAFT_ALLOW_PATTERNS
    assert prefix_draft_allow_patterns(SINGLE_FILE_DRAFT_ALLOW_PATTERNS, "") == SINGLE_FILE_DRAFT_ALLOW_PATTERNS
    assert prefix_draft_allow_patterns(SINGLE_FILE_DRAFT_ALLOW_PATTERNS, "sub") == (
        "sub/config.json",
        "sub/model.safetensors",
    )
    assert prefix_draft_allow_patterns(("sub/config.json", "model.safetensors"), "/sub/") == (
        "sub/config.json",
        "sub/model.safetensors",
    )

    peer_cache = str(tmp_path / "peer_cache")
    monkeypatch.setenv("HF_HUB_CACHE", peer_cache)

    rank0_subdir = tmp_path / "rank0_only" / "sub"
    peer_repo_root = tmp_path / "peer_hub_root"
    (peer_repo_root / "sub").mkdir(parents=True)

    calls = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: calls.append((repo, kw)) or str(peer_repo_root),
    )

    # Passing repo_subdir automatically prefixes default allow_patterns and joins the subdirectory.
    resolved_peer = resolve_draft_snapshot(
        rank0_subdir,
        repository="org/draft",
        revision="rev1",
        rank=1,
        hosts=("spark-0", "spark-1"),
        repo_subdir="sub",
    )
    assert resolved_peer == peer_repo_root / "sub"
    assert calls == [
        (
            "org/draft",
            {
                "revision": "rev1",
                "cache_dir": peer_cache,
                "allow_patterns": ("sub/config.json", "sub/model.safetensors"),
            },
        )
    ]

    # Pre-prefixed allow_patterns are not double-prefixed.
    resolved_prefixed = resolve_draft_snapshot(
        rank0_subdir,
        repository="org/draft",
        revision="rev1",
        rank=1,
        hosts=("spark-0", "spark-1"),
        allow_patterns=("sub/config.json", "sub/model.safetensors"),
        repo_subdir="/sub/",
    )
    assert resolved_prefixed == peer_repo_root / "sub"
    assert len(calls) == 2
    assert calls[1][1]["allow_patterns"] == ("sub/config.json", "sub/model.safetensors")

    # Rank 0 and shared mounts already point at the subdirectory and must not append repo_subdir twice.
    shared_subdir = tmp_path / "shared_mount" / "sub"
    shared_subdir.mkdir(parents=True)
    (shared_subdir / "config.json").write_text("{}")
    (shared_subdir / "model.safetensors").write_text("")
    assert (
        resolve_draft_snapshot(
            shared_subdir,
            repository="org/draft",
            revision="rev1",
            rank=1,
            hosts=("spark-0", "spark-1"),
            repo_subdir="sub",
        )
        == shared_subdir
    )
    assert len(calls) == 2


def test_dflash2_selects_a16_for_w4a16_nvfp4_and_stages_grouped_context_kv(monkeypatch):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components import dflash2
    from hyperflare_recipes.components.weights import GroupedLinearWeights

    def make_nvfp4(out_features: int, *, activation_scale):
        w = object.__new__(NVFP4LinearWeight)
        object.__setattr__(w, "values", torch.empty((out_features, 64), dtype=torch.uint8))
        object.__setattr__(w, "scale_mma", torch.empty((out_features, 8), dtype=torch.float8_e4m3fn))
        object.__setattr__(w, "weight_global_scale", torch.tensor(1.0))
        object.__setattr__(w, "activation_global_scale", activation_scale)
        return w

    w4a16 = make_nvfp4(64, activation_scale=None)
    w4a4 = make_nvfp4(64, activation_scale=torch.tensor(1.0))
    grouped_w4a16 = GroupedLinearWeights((w4a16, make_nvfp4(32, activation_scale=None)), (64, 32))
    grouped_w4a4 = GroupedLinearWeights((w4a4, make_nvfp4(32, activation_scale=torch.tensor(1.0))), (64, 32))

    assert dflash2._projection_activation_mode(w4a16) == "a16"
    assert dflash2._projection_activation_mode(grouped_w4a16) == "a16"
    assert dflash2._projection_activation_mode(w4a4) == "auto"
    assert dflash2._projection_activation_mode(grouped_w4a4) == "auto"
    assert dflash2._projection_activation_mode(torch.empty((64, 128), dtype=torch.bfloat16)) == "auto"

    recorded = []

    class FakeProjection:
        def functional(self, **kwargs):
            return lambda x: x

    def fake_prepare_projection(source, weight, out, **kwargs):
        recorded.append((kwargs["name"], kwargs.get("activation_mode"), kwargs.get("staging")))
        return FakeProjection()

    class FakeCollective:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dflash2, "prepare_projection", fake_prepare_projection)
    monkeypatch.setattr(dflash2, "PreparedChunkedAllGather", FakeCollective)
    monkeypatch.setattr(dflash2, "PreparedPagedKVWriter", FakeCollective)
    monkeypatch.setattr(dflash2, "_norm", lambda weight, eps: lambda x: x)

    geometry = DraftAttentionGeometry(4, 2, 16, 16, 16, 10000.0, 64)
    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 1),
        config=SimpleNamespace(
            draft=SimpleNamespace(
                attention=geometry,
                layers=2,
                text={"hidden_size": 128, "rms_norm_eps": 1e-5},
            )
        ),
        draft=SimpleNamespace(
            projection=w4a16,
            hidden_norm=torch.ones(128, dtype=torch.bfloat16),
            context_kv=grouped_w4a16,
            layers=(
                SimpleNamespace(key_norm=torch.ones(16, dtype=torch.bfloat16)),
                SimpleNamespace(key_norm=torch.ones(16, dtype=torch.bfloat16)),
            ),
        ),
    )
    pool = SimpleNamespace(
        reserved_region=lambda name: torch.zeros((4, 128, 2, 16), dtype=torch.bfloat16),
        reserved_backing=None,
        backing=None,
    )
    metadata = SimpleNamespace(starts=torch.zeros(1, dtype=torch.int32), positions=torch.arange(4, dtype=torch.int32))
    dflash2.PreparedContext(
        weights,
        torch.zeros((4, 128), dtype=torch.bfloat16),
        metadata,
        pool,
        session=SimpleNamespace(native_dense_activations=True),
        name="ctx",
        workspace=None,
        runtime=None,
        coordinator=None,
    )
    assert recorded[0][0] == "ctx.project" and recorded[0][1] == "a16" and recorded[0][2] is None
    assert recorded[1][0] == "ctx.kv" and recorded[1][1] == "a16" and recorded[1][2].shape == (4, 64)
