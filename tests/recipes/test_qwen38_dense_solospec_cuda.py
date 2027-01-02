# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured SoloSpec draft attention and masked draft decoder over a frozen Qwen target."""

import gc
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load
from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast, PreparedDraftDistribution
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit, PreparedSpeculativeDistributions, PreparedStochasticVerification,
)
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.qwen38_dense.decoder import Scratch
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
from hyperflare_recipes.recipes.qwen38_dense.solospec import DraftPass, LiteTree, SoloSpecPreparation
from hyperflare_recipes.recipes.qwen38_dense.solospec_config import (
    FILES, MANIFEST_SHA256, MASK_ID, RANK, SoloSpecConfig, checked_bytes,
)
from hyperflare_recipes.recipes.qwen38_dense.solospec_weights import (
    HEAD_SHAPES, SoloSpecWeights, validate_embedding, validate_tensors,
)
from hyperflare_recipes.recipes.qwen38_dense.weights import ModelWeights
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


@pytest.fixture(autouse=True)
def release_cuda_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


# Qwen3.8-27B full-attention geometry: 24 query heads over 4 FP8 KV heads of width 256,
# verified as one masked block of 16 tokens with two private tail pages per request.
WIDTH, HEADS, KV_HEADS, DIM, TABLE_PAGES = 16, 24, 4, 256, 4
FP8_NAN = 0x7F
UPSTREAM_DIGESTS = {
    "litetree_head.py": "698da94ee5904705d31c1ff878aec9da91acd5045b5393f81cbed11366c6aac6",
    "litetree_kernels.py": "9d6c8f4a331df731c8ad49bd9d30c1edf2a1adcd1f9f37e39477429f1383287f",
}
CHECKPOINT_ASSETS = tuple(os.environ.get(name) for name in (
    "FLARE_QWEN38_SOLOSPEC_TARGET", "FLARE_QWEN38_SOLOSPEC_PAIR", "FLARE_SOLOSPEC_REFERENCE",
))


@pytest.mark.skipif(not all(CHECKPOINT_ASSETS), reason="requires pinned checkpoints and the SoloSpec reference checkout")
@torch.no_grad()
def test_litetree_scores_match_pinned_upstream_and_checkpoint():
    # NVIDIA's fused reference at f8fde52a36ac362b4ccab41fe8e07f3feba1e1de is the numerical oracle.
    target, pair, reference = map(Path, CHECKPOINT_ASSETS)
    for name, digest in UPSTREAM_DIGESTS.items():
        path = reference / "pytorch/solospec" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    sys.path.insert(0, str(reference / "pytorch"))
    try:
        from solospec.litetree_head import LiteTreeScorer
    finally:
        sys.path.pop(0)

    config = SoloSpecConfig.load(
        pair, target_repository="nvidia/Qwen3.8-27B-NVFP4",
        target_revision="482ca0f3832238542f8f5295dde86b5f22711d80", manifest_sha256=MANIFEST_SHA256,
    )
    with safe_open(str(target / "model-00001-of-00003.safetensors"), framework="pt", device="cpu") as shard:
        embedding = shard.get_tensor("model.language_model.embed_tokens.weight")
    validate_embedding(embedding, config.text["embedding"])
    device = torch.device("cuda", 0)
    embedding = embedding.to(device)
    head = load(checked_bytes(pair / FILES[3], config.text["files_sha256"][FILES[3]]))
    validate_tensors(head, HEAD_SHAPES)
    upstream = LiteTreeScorer(head, embedding, device)
    prepared = LiteTree({name: value.to(device) for name, value in head.items()}, embedding, MASK_ID)

    generator = torch.Generator(device=device).manual_seed(434)
    logits = torch.randn((31, embedding.shape[0]), device=device, generator=generator)
    log_p, ids = prepared.prepare_shortlists(logits)
    root = torch.randint(0, embedding.shape[0], (1,), device=device, generator=generator)
    hidden = (torch.randn((31, embedding.shape[1]), device=device, generator=generator) * .1).bfloat16()
    expected = upstream.scores(ids, log_p, root, hidden).clone()
    actual = prepared.scores(root, hidden, log_p, ids)
    assert not (ids == MASK_ID).any()
    torch.testing.assert_close(actual, expected, atol=.002, rtol=.003)


@torch.no_grad()
def test_noncausal_verify_reads_committed_prefix_and_private_tail():
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(432)

    def randn(*shape):
        return torch.randn(shape, device=device, generator=generator) * .2

    # Six physical pages, two of them never referenced, in a permuted page table.
    key = randn(6, PAGE_TOKENS, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    value = randn(6, PAGE_TOKENS, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    clean_key, clean_value = key.clone(), value.clone()
    pages = torch.tensor([[5, 2, 4, 1]], dtype=torch.int32, device=device)
    query = randn(WIDTH, HEADS, DIM).bfloat16()
    block_key = randn(WIDTH, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    block_value = randn(WIDTH, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    starts = torch.zeros(1, dtype=torch.int64, device=device)
    counts = torch.full((1,), WIDTH, dtype=torch.int32, device=device)
    cu = torch.tensor([0, WIDTH], dtype=torch.int32, device=device)
    columns = torch.arange(WIDTH, device=device)
    tail_shape = (2, PAGE_TOKENS, KV_HEADS, DIM)

    def expected(committed):
        token_pages = pages[0].long().repeat_interleave(PAGE_TOKENS)[:committed]
        rows = torch.arange(committed, device=device) % PAGE_TOKENS
        k = torch.cat((clean_key[token_pages, rows], block_key)).float()
        v = torch.cat((clean_value[token_pages, rows], block_value)).float()
        k, v = (t.repeat_interleave(HEADS // KV_HEADS, dim=1).transpose(0, 1) for t in (k, v))
        scores = query.float().transpose(0, 1) @ k.transpose(1, 2) / DIM ** .5
        return (scores.softmax(-1) @ v).transpose(0, 1)

    with RecordedPreparationSession(
        device=device, checkpoint="qwen-solospec-tail", workload_schema="qwen-solospec-tail",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prepared = PreparedPagedAttention(
            query, key, value, pages, starts.int() + counts, cu, torch.zeros_like(query),
            mode="verify", width=WIDTH, causal=False,
            tail_key=key.new_empty(tail_shape), tail_value=value.new_empty(tail_shape),
            tuning_page_count=key.shape[0], session=session, workspace=arena,
            name="solospec.attention", caller_owned_placeholders=True,
        )
        assert prepared.decode and prepared.tma is None
        attention = prepared.functional(session=session, cache_seqlens=None, page_table=None,
                                        cu_seqlens_q=None, tail_key=None, tail_value=None)

        def draft_attention():
            # Production order: stage the committed partial page, then write the block's own KV.
            metadata = SimpleNamespace(starts=starts, lengths=counts, page_table=pages,
                                       positions=starts + columns)
            tail_key, tail_value = DraftPass.tail(key, metadata), DraftPass.tail(value, metadata)
            slots = DraftPass.slots(metadata)
            for tail, block in ((tail_key, block_key), (tail_value, block_value)):
                tail.view(torch.uint8).view(-1, KV_HEADS, DIM).index_copy_(0, slots, block.view(torch.uint8))
            lengths = (starts + counts).to(torch.int32)
            return attention(query, page_table=pages, cu_seqlens_q=cu, cache_seqlens=lengths,
                             tail_key=tail_key, tail_value=tail_value)

        session.tune()
        compiled = compile_forward(draft_attention)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            output = compiled()
        session.freeze()

        def replay():
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            return output

        table_columns = torch.arange(TABLE_PAGES * PAGE_TOKENS, device=device)
        # Page-aligned, unaligned, boundary-crossing (start % 128 > 112), and empty prefixes.
        for committed in (0, 1, 112, 113, 125, 127, 128, 129, 255, 256, 383, 495):
            starts.fill_(committed)
            key.copy_(clean_key)
            value.copy_(clean_value)
            clean = replay().clone()
            torch.testing.assert_close(clean.float(), expected(committed), atol=.002, rtol=.02,
                                       msg=lambda message, c=committed: f"committed={c}: {message}")
            # Uncommitted target rows, including the remainder of the tail-start page, are never read.
            uncommitted = table_columns[committed:]
            physical = pages[0, uncommitted // PAGE_TOKENS].long() * PAGE_TOKENS + uncommitted % PAGE_TOKENS
            for cache in (key, value):
                cache.view(torch.uint8).view(-1, KV_HEADS, DIM)[physical] = FP8_NAN
            poisoned_key, poisoned_value = key.clone(), value.clone()
            assert torch.equal(replay(), clean), f"committed={committed}: uncommitted target rows changed the draft"
            # The draft block writes only private tails.
            assert torch.equal(key.view(torch.uint8), poisoned_key.view(torch.uint8))
            assert torch.equal(value.view(torch.uint8), poisoned_value.view(torch.uint8))
        graph.reset()


def _synthetic_target(device, generator):
    """Two Qwen3.8-27B layers (one GDN, one full attention) with BF16 projections and SoloSpec factors."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    def randn(shape, scale, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device, generator=generator) * scale).to(dtype)

    text = dict(model_type="qwen3_5_text", hidden_act="silu", attention_bias=False, linear_conv_kernel_dim=4,
                linear_key_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=48,
                linear_value_head_dim=128, head_dim=DIM, tie_word_embeddings=False, hidden_size=5120,
                intermediate_size=17408, vocab_size=248320, num_hidden_layers=2, num_attention_heads=HEADS,
                num_key_value_heads=KV_HEADS, max_position_embeddings=4096,
                layer_types=["linear_attention", "full_attention"], rms_norm_eps=1e-6,
                rope_parameters=dict(rope_type="default", partial_rotary_factor=.25, rope_theta=1e7))
    config = ModelConfig(text, {}, draft=SoloSpecConfig({}))
    tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(text))
    projections = {}
    for name, parameter in list(tree.named_parameters()):
        parent, _, field = name.rpartition(".")
        module = tree.get_submodule(parent)
        linear = isinstance(module, torch.nn.Linear)
        if field == "A_log":
            tensor = randn(parameter.shape, .5, torch.float32)
        elif name.endswith("norm.weight"):
            tensor = 1 + randn(parameter.shape, .05, torch.float32)
        else:
            tensor = randn(parameter.shape, parameter.shape[1] ** -.5 if linear else 1 if "embed" in name else .1)
        setattr(module, field, torch.nn.Parameter(tensor, requires_grad=False))
        if linear and not parent.endswith(("in_proj_b", "in_proj_a")):
            projections[parent] = tensor
    # BF16 checkpoints load GDN gates as one grouped projection.
    prefix = "layers.0.linear_attn."
    projections[prefix + "in_proj_ba"] = torch.cat((tree.get_parameter(prefix + "in_proj_b.weight"),
                                                    tree.get_parameter(prefix + "in_proj_a.weight")))
    factors = tuple((randn((RANK, 6144), .01, torch.float32), randn((5120, RANK), .01, torch.float32))
                    for _ in range(2))
    head = {name: randn(shape, .02, torch.float32) for name, shape in HEAD_SHAPES.items()}
    return ModelWeights(config, tree, projections, randn((248320, 5120), 5120 ** -.5), 0,
                        draft=SoloSpecWeights(factors, head))


@pytest.mark.parametrize("width", (8, 16))
@torch.no_grad()
def test_captured_solospec_round_matches_compiled_execution(width):
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(433)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    weights = _synthetic_target(device, generator)
    config = weights.config
    pool = ContinuationPool.for_model(config, 3, TABLE_PAGES, device, mtp=True, verification_width=width)
    key_cache, value_cache = pool.attention(1, config)
    for cache in (key_cache, value_cache):
        cache.copy_((torch.randn(cache.shape, device=device, generator=generator) * .5).to(cache.dtype))
    state = pool.recurrent(0)
    state.convolution.copy_(torch.randn(state.convolution.shape, device=device, generator=generator) * .1)
    state.recurrent.copy_(torch.randn(state.recurrent.shape, device=device, generator=generator) * .01)

    target_scratch = Scratch.allocate(width, width, config, device)
    pages = torch.arange(TABLE_PAGES, dtype=torch.int32, device=device).flip(0)[None]
    requests = DeviceRequestState.allocate(device, vocab_size=config.vocabulary, capacity=1)
    requests.admit(0, RequestAdmission(generation=1, seed=433, max_new_tokens=4096, top_k=-1, top_p=1.), [1234])
    requests.pending_token.fill_(1234)
    inputs = BatchInputs.allocate(width, TABLE_PAGES, device, capacity=1)
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 1
    inputs.live_rows[0] = 1
    inputs.request_state_rows[0, 0] = 1
    inputs.query_lengths[0] = width
    inputs.page_tables.copy_(pages)
    completion = CompletionOutputs.allocate((2, 1, 16 + width), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    gd = attach_recipe_grammar_delivery(
        requests,
        SimpleNamespace(speculative_round_shapes=((1, width, width),)),
        completion,
        frame=frame,
    )
    try:
        with RecordedPreparationSession(
            device=device, checkpoint=f"qwen-solospec-round-w{width}", workload_schema="qwen-solospec-round",
            numerical_policy="default",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            owner = SoloSpecPreparation(weights, pool, requests, inputs, target_scratch, completion=completion,
                frame=frame, sequence=sequence, session=session, workspace=arena, verification_width=width)
            operation = owner.round(1, width, f"solospec.round.w{width}", target_token_capacity=width)
            target, proposals, verify, commit = operation.operations
            assert isinstance(target, PreparedSpeculativeDistributions)
            assert target.grammar_delivery is gd
            assert len(proposals) == width - 1
            assert all(isinstance(p, PreparedDraftDistribution) and p.has_shortlist_scores for p in proposals)
            assert isinstance(operation.proposal_block, PreparedDraftBlockBroadcast)
            assert isinstance(verify, PreparedStochasticVerification)
            assert isinstance(commit, PreparedSpeculativeCommit)

            def gdn_of(decoder):
                return next(layer.layer.linear_attn.operation for layer in decoder.layers
                            if layer.layer.block_type == "linear_attention")

            target_gdn, draft_gdn = gdn_of(operation.decoder), gdn_of(operation.draft.decoder)
            if width == 8:
                assert target_gdn.fused_verify_plan is not None and draft_gdn.fused_verify_plan is not None
                assert target_gdn.recovered is None and draft_gdn.recovered is None
            else:
                assert target_gdn.fused_verify_plan is None and draft_gdn.fused_verify_plan is None
                assert target_gdn.recovered is not None and draft_gdn.recovered is not None

            def observed_round():
                proposal, (metadata, acceptance, committed) = operation._round()
                return {
                    "draft_input_ids": proposal.metadata.token_ids,
                    "target_input_ids": metadata.token_ids,
                    "candidates": proposal.candidates,
                    "drafts": proposal.drafts,
                    "draft_starts": proposal.metadata.starts,
                    "target_starts": metadata.starts,
                    "draft_lengths": proposal.metadata.lengths,
                    "target_lengths": metadata.lengths,
                    "offered_drafts": acceptance.offered_drafts,
                    "accepted_drafts": acceptance.accepted_drafts,
                    "acceptance_valid": acceptance.valid,
                    "survival": acceptance.survival,
                    "emitted_ids": committed.emitted_ids,
                    "emitted_count": committed.emitted_count,
                }

            session.tune()
            if width == 8:
                assert target_gdn.fused_verify is not None and draft_gdn.fused_verify is not None
            owner.release_examples()

            def mutable_tensors():
                return {
                    "pool": pool.backing, "key": key_cache, "value": value_cache,
                    **{
                        f"request.{name}": value
                        for name, value in vars(requests).items()
                        if isinstance(value, torch.Tensor)
                    },
                    "gd.last_commit_seq": gd.last_commit_seq,
                    "gd.last_emitted_count": gd.last_emitted_count,
                    "gd.last_emitted_tokens": gd.last_emitted_tokens,
                    "owner.offset": owner.offset, "owner.generation": owner.generation,
                    "rng.generation": owner.rng.generation, "rng.target_offset": owner.rng.target_offset,
                    "frame": frame, "sequence": sequence, **completion.buffers(),
                }

            baseline = {name: value.clone() for name, value in mutable_tensors().items()}

            def restore(committed):
                for name, value in mutable_tensors().items():
                    value.copy_(baseline[name])
                requests.consumed_tokens[0] = committed

            def snapshot():
                return {name: value.clone() for name, value in mutable_tensors().items()}

            def assert_state(actual, expected, *, caches=True):
                for name, value in actual.items():
                    if caches or name not in ("key", "value"):
                        assert torch.equal(value, expected[name]), name

            restore(130)
            compiled = compile_forward(observed_round)
            compiled()
            restore(130)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                output = compiled()
            session.freeze()

            def replay():
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                return output

            def assert_outputs(observed, expected, committed):
                for name, value in observed.items():
                    assert torch.equal(value, expected[name]), (committed, name)
                    if value.is_floating_point():
                        assert torch.isfinite(value).all(), (committed, name)
                assert observed["draft_input_ids"][0].item() == 1234
                assert observed["draft_input_ids"][1:].eq(MASK_ID).all()
                assert observed["drafts"].shape == (1, width - 1)
                assert observed["drafts"].ge(0).all() and observed["drafts"].lt(config.vocabulary).all()
                assert not observed["drafts"].eq(MASK_ID).any()
                assert observed["target_input_ids"][0].item() == 1234
                assert torch.equal(observed["target_input_ids"][1:], observed["drafts"][0])
                assert observed["candidates"][0, 0].item() == 1234
                assert torch.equal(observed["candidates"][0, 1:], observed["drafts"][0])
                assert observed["draft_starts"].item() == observed["target_starts"].item() == committed
                assert observed["draft_lengths"].item() == observed["target_lengths"].item() == width
                assert observed["acceptance_valid"].all()
                assert observed["offered_drafts"].item() == width - 1
                assert 0 <= observed["accepted_drafts"].item() <= width - 1
                assert 1 <= observed["emitted_count"].item() <= width
                assert requests.error_code.item() == 0

            table_columns = torch.arange(TABLE_PAGES * PAGE_TOKENS, device=device)
            physical = pages[0, table_columns // PAGE_TOKENS].long() * PAGE_TOKENS + table_columns % PAGE_TOKENS
            # Unaligned, page-aligned, and page-crossing complete rounds after a committed prefix.
            for committed in (1, 125, 127, 128, 130, 255, 300):
                restore(committed)
                expected = {name: value.clone() for name, value in compiled().items()}
                expected_state = snapshot()
                restore(committed)
                assert_outputs(replay(), expected, committed)
                assert_state(snapshot(), expected_state)

                # Stale draft scratch and rows beyond the verification block cannot affect the round.
                restore(committed)
                owner.convolution.fill_(float("nan"))
                uncommitted = physical[committed + width:]
                poisoned = {}
                for name, cache in (("key", key_cache), ("value", value_cache)):
                    cache.view(torch.uint8).view(-1, KV_HEADS, DIM)[uncommitted] = FP8_NAN
                    poisoned[name] = cache.clone()
                assert_outputs(replay(), expected, committed)
                observed_state = snapshot()
                assert_state(observed_state, expected_state, caches=False)
                verified = physical[:committed + width]
                for name, cache in (("key", key_cache), ("value", value_cache)):
                    actual_rows = cache.view(torch.uint8).view(-1, KV_HEADS, DIM)
                    expected_rows = expected_state[name].view(torch.uint8).view(-1, KV_HEADS, DIM)
                    poisoned_rows = poisoned[name].view(torch.uint8).view(-1, KV_HEADS, DIM)
                    assert torch.equal(actual_rows[verified], expected_rows[verified]), (committed, name)
                    assert torch.equal(actual_rows[uncommitted], poisoned_rows[uncommitted]), (committed, name)
            graph.reset()
    finally:
        gd.close()
    print(f"device={torch.cuda.get_device_name(device)} width={width} "
          f"peak_allocated_gib={torch.cuda.max_memory_allocated(device) / 2**30:.2f}", flush=True)
