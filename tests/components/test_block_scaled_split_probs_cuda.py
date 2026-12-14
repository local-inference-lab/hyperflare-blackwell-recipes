# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-scaled BF16 proposal probability contracts, exact zero-TV verification, and split roundtrips."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import triton

from ignition.components.sampling import RUNNING, DeviceRequestState
from hyperflare_recipes.components import packed_speculation as ps
from hyperflare_recipes.components.markov_sampling import (
    MARKOV_SCALE_BLOCK,
    PreparedMarkovProposals,
    fp8_markov_head,
)
from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    _can_fuse_markov_proposals,
)
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
    SpeculativeRngState,
)

requires_cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _materialize_block_scaled(
    exp_bf16: torch.Tensor,
    block_scales: torch.Tensor,
    *,
    scale_block: int = MARKOV_SCALE_BLOCK,
) -> torch.Tensor:
    vocab = exp_bf16.shape[-1]
    scales = block_scales.repeat_interleave(scale_block, dim=-1)[..., :vocab]
    return exp_bf16.float() * scales


def _make_block_scaled_probs(
    logits: torch.Tensor,
    *,
    scale_block: int = MARKOV_SCALE_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact block-scaled BF16 representation (exp_bf16, block_scales, materialized_fp32)."""
    batch, depth, vocab = logits.shape
    n_blocks = triton.cdiv(vocab, scale_block)
    pad = n_blocks * scale_block - vocab
    padded = torch.nn.functional.pad(logits.float(), (0, pad), value=float("-inf"))
    blocks = padded.view(batch, depth, n_blocks, scale_block)
    block_max = blocks.amax(dim=-1, keepdim=True)
    finite_max = torch.isfinite(block_max)
    safe_max = torch.where(finite_max, block_max, torch.zeros_like(block_max))
    exp_bf16_padded = torch.where(
        finite_max,
        torch.exp(blocks - safe_max),
        torch.zeros_like(blocks),
    ).to(torch.bfloat16)
    exp_q = exp_bf16_padded.float()
    block_sums = exp_q.sum(dim=-1)
    row_max = block_max.squeeze(-1).amax(dim=-1, keepdim=True)
    scale_num = torch.exp(block_max.squeeze(-1) - row_max)
    row_total = (block_sums * scale_num).sum(dim=-1, keepdim=True)
    block_scales = (scale_num / row_total).contiguous()
    exp_bf16 = exp_bf16_padded.view(batch, depth, n_blocks * scale_block)[..., :vocab].contiguous()
    materialized = _materialize_block_scaled(exp_bf16, block_scales, scale_block=scale_block)
    return exp_bf16, block_scales, materialized


def test_split_proposal_storage_block_scaled_bf16_contracts():
    from ignition.preparation.disposable import storage_ranges

    vocab = 129280
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    fp32 = ps.SplitProposalStorage.allocate(4, 8, vocab, device="cpu")
    bf16 = ps.SplitProposalStorage.allocate(
        4, 8, vocab, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=scale_blocks,
    )
    assert bf16.probabilities.shape == (4, 7, vocab)
    assert bf16.probabilities.dtype == torch.bfloat16
    assert bf16.probability_block_scales is not None
    assert bf16.probability_block_scales.shape == (4, 7, scale_blocks)
    assert bf16.probability_block_scales.dtype == torch.float32
    assert bf16.tile_masses is None
    assert fp32.probability_block_scales is None
    assert fp32.nbytes - bf16.nbytes == 4 * 7 * vocab * 2 - 4 * 7 * scale_blocks * 4
    assert len(storage_ranges([bf16])) == 14

    bf16_rot = ps.SplitProposalStorage.allocate(
        4, 8, vocab, device="cpu", has_rotary_offsets=True,
        probability_dtype=torch.bfloat16, scale_blocks=scale_blocks,
    )
    assert len(storage_ranges([bf16_rot])) == 15

    with pytest.raises(ValueError, match="float32 or bfloat16"):
        ps.SplitProposalStorage.allocate(2, 4, 256, device="cpu", probability_dtype=torch.float16)
    with pytest.raises(ValueError, match="scale_blocks"):
        ps.SplitProposalStorage.allocate(2, 4, 256, device="cpu", probability_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="scale_blocks"):
        ps.SplitProposalStorage.allocate(2, 4, 256, device="cpu", probability_dtype=torch.float32, scale_blocks=2)
    with pytest.raises(ValueError, match="tile masses"):
        ps.SplitProposalStorage.allocate(
            2, 4, 256, device="cpu", mass_blocks=1, probability_dtype=torch.bfloat16, scale_blocks=2,
        )


def test_split_proposal_and_verify_roundtrip_block_scaled_cpu(monkeypatch):
    class _SingleAllReduce:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, tensor):
            return tensor.clone()

    class _CpuAllocator:
        def functional(self):
            return self

        def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, query_lengths):
            admitted = submitted & source_valid
            query_lengths.copy_(torch.where(admitted, prefix_limits, 0))
            return admitted

    monkeypatch.setattr(ps, "PreparedAllReduce", _SingleAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", lambda *a, **kw: _CpuAllocator())

    batch, capacity, width, vocab = 2, 4, 4, 300
    depth = width - 1
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            query_lengths=torch.zeros(capacity, dtype=torch.int32),
            row_slot_ids=torch.arange(capacity, dtype=torch.int32),
            row_generations=torch.ones(capacity, dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
        ),
        requests=state,
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(rank=0, world_size=1),
            draft=SimpleNamespace(confidence_head=None),
        ),
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        session=None,
        frame=torch.tensor([0], dtype=torch.int32),
    )
    prefix_limits = torch.full((capacity,), width, dtype=torch.int32)
    confidence_out = torch.zeros((2, capacity, depth), dtype=torch.float32)
    g = torch.Generator().manual_seed(17)
    exp_bf16, block_scales, _ = _make_block_scaled_probs(torch.randn((batch, depth, vocab), generator=g))

    seen = {}

    def fake_propose(advance_rng=False, probabilities=None, probability_block_scales=None):
        seen["propose_prob_ptr"] = probabilities.data_ptr()
        seen["propose_scale_ptr"] = probability_block_scales.data_ptr()
        probabilities.copy_(exp_bf16)
        probability_block_scales.copy_(block_scales)
        return DraftProposalState(
            before=torch.tensor([5, 6], dtype=torch.int64),
            active=torch.ones(batch, dtype=torch.bool),
            candidates=torch.arange(batch * width, dtype=torch.int64).view(batch, width),
            drafts=torch.arange(batch * depth, dtype=torch.int64).view(batch, depth),
            valid=torch.ones((batch, depth), dtype=torch.bool),
            base_offset=torch.zeros(batch, dtype=torch.int64),
            metadata=None,
            confidence=torch.full((batch, depth), 0.8, dtype=torch.float32),
            probability_block_scales=probability_block_scales,
        )

    def fake_verify(admitted, *, probabilities, proposal):
        seen["verify_prob_dtype"] = probabilities.dtype
        seen["verify_probs"] = probabilities.clone()
        seen["verify_scales"] = proposal.probability_block_scales.clone()
        return admitted

    source = SimpleNamespace(
        batch=batch,
        width=width,
        owner=owner,
        probability_shape=(batch, depth, vocab),
        probability_dtype=torch.bfloat16,
        probability_scale_shape=(batch, depth, scale_blocks),
        distribution_confidence=True,
        propose=fake_propose,
        commit_draft_rng=lambda *, proposal: None,
    )
    target = SimpleNamespace(
        batch=batch,
        width=width,
        owner=owner,
        target_token_capacity=batch * width,
        probability_dtype=torch.bfloat16,
        probability_scale_shape=(batch, depth, scale_blocks),
        verify=fake_verify,
    )
    storage = ps.SplitProposalStorage.allocate(
        capacity, width, vocab, device="cpu",
        probability_dtype=torch.bfloat16, scale_blocks=scale_blocks,
    )
    prop_op = ps.PreparedSplitProposalRound(source, prefix_limits, confidence_out, storage, name="prop")
    ver_op = ps.PreparedSplitVerifyRound(target, prefix_limits, storage, proposal_width=width, name="ver")

    prop_op()
    # Direct write into SplitProposalStorage avoids transient BF16/scale copies.
    assert seen["propose_prob_ptr"] == storage.probabilities.data_ptr()
    assert seen["propose_scale_ptr"] == storage.probability_block_scales.data_ptr()

    admitted = ver_op()
    assert admitted.tolist() == [True, True]
    assert seen["verify_prob_dtype"] == torch.bfloat16
    assert torch.equal(seen["verify_probs"], exp_bf16)
    assert torch.equal(seen["verify_scales"], block_scales)

    # Mismatched storage dtype fails loudly at init.
    fp32_storage = ps.SplitProposalStorage.allocate(capacity, width, vocab, device="cpu")
    with pytest.raises(ValueError, match="dtype must match"):
        ps.PreparedSplitProposalRound(source, prefix_limits, confidence_out, fp32_storage, name="bad-prop")
    with pytest.raises(ValueError, match="dtype must match"):
        ps.PreparedSplitVerifyRound(target, prefix_limits, fp32_storage, proposal_width=width, name="bad-ver")


def test_stochastic_verification_block_scaled_cpu_parity_and_rejection(monkeypatch):
    from hyperflare_recipes.components import speculation as spec_mod

    batch, width, vocab = 4, 5, 300
    depth = width - 1
    g = torch.Generator().manual_seed(123)
    exp_bf16, block_scales, q_fp32 = _make_block_scaled_probs(torch.randn((batch, depth, vocab), generator=g))
    target_probs = torch.softmax(torch.randn((batch, width, vocab), generator=g), dim=-1)
    draft_ids = torch.randint(0, vocab, (batch, depth), generator=g, dtype=torch.int64)
    limits = torch.tensor([5, 3, 5, 2], dtype=torch.int32)

    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    state.seed.copy_(torch.arange(10, 10 + batch, dtype=torch.int64))
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.ones(batch, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    rng_ref = SpeculativeRngState.allocate("cpu", capacity=batch)
    rng_bs = SpeculativeRngState.allocate("cpu", capacity=batch)

    captured = {}

    def _capture(tag):
        def _fake_verify_chain(sd, sids, st, ind_acc, emitted, *, seed, offset):
            captured[tag] = (sd.clone(), st.clone(), sids.clone())
            emitted.copy_(torch.tensor([2, 1, 3, 1], dtype=torch.int32))
            return torch.arange(batch * width, dtype=torch.int64).view(batch, width), None, None

        return _fake_verify_chain

    ref_op = PreparedStochasticVerification(
        q_fp32.clone(), draft_ids, target_probs.clone(), state, slots, gens, live,
        rng=rng_ref, token_limits=limits,
    )
    bs_op = PreparedStochasticVerification(
        exp_bf16.clone(), draft_ids, target_probs.clone(), state, slots, gens, live,
        rng=rng_bs, token_limits=limits, draft_block_scales=block_scales.clone(),
    )
    ref_op._prepared = True
    bs_op._prepared = True
    ref_op.probability_masks[0].run_disjoint = lambda s, d, v, l, dm: d.copy_(
        torch.where((v[:, None] & (torch.arange(s.shape[1])[None, :] < l[:, None] - 1))[:, :, None], s, dm)
    )
    ref_op.probability_masks[1].run_disjoint = lambda s, d, v, l, dm: d.copy_(
        torch.where((v[:, None] & (torch.arange(s.shape[1])[None, :] < l[:, None]))[:, :, None], s, dm)
    )
    ref_scratch = {n: torch.empty(sh, dtype=dt) for n, (sh, dt) in ref_op.layout.items()}
    bs_scratch = {n: torch.empty(sh, dtype=dt) for n, (sh, dt) in bs_op.layout.items()}

    monkeypatch.setattr(spec_mod, "verify_chain", _capture("ref"))
    ref_out = ref_op.run(ref_scratch, q_fp32.clone(), target_probs.clone(), torch.ones((batch, width), dtype=torch.bool), disjoint=True)
    monkeypatch.setattr(spec_mod, "verify_chain", _capture("bs"))
    bs_out = bs_op.run(
        bs_scratch, exp_bf16.clone(), target_probs.clone(), torch.ones((batch, width), dtype=torch.bool),
        disjoint=True, draft_block_scales=block_scales.clone(),
    )
    assert torch.equal(bs_out.valid, ref_out.valid)
    assert bs_out.valid.all()
    assert torch.equal(bs_out.token_ids, ref_out.token_ids)
    assert torch.equal(bs_out.accepted_drafts, ref_out.accepted_drafts)
    assert torch.equal(bs_out.proposed_count, ref_out.proposed_count)
    assert torch.allclose(bs_out.survival, ref_out.survival, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(captured["bs"][0], captured["ref"][0])
    torch.testing.assert_close(captured["bs"][1], captured["ref"][1])

    # Corrupt row 0 with negative scale, row 1 with NaN scale, row 2 with +inf scale.
    bad_scales = block_scales.clone()
    bad_scales[0, 0, 0] = -1.0
    bad_scales[1, 0, 0] = float("nan")
    bad_scales[2, 0, 0] = float("inf")
    bad_op = PreparedStochasticVerification(
        exp_bf16.clone(), draft_ids, target_probs.clone(), state, slots, gens, live,
        rng=SpeculativeRngState.allocate("cpu", capacity=batch), token_limits=limits,
        draft_block_scales=bad_scales,
    )
    bad_op._prepared = True
    monkeypatch.setattr(spec_mod, "verify_chain", _capture("bad"))
    bad_out = bad_op()
    assert bad_out.valid.tolist() == [False, False, False, True]


@requires_cuda
@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8, 16, 32])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_markov_block_scaled_bf16_all_kernels_exact_mass_and_zero_tv(batch, use_fp8):
    device = torch.device("cuda")
    depth, vocab, rank = 5, 4100, 128
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    torch.manual_seed(1000 + batch * 10 + int(use_fp8))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = torch.linspace(0.5, 1.5, batch, device=device)
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    if batch >= 2:
        state.parameters[1, 3] = 1.15
        state.parameters[1, 4] = 0.2
        state.parameters[1, 5] = 0.1
        state.histogram[1, :32] = 2
    if batch >= 4:
        state.grammar_enabled[2] = 1
        state.grammar_mask[2].zero_()
        state.grammar_mask[2, :16] = -1  # allow first 512 tokens only

    base = torch.randn((batch, depth, vocab), dtype=torch.bfloat16, device=device) * 2.0
    embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.2
    head_bf16 = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.2
    head = fp8_markov_head(head_bf16) if use_fp8 else head_bf16
    pending = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live_count = max(1, batch - 1) if batch >= 4 else batch
    live = torch.tensor([live_count], dtype=torch.int32, device=device)
    seeds = torch.arange(batch, dtype=torch.int64, device=device) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros(batch, dtype=torch.int64, device=device)

    tokens_bs = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_bs = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device)
    scales_bs = torch.empty((batch, depth, scale_blocks), dtype=torch.float32, device=device)
    valid_bs = torch.empty((batch, depth), dtype=torch.bool, device=device)

    op = PreparedMarkovProposals(
        base, embed, head, pending, tokens_bs, probs_bs, valid_bs,
        state, slots, gens, live, seeds, offsets,
        block_scales=scales_bs,
    )
    op.prepare()
    assert op.norm_op is None
    assert op.block_scaled is True

    # Materialized distribution must be valid and sum to 1.0 within 1e-5 for every live row.
    assert valid_bs[:live_count].all()
    if live_count < batch:
        assert not valid_bs[live_count:].any()
        assert torch.equal(scales_bs[live_count:], torch.zeros_like(scales_bs[live_count:]))
    q_mat = _materialize_block_scaled(probs_bs[:live_count], scales_bs[:live_count])
    assert torch.isfinite(q_mat).all()
    assert (q_mat >= 0).all()
    masses = q_mat.sum(dim=-1)
    assert (masses - 1.0).abs().max().item() < 1e-5

    # Grammar-masked row 2 must have zero probability outside allowed first 512 tokens.
    if batch >= 4 and live_count > 2:
        assert q_mat[2, :, 512:].max().item() == 0.0
        assert (tokens_bs[2] < 512).all()

    # Functional execution reproduces bound outputs bit-for-bit on every live row
    # (and tokens, valid, and zeroed block_scales across every row, live or inactive).
    op_fn = op.functional(session=None)
    tokens_fn = torch.empty_like(tokens_bs)
    probs_fn = torch.empty_like(probs_bs)
    scales_fn = torch.empty_like(scales_bs)
    valid_fn = torch.empty_like(valid_bs)
    op_fn.run(base, pending, tokens_fn, probs_fn, valid_fn, seeds, offsets, block_scales=scales_fn)
    assert torch.equal(tokens_fn, tokens_bs)
    assert torch.equal(probs_fn[:live_count], probs_bs[:live_count])
    assert torch.equal(scales_fn, scales_bs)
    assert torch.equal(valid_fn, valid_bs)


@requires_cuda
@pytest.mark.parametrize("scale", [0.4, 1.2, 2.5, 5.0])
def test_markov_block_scaled_exact_zero_tv_across_entropies(scale):
    """Verify exact self-consistency: Gumbel-Max sampling distribution == stored block-scaled q (0 TV)."""
    device = torch.device("cuda")
    batch, depth, vocab, rank = 16, 4, 4096, 64
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    torch.manual_seed(42 + int(scale * 100))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0

    # Zero transition weights so base logits alone define exact per-step scores at varying entropies.
    base = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device) * scale
    embed = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)
    head = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)
    pending = torch.zeros(batch, dtype=torch.int64, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seeds = torch.arange(batch, dtype=torch.int64, device=device) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros(batch, dtype=torch.int64, device=device)

    tokens = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_bf16 = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device)
    scales = torch.empty((batch, depth, scale_blocks), dtype=torch.float32, device=device)
    valid = torch.empty((batch, depth), dtype=torch.bool, device=device)

    op = PreparedMarkovProposals(
        base, embed, head, pending, tokens, probs_bf16, valid,
        state, slots, gens, live, seeds, offsets, block_scales=scales,
    )
    op.prepare()
    assert valid.all()

    # Exact stored distribution q_stored = exp_bf16.float() * block_scales.
    q_stored = _materialize_block_scaled(probs_bf16, scales)
    assert (q_stored.sum(dim=-1) - 1.0).abs().max().item() < 1e-5

    # Exact sampling distribution implied by Gumbel-Max on log_q = block_max + log(exp_bf16):
    # softmax(log_q) must equal q_stored to FP32 rounding (exact 0 output TV under speculative verify).
    blocks = base.view(batch, depth, scale_blocks, MARKOV_SCALE_BLOCK)
    block_max = blocks.amax(dim=-1, keepdim=True).expand_as(blocks).reshape(batch, depth, vocab)
    exp_q = probs_bf16.float()
    log_q = torch.where(exp_q > 0.0, block_max + torch.log(exp_q.clamp_min(1e-45)), float("-inf"))
    q_sampled = torch.softmax(log_q.double(), dim=-1).float()
    tv = 0.5 * (q_sampled - q_stored).abs().sum(dim=-1)
    assert tv.max().item() < 1e-6

    # Also verify exact token identity: running FP32 PreparedMarkovProposals on log_q directly
    # produces the exact same sampled token IDs!
    tokens_ref = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_ref = torch.empty((batch, depth, vocab), dtype=torch.float32, device=device)
    valid_ref = torch.empty((batch, depth), dtype=torch.bool, device=device)
    op_ref = PreparedMarkovProposals(
        log_q.contiguous(), embed, head, pending, tokens_ref, probs_ref, valid_ref,
        state, slots, gens, live, seeds, offsets,
    )
    op_ref.prepare()
    assert torch.equal(tokens, tokens_ref)


@requires_cuda
def test_markov_block_scaled_invalid_logits_and_partial_active_depth():
    device = torch.device("cuda")
    batch, depth, active_depth, vocab, rank = 8, 7, 4, 2048, 64
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    torch.manual_seed(77)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    base = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    base[0, 1, 17] = float("nan")
    base[1, 0, 5] = float("inf")
    embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.1
    head = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.1
    pending = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seeds = torch.arange(batch, dtype=torch.int64, device=device) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros(batch, dtype=torch.int64, device=device)

    tokens = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device)
    scales = torch.full((batch, depth, scale_blocks), 99.0, dtype=torch.float32, device=device)
    valid = torch.empty((batch, depth), dtype=torch.bool, device=device)

    op = PreparedMarkovProposals(
        base, embed, head, pending, tokens, probs, valid,
        state, slots, gens, live, seeds, offsets,
        proposal_capacity=active_depth,
        block_scales=scales,
    )
    op.prepare()

    assert not valid[0, 1].item()
    assert not valid[1, 0].item()
    assert not valid[:, active_depth:].any()
    assert torch.equal(scales[0, 1], torch.zeros(scale_blocks, device=device))
    assert torch.equal(scales[1, 0], torch.zeros(scale_blocks, device=device))
    assert torch.equal(scales[:, active_depth:], torch.zeros((batch, depth - active_depth, scale_blocks), device=device))
    assert valid[2:, :active_depth].all()
    q_ok = _materialize_block_scaled(probs[2:, :active_depth], scales[2:, :active_depth])
    assert (q_ok.sum(dim=-1) - 1.0).abs().max().item() < 1e-5


@requires_cuda
@pytest.mark.parametrize("mode", ["dense", "compact", "chunked"])
def test_cuda_graph_end_to_end_block_scaled_verify_bit_exact_vs_fp32_materialized(mode):
    device = torch.device("cuda")
    batch, width, vocab, rank = 16, 6, 8192, 128
    depth = width - 1
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    torch.manual_seed(2026 + hash(mode) % 1000)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    state.seed.copy_(torch.arange(500, 500 + batch, dtype=torch.int64, device=device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros(batch, dtype=torch.int64, device=device)
    limits = torch.tensor([width if i % 3 else max(2, width - 2) for i in range(batch)], dtype=torch.int32, device=device)

    base = torch.randn((batch, depth, vocab), dtype=torch.bfloat16, device=device) * 1.8
    embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.15
    head = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.15
    pending = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)

    tokens = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_bf16 = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device)
    scales = torch.empty((batch, depth, scale_blocks), dtype=torch.float32, device=device)
    draft_valid = torch.empty((batch, depth), dtype=torch.bool, device=device)

    prop_op = PreparedMarkovProposals(
        base, embed, head, pending, tokens, probs_bf16, draft_valid,
        state, slots, gens, live, seeds, offsets, block_scales=scales,
    )
    prop_op.prepare()

    target_dense = torch.softmax(torch.randn((batch, width, vocab), device=device) * 1.8, dim=-1).contiguous()
    target_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    q_fp32 = _materialize_block_scaled(probs_bf16, scales).contiguous()

    # Reference FP32 verification on the exact materialized distribution.
    rng_ref = SpeculativeRngState.allocate(device, capacity=batch)
    ref_verify = PreparedStochasticVerification(
        q_fp32, tokens, target_dense, state, slots, gens, live,
        rng=rng_ref, draft_valid=draft_valid, target_valid=target_valid,
        token_limits=limits, consume_inputs=True,
    )
    ref_verify.prepare()
    ref_out = ref_verify()

    rng_bs = SpeculativeRngState.allocate(device, capacity=batch)
    if mode == "dense":
        bs_verify = PreparedStochasticVerification(
            probs_bf16, tokens, target_dense, state, slots, gens, live,
            rng=rng_bs, draft_valid=draft_valid, target_valid=target_valid,
            token_limits=limits, consume_inputs=True, draft_block_scales=scales,
        )
        bs_verify.prepare()
        # Capture and replay inside a CUDA graph!
        graph = torch.cuda.CUDAGraph()
        bs_verify()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            prop_op()
            bs_verify()
        graph.replay()
        torch.cuda.synchronize()
        bs_out = bs_verify.output
    elif mode == "compact":
        # Pack active positions into a compact 2D target tensor.
        compact_rows_list = []
        sample_indices = torch.full((batch * width,), -1, dtype=torch.int64, device=device)
        sample_limits = limits.clone()
        cursor = 0
        for row in range(batch):
            lim = int(limits[row].item())
            for col in range(lim):
                compact_rows_list.append(target_dense[row, col])
                sample_indices[row * width + col] = cursor
                cursor += 1
        target_compact = torch.stack(compact_rows_list, dim=0).contiguous()
        bs_verify = PreparedStochasticVerification(
            probs_bf16, tokens, target_compact, state, slots, gens, live,
            rng=rng_bs, draft_valid=draft_valid, target_valid=target_valid,
            token_limits=limits, consume_inputs=True,
            sample_indices=sample_indices, sample_limits=sample_limits,
            draft_block_scales=scales,
        )
        bs_verify.prepare()
        graph = torch.cuda.CUDAGraph()
        bs_verify()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            prop_op()
            bs_verify()
        graph.replay()
        torch.cuda.synchronize()
        bs_out = bs_verify.output
    else:
        chunk_batch = 4
        target_chunks = [
            target_dense[b0:b0 + chunk_batch].contiguous()
            for b0 in range(0, batch, chunk_batch)
        ]
        valid_chunks = [
            target_valid[b0:b0 + chunk_batch].contiguous()
            for b0 in range(0, batch, chunk_batch)
        ]
        bs_verify = PreparedStochasticVerification(
            probs_bf16, tokens, target_chunks[0], state, slots, gens, live,
            rng=rng_bs, draft_valid=draft_valid, target_valid=valid_chunks[0],
            token_limits=limits, consume_inputs=True, chunk_batch=chunk_batch,
            draft_block_scales=scales,
        )
        bs_verify.prepare()
        bs_verify_fn = bs_verify.functional()
        scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in bs_verify_fn.layout.items()}
        bs_out = SpeculativeAcceptance.allocate(batch, width, device)

        def _run_chunked():
            prop_op()
            for chunk_idx, b0 in enumerate(range(0, batch, chunk_batch)):
                bs_verify_fn.run_chunk(
                    scratch, probs_bf16, target_chunks[chunk_idx], valid_chunks[chunk_idx],
                    row_offset=b0, out=bs_out, drafts=tokens, draft_valid=draft_valid,
                    token_limits=limits, draft_block_scales=scales,
                )

        # Warm up, capture the full proposal + chunked verification loop in a CUDA graph,
        # poison outputs, and replay to prove graph-captured bit-exactness.
        _run_chunked()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_chunked()
        bs_out.token_ids.fill_(-99)
        bs_out.valid.zero_()
        graph.replay()
        torch.cuda.synchronize()

    assert torch.equal(bs_out.valid, ref_out.valid)
    assert bs_out.valid.all()
    assert torch.equal(bs_out.token_ids, ref_out.token_ids)
    assert torch.equal(bs_out.accepted_drafts, ref_out.accepted_drafts)
    assert torch.equal(bs_out.proposed_count, ref_out.proposed_count)
    assert torch.equal(bs_out.offered_drafts, ref_out.offered_drafts)
    assert torch.equal(bs_out.rng_increment, ref_out.rng_increment)
    assert torch.allclose(bs_out.survival, ref_out.survival, atol=1e-6, rtol=1e-6)

    # Corrupting block scales (negative / NaN / half mass) is caught by CUDA validator.
    if mode == "dense":
        scales_bad = scales.clone()
        scales_bad[0, 0, 0] = -0.1
        scales_bad[1, 0, 0] = float("nan")
        scales_bad[2, 0] *= 0.5
        bad_verify = PreparedStochasticVerification(
            probs_bf16, tokens, target_dense, state, slots, gens, live,
            rng=SpeculativeRngState.allocate(device, capacity=batch),
            draft_valid=draft_valid, target_valid=target_valid,
            token_limits=limits, consume_inputs=True, draft_block_scales=scales_bad,
        )
        bad_verify.prepare()
        bad_out = bad_verify()
        assert bad_out.valid[:3].tolist() == [False, False, False]
        assert bad_out.valid[3:].all()


def test_can_fuse_markov_b6_second_recipe_and_split_storage_default():
    from hyperflare_recipes.recipes.deepseek41.config import (
        _split_proposal_storage_bytes,
        split_speculative_storage_bytes,
    )

    # Second-recipe BF16 Markov head geometry (non-129280 vocab, rank 64) fuses at b=6 (even)
    # and rejects odd batches > 1 or non-contiguous heads.
    second_recipe_head = torch.empty((152_064, 64), dtype=torch.bfloat16)
    owner = SimpleNamespace(
        block_proposal_broadcast=True,
        markov_runtime=None,
        weights=SimpleNamespace(draft=SimpleNamespace(markov_head=second_recipe_head)),
    )
    assert _can_fuse_markov_proposals(
        owner, 6, 5, sparse_verification=False, vocabulary_parallel=False, has_markov=True,
    )
    assert not _can_fuse_markov_proposals(
        owner, 5, 5, sparse_verification=False, vocabulary_parallel=False, has_markov=True,
    )
    noncontig_owner = SimpleNamespace(
        block_proposal_broadcast=True,
        markov_runtime=None,
        weights=SimpleNamespace(draft=SimpleNamespace(markov_head=second_recipe_head.t())),
    )
    assert not _can_fuse_markov_proposals(
        noncontig_owner, 6, 5, sparse_verification=False, vocabulary_parallel=False, has_markov=True,
    )

    # Default split_speculative_storage_bytes matches _split_proposal_storage_bytes(block_scaled=False).
    kwargs = dict(
        world_size=4,
        max_concurrency=32,
        widths=(1, 6),
        draft_tokens=5,
        token_capacity=128,
        graph_budget=64,
        speculative_schedule="split",
        dp_ep=True,
    )
    default_bytes = split_speculative_storage_bytes(**kwargs)
    fp32_bytes = split_speculative_storage_bytes(**kwargs, block_scaled_probabilities=False)
    bf16_bytes = split_speculative_storage_bytes(**kwargs, block_scaled_probabilities=True)
    assert default_bytes == fp32_bytes
    assert bf16_bytes < fp32_bytes
    assert _split_proposal_storage_bytes(32, 6, 129_280) == _split_proposal_storage_bytes(
        32, 6, 129_280, block_scaled_probabilities=False,
    )


@requires_cuda
def test_b6_second_recipe_bf16_markov_fused_vs_unfused_smoke():
    """Verify b=6 fused Markov proposals on a second-recipe BF16 geometry (vocab=152064, rank=64)."""
    device = torch.device("cuda")
    batch, width, vocab, rank = 6, 5, 152_064, 64
    depth = width - 1
    scale_blocks = triton.cdiv(vocab, MARKOV_SCALE_BLOCK)
    torch.manual_seed(6152064)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    state.seed.copy_(torch.arange(900, 900 + batch, dtype=torch.int64, device=device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones(batch, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.zeros(batch, dtype=torch.int64, device=device)

    base = torch.randn((batch, depth, vocab), dtype=torch.bfloat16, device=device) * 1.6
    embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.15
    head = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.15
    pending = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)

    # Fused FP32 probabilities at b=6.
    tok_fp32 = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_fp32 = torch.empty((batch, depth, vocab), dtype=torch.float32, device=device)
    valid_fp32 = torch.empty((batch, depth), dtype=torch.bool, device=device)
    op_fp32 = PreparedMarkovProposals(
        base, embed, head, pending, tok_fp32, probs_fp32, valid_fp32,
        state, slots, gens, live, seeds, offsets,
    )
    op_fp32.prepare()
    op_fp32()

    # Fused block-scaled BF16 probabilities at b=6.
    tok_bs = torch.empty((batch, depth), dtype=torch.int64, device=device)
    probs_bf16 = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device)
    scales = torch.empty((batch, depth, scale_blocks), dtype=torch.float32, device=device)
    valid_bs = torch.empty((batch, depth), dtype=torch.bool, device=device)
    op_bs = PreparedMarkovProposals(
        base, embed, head, pending, tok_bs, probs_bf16, valid_bs,
        state, slots, gens, live, seeds, offsets, block_scales=scales,
    )
    op_bs.prepare()
    op_bs()
    torch.cuda.synchronize()

    assert valid_fp32.all() and valid_bs.all()
    assert torch.equal(tok_fp32, tok_bs)

    # Unfused reference: sequentially compute base + embed[prev] @ head.T and softmax in FP32.
    prev = pending
    head_f32 = head.float()
    embed_f32 = embed.float()
    for step in range(depth):
        transition = embed_f32[prev] @ head_f32.T
        ref_probs = torch.softmax(base[:, step].float() + transition, dim=-1)
        assert (probs_fp32[:, step] - ref_probs).abs().max().item() < 2e-5
        mat_bs = _materialize_block_scaled(probs_bf16[:, step : step + 1], scales[:, step : step + 1]).squeeze(1)
        tv_distance = 0.5 * (mat_bs - ref_probs).abs().sum(dim=-1).max().item()
        assert tv_distance < 2e-3
        prev = tok_fp32[:, step]
