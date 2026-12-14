# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for speculation memory-profile knobs and draft_sampling NaN rejection."""

import os
import pytest
import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.sampling import DeviceRequestState


def test_speculative_distribution_chunk_width_bounds_scratch_footprint():
    full = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072)
    chunked = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=1)
    assert full["scores"][0] == (1, 8, 131072)
    assert chunked["scores"][0] == (1, 1, 131072)
    assert chunked["probabilities"][0] == (1, 8, 131072)
    assert chunked["packed_top_k"][0] == (1,)
    assert chunked["packed_top_p"][0] == (1,)
    with pytest.raises(ValueError, match="chunk_width"):
        PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=0)


def test_stochastic_verification_inplace_mask_omits_safe_prob_copies():
    copied = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64)
    inplace = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64, inplace_mask=True)
    assert "safe_draft_probs" in copied and "safe_target_probs" in copied
    assert "safe_draft_probs" not in inplace and "safe_target_probs" not in inplace

    requests = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    verification = PreparedStochasticVerification(
        torch.full((2, 2, 32), 1.0 / 32),
        torch.zeros((2, 2), dtype=torch.int64),
        torch.full((2, 3, 32), 1.0 / 32),
        requests,
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([2], dtype=torch.int32),
        rng=rng,
        inplace_mask=True,
    )
    assert verification.probability_masks == ()
    assert verification.dummy is None


@pytest.mark.parametrize("vocab", [64, 70])
def test_stochastic_verification_cpu_block_scaled_reconstruction_is_non_aliasing(monkeypatch, vocab):
    """CPU block-scaled draft reconstruction matches reference and never aliases caller draft_probs."""
    from hyperflare_recipes.components import speculation as speculation_mod

    batch, width, scale_block = 2, 3, 32
    scale_blocks = (vocab + scale_block - 1) // scale_block
    torch.manual_seed(4100 + vocab)

    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    requests.status[:batch] = 1
    requests.generation[:batch] = 1
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch] = 1

    # Construct normalized block-scaled BF16 draft probabilities and FP32 block scales.
    raw = torch.rand((batch, width - 1, vocab), dtype=torch.float32) + 0.05
    raw = raw / raw.sum(dim=-1, keepdim=True)
    scales = torch.empty((batch, width - 1, scale_blocks), dtype=torch.float32)
    scaled_bf16 = torch.empty((batch, width - 1, vocab), dtype=torch.bfloat16)
    for blk in range(scale_blocks):
        lo = blk * scale_block
        hi = min(vocab, lo + scale_block)
        block_max = raw[..., lo:hi].amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scales[..., blk] = block_max.squeeze(-1)
        scaled_bf16[..., lo:hi] = (raw[..., lo:hi] / block_max).to(torch.bfloat16)
    # Renormalize scales so reconstructed mass == 1.0 within tolerance.
    recon_ref = scaled_bf16.float() * scales.repeat_interleave(scale_block, dim=-1)[..., :vocab]
    scales = scales / recon_ref.sum(dim=-1, keepdim=True)
    recon_ref = scaled_bf16.float() * scales.repeat_interleave(scale_block, dim=-1)[..., :vocab]

    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    target_probs = recon_ref.new_full((batch, width, vocab), 1.0 / vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones(batch, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)

    captured_draft_probs: list[torch.Tensor] = []

    def _stub_verify_chain(draft_p, ids, target_p, indep, emitted, *, seed, offset):
        captured_draft_probs.append(draft_p.clone())
        emitted.fill_(width - 1)
        return torch.zeros((batch, width), dtype=torch.int64), indep, emitted

    monkeypatch.setattr(speculation_mod, "verify_chain", _stub_verify_chain)

    verification = PreparedStochasticVerification(
        scaled_bf16,
        draft_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        rng=rng,
        draft_block_scales=scales,
        draft_scale_block=scale_block,
    )
    verification._prepared = True
    bf16_before = scaled_bf16.clone()
    out_bf16 = verification()
    assert out_bf16.valid.all()
    assert torch.equal(scaled_bf16, bf16_before), "BF16 draft_probs mutated in place"
    assert torch.equal(captured_draft_probs[-1], recon_ref)

    # Even if a caller/future invariant changes draft_prob_dtype to FP32, the
    # in-place `.mul_` must copy first and leave caller storage untouched.
    fp32_caller = scaled_bf16.float().contiguous()
    fp32_before = fp32_caller.clone()
    assert not torch.equal(fp32_before, recon_ref), "scales must alter values so aliasing is observable"

    verification.draft_prob_dtype = torch.float32
    verification.draft_probs = fp32_caller
    out_fp32 = verification()
    assert out_fp32.valid.all()
    assert torch.equal(fp32_caller, fp32_before), (
        "FP32 draft_probs aliased and mutated in place"
    )
    assert torch.equal(captured_draft_probs[-1], recon_ref)


def test_stochastic_verification_cpu_block_scaled_guard_handles_meta_fake_and_aliasing(monkeypatch):
    """Block-scaled reconstruction guard survives meta/FakeTensor tracing and fails closed on aliasing."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import speculation as speculation_mod

    batch, width, vocab, scale_block = 2, 3, 64, 32
    scale_blocks = vocab // scale_block

    def _stub_verify_chain(draft_p, ids, target_p, indep, emitted, *, seed, offset):
        return torch.zeros((batch, width), dtype=torch.int64, device=draft_p.device), indep, emitted

    monkeypatch.setattr(speculation_mod, "verify_chain", _stub_verify_chain)

    def _build_verification(device: str) -> PreparedStochasticVerification:
        requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
        rng = SpeculativeRngState.allocate(device, capacity=4)
        return PreparedStochasticVerification(
            torch.empty((batch, width - 1, vocab), dtype=torch.bfloat16, device=device),
            torch.zeros((batch, width - 1), dtype=torch.int64, device=device),
            torch.empty((batch, width, vocab), dtype=torch.float32, device=device),
            requests,
            torch.zeros(batch, dtype=torch.int32, device=device),
            torch.ones(batch, dtype=torch.int64, device=device),
            torch.ones((1,), dtype=torch.int32, device=device),
            rng=rng,
            draft_block_scales=torch.ones((batch, width - 1, scale_blocks), dtype=torch.float32, device=device),
            draft_scale_block=scale_block,
        )

    # 1. Meta-device dry run must not false-positive on data_ptr() == 0.
    meta_ver = _build_verification("meta")
    meta_ver._prepared = True
    meta_out = meta_ver()
    assert meta_out.valid.device.type == "meta"

    # 2. FakeTensorMode dry run must neither warn on data_ptr() nor raise
    # (both with torch._subclasses.fake_tensor.is_fake and with FakeTensor fallback).
    with FakeTensorMode():
        fake_ver = _build_verification("cpu")
        fake_ver._prepared = True
        fake_out = fake_ver()
        assert fake_out.valid.shape == (batch,)

    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensor

    with monkeypatch.context() as mp:
        mp.setattr(speculation_mod, "_fake_tensor_mod", SimpleNamespace(FakeTensor=FakeTensor))
        with FakeTensorMode():
            fallback_ver = _build_verification("cpu")
            fallback_ver._prepared = True
            fallback_out = fallback_ver()
            assert fallback_out.valid.shape == (batch,)

    # 3. Real eager CPU tensors are not skipped and forced aliasing raises RuntimeError
    # (not stripped under python -O), including when _fake_tensor_mod is unavailable
    # (ImportError fallback).
    assert not speculation_mod._is_trace_or_fake_tensor(torch.zeros((1,), dtype=torch.float32))

    class _AliasingTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            return self

    real_ver = _build_verification("cpu")
    real_ver._prepared = True
    real_ver.draft_prob_dtype = torch.float32
    real_ver.draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab).as_subclass(_AliasingTensor)
    with pytest.raises(RuntimeError, match="aliased caller storage"):
        real_ver()

    with monkeypatch.context() as mp:
        mp.setattr(speculation_mod, "_fake_tensor_mod", None)
        assert not speculation_mod._is_trace_or_fake_tensor(torch.zeros((1,), dtype=torch.float32))
        meta_no_fake_ver = _build_verification("meta")
        meta_no_fake_ver._prepared = True
        assert meta_no_fake_ver().valid.device.type == "meta"
        with pytest.raises(RuntimeError, match="aliased caller storage"):
            real_ver()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
def test_draft_distribution_rejects_nan_logits():
    device = torch.device("cuda")
    vocab = 8192
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    requests.status[0] = 1
    requests.generation[0] = 1
    requests.top_k[0] = 16
    requests.parameters[0] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device)

    logits = torch.zeros((1, 1, vocab), dtype=torch.float32, device=device)
    logits[0, 0, 5] = 2.0
    logits[0, 0, 5000] = float("nan")
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    generations = torch.tensor([1], dtype=torch.int64, device=device)
    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    prefix = torch.zeros((1, 1), dtype=torch.int64, device=device)
    seed = torch.tensor([123], dtype=torch.int64, device=device)
    offset = torch.tensor([0], dtype=torch.int64, device=device)
    sampled = torch.zeros((1,), dtype=torch.int64, device=device)

    dist = PreparedDraftDistribution(
        logits, requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist.prepare()
    dist()
    assert not bool(dist.valid[0, 0].item()), "NaN draft logit must mark row invalid"

    dist_bound = PreparedDraftDistribution(
        torch.zeros_like(logits), requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist_bound.bind_logits(logits[:, 0].contiguous())
    dist_bound.prepare()
    dist_bound()
    assert not bool(dist_bound.valid[0, 0].item()), "NaN bound draft logit must mark row invalid"
