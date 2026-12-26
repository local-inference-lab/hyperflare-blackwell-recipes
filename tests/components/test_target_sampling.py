# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare conditional target filtering with Recipes and the installed FlashInfer."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
from hyperflare_recipes.components.target_sampling_kernel import distribution
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, SpeculationParameters
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward


@pytest.mark.parametrize("mtp_only", [True, False])
def test_target_policy(mtp_only):
    base = DeepSeek41Parameters(speculation=SpeculationParameters(7, mtp_only=mtp_only))
    offload = replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True))
    enabled = replace(offload, fuse_target_sampling=True)

    def policy(params, world=1, trellis=True):
        return params.resolve_policy(world_size=world, trellismx=trellis)

    before, after = policy(offload), policy(enabled)
    assert not before.decode.fuse_target_sampling
    assert after.decode.fuse_target_sampling
    assert build_forward_namespace(None, before) == {}
    assert build_forward_namespace(None, after) == {"fuse_target_sampling": True}
    both = policy(replace(enabled, fuse_chain_checks=True))
    assert build_forward_namespace(None, both) == {"fuse_target_sampling": True, "fuse_chain_checks": True}
    assert before.target_weight_layout_fingerprint() == after.target_weight_layout_fingerprint()
    assert before.draft_weight_layout_fingerprint() == after.draft_weight_layout_fingerprint()
    assert not policy(enabled, world=2).decode.fuse_target_sampling
    assert not policy(enabled, trellis=False).decode.fuse_target_sampling
    assert not policy(replace(base, fuse_target_sampling=True)).decode.fuse_target_sampling
    assert not policy(replace(enabled, speculation=None)).decode.fuse_target_sampling
    with pytest.raises(TypeError, match="fuse_target_sampling"):
        replace(offload, fuse_target_sampling=1)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("batch,width,packed", [(1, 1, None), (1, 8, None), (4, 4, 12), (16, 8, 64)])
@torch.no_grad()
def test_target_replay(batch, width, packed, monkeypatch):
    device, vocab = torch.device("cuda:0"), 129280
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row in range(batch):
        state.admit(row, RequestAdmission(generation=7, seed=101 + row, max_new_tokens=20,
                                         eos_token_ids=()), [1, 2, 2])
    state.top_k.zero_()
    state.parameters[:, :2] = 1.
    generator = torch.Generator(device=device).manual_seed(43)
    shape = (packed, vocab) if packed else (batch, width, vocab)
    logits = torch.randn(shape, device=device, generator=generator)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.full((1,), batch, device=device, dtype=torch.int32)
    limits = torch.full_like(slots, width)
    candidates = torch.full((batch, width + 1), 2, device=device, dtype=torch.int64)[:, :width - 1]
    options, runtime = {}, {}
    if packed:
        index = torch.arange(batch * width, device=device) % packed
        offsets = slots * width
        options.update(sample_indices=index, batch=batch, width=width)
        runtime.update(sample_indices=index, row_offsets=offsets)
        # Emulate an already delivered mask without an external grammar producer.
        gd = SimpleNamespace(
            max_packed_rows=packed,
            row_mask_index=torch.full((packed,), -1, device=device, dtype=torch.int32),
            masks=torch.full((packed, vocab // 32 + 4), -1, device=device, dtype=torch.int32),
        )

    def prepare(fuse):
        op = PreparedSpeculativeDistributions(
            logits, state, slots, epochs, live, candidates.contiguous(), token_limits=limits,
            fuse_target_sampling=fuse, **options,
        )
        assert op.fuse_target_sampling == fuse
        op.prepare()
        op.functional(dynamic_inputs=True)
        if packed:
            op.grammar_delivery = gd
            op._has_row_offsets = True
        return op, {k: torch.empty(s, dtype=t, device=device) for k, (s, t) in op.layout.items()}

    reference, expected = prepare(False)
    fused, actual = prepare(True)

    def run(op, scratch):
        op.run(scratch, logits, candidates=candidates, slots=slots, generations=epochs,
               live_rows=live, token_limits=limits, **runtime)

    def forward():
        run(fused, actual)

    def compare():
        run(reference, expected)
        assert torch.equal(expected["valid"], actual["valid"])
        a, b = expected["probabilities"], actual["probabilities"]
        mismatch = a.view(torch.int32) != b.view(torch.int32)
        assert not mismatch.any(), (mismatch.sum().item(), (a - b).abs().max().item())

    # A silent fallback would make the reference comparison tautological.
    calls = []

    def record(*args):
        calls.append(args)
        distribution(*args)

    with monkeypatch.context() as patch:
        patch.setattr("hyperflare_recipes.components.target_sampling_kernel.distribution", record)
        forward()
    assert len(calls) == 1
    compare()

    args = list(calls[0])
    args[-2] = args[-2][:1]
    with pytest.raises(RuntimeError, match="workspace too small"):
        distribution(*args)
    args = list(calls[0])
    args[-5] = args[-6]
    with pytest.raises(RuntimeError, match="overlapping writable"):
        distribution(*args)
    args = list(calls[0])
    args[0] = torch.empty(logits.numel() + 1, device=device, dtype=logits.dtype)[1:].view_as(logits)
    with pytest.raises(RuntimeError, match="aligned to 16 bytes"):
        distribution(*args)
    torch._dynamo.reset()
    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    def replay():
        actual["probabilities"].fill_(float("nan"))
        actual["valid"].copy_(~expected["valid"])
        actual["top_p_workspace"].fill_(255)
        graph.replay()
        compare()

    replay()
    assert actual["valid"].all()
    if batch == width == 1:
        # Both exponentials are normal. Only the second product with the
        # softmax reciprocal is subnormal and must be flushed to zero.
        saved = logits.clone()
        logits.zero_()
        for score, retained in ((-75., True), (-80., False)):
            logits[0, 0, -1] = score
            replay()
            assert actual["valid"].all()
            assert (actual["probabilities"][0, 0, -1] > 0).item() == retained
        logits.copy_(saved)
    # Change exactly one condition per replay while every request is live.
    score = logits.reshape(-1, vocab)[0, -1]
    original = score.clone()
    for value in (float("nan"), float("inf")):
        score.fill_(value)
        replay()
        assert not actual["valid"][0, 0]
    score.copy_(original)
    epochs[0] += 1
    replay()
    assert not actual["valid"][0].any()
    epochs[0] -= 1
    if width > 1:
        candidates[0, 0] = vocab
        replay()
        assert actual["valid"][0, 0] and not actual["valid"][0, 1:].any()
        candidates[0, 0] = 2
    state.parameters[:] = torch.tensor([0.83, 0.91, 0.07, 1.125, 0.25, -0.125], device=device)
    state.top_k[::2] = 17
    logits[..., 1:4] = 8.
    if packed:
        gd.row_mask_index[0] = packed - 1
        gd.masks[-1, 0] = 0
        gd.row_mask_index[1] = packed
        index[-1] = -1
        limits[-1] = 2
    replay()
    state.top_k.fill_(1)
    state.parameters[:, :3] = torch.tensor([1., 1., 0.], device=device)
    logits[..., -3:] = 16.
    replay()
    assert (actual["probabilities"][0, 0, -3:] > 0).all()
    if packed:
        epochs[-1] += 1
        slots[2] = slots[1]
        candidates[0, 0] = vocab
        live.fill_(batch - 1)
    state.grammar_enabled[0] = 1
    state.grammar_mask[0].zero_()
    logits.reshape(-1, vocab)[0, -1] = float("nan")
    replay()
    assert not actual["valid"][0].any()
    slots.fill_(-1)
    replay()
    assert not actual["valid"].any()
