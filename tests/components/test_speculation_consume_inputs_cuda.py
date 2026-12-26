# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact parity for fused Triton probability validation and in-place masking."""

import os
from dataclasses import replace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from hyperflare_recipes.components.speculation import (
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from tests.components.probability_mask_reference import FunctionalVerificationReference

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


# complete snapshot under the same compiler and FlashInfer draw reservation.
@pytest.mark.parametrize("limited,init_consume_inputs,fused,width,vocab,strided", [
    (limited, consume, False, 4, 256, False) for limited in (False, True) for consume in (False, True)
] + [(True, True, True, 4, 256, False), (True, True, True, 4, 256, True),
     (True, False, True, 8, 129280, False)])
@torch.no_grad()
def test_consume_inputs_matches_reference_compiled_and_captured(
    limited, init_consume_inputs, fused, width, vocab, strided
):
    batch = 4
    device = torch.device("cuda:0")
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row in range(batch):
        state.admit(
            row,
            RequestAdmission(generation=7, seed=101 + row, max_new_tokens=20, eos_token_ids=()),
            [1, 2],
        )
    generator = torch.Generator(device=device).manual_seed(73)
    q = torch.rand((batch, width - 1, vocab), generator=generator, device=device)
    q[..., 0] = -0.0
    q /= q.sum(-1, keepdim=True)
    p = torch.rand((batch, width, vocab), generator=generator, device=device)
    p[..., 1] = -0.0
    p /= p.sum(-1, keepdim=True)
    q[1, 1, 7] = float("nan")
    p[2, 0, 9] = -1e-5
    if limited:
        q[3, 1:] = float("nan")
        p[3, 2:] = float("inf")
    ids = torch.randint(0, vocab, (batch, width - 1), device=device, dtype=torch.int64)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    limits = torch.tensor([width, width, width, 2], device=device, dtype=torch.int32) if limited else None
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.fill_(44)

    ref = FunctionalVerificationReference(
        q.clone(), ids, p.clone(), state, slots, epochs, live, rng=rng, token_limits=limits
    )
    ref.prepare()
    torch._dynamo.reset()

    def ref_forward():
        ref()

    ref_call = compile_forward(ref_forward)
    ref_call()
    torch.cuda.synchronize()
    expected = {name: tensor.cpu().clone() for name, tensor in vars(ref.output).items()}

    def column(source):
        if not strided:
            return source
        # Odd indices hold zeros, including the gap before the second seed.
        data = torch.zeros(2 * source.numel(), device=device, dtype=source.dtype)
        return data[::2].copy_(source)

    requests = replace(state, generation=column(state.generation), status=column(state.status),
                       seed=column(state.seed)) if strided else state
    op = PreparedStochasticVerification(
        q.clone(),
        ids,
        p.clone(),
        requests,
        slots,
        epochs,
        live,
        rng=rng,
        token_limits=limits,
        consume_inputs=init_consume_inputs,
        fuse_chain_checks=fused,
    )
    assert op.fuse_chain_checks == fused
    if init_consume_inputs:
        assert "safe_draft_probs" not in op.layout
        assert "safe_target_probs" not in op.layout
        assert op.inplace_mask is True
        assert op.dummy is None
    op.prepare()
    if init_consume_inputs:
        torch.cuda.synchronize(device)
        for name, expected_tensor in expected.items():
            actual_tensor = getattr(op.output, name).cpu()
            if actual_tensor.is_floating_point():
                torch.testing.assert_close(actual_tensor, expected_tensor, atol=1e-6, rtol=1e-6)
            else:
                assert torch.equal(actual_tensor, expected_tensor), (limited, name)
    op.functional()
    run_slots, run_epochs, run_limits = column(slots), column(epochs), column(limits)
    if strided:
        op.rng = SpeculativeRngState(column(rng.generation), column(rng.target_offset))
    scratch = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(
            batch, width, vocab, consume_inputs=True
        ).items()
    }
    q_in = q.clone()
    p_in = p.clone()
    q_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    p_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    out_buf = {
        name: torch.empty_like(tensor, device=device)
        for name, tensor in expected.items()
    }

    def forward():
        res = op.run(
            scratch,
            q_in,
            p_in,
            p_valid,
            drafts=ids,
            draft_valid=q_valid,
            slots=run_slots,
            generations=run_epochs,
            token_limits=run_limits,
            disjoint=True,
            consume_inputs=True,
        )
        for name, tensor in out_buf.items():
            tensor.copy_(getattr(res, name))

    torch._dynamo.reset()
    call = compile_forward(forward)
    q_in.copy_(q)
    p_in.copy_(p)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    q_in.copy_(q)
    p_in.copy_(p)
    with torch.cuda.graph(graph):
        call()
    q_in.copy_(q)
    p_in.copy_(p)
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc
    for name, expected_tensor in expected.items():
        assert torch.equal(
            out_buf[name].cpu().contiguous().view(torch.uint8),
            expected_tensor.contiguous().view(torch.uint8),
        ), (limited, name)
    if fused:
        for name in ("seed_bits", "offset"):
            assert torch.equal(scratch[name], getattr(ref, name)), name
        # Share a slot across two live generations. The stale entry cannot
        # invalidate the other. Equal generations must invalidate both.
        slots[1] = 0
        ids[0, -1] = vocab
        ids[3, 0] = 0
        rng.generation[0] = 6
        for generation, length, valid in (
            (6, width - 1, [True, False, False, True]),
            (7, width - 1, [False, False, False, True]),
            (6, width, [False, False, False, True]),
        ):
            epochs[1] = generation
            limits[0] = length
            if strided:
                run_slots.copy_(slots)
                run_epochs.copy_(epochs)
                run_limits.copy_(limits)
                op.rng.generation.copy_(rng.generation)
            ref_call()
            q_in.copy_(q)
            p_in.copy_(p)
            graph.replay()
            assert out_buf["valid"].tolist() == valid
            for name, tensor in vars(ref.output).items():
                assert torch.equal(out_buf[name].view(torch.uint8), tensor.view(torch.uint8)), name
            for actual, masked in ((q_in, ref.safe_draft_probs), (p_in, ref.safe_target_probs)):
                assert torch.equal(actual.view(torch.uint8), masked.view(torch.uint8))
            for name in ("safe_ids", "seed_bits", "offset", "independent_accepted", "emitted_drafts"):
                assert torch.equal(scratch[name], getattr(ref, name)), name
    graph.reset()
