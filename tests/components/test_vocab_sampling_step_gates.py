# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import sys

import torch


def test_proposal_gates_and_verification_reads_on_cpu():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "gates"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_batched_markov_proposal_prepare_and_execute_on_cpu():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "batched_markov"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_proposal_gates():
    from hyperflare_recipes.components.vocabulary_sampling import _prepare_proposal_step_gates

    limits = torch.tensor([1, 5, 3, 0], dtype=torch.int32)
    valid = torch.ones((4, 7), dtype=torch.bool)
    tokens = torch.full((4, 7), 9, dtype=torch.int64)
    confidence = torch.ones((4, 7))
    gates = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        limits, valid, tokens, confidence, gates,
        None, None, None, None, None,
        BATCH=4, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=4, STEP_PAD=8, HAS_CONFIDENCE=True,
    )
    expected = torch.arange(7)[None, :] < torch.tensor([0, 4, 2, 0])[:, None]
    assert gates[:, 0].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert (gates[:, 1:] == -1).all()
    assert torch.equal(valid, expected)
    assert torch.equal(tokens, 9 * expected)
    assert torch.equal(confidence, expected.float())

    # Liveness enforcement: non-running, stale generation, duplicate slots, and row >= live_rows
    # are masked to zero limits even if nonzero limits remain in Limits.
    limits_live = torch.tensor([3, 8, 8, 8, 8, 8, 0, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1, 2, 3, 3, 4, 5, 6], dtype=torch.int32)
    generations = torch.tensor([7, 7, 99, 7, 7, 7, 7, 7], dtype=torch.int64)
    live_rows = torch.tensor([5], dtype=torch.int32)
    generation = torch.full((8,), 7, dtype=torch.int64)
    status = torch.tensor([1, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    valid8 = torch.ones((8, 7), dtype=torch.bool)
    tokens8 = torch.full((8, 7), 5, dtype=torch.int64)
    conf8 = torch.ones((8, 7))
    gates8 = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        limits_live, valid8, tokens8, conf8, gates8,
        slots, generations, live_rows, generation, status,
        BATCH=8, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=8, STEP_PAD=8,
        CAPACITY=8, RUNNING=1, HAS_CONFIDENCE=True, HAS_LIVENESS=True,
    )
    # Only row 0 is live (limit=3 -> 2 drafts); rows 1 (status=0), 2 (gen mismatch),
    # 3&4 (duplicate slot 3), and 5..7 (row >= live_rows) must all be forced to 0 drafts.
    expected8 = torch.arange(7)[None, :] < torch.tensor([2, 0, 0, 0, 0, 0, 0, 0])[:, None]
    assert gates8[:, 0].tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert torch.equal(valid8, expected8)
    assert torch.equal(tokens8, 5 * expected8)
    assert torch.equal(conf8, expected8.float())

    # BATCH=1 edge case with all-inactive limit=0 and HAS_LIVENESS=True.
    v1 = torch.ones((1, 7), dtype=torch.bool)
    t1 = torch.full((1, 7), 4, dtype=torch.int64)
    g1 = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        torch.tensor([0], dtype=torch.int32), v1, t1, None, g1,
        torch.tensor([0], dtype=torch.int32), torch.tensor([7], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32), generation, status,
        BATCH=1, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=1, STEP_PAD=8,
        CAPACITY=8, RUNNING=1, HAS_CONFIDENCE=False, HAS_LIVENESS=True,
    )
    assert g1[:, 0].tolist() == [0] * 7
    assert not v1.any()
    assert (t1 == 0).all()


    # Truncated ACTIVE_STEPS < WIDTH clamps drafts to ACTIVE_STEPS and clears unexecuted tail slots.
    v_trunc = torch.ones((4, 7), dtype=torch.bool)
    t_trunc = torch.full((4, 7), 9, dtype=torch.int64)
    c_trunc = torch.ones((4, 7))
    g_trunc = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        torch.tensor([8, 3, 1, 0], dtype=torch.int32), v_trunc, t_trunc, c_trunc, g_trunc,
        None, None, None, None, None,
        BATCH=4, WIDTH=7, ACTIVE_STEPS=4, BATCH_PAD=4, STEP_PAD=8, HAS_CONFIDENCE=True,
    )
    expected_trunc = torch.arange(7)[None, :] < torch.tensor([4, 2, 0, 0])[:, None]
    assert g_trunc[:4, 0].tolist() == [1, 1, 1, 1]
    assert (g_trunc[4:, 0] == -1).all()
    assert torch.equal(v_trunc, expected_trunc)
    assert torch.equal(t_trunc, 9 * expected_trunc)
    assert torch.equal(c_trunc, expected_trunc.float())


def _check_verification_masks_skipped_proposals():
    from hyperflare_recipes.components.vocabulary_sampling import _distribution_masses, _selected_records

    target = torch.full((2, 4, 4), 0.25)
    draft = torch.full((2, 3, 4), torch.nan)
    draft[0, 0].fill_(0.25)
    draft_tokens = torch.zeros((2, 3), dtype=torch.int64)
    draft_masses = draft.sum(dim=-1, keepdim=True)
    target_masses = target.sum(dim=-1, keepdim=True)
    limits = torch.tensor([2, 1], dtype=torch.int32)
    records = torch.empty((2, 16))
    partials = torch.empty((2, 4, 3))
    _distribution_masses[(1, 8)](
        target, draft, partials, limits, LOCAL=4, WIDTH=4, BLOCKS=1, BLOCK=4, HAS_LIMITS=True,
    )
    for precomputed in (True, False):
        _selected_records[(2,)](
            torch.zeros(1, dtype=torch.int32), target, draft, draft_tokens,
            partials, target_masses, draft_masses, records, limits, None, None,
            LOCAL=4, WIDTH=4, BLOCKS=1, PAD=1, WORDS=16, PRECOMPUTED_MASSES=precomputed, HAS_LIMITS=True,
        )
        torch.testing.assert_close(records[:, 4:8], torch.tensor([[0.25, 0., 0., 0.], [0., 0., 0., 0.]]))
        torch.testing.assert_close(records[:, 8:12], torch.tensor([[1., 1., 0., 0.], [1., 0., 0., 0.]]))
        torch.testing.assert_close(records[:, 12:16], torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]]))


def _check_packed_target_scores():
    from hyperflare_recipes.components.vocabulary_sampling import _score_tiles

    # This shard owns IDs 32..63. Graph lanes 0 and 1 map to slots 1 and 0.
    scores = torch.arange(32).float().expand(2, 2, -1).contiguous()
    retained = torch.full_like(scores, torch.nan)
    partials = torch.empty(4, 6)
    # Slot 1 allows only token 33 (bit 1) in the 2-D position-0 mask, while packed_grammar_mask
    # allows tokens {33, 62} at position 0 and exclusively token 37 (bit 5, disjoint from slot 1)
    # at position 1. Packed verification masks must replace the 2-D slot mask across all positions.
    slot_words = torch.tensor([[-1, -1], [-1, 1 << 1]], dtype=torch.int32)
    packed = torch.zeros(2, 3, 2, dtype=torch.int32)
    packed[0, 0, 1] = (1 << 1) | (1 << 30)
    packed[0, 1, 1] = 1 << 5
    packed[1, 0, 1] = -(1 << 31)
    epochs = torch.ones(2, dtype=torch.int64)
    _score_tiles[(1, 4)](
        torch.tensor([32], dtype=torch.int32), scores, retained, partials, None, None, None, None,
        torch.zeros(2, 1, dtype=torch.int64), torch.zeros(2, 64, dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int32), epochs, torch.tensor([2], dtype=torch.int32),
        epochs, torch.ones(2, dtype=torch.int32), torch.tensor([[1., 1., 0., 1., 0., 0.]] * 2),
        torch.zeros(2, dtype=torch.int32), slot_words, torch.tensor([0, 1], dtype=torch.int32),
        packed, None, None, torch.tensor([2, 1], dtype=torch.int32), None, None, None,
        64, 32, 64, 2, LOCAL=32, VOCAB=64, WIDTH=2, DRAFTS=1, PREFIX=1, BLOCKS=1, CAPACITY=2,
        BATCH=2, RUNNING=1, MARKOV=False, RANK=64, FP8=False, SAMPLE=False, STEP=0, BLOCK=32,
        HAS_LIMITS=True, GRAMMAR_WIDTH=3,
    )
    expected = torch.full((3, 32), -torch.inf)
    expected[0, [1, 30]] = torch.tensor([1., 30.])
    expected[1, 5] = 5.
    expected[2, 31] = 31.
    assert torch.equal(retained.view(-1, 32)[:3], expected)
    assert retained[1, 1].isnan().all()
    assert torch.equal(partials[:3, 0], expected.amax(-1))
    assert partials[:3, 3].tolist() == [62., 37., 63.]


def _check_batched_markov_prepare_and_execute():
    import inspect
    from types import SimpleNamespace

    import triton
    import triton.language as tl
    from ignition.components.sampling import DeviceRequestState, RUNNING

    from hyperflare_recipes.components import markov_sampling as ms
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head

    # Triton's interpreter resolves `tl` from the decorated function's module globals.
    globals()["tl"] = tl

    @triton.jit
    def _interp_log1p(x):
        return tl.log(1.0 + x)

    torch.manual_seed(7)
    batch, width, vocab, rank = 2, 2, 32, 64
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]] * 4))
    # Distinct per-slot grammar masks verify `mask_stride` (the final positional argument in
    # _score_tiles_markov_batched's 27-arg ABI) reaches the kernel unshifted.
    state.grammar_mask.zero_()
    state.grammar_mask[0, 0] = (1 << 2) | (1 << 7)
    state.grammar_mask[1, 0] = (1 << 5) | (1 << 13)
    state.grammar_enabled.zero_()
    state.grammar_enabled[:2] = 1

    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    # Use zero embeddings so Triton 3.8's CPU interpreter (whose bf16 tl.dot operates on raw
    # uint16 bit patterns) contributes exact 0.0 bias while still executing the tl.dot loop,
    # FP8 HeadScale load, grammar mask indexing, liveness, token limits, and _token_noise.
    embedding = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head_bf16 = torch.randn((vocab, rank), dtype=torch.bfloat16)
    head_fp8 = fp8_markov_head(head_bf16)
    pending = torch.tensor([3, 11], dtype=torch.int64)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = torch.full((batch,), 5, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    seeds = torch.tensor([17, 29], dtype=torch.int64)
    offsets = torch.tensor([0, 4], dtype=torch.int64)
    token_limits = torch.tensor([3, 2], dtype=torch.int32)

    orig_prepare = vs.prepare_triton
    orig_libdevice = ms.libdevice
    try:
        # Triton's CPU interpreter does not implement CUDA libdevice.log1p; substitute tl.log(1 + x)
        # solely for CPU interpreter execution of _token_noise inside _score_tiles_markov_batched.
        ms.libdevice = SimpleNamespace(log1p=_interp_log1p)
        for head in (head_bf16, head_fp8):
            probs = torch.full((batch, width, vocab), float("nan"), dtype=torch.float32)
            valid = torch.zeros((batch, width), dtype=torch.bool)
            candidates = torch.tensor([[5, 0], [9, 0]], dtype=torch.int64)
            tokens = torch.zeros((batch, width), dtype=torch.int64)
            recorded = []
            step_partials = {}

            def fake_prepare_triton(kernel, args, grid, **options):
                recorded.append((kernel, args, grid, options))
                if kernel is vs._score_tiles_markov_batched:
                    params = list(inspect.signature(kernel.fn).parameters.values())
                    runtime_params = [
                        p.name for p in params if "constexpr" not in str(p.annotation)
                    ]
                    assert len(args) == len(runtime_params), (
                        f"expected {len(runtime_params)} args ({runtime_params}), got {len(args)}"
                    )
                    assert args[runtime_params.index("Limits")] is token_limits
                    assert args[runtime_params.index("mask_stride")] == state.grammar_mask.stride(0)
                    run_opts = {
                        k: v for k, v in options.items() if k not in ("num_warps", "enable_fp_fusion")
                    }
                    if run_opts.get("HAS_GATE"):
                        args[runtime_params.index("Gate")].fill_(1)
                    kernel[grid](*args, **run_opts)
                    step_partials[run_opts["STEP"]] = args[runtime_params.index("Partials")].clone()
                return (kernel, args, grid, options)

            vs.prepare_triton = fake_prepare_triton
            softmax = vs.PreparedVocabularySoftmax(
                logits,
                probs,
                valid,
                state,
                slots,
                generations,
                live_rows,
                candidates,
                start=0,
                runtime=None,
                session=None,
                coordinator=None,
                name="batched-markov-test",
                embedding=embedding,
                head=head,
                pending=pending,
                seeds=seeds,
                offsets=offsets,
                tokens=tokens,
                token_limits=token_limits,
            )
            softmax.prepare()
            batched_calls = [entry for entry in recorded if entry[0] is vs._score_tiles_markov_batched]
            assert len(batched_calls) == width
            expected_step0 = torch.full((batch, vocab), -torch.inf, dtype=torch.float32)
            expected_step0[0, [2, 7]] = logits[0, 0, [2, 7]]
            expected_step0[1, [5, 13]] = logits[1, 0, [5, 13]]
            assert torch.equal(probs[:, 0, :], expected_step0)
            assert (step_partials[0][:, 4, 0] == 0.0).all()
            assert torch.equal(step_partials[0][:, 0, 0], expected_step0.amax(-1))
            # At step 1, token_limits=[3, 2] keeps row 0 active and gates off row 1
            # (leaving probs[1, 1] untouched and invalid partial = 1.0).
            expected_row0_step1 = torch.full((vocab,), -torch.inf, dtype=torch.float32)
            expected_row0_step1[[2, 7]] = logits[0, 1, [2, 7]]
            assert torch.equal(probs[0, 1, :], expected_row0_step1)
            assert probs[1, 1].isnan().all()
            assert step_partials[1][0, 4, 0].item() == 0.0
            assert torch.isneginf(step_partials[1][1, 0, 0]) and step_partials[1][1, 4, 0].item() == 1.0
    finally:
        vs.prepare_triton = orig_prepare
        ms.libdevice = orig_libdevice


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "gates"):
        _check_proposal_gates()
        _check_verification_masks_skipped_proposals()
        _check_packed_target_scores()
    if mode in ("all", "batched_markov"):
        _check_batched_markov_prepare_and_execute()
