# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Quantized proposal heads preserve target weights and replay with bounded storage."""

import os

import pytest
import torch

from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection, mxfp8_draft_head, nvfp4_draft_head
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("rows", [1, 5, 20, 40, 160])
@pytest.mark.parametrize("hidden", [5120, 6144])
@torch.no_grad()
def test_nvfp4_vocabulary_shard_keeps_target_weights(rows, hidden):
    device = torch.device("cuda:0")
    torch.manual_seed(1017)
    # A TP4 DeepSeek vocabulary shard has 64-aligned rows, requiring scale padding.
    target = torch.randn((32320, hidden), device=device, dtype=torch.bfloat16) * .02
    original = target.clone()
    weight = nvfp4_draft_head(target)
    assert torch.equal(target, original)
    source = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * .1
    local = torch.empty((rows, 32320), device=device, dtype=torch.bfloat16)
    logits = torch.empty_like(local)
    with RecordedPreparationSession(device=device, checkpoint="draft-vocabulary-shard",
            workload_schema="nvfp4-a16", numerical_policy="nvfp4", compile_workers=4) as session:
        operation = PreparedVocabularyProjection(source, weight, local, logits,
            runtime=None, coordinator=None, session=session, name="draft-head")
        session.tune(show_progress=False)
        compiled = compile_forward(lambda: operation(source))
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        for factor in (1., -.5):
            source.mul_(factor)
            expected = torch.nn.functional.linear(source.float(), original.float())
            operation(source)
            eager = logits.clone()
            logits.fill_(float("nan"))
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            torch.testing.assert_close(logits, eager, atol=0, rtol=0)
            assert torch.isfinite(logits).all()
            assert (logits.float() - expected).norm() / expected.norm() < .15
            assert torch.equal(target, original)
        graph.reset()


@torch.no_grad()
def test_nvfp4_realigned_draft_head_streams_through_vocabulary_projection():
    from hyperflare_recipes.components.draft_wsp_realign import (
        DraftHeadCalibration,
        fit_wsp_alignment,
        realign_nvfp4_draft_head,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    rows, vocab, hidden = 8, 1024, 512
    target = torch.randn((vocab, hidden), device=device, dtype=torch.bfloat16) * 0.02
    original = target.clone()
    norm_weight = (0.5 + torch.rand(hidden, device=device)).bfloat16()
    norm_saved = norm_weight.clone()
    normalized = torch.nn.functional.rms_norm(
        torch.randn((256, hidden), device=device, dtype=torch.float32), (hidden,), eps=1e-6
    ).bfloat16()
    quantized_states = normalized * norm_weight
    reference_states = quantized_states.roll(1, dims=1)
    calibration = DraftHeadCalibration(
        quantized=quantized_states,
        reference=reference_states,
        ridge=0.01,
        alpha=0.5,
    )
    alignment = fit_wsp_alignment(quantized_states, reference_states, ridge=0.01)
    folded_norm, packed_head = realign_nvfp4_draft_head(
        norm_weight, target, calibration, rows_per_chunk=128
    )
    assert torch.equal(target, original)
    assert torch.equal(norm_weight, norm_saved)
    assert folded_norm.dtype == norm_weight.dtype
    assert not torch.allclose(folded_norm, norm_weight)

    source_normed = torch.nn.functional.rms_norm(
        torch.randn((rows, hidden), device=device, dtype=torch.float32), (hidden,), eps=1e-6
    ).bfloat16()
    source = (source_normed * folded_norm).contiguous()
    local = torch.empty((rows, vocab), device=device, dtype=torch.bfloat16)
    logits = torch.empty_like(local)
    with RecordedPreparationSession(
        device=device,
        checkpoint="draft-vocabulary-realigned",
        workload_schema="nvfp4-a16-realigned",
        numerical_policy="nvfp4",
        compile_workers=4,
    ) as session:
        operation = PreparedVocabularyProjection(
            source, packed_head, local, logits,
            runtime=None, coordinator=None, session=session, name="realigned-draft-head",
        )
        session.tune(show_progress=False)
        compiled = compile_forward(lambda: operation(source))
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        try:
            for factor in (1.0, -0.5):
                source_normed.mul_(factor)
                source.copy_(source_normed * folded_norm)
                expected = torch.nn.functional.linear(
                    ((source_normed * norm_weight).double() @ alignment).float(),
                    original.float(),
                )
                operation(source)
                eager = logits.clone()
                logits.fill_(float("nan"))
                allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
                torch.testing.assert_close(logits, eager, atol=0, rtol=0)
                assert torch.isfinite(logits).all()
                assert (logits.float() - expected).norm() / expected.norm() < 0.15
                assert torch.equal(target, original)
        finally:
            graph.reset()


@pytest.mark.parametrize("rows", [1, 7, 8, 32, 4096])
@torch.no_grad()
def test_mxfp8_vocabulary_shard_replays_changed_inputs_without_target_mutation(rows):
    from ignition.preparation.graphs import PreparedGraphBundle

    torch.manual_seed(41017)
    target = torch.randn((192, 512), device="cuda", dtype=torch.bfloat16) * .02
    target[:32].zero_()
    original = target.clone()
    weight = mxfp8_draft_head(target, rows_per_chunk=71)
    scales = weight.weight.scale_rows.view(torch.float8_e8m0fnu).reshape(192, 16)
    restored = (weight.weight.values.float().reshape(192, 16, 32) * scales.float()[..., None]).reshape(192, 512)
    # Compute the conversion independently, including all-zero groups and the chunk tail.
    blocks = original.float().reshape(192, 16, 32)
    maxima = blocks.abs().amax(-1)
    exponents = torch.ceil(torch.log2(torch.where(maxima > 0, maxima / 448., 1.)))
    expected_scales = torch.exp2(exponents)
    expected_values = (blocks / expected_scales[..., None]).to(torch.float8_e4m3fn)
    torch.testing.assert_close(scales.float(), expected_scales, rtol=0, atol=0)
    assert torch.equal(weight.weight.values.view(torch.uint8), expected_values.reshape(192, 512).view(torch.uint8))
    assert torch.equal(target, original)
    source = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
    local, logits = (torch.empty((rows, 192), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    with RecordedPreparationSession(device="cuda:0", checkpoint="mxfp8-proposal-head",
            workload_schema="a16-vocabulary", numerical_policy="mxfp8-weight-bf16-source",
            autotune_effort="default", compile_workers=4) as session:
        operation = PreparedVocabularyProjection(source, weight, local, logits,
            runtime=None, coordinator=None, session=session, name="draft-head")
        session.tune(show_progress=False)
        assert operation.projection.plan.prepared.selection.config.mode == "a16"
        compiled = compile_forward(lambda: operation(source))
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        bundle = PreparedGraphBundle(device=0, graphs={"head": graph}, buffers={},
            resources=(operation, compiled, source, weight, local, logits, session))
        worker = bundle.start_worker()
        try:
            for factor in (1., -.5, 0.):
                source.mul_(factor)
                expected = source.double() @ restored.double().T
                logits.fill_(float("nan"))
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                for _ in range(11):
                    ticket = worker.submit(0)
                    completion = worker.poll(timeout_ms=30000)
                    assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats()
                for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]
                bound = expected.abs() * 2**-7 + expected.abs().max() * 1e-6
                assert bool(((logits.double() - expected).abs() <= bound).all())
                assert torch.equal(target, original)
        finally:
            worker.close()
            graph.reset()


@torch.no_grad()
def test_mxfp8_head_retains_the_actual_bounded_proposal_distribution():
    from hyperflare_recipes.components.draft_sampling import PreparedDraftProposal
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from ignition.preparation.graphs import PreparedGraphBundle

    torch.manual_seed(41018)
    rows, vocab = 7, 1024
    target = torch.randn((vocab, 512), device="cuda", dtype=torch.bfloat16) * .02
    saved_target = target.clone()
    weight = mxfp8_draft_head(target)
    source = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
    local, base = (torch.empty((rows, vocab), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    markov_head = torch.randn((vocab, 256), device="cuda", dtype=torch.bfloat16) * .02
    saved_markov = markov_head.clone()
    markov_inputs = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    bias = torch.empty((rows, vocab), device="cuda", dtype=torch.float32)
    scores, probabilities = (torch.empty_like(bias) for _ in range(2))
    valid = torch.ones(rows, device="cuda", dtype=torch.bool)
    top_k = torch.full((rows,), 64, device="cuda", dtype=torch.int32)
    top_p = torch.ones(rows, device="cuda")
    parameters = torch.tensor([[1., 1., 0., 1., 0., 0.]], device="cuda").repeat(rows, 1)
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    seeds = torch.arange(17, 17 + rows, device="cuda", dtype=torch.int64)
    offsets = torch.zeros(rows, device="cuda", dtype=torch.int64)
    sampled = torch.empty(rows, device="cuda", dtype=torch.int64)
    proposal = PreparedDraftProposal(scores, probabilities, valid, top_k, top_p,
        parameters, slots, seeds, offsets, sampled, capacity=rows)
    with RecordedPreparationSession(device="cuda:0", checkpoint="mxfp8-draft-proposal",
            workload_schema="bounded-q-checkpoint-markov", numerical_policy="mxfp8-draft-checkpoint-target",
            autotune_effort="default", compile_workers=4) as session:
        head = PreparedVocabularyProjection(source, weight, local, base,
            runtime=None, coordinator=None, session=session, name="draft-head")
        markov = UnquantizedProjection(markov_inputs, markov_head, bias,
            session=session, name="markov")
        session.tune(show_progress=False)
        head(source)
        markov(markov_inputs)
        scores.copy_(base.float() + bias)
        proposal.prepare()

        def run():
            head(source)
            markov(markov_inputs)
            scores.copy_(base.float() + bias)
            valid.fill_(True)
            proposal()

        compiled = compile_forward(run)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        bundle = PreparedGraphBundle(device=0, graphs={"proposal": graph}, buffers={},
            resources=(compiled, head, markov, proposal, source, weight, local, base, session))
        worker = bundle.start_worker()
        try:
            for factor in (1., -.5, 0.):
                source.mul_(factor)
                offsets.add_(28)
                base.fill_(float("nan"))
                probabilities.fill_(float("nan"))
                sampled.fill_(-1)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                for _ in range(11):
                    ticket = worker.submit(0)
                    completion = worker.poll(timeout_ms=30000)
                    assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats()
                for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]
                assert valid.all() and torch.isfinite(probabilities).all()
                assert (probabilities.gather(1, sampled[:, None]) > 0).all()
                # The ordinary sampler retains its bounded q from the emitted
                # quantized-head scores, rather than checkpoint-head logits.
                values, ids = scores.double().topk(64, dim=-1)
                expected = torch.zeros_like(scores, dtype=torch.float64)
                expected.scatter_(1, ids, values.softmax(-1))
                torch.testing.assert_close(probabilities.double(), expected, atol=1e-9, rtol=3e-6)
                torch.testing.assert_close(bias, torch.nn.functional.linear(markov_inputs.float(), markov_head.float()),
                                           atol=2e-5, rtol=2e-5)
                assert torch.equal(markov_head, saved_markov)
                assert torch.equal(target, saved_target)
        finally:
            worker.close()
            graph.reset()


@torch.no_grad()
def test_nvfp4_draft_head_scale_search_and_norm_importance_reduce_logit_error():
    """Real b12x W4A16 execution: MSE scale search and norm-weight importance cut logit RMSE and KL."""
    from b12x.gemm.blockscaled import mm as b12x_mm, pack_weight
    from b12x.quantization import swizzle_block_scale
    from hyperflare_recipes.components.vocabulary import (
        _E2M1_BOUNDS,
        norm_channel_importance,
        nvfp4_draft_projection,
    )
    from ignition.preparation.persistent import persistent_empty

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(202612)
    vocab, hidden, tokens = 1024, 512, 32
    weight = (torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    # Add sparse weight outliers adjacent to 8x RMS (64x squared importance) activation outliers aligned with norm_weight.
    outlier_cols = torch.tensor([5, 37, 101, 211, 333, 449], device=device)
    weight[:, outlier_cols + 1] *= 4.0

    norm_weight = torch.full((hidden,), 2.0, device=device, dtype=torch.bfloat16)
    norm_weight[outlier_cols] = 16.0
    x_pre = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    x = (x_pre.float() * norm_weight.float()).to(torch.bfloat16)
    ref_logits = torch.nn.functional.linear(x.float(), weight.float())
    ref_probs = torch.softmax(ref_logits, dim=-1)

    # Reference single-scale RTN NVFP4 (previous behavior).
    max_abs = weight.abs().amax().float()
    global_scale = (6.0 * 448.0) / max_abs.clamp_min(1e-8)
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    blk = weight.float().view(vocab, hidden // 16, 16)
    rtn_scales = (blk.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff = rtn_scales.float() / global_scale
    q = blk / torch.where(eff > 0, eff, torch.ones_like(eff)).unsqueeze(-1)
    codes = (
        torch.bucketize(q.abs(), bounds, out_int32=True).to(torch.uint8)
        | ((q < 0).to(torch.uint8) << 3)
    ).view(vocab, hidden)
    rtn_values = persistent_empty((vocab, hidden // 2), dtype=torch.uint8, device=device)
    rtn_values.copy_(codes[:, 0::2] | (codes[:, 1::2] << 4))
    rtn_gain = persistent_empty((1,), dtype=torch.float32, device=device)
    rtn_gain.copy_((1.0 / global_scale).reshape(1))
    rtn_weight = pack_weight(
        rtn_values,
        swizzle_block_scale(rtn_scales, allocate=persistent_empty),
        recipe="nvfp4",
        global_scale=rtn_gain,
        global_scale_kind="multiplier",
        allocate=persistent_empty,
    )

    imp = norm_channel_importance(norm_weight)
    opt_uniform = nvfp4_draft_head(weight, rows_per_chunk=128)
    opt_weighted = nvfp4_draft_head(weight, rows_per_chunk=128, channel_importance=imp)
    opt_proj = nvfp4_draft_projection(weight, rows_per_chunk=96, channel_importance=imp)
    assert torch.equal(opt_weighted.values, opt_proj.values)
    assert torch.equal(opt_weighted.scale_mma.view(torch.uint8), opt_proj.scale_mma.view(torch.uint8))
    assert torch.equal(opt_weighted.global_scale, opt_proj.global_scale)

    def _run_metrics(packed_w):
        out = torch.full((tokens, vocab), float("nan"), device=device, dtype=torch.bfloat16)
        b12x_mm(x, packed_w, out=out)
        assert torch.isfinite(out).all()
        logits = out.float()
        rmse = (logits - ref_logits).pow(2).mean().sqrt().item()
        kl = (ref_probs * (ref_probs.clamp_min(1e-12).log() - torch.log_softmax(logits, dim=-1))).sum(-1).mean().item()
        return rmse, kl

    rtn_rmse, rtn_kl = _run_metrics(rtn_weight)
    uni_rmse, uni_kl = _run_metrics(opt_uniform)
    imp_rmse, imp_kl = _run_metrics(opt_weighted)

    assert uni_rmse < rtn_rmse, f"Uniform MSE search should beat RTN RMSE: {uni_rmse:.4f} vs {rtn_rmse:.4f}"
    assert imp_rmse < uni_rmse * 0.85, (
        f"Norm-weighted MSE search should cut RMSE >=15% vs uniform: {imp_rmse:.4f} vs {uni_rmse:.4f}"
    )
    assert imp_kl < uni_kl and imp_kl < rtn_kl * 0.6, f"Norm-weighted MSE search should beat uniform and cut KL >=40% vs RTN: imp={imp_kl:.4f}, uni={uni_kl:.4f}, rtn={rtn_kl:.4f}"
