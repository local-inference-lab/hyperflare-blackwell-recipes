# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, grammar-skip, penalty-ranking, and CUDAGraph replay tests for certified LM head."""

import os

import pytest
import torch
from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch, quantize_mxfp8_rows_torch
from b12x.gemm.blockscaled import MXFP8LinearWeight

from hyperflare_recipes.components.certified_lm_head import (
    PreparedCertifiedLMHead,
    apply_exact_penalty_upper_bound,
)
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


def _make_cuda_mxfp8_weight(v: int, d: int, device: torch.device, seed: int = 41) -> tuple[MXFP8LinearWeight, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    raw = (torch.randn((v, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.08).contiguous()
    q = quantize_mxfp8_rows_torch(raw, retain_scale_rows=True)
    mx = MXFP8LinearWeight(q, d, d, v)
    dequant = dequantize_mxfp8_rows_torch(q.values, q.scale_rows)[:, :d].float()
    return mx, dequant


def test_grammar_sparse_mxfp8_tile_skip_and_exact_active_tiles():
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device)[0] < 10:
        pytest.skip("requires SM100+ hardware tl.dot_scaled")

    v, d, batch, cap = 512, 512, 3, 4
    mx, w_ref = _make_cuda_mxfp8_weight(v, d, device, seed=103)
    gen = torch.Generator(device=device).manual_seed(109)
    source = (torch.randn((batch, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).contiguous()

    mask_words = (v + 31) // 32
    grammar_mask = torch.zeros((cap, mask_words), dtype=torch.int32, device=device)
    # Enable grammar on all active slots; permit tokens only inside tile 1 (rows 64..127 -> words 2..3)
    # and tile 5 (rows 320..383 -> words 10..11). All other 64-row tiles must short-circuit to -inf.
    grammar_mask[:, 2] = 0x00FF00FF
    grammar_mask[:, 11] = 0x0F0F0F0F
    grammar_enabled = torch.ones((cap,), dtype=torch.int32, device=device)
    row_slot_ids = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="certified-lm-head-grammar",
        workload_schema="certified-lm-head-grammar",
        numerical_policy="default",
    ) as session:
        head = PreparedCertifiedLMHead(
            source,
            mx,
            session=session,
            name="lm_head",
            grammar_mask=grammar_mask,
            grammar_enabled=grammar_enabled,
            row_slot_ids=row_slot_ids,
            use_mxfp4_screen=False,
        ).functional(session=session)

        out = head(source)
        expected = (source.float() @ w_ref.T).bfloat16()

        active_cols = list(range(64, 128)) + list(range(320, 384))
        masked_cols = [i for i in range(v) if i not in active_cols]
        assert torch.all(out[:, masked_cols] == -float("inf"))
        torch.testing.assert_close(out[:, active_cols].float(), expected[:, active_cols].float(), rtol=1e-2, atol=2e-2)


def test_prepared_certified_lm_head_penalties_session_sharing_and_cudagraph_replay():
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device)[0] < 10:
        pytest.skip("requires SM100+ hardware tl.dot_scaled")

    v, d, cap = 2048, 512, 8
    mx, w_ref = _make_cuda_mxfp8_weight(v, d, device, seed=211)
    gen = torch.Generator(device=device).manual_seed(223)

    histogram = torch.zeros((cap, v), dtype=torch.int32, device=device)
    histogram[:, :128] = 10
    parameters = torch.zeros((cap, 6), dtype=torch.float32, device=device)
    parameters[:, 0] = 1.0  # temperature
    parameters[:, 1] = 1.0  # top_p
    parameters[:, 3] = 1.7  # repetition_penalty
    parameters[:, 4] = 0.6  # presence_penalty
    parameters[:, 5] = 0.35  # frequency_penalty

    grammar_mask = torch.zeros((cap, (v + 31) // 32), dtype=torch.int32, device=device)
    grammar_enabled = torch.zeros((cap,), dtype=torch.int32, device=device)

    src_b2 = (torch.randn((2, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.6).contiguous()
    src_b4 = (torch.randn((4, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.6).contiguous()
    src_b16 = (torch.randn((16, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.6).contiguous()
    slots_b2 = torch.tensor([0, 1], dtype=torch.int32, device=device)
    slots_b4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    out_b4 = torch.empty((4, v), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="certified-lm-head-replay",
        workload_schema="certified-lm-head-replay",
        numerical_policy="default",
    ) as session:
        head_b2 = PreparedCertifiedLMHead(
            src_b2,
            mx,
            session=session,
            name="lm_head.b2",
            grammar_mask=grammar_mask,
            grammar_enabled=grammar_enabled,
            row_slot_ids=slots_b2,
            histogram=histogram,
            parameters=parameters,
            k_cand=128,
            max_batch=8,
        ).functional(session=session)
        head_b4 = PreparedCertifiedLMHead(
            src_b4,
            mx,
            out_b4,
            session=session,
            name="lm_head.b4",
            grammar_mask=grammar_mask,
            grammar_enabled=grammar_enabled,
            row_slot_ids=slots_b4,
            histogram=histogram,
            parameters=parameters,
            k_cand=128,
            max_batch=8,
        )
        # Capacity above max_batch=8 must delegate to QuantizedProjection fallback.
        head_b16 = PreparedCertifiedLMHead(
            src_b16,
            mx,
            session=session,
            name="lm_head.b16",
            max_batch=8,
        ).functional(session=session)
        assert head_b2.fallback is None and head_b4.fallback is None
        assert head_b16.fallback is not None
        # Both certified capacities in the same session share one packed MXFP4 screening table.
        assert head_b2.w_fp4.data_ptr() == head_b4.w_fp4.data_ptr()

        session.tune()

        def forward():
            head_b4(src_b4)

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        for scale in (1.0, 0.5, 1.4):
            src_b4.mul_(scale)
            before = torch.cuda.memory_stats(device)
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats(device)
            assert before["allocation.all.allocated"] == after["allocation.all.allocated"]

            ref_logits = (src_b4.float() @ w_ref.T).bfloat16().float()
            pen_ref = apply_exact_penalty_upper_bound(
                ref_logits,
                histogram[:4],
                repetition_penalty=1.7,
                presence_penalty=0.6,
                frequency_penalty=0.35,
            )
            top16_ref = torch.topk(pen_ref, k=16, dim=-1).indices
            # Every true penalized top-16 candidate must have been refined to exact MXFP8 precision.
            gathered_out = out_b4.float().gather(-1, top16_ref)
            gathered_ref = ref_logits.gather(-1, top16_ref)
            torch.testing.assert_close(gathered_out, gathered_ref, rtol=1e-3, atol=2e-3)

        fallback_logits = head_b16(src_b16)
        torch.testing.assert_close(
            fallback_logits.float(),
            src_b16.float() @ w_ref.T,
            rtol=2e-2,
            atol=3e-2,
        )
        graph.reset()
