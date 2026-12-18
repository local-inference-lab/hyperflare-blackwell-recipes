# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, session sharing, PreparedDraft wiring, and CUDAGraph replay tests for ternary draft LM head."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch, quantize_mxfp8_rows_torch
from b12x.gemm.blockscaled import MXFP8LinearWeight

from hyperflare_recipes.components.dflash2 import DraftScratch, PreparedDraft
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.ternary_draft_lm_head import (
    PreparedTernaryDraftLMHead,
    pack_ternary_5_per_byte,
    ternary_draft_lm_head,
    unpack_ternary_5_per_byte,
)
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


def _make_cuda_mxfp8_weight(v: int, d: int, device: torch.device, seed: int = 53) -> tuple[MXFP8LinearWeight, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    raw = (torch.randn((v, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.08).contiguous()
    q = quantize_mxfp8_rows_torch(raw, retain_scale_rows=True)
    mx = MXFP8LinearWeight(q, d, d, v)
    dequant = dequantize_mxfp8_rows_torch(q.values, q.scale_rows)[:, :d].float()
    return mx, dequant


@pytest.mark.parametrize(("batch", "hidden"), [(1, 320), (5, 512), (19, 2048)])
def test_ternary_draft_screen_matches_unpacked_reference_across_geometries(batch, hidden):
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(300 + batch + hidden)
    v = 384
    w_fp32 = torch.randn((v, hidden), device=device, dtype=torch.float32, generator=gen) * 0.12
    w_trit, w_sc = pack_ternary_5_per_byte(w_fp32)
    w_recon = unpack_ternary_5_per_byte(w_trit, w_sc, hidden)

    source = (torch.randn((batch, hidden), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).contiguous()
    actual = ternary_draft_lm_head(source, w_trit, w_sc, k_ref=0)
    expected = (source.float() @ w_recon.T).bfloat16()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=2e-2)


def test_prepared_ternary_draft_lm_head_refinement_session_sharing_and_cudagraph_replay():
    device = torch.device("cuda", 0)
    v, d = 1024, 512
    mx, w_ref = _make_cuda_mxfp8_weight(v, d, device, seed=67)
    gen = torch.Generator(device=device).manual_seed(71)

    src_b4 = (torch.randn((4, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.4).contiguous()
    src_b8 = (torch.randn((8, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.4).contiguous()
    src_b16 = (torch.randn((16, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.4).contiguous()
    out_b8 = torch.empty((8, v), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="ternary-draft-lm-head",
        workload_schema="ternary-draft-lm-head",
        numerical_policy="default",
    ) as session:
        head_b4 = PreparedTernaryDraftLMHead(
            src_b4,
            mx,
            session=session,
            name="draft_head.b4",
            k_ref=64,
            max_batch=8,
        ).functional(session=session)
        head_b8 = PreparedTernaryDraftLMHead(
            src_b8,
            mx,
            out_b8,
            session=session,
            name="draft_head.b8",
            k_ref=64,
            max_batch=8,
        )
        head_b16 = PreparedTernaryDraftLMHead(
            src_b16,
            mx,
            session=session,
            name="draft_head.b16",
            k_ref=64,
            max_batch=8,
        ).functional(session=session)

        assert head_b4.fallback is None and head_b8.fallback is None
        assert head_b16.fallback is not None
        assert head_b4.w_trit.data_ptr() == head_b8.w_trit.data_ptr()

        session.tune()

        def forward():
            head_b8(src_b8)

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        for scale in (1.0, 0.7, 1.3):
            src_b8.mul_(scale)
            before = torch.cuda.memory_stats(device)
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats(device)
            assert before["allocation.all.allocated"] == after["allocation.all.allocated"]

            # The shortlisted top-64 candidates from the ternary screen must be refined to exact MXFP8 logits.
            screen_only = ternary_draft_lm_head(src_b8, head_b8.w_trit, head_b8.w_scale, k_ref=0)
            top64 = torch.topk(screen_only, k=64, dim=-1, sorted=False).indices
            exact_ref = (src_b8.float() @ w_ref.T).bfloat16().float()
            torch.testing.assert_close(
                out_b8.float().gather(-1, top64),
                exact_ref.gather(-1, top64),
                rtol=1e-3,
                atol=2e-3,
            )

        fallback_out = head_b16(src_b16)
        torch.testing.assert_close(fallback_out.float(), src_b16.float() @ w_ref.T, rtol=2e-2, atol=3e-2)
        graph.reset()


def test_dflash2_prepared_draft_ternary_opt_in_forward_cuda():
    device = torch.device("cuda", 0)
    v, d, block_size = 256, 256, 4
    mx, _ = _make_cuda_mxfp8_weight(v, d, device, seed=89)
    gen = torch.Generator(device=device).manual_seed(97)
    embedding = (torch.randn((v, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.1).contiguous()
    selector = {
        "projection": (torch.randn((32, d), device=device, dtype=torch.bfloat16, generator=gen) * 0.05).contiguous(),
        "predecessor": (torch.randn((v, 32), device=device, dtype=torch.bfloat16, generator=gen) * 0.05).contiguous(),
        "successor": (torch.randn((v, 32), device=device, dtype=torch.bfloat16, generator=gen) * 0.05).contiguous(),
    }

    config = SimpleNamespace(
        block_size=block_size,
        text=dict(
            hidden_size=d,
            intermediate_size=512,
            vocab_size=v,
            rms_norm_eps=1e-6,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=16),
        ),
        attention=DraftAttentionGeometry(4, 2, 64, 64, 64, 10000.0, 128),
    )
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, block_size, device, block_size=block_size)
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64, device=device),
        token_ids=torch.tensor([3, 7, 11, 19], dtype=torch.int64, device=device),
        live_counts=torch.tensor([4], dtype=torch.int32, device=device),
        sample_indices=torch.arange(block_size, dtype=torch.int64, device=device),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=config),
        shard=shard,
        draft=SimpleNamespace(
            layers=(),
            norm=torch.ones(d, dtype=torch.bfloat16, device=device),
            selector=selector,
        ),
    )

    with RecordedPreparationSession(
        device=device,
        checkpoint="dflash2-ternary-draft",
        workload_schema="dflash2-ternary-draft",
        numerical_policy="default",
    ) as session:
        draft = PreparedDraft(
            weights,
            scratch,
            metadata,
            pool=None,
            runtime=None,
            vocabulary_runtime=None,
            embedding_runtime=None,
            coordinator=None,
            session=session,
            name="draft",
            workspace=None,
            embedding=embedding,
            head=mx,
            output_multiplier=1.0,
            final_logit_softcapping=None,
            ternary_draft_head=True,
            ternary_head_refinement_top_k=32,
            ternary_head_max_rows=16,
        )
        assert isinstance(draft.head, PreparedTernaryDraftLMHead)
        session.tune()
        logits, selector_features, extras = draft(metadata)
        assert logits.shape == (block_size, v)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        assert selector_features is not None
        assert extras["head_hidden"].shape == (1, block_size, d)
