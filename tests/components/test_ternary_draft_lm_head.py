# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for the 5-trits-per-byte L2-resident ternary draft LM head."""

import math
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight

from hyperflare_recipes.components.dflash2 import DraftScratch, PreparedDraft
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.ternary_draft_lm_head import (
    PreparedTernaryDraftLMHead,
    pack_mxfp8_weight_to_ternary,
    pack_ternary_5_per_byte,
    should_use_ternary_draft_head,
    unpack_ternary_5_per_byte,
)


def _make_cpu_mxfp8_weight(v: int = 128, d: int = 256) -> MXFP8LinearWeight:
    gen = torch.Generator().manual_seed(31)
    vals = torch.randn((v, d), generator=gen).to(torch.float8_e4m3fn).contiguous()
    scales = torch.full((v, d // 32), 126, dtype=torch.uint8).contiguous()
    mx = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
    object.__setattr__(mx, "weight", SimpleNamespace(values=vals, scale_rows=scales, scale_mma=None))
    object.__setattr__(mx, "in_features", d)
    object.__setattr__(mx, "padded_in_features", d)
    object.__setattr__(mx, "out_features", v)
    return mx


def test_ternary_5_per_byte_exact_roundtrip_and_footprint_across_dimensions():
    torch.manual_seed(11)
    for d in (256, 512, 513, 2048, 4096):
        v = 384
        w = torch.randn((v, d), dtype=torch.float32) * 0.2
        w[0].zero_()  # Zero row must remain finite without NaN/Inf under clamping.
        w_trit, w_sc = pack_ternary_5_per_byte(w, chunk_rows=128)
        assert w_trit.shape == (v, math.ceil(d / 5))
        assert w_trit.dtype == torch.uint8
        assert w_sc.shape == (v,)
        assert w_sc.dtype == torch.float16
        assert int(w_trit.max()) <= 242  # 3^5 - 1
        assert torch.isfinite(w_sc).all()

        recon = unpack_ternary_5_per_byte(w_trit, w_sc, d)
        assert torch.all(recon[0] == 0.0)
        # Re-packing reconstructed non-zero ternary rows must be bit-exact.
        w_trit2, _ = pack_ternary_5_per_byte(recon[1:])
        assert torch.equal(w_trit[1:], w_trit2)

    # V=248,320 x D=2,048 fits strictly below a 128 MiB L2 cache (< 100 MiB).
    footprint_mib = (248_320 * math.ceil(2048 / 5) + 248_320 * 2) / (1024**2)
    assert footprint_mib < 100.0


def test_ternary_draft_top64_recall_and_regime_gate():
    assert not should_use_ternary_draft_head(0)
    assert should_use_ternary_draft_head(1)
    assert should_use_ternary_draft_head(8)
    assert should_use_ternary_draft_head(32)
    assert should_use_ternary_draft_head(96)
    assert should_use_ternary_draft_head(256)
    assert not should_use_ternary_draft_head(257)
    assert not should_use_ternary_draft_head(16, max_batch=8)

    with pytest.raises(ValueError, match="max_batch"):
        should_use_ternary_draft_head(1, max_batch=0)

    torch.manual_seed(19)
    v, d = 2048, 512
    w = torch.randn((v, d), dtype=torch.float32) * 0.1
    w_trit, w_sc = pack_ternary_5_per_byte(w)
    w_hat = unpack_ternary_5_per_byte(w_trit, w_sc, d)

    hits = 0
    for i in range(16):
        h = 12.0 * w[i * 17] + 4.0 * w[i * 31 + 1] + torch.randn(d) * 0.1
        true_top1 = int((h @ w.T).argmax())
        approx_top64 = torch.topk(h @ w_hat.T, k=64).indices.tolist()
        if true_top1 in approx_top64:
            hits += 1
    assert hits == 16


def test_pack_mxfp8_weight_to_ternary_streaming_parity_and_validation():
    mx = _make_cpu_mxfp8_weight(v=192, d=256)
    w_trit, w_sc, w_fp8, w_fp8_sc = pack_mxfp8_weight_to_ternary(mx, chunk_rows=64, require_256_aligned=True)
    assert w_trit.shape == (192, math.ceil(256 / 5))
    assert w_sc.shape == (192,)
    assert w_fp8 is mx.weight.values

    sc_f = torch.exp2(w_fp8_sc.float() - 127.0).unsqueeze(-1)
    wb = (w_fp8.float().view(192, 8, 32) * sc_f).view(192, 256)
    ref_trit, ref_sc = pack_ternary_5_per_byte(wb)
    assert torch.equal(w_trit, ref_trit)
    assert torch.equal(w_sc, ref_sc)

    source = torch.zeros((4, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="MXFP8LinearWeight"):
        PreparedTernaryDraftLMHead(source, torch.zeros((192, 256), dtype=torch.bfloat16), session=None, name="head")
    with pytest.raises(ValueError, match="k_ref"):
        PreparedTernaryDraftLMHead(source, mx, session=None, name="head", k_ref=-1)


def test_dflash2_prepared_draft_opt_in_parameter_validation():
    config = SimpleNamespace(
        block_size=4,
        text=dict(
            hidden_size=256,
            intermediate_size=512,
            vocab_size=128,
            rms_norm_eps=1e-6,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=16),
        ),
        attention=DraftAttentionGeometry(4, 2, 64, 64, 64, 10000.0, 128),
    )
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, 4, "cpu", block_size=4)
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        token_ids=torch.zeros(4, dtype=torch.int64),
        live_counts=torch.ones(1, dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=config),
        shard=shard,
        draft=SimpleNamespace(
            layers=(),
            norm=torch.ones(256, dtype=torch.bfloat16),
            selector={
                "projection": torch.ones((32, 256), dtype=torch.bfloat16),
                "predecessor": torch.ones((128, 32), dtype=torch.bfloat16),
                "successor": torch.ones((128, 32), dtype=torch.bfloat16),
            },
        ),
    )
    embedding = torch.zeros((128, 256), dtype=torch.bfloat16)
    head = _make_cpu_mxfp8_weight(v=128, d=256)

    for bad_kwargs, match in (
        (dict(ternary_draft_head=1), "ternary_draft_head must be a bool"),
        (dict(ternary_draft_head=True, ternary_head_refinement_top_k=-1), "ternary_head_refinement_top_k"),
        (dict(ternary_draft_head=True, ternary_head_max_rows=0), "ternary_head_max_rows"),
    ):
        with pytest.raises(ValueError, match=match):
            PreparedDraft(
                weights,
                scratch,
                metadata,
                pool=None,
                runtime=None,
                vocabulary_runtime=None,
                embedding_runtime=None,
                coordinator=None,
                session=None,
                name="draft",
                workspace=None,
                embedding=embedding,
                head=head,
                output_multiplier=1.0,
                final_logit_softcapping=None,
                **bad_kwargs,
            )
