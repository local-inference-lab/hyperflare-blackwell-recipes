# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for Lipschitz MXFP4 certification and penalty-aware ranking."""

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight

from hyperflare_recipes.components.certified_lm_head import (
    _E2M1_LUT,
    PreparedCertifiedLMHead,
    apply_exact_penalty_upper_bound,
    pack_mxfp4_with_residual_norms,
    pack_mxfp8_weight_to_mxfp4,
)


def _dequant_mxfp4(w_fp4: torch.Tensor, w_sc: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_fp4.device)
    lo = (w_fp4 & 0xF).long()
    hi = ((w_fp4 >> 4) & 0xF).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(w_fp4.shape[0], -1)
    sc = torch.exp2(w_sc.to(torch.float32) - 127.0).unsqueeze(-1)
    return (lut[codes].view(w_fp4.shape[0], -1, 32) * sc).reshape(w_fp4.shape[0], -1)


def _make_cpu_mxfp8_weight(v: int = 128, d: int = 256) -> MXFP8LinearWeight:
    gen = torch.Generator().manual_seed(19)
    vals = torch.randn((v, d), generator=gen).to(torch.float8_e4m3fn).contiguous()
    scales = torch.full((v, d // 32), 126, dtype=torch.uint8).contiguous()
    mx = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
    object.__setattr__(mx, "weight", SimpleNamespace(values=vals, scale_rows=scales, scale_mma=None))
    object.__setattr__(mx, "in_features", d)
    object.__setattr__(mx, "padded_in_features", d)
    object.__setattr__(mx, "out_features", v)
    return mx


def test_mxfp4_lipschitz_upper_bound_and_zero_false_certificates_under_penalties():
    torch.manual_seed(7)
    for d in (512, 2048):
        v = 1024
        w = torch.randn((v, d), dtype=torch.float32) * 0.1
        w_fp4, w_sc, rho = pack_mxfp4_with_residual_norms(w, chunk_rows=256)
        w_hat = _dequant_mxfp4(w_fp4, w_sc)

        h = torch.randn((4, d), dtype=torch.float32)
        z_true = h @ w.T
        z_hat = h @ w_hat.T
        z_up = z_hat + h.norm(dim=-1, keepdim=True) * rho.float().unsqueeze(0)

        # Cauchy-Schwarz bound must hold elementwise: z_up >= z_true everywhere.
        assert torch.all(z_up >= z_true - 1e-3), f"upper bound violated for D={d}"

        # Under aggressive repetition, presence, and frequency penalties, the true
        # penalized argmax must appear inside the top-64 penalized upper-bound shortlist.
        hist = torch.zeros((4, v), dtype=torch.int32)
        hist[:, :64] = 8
        z_true_pen = apply_exact_penalty_upper_bound(
            z_true, hist, repetition_penalty=1.8, presence_penalty=0.5, frequency_penalty=0.4
        )
        z_up_pen = apply_exact_penalty_upper_bound(
            z_up, hist, repetition_penalty=1.8, presence_penalty=0.5, frequency_penalty=0.4
        )
        true_top1 = z_true_pen.argmax(dim=-1)
        shortlist = torch.topk(z_up_pen, k=64, dim=-1).indices
        for row in range(4):
            assert int(true_top1[row]) in shortlist[row].tolist(), "false certificate under penalties"


def test_pack_mxfp8_weight_to_mxfp4_streaming_parity_and_validation():
    mx = _make_cpu_mxfp8_weight(v=192, d=256)
    w_fp4, w_fp4_sc, rho, w_fp8, w_fp8_sc = pack_mxfp8_weight_to_mxfp4(mx, chunk_rows=64)
    assert w_fp4.shape == (192, 128)
    assert w_fp4_sc.shape == (192, 8)
    assert rho.shape == (192,)
    assert w_fp8 is mx.weight.values
    assert w_fp8_sc.shape == (192, 8)

    sc_f = torch.exp2(w_fp8_sc.float() - 127.0).unsqueeze(-1)
    wb = (w_fp8.float().view(192, 8, 32) * sc_f).view(192, 256)
    ref_fp4, ref_sc, ref_rho = pack_mxfp4_with_residual_norms(wb)
    assert torch.equal(w_fp4, ref_fp4)
    assert torch.equal(w_fp4_sc, ref_sc)
    assert torch.equal(rho, ref_rho)

    with pytest.raises(ValueError, match="multiple of 32"):
        pack_mxfp4_with_residual_norms(torch.zeros((8, 48)))
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_exact_penalty_upper_bound(torch.zeros((2, 8)), torch.zeros((2, 8), dtype=torch.int32), repetition_penalty=0.0)


def test_prepared_certified_lm_head_contract_validation():
    mx = _make_cpu_mxfp8_weight(v=128, d=256)
    source = torch.zeros((2, 256), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="MXFP8LinearWeight"):
        PreparedCertifiedLMHead(source, torch.zeros((128, 256), dtype=torch.bfloat16), session=None, name="head")

    with pytest.raises(ValueError, match="provided together"):
        PreparedCertifiedLMHead(
            source,
            mx,
            session=None,
            name="head",
            grammar_mask=torch.zeros((2, 4), dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="histogram and parameters"):
        PreparedCertifiedLMHead(
            source,
            mx,
            session=None,
            name="head",
            histogram=torch.zeros((2, 128), dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="k_cand"):
        PreparedCertifiedLMHead(source, mx, session=None, name="head", k_cand=0)
