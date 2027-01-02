# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reference parity for pre-only Hy4 iHC and hc_head kernels under the Triton CPU interpreter."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.ihc import PreparedIHC, PreparedIHCHead, scatter_branch


def _reference(x, fn, scale, base, rms_eps, hc_eps, magnitude):
    flat = x.flatten(1).float()
    mixes = flat @ fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + hc_eps
    post = magnitude * torch.sigmoid(mixes[:, 4:] * scale[1] + base[4:]) + hc_eps
    return torch.cat((pre, post), dim=1)


def _case():
    gen = torch.Generator().manual_seed(0)
    hidden = 3072
    for tokens in (0, 1, 3, 8):
        x = (torch.randn(tokens, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
        fn = (torch.randn(8, 4 * hidden, generator=gen) / 64).float()
        scale = torch.tensor([0.01, -0.02], dtype=torch.float32)
        base = (torch.randn(8, generator=gen) / 5).float()
        ihc = PreparedIHC(fn, scale, base)
        gates = ihc.gates(x)
        expected = _reference(x, fn, scale, base, 1e-5, 1e-6, 2.0)
        if tokens == 0:
            assert gates.shape == (0, 8)
            assert ihc.apply(x, gates).shape == (0, hidden)
        else:
            torch.testing.assert_close(gates, expected, rtol=0, atol=1e-6)
            y = ihc.apply(x, gates)
            y_ref = (gates[:, :4, None] * x.float()).sum(1).to(torch.bfloat16)
            assert y.dtype == torch.bfloat16 and y.shape == (tokens, hidden)
            torch.testing.assert_close(y, y_ref, rtol=0, atol=1.0 / 64)
            branch = (torch.randn(tokens, hidden, generator=gen) / 4).to(torch.bfloat16)
            scattered = scatter_branch(x, gates[:, 4:], branch)
            scattered_ref = (gates[:, 4:, None] * branch.float()[:, None, :] + x.float()).to(torch.bfloat16)
            torch.testing.assert_close(scattered, scattered_ref, rtol=0, atol=1.0 / 64)

        hfn = (torch.randn(4, 4 * hidden, generator=gen) / 64).float()
        hscale = torch.tensor([0.01], dtype=torch.float32)
        hbase = (torch.randn(4, generator=gen) / 5).float()
        head = PreparedIHCHead(hfn, hscale, hbase)
        hg = head.gates(x)
        if tokens:
            flat = x.flatten(1).float()
            hm = flat @ hfn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
            torch.testing.assert_close(hg, torch.sigmoid(hm * hscale[0] + hbase) + 1e-6, rtol=0, atol=1e-6)
            collapsed = head.apply(x, hg)
            torch.testing.assert_close(collapsed, (hg[:, :4, None] * x.float()).sum(1).to(torch.bfloat16),
                                       rtol=0, atol=1.0 / 64)
        else:
            assert hg.shape == (0, 4)


def test_ihc_and_head_parity_cpu_interpreter():
    pytest.importorskip(
        "b12x.norm.mhc",
        reason="requires local-inference-lab/flashinfer@main (b12x iHC kernels)",
        exc_type=ImportError,
    )
    from b12x.norm import mhc as _mhc
    if not callable(getattr(_mhc, "ihc_mix", None)):
        pytest.skip("requires local-inference-lab/flashinfer@main (b12x iHC kernels)")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case"], env=env,
                            text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HY41_CASE_OK" in result.stdout, "subprocess case did not execute: " + result.stdout + result.stderr


def test_ihc_validates_weight_shapes():
    x = torch.zeros(2, 4, 3072, dtype=torch.bfloat16)
    fn = torch.zeros(8, 12288)
    scale = torch.zeros(2)
    base = torch.zeros(8)
    with pytest.raises(ValueError, match="fn must be"):
        PreparedIHC(torch.zeros(24, 12288), scale, base).gates(x)
    with pytest.raises(ValueError, match="scale"):
        PreparedIHC(fn, torch.zeros(3), base).gates(x)
    with pytest.raises(ValueError, match="base"):
        PreparedIHC(fn, scale, torch.zeros(4)).gates(x)
    with pytest.raises(TypeError, match="FP32"):
        PreparedIHC(fn.half(), scale, base).gates(x)
    with pytest.raises(ValueError, match="fn must be"):
        PreparedIHCHead(torch.zeros(8, 12288), torch.zeros(1), torch.zeros(4)).gates(x)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--case":
    _case()
    print("HY41_CASE_OK", flush=True)
