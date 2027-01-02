# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 PTX/SASS and repeated-token histogram tests for relaxed speculative commit atomics."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import pytest
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from hyperflare_recipes.components import speculation as spec

_COMMIT_SIGNATURE = {
    "RGeneration": "*i64",
    "RStatus": "*i32",
    "RError": "*i32",
    "RConsumed": "*i64",
    "RGenerated": "*i64",
    "RPending": "*i64",
    "RMaxNew": "*i64",
    "REosIds": "*i64",
    "REosCount": "*i32",
    "RRngCounter": "*i64",
    "RHistogram": "*i32",
    "History": "*i64",
    "RngGen": "*i64",
    "RngOff": "*i64",
    "TokenLimits": "*i32",
    "Records": "*i64",
    "Survival": "*fp32",
    "Frame": "*i32",
    "Sequence": "*i64",
    "AccSurvival": "*fp32",
    "Slots": "*i32",
    "Generations": "*i64",
    "LiveRows": "*i32",
    "Inputs": "*i64",
    "AccTokenIds": "*i64",
    "AccProposed": "*i32",
    "AccAccepted": "*i32",
    "AccOffered": "*i32",
    "AccValid": "*i1",
    "AccRngInc": "*i64",
    "OutEmittedIds": "*i64",
    "OutCommittedInputIds": "*i64",
    "OutEmittedCount": "*i32",
    "OutAcceptedCount": "*i32",
    "OutAcceptedDrafts": "*i32",
    "OutCommitColumn": "*i32",
    "OutConsumedBefore": "*i64",
    "OutGeneratedBefore": "*i64",
    "OutHistoryBefore": "*i64",
    "OutConsumedAfter": "*i64",
    "OutHistoryAfter": "*i64",
    "consumed_stride": "i32",
    "counter_stride": "i32",
    "hist_row_stride": "i32",
}

_COMMIT_CONSTEXPRS = {
    "BATCH": 8,
    "CAPACITY": 16,
    "WIDTH": 4,
    "TOKEN_CAPACITY": 8,
    "VERIFICATION_WIDTH": 4,
    "VOCAB_SIZE": 131072,
    "EOS_WIDTH": 4,
    "DRAFT_CONTEXT_LAG": 1,
    "HAS_HISTORY": True,
    "HAS_RNG": True,
    "HAS_TOKEN_LIMITS": True,
    "HAS_RECORDS": True,
    "HAS_SURVIVAL": True,
    "STAGE_POOL_STATE": False,
    "BLOCK_B": 8,
    "BLOCK_C": 16,
    "BLOCK_W": 8,
    "RUNNING_STATE": 0,
    "FINISHED_STATE": 1,
    "ERROR_STATE": 2,
    "ERR_INVALID_DIST": 1,
    "ERR_DUP_SLOT": 2,
    "ERR_INVALID_SPEC": 6,
}


def test_speculative_commit_sm120_ptx_uses_relaxed_histogram_atomic() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    compiled = triton_compile(
        ASTSource(
            fn=spec._fused_speculative_commit_kernel,
            signature=_COMMIT_SIGNATURE,
            constexprs=_COMMIT_CONSTEXPRS,
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "atom.global.gpu.relaxed.add" in ptx or "red.relaxed.gpu.global.add" in ptx or "atom.relaxed.gpu.global.add" in ptx
    assert "acq_rel" not in ptx
    assert "membar.gl" not in ptx


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_speculative_commit_cuda_redg_sass_and_repeated_token_histogram() -> None:
    """Verify fire-and-forget REDG SASS (zero ATOMG/MEMBAR/CCTL.IVALL) and exact repeated-token counts."""
    B, CAP, WIDTH, VOCAB = 8, 16, 4, 1024
    TOKEN_CAP, EOS_W = 8, 4
    REC_FIELDS, SURV_COLS = 16 + TOKEN_CAP, TOKEN_CAP - 1
    dev = torch.device("cuda")

    RGen = torch.ones((CAP,), dtype=torch.int64, device=dev)
    RStat = torch.zeros((CAP,), dtype=torch.int32, device=dev)
    RErr = torch.zeros((CAP,), dtype=torch.int32, device=dev)
    RCons = torch.zeros((CAP,), dtype=torch.int64, device=dev)
    RGenT = torch.zeros((CAP,), dtype=torch.int64, device=dev)
    RPend = torch.full((CAP,), 7, dtype=torch.int64, device=dev)
    RMaxN = torch.full((CAP,), 1024, dtype=torch.int64, device=dev)
    REos = torch.full((CAP, EOS_W), 2, dtype=torch.int64, device=dev)
    REosC = torch.ones((CAP,), dtype=torch.int32, device=dev)
    RRngC = torch.zeros((CAP,), dtype=torch.int64, device=dev)
    RHist = torch.zeros((CAP, VOCAB), dtype=torch.int32, device=dev)
    Hist = torch.zeros((CAP, 2), dtype=torch.int64, device=dev)
    RngG = torch.ones((CAP,), dtype=torch.int64, device=dev)
    RngO = torch.zeros((CAP,), dtype=torch.int64, device=dev)
    TokLim = torch.full((B,), WIDTH, dtype=torch.int32, device=dev)
    Recs = torch.zeros((2, CAP, REC_FIELDS), dtype=torch.int64, device=dev)
    Surv = torch.zeros((2, CAP, SURV_COLS), dtype=torch.float32, device=dev)
    Frame = torch.zeros((1,), dtype=torch.int32, device=dev)
    Seq = torch.ones((1,), dtype=torch.int64, device=dev)
    AccSurv = torch.full((B, WIDTH - 1), 0.9, dtype=torch.float32, device=dev)
    Slots = torch.arange(B, dtype=torch.int32, device=dev)
    Gens = torch.ones((B,), dtype=torch.int64, device=dev)
    Live = torch.tensor([B], dtype=torch.int32, device=dev)
    # Row 0 emits token 7 four times (4-way same-slot atomic collision); rows 1..7 emit distinct tokens.
    Inputs = torch.full((B, WIDTH), 7, dtype=torch.int64, device=dev)
    AccTok = torch.full((B, WIDTH), 7, dtype=torch.int64, device=dev)
    for row in range(1, B):
        toks = [7, 10 + row, 20 + row, 30 + row]
        Inputs[row] = torch.tensor(toks, dtype=torch.int64, device=dev)
        AccTok[row] = torch.tensor([10 + row, 20 + row, 30 + row, 40 + row], dtype=torch.int64, device=dev)
    AccProp = torch.full((B,), WIDTH, dtype=torch.int32, device=dev)
    AccAcc = torch.full((B,), WIDTH - 1, dtype=torch.int32, device=dev)
    AccOff = torch.full((B,), WIDTH - 1, dtype=torch.int32, device=dev)
    AccVal = torch.ones((B,), dtype=torch.bool, device=dev)
    AccInc = torch.ones((B,), dtype=torch.int64, device=dev)
    OutE = torch.empty((B, WIDTH), dtype=torch.int64, device=dev)
    OutCI = torch.empty((B, WIDTH), dtype=torch.int64, device=dev)
    OutEC = torch.empty((B,), dtype=torch.int32, device=dev)
    OutAC = torch.empty((B,), dtype=torch.int32, device=dev)
    OutAD = torch.empty((B,), dtype=torch.int32, device=dev)
    OutCC = torch.empty((B,), dtype=torch.int32, device=dev)
    OutCB = torch.empty((B,), dtype=torch.int64, device=dev)
    OutGB = torch.empty((B,), dtype=torch.int64, device=dev)
    OutHB = torch.empty((B, 2), dtype=torch.int64, device=dev)
    OutCA = torch.empty((CAP,), dtype=torch.int64, device=dev)
    OutHA = torch.empty((CAP, 2), dtype=torch.int64, device=dev)

    compiled = spec._fused_speculative_commit_kernel[(1,)](
        RGen, RStat, RErr, RCons, RGenT, RPend, RMaxN,
        REos, REosC, RRngC, RHist,
        Hist, RngG, RngO, TokLim, Recs, Surv, Frame, Seq, AccSurv,
        Slots, Gens, Live, Inputs,
        AccTok, AccProp, AccAcc, AccOff, AccVal, AccInc,
        OutE, OutCI, OutEC, OutAC, OutAD, OutCC, OutCB, OutGB, OutHB, OutCA, OutHA,
        1, 1, 2,
        BATCH=B, CAPACITY=CAP, WIDTH=WIDTH, TOKEN_CAPACITY=TOKEN_CAP,
        VERIFICATION_WIDTH=WIDTH, VOCAB_SIZE=VOCAB, EOS_WIDTH=EOS_W,
        DRAFT_CONTEXT_LAG=1, HAS_HISTORY=True, HAS_RNG=True,
        HAS_TOKEN_LIMITS=True, HAS_RECORDS=True, HAS_SURVIVAL=True,
        STAGE_POOL_STATE=False, BLOCK_B=8, BLOCK_C=16, BLOCK_W=8,
        RUNNING_STATE=0, FINISHED_STATE=1, ERROR_STATE=2,
        ERR_INVALID_DIST=1, ERR_DUP_SLOT=2, ERR_INVALID_SPEC=6,
    )
    torch.cuda.synchronize()

    # Exact repeated-token and distinct-token histogram accumulation.
    assert int(RHist[0, 7].item()) == WIDTH
    for row in range(1, B):
        for tok in (10 + row, 20 + row, 30 + row, 40 + row):
            assert int(RHist[row, tok].item()) == 1
    assert int(RHist.sum().item()) == B * WIDTH

    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is not None:
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(compiled.asm["cubin"])
            cubin_path = f.name
        try:
            sass = subprocess.check_output([nvdisasm, cubin_path], text=True)
        finally:
            os.unlink(cubin_path)
        assert "REDG.E.ADD.STRONG.GPU" in sass
        assert "ATOMG" not in sass
        assert "MEMBAR.ALL.GPU" not in sass
        assert "ERRBAR" not in sass
        assert "CGAERRBAR" not in sass
        assert "CCTL.IVALL" not in sass
