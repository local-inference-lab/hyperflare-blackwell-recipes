# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parity and offline compile checks for the Hy4.1 fused glue Triton kernels.

Covers the slot-table/expand kernels in ``recipes/hy41/model.py``, the RoPE/RMSNorm/
gated-merge kernels in ``recipes/hy41/decoder.py``, and the Engram/iHC kernels in
``recipes/hy41/decoder_layer.py``. Parity runs through the Triton CPU interpreter in
a subprocess (like ``test_hy41_decoder_layer.py``); offline PTX compilation for
sm_120 runs without the interpreter.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import triton

from hyperflare_recipes.recipes.hy41 import decoder as D
from hyperflare_recipes.recipes.hy41 import decoder_layer as L
from hyperflare_recipes.recipes.hy41 import model as M
from hyperflare_recipes.recipes.hy41 import reference as ref
from hyperflare_recipes.recipes.hy41.config import ENGRAM_TABLE_HEAD_DIM
from hyperflare_recipes.components.rotary import PreparedRotaryAngles


def _slot_cases():
    # Multi-row, valid prefix, unsorted group ids with holes, position 0, padding -1.
    pt = torch.tensor([[10, 11, 12, -1], [5, 6, 7, 8], [0, 0, 0, 0]], dtype=torch.int32)
    selected = torch.full((3, 2048), -1, dtype=torch.int64)
    selected[0, :3] = torch.tensor([0, 130, 400])
    selected[1, 0] = 0
    # row 2 stays all -1 (no selected slots)
    got_t, got_l = M.sparse_slot_table(selected, pt)
    ref_t, ref_l = M._sparse_slot_table_torch(selected, pt)
    assert torch.equal(got_t, ref_t) and torch.equal(got_l, ref_l)
    # position 400 maps to logical page 3, whose physical page is -1 -> invalid.
    assert got_l.tolist() == [2, 1, 0]
    assert got_t[0, :3].tolist() == [10 * 128, 11 * 128 + 2, -1]
    assert (got_t[2] == -1).all()

    # Single token, all selected -1 and one valid at the tail of the table.
    selected = torch.full((1, 2048), -1, dtype=torch.int64)
    selected[0, 2047] = 3
    pt1 = torch.tensor([[7, 8, 9, 10]], dtype=torch.int32)
    got_t, got_l = M.sparse_slot_table(selected, pt1)
    ref_t, ref_l = M._sparse_slot_table_torch(selected, pt1)
    assert torch.equal(got_t, ref_t) and torch.equal(got_l, ref_l)
    assert got_l.tolist() == [1] and got_t[0, 2047].item() == 7 * 128 + 3

    # Expand: tokens 1 and 3; token 1 has position 11 (full prior groups 0,1 + own
    # group tokens 8..11), token 0 has position 0 (no prior groups, own token 0),
    # token 2 has position -1 (padding: no own group).
    groups = torch.full((3, 512), -1, dtype=torch.int32)
    groups[0, :1] = torch.tensor([3])
    groups[1, :2] = torch.tensor([0, 1])
    groups[2, :2] = torch.tensor([5, 2])
    positions = torch.tensor([0, 11, -1], dtype=torch.int64)
    out = torch.full((3, 2048), -7, dtype=torch.int64)
    M.expand_selected_slots(groups, positions, out)
    expected = torch.full((3, 2048), -7, dtype=torch.int64)
    M._expand_selected_slots_torch(groups, positions, expected)
    assert torch.equal(out, expected)
    assert out[0, :5].tolist() == [12, 13, 14, 15, 0]
    assert (out[0, 5:] == -1).all()
    assert out[1, :12].tolist() == list(range(12))
    assert (out[1, 12:] == -1).all()
    assert out[2, :8].tolist() == [20, 21, 22, 23, 8, 9, 10, 11]
    assert (out[2, 8:] == -1).all()

    # Stride-0 expanded token_page_table (rows==1 prefill) and a padded-width
    # non-contiguous view must give the same answer as the contiguous table.
    pages = torch.tensor([[10, 11, 12, -1]], dtype=torch.int32)
    expanded = pages.expand(4, -1)  # stride(0) == 0 (rows==1 prefill view)
    wide = torch.cat((pages.expand(4, -1), torch.full((4, 4), 99, dtype=torch.int32)), dim=1)
    strided = wide[:, :4]  # stride(0) == 8, rows not contiguous with the row width
    assert expanded.stride(0) == 0 and strided.stride(0) == 8 and strided.shape == (4, 4)
    sel = torch.full((4, 2048), -1, dtype=torch.int64)
    for r in range(4):
        sel[r, :2] = torch.tensor([r * 128, r * 128 + 5])
    for pt in (expanded, strided):
        gt, gl = M.sparse_slot_table(sel, pt)
        rt, rl = M._sparse_slot_table_torch(sel, pages.expand(4, -1).contiguous())
        assert torch.equal(gt, rt) and torch.equal(gl, rl)

    one_groups = torch.full((1, 512), -1, dtype=torch.int32)
    one_groups[0, 0] = 7
    one_pos = torch.tensor([3], dtype=torch.int64)
    one_out = torch.full((1, 2048), -7, dtype=torch.int64)
    M.expand_selected_slots(one_groups, one_pos, one_out)
    # prior group 7 (tokens 28..31) then own group 0 (tokens 0..3 at position 3)
    assert one_out[0, :8].tolist() == [28, 29, 30, 31, 0, 1, 2, 3]
    assert (one_out[0, 8:] == -1).all()


def _qkv_cases():
    gen = torch.Generator().manual_seed(71)
    for tokens, width, stride in ((1, 1024, 1024), (3, 1024, 1024), (2, 512, 576)):
        x = torch.randn(tokens, stride, generator=gen).to(torch.bfloat16)
        w = (torch.randn(width, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
        tail = x[:, width:].clone()
        expected = ref.rms_norm(x[:, :width].clone(), w)
        D._rms_norm_rows_inplace(x, w, width, stride, 1e-5)
        assert torch.equal(x[:, :width].float(), expected.float())
        assert torch.equal(x[:, width:], tail)

    tokens, heads = 3, 4
    positions = torch.tensor([0, 5, 100], dtype=torch.int64)
    q = torch.randn(tokens, heads * 256, generator=gen).to(torch.bfloat16)
    angles = PreparedRotaryAngles(positions, D.rope_frequencies(10000.0, torch.device("cpu")), split=True)
    values = angles(positions)
    cos, sin = ref.text_rope(positions, 64, 10000.0)
    assert (values[:, :32] - cos[:, ::2]).abs().max() < 1e-6
    assert (values[:, 32:] - sin[:, ::2]).abs().max() < 1e-6
    out = torch.zeros(tokens, heads * 576, dtype=torch.bfloat16)
    torch.library.wrap_triton(D._rotate_copy_q_rope_kernel)[(tokens, triton.cdiv(heads, 2))](
        q, values, out, heads,
        Q_STRIDE=heads * 256, OUT_STRIDE=heads * 576, OFFSET=192,
        HEAD_IN_STRIDE=256, HEAD_OUT_STRIDE=576, DST_OFFSET=512, HEADS_PER_CTA=2)
    q3 = q.view(tokens, heads, 256)
    expected_rope = ref.interleaved_rope(q3[..., 192:], cos[:, None, :], sin[:, None, :]).to(torch.bfloat16)
    got_rope = out.view(tokens, heads, 576)[..., 512:]
    assert torch.equal(got_rope, expected_rope)
    assert (out.view(tokens, heads, 576)[..., :512] == 0).all()

    values_buf = torch.randn(tokens, heads * 256, generator=gen).to(torch.bfloat16)
    gate = torch.randn(tokens, heads * 256, generator=gen).to(torch.bfloat16)
    merged = torch.empty_like(values_buf)
    torch.library.wrap_triton(D._gated_merge_kernel)[(tokens, 1)](
        values_buf, gate, merged, WIDTH=heads * 256, BLOCK=1024, num_warps=4)
    expected_merge = (values_buf.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    assert torch.equal(merged, expected_merge)


def _engram_and_ihc_cases():
    gen = torch.Generator().manual_seed(72)
    tokens = 3
    lookup = (torch.randn(tokens, 16 * ENGRAM_TABLE_HEAD_DIM, generator=gen) * 3).to(torch.bfloat16)
    head_norm = (torch.randn(16, ENGRAM_TABLE_HEAD_DIM, generator=gen) * 0.1 + 1.0).float()
    out = torch.zeros(tokens, 16 * ENGRAM_TABLE_HEAD_DIM, dtype=torch.bfloat16)
    torch.library.wrap_triton(L._engram_fp8_head_norm_kernel)[(tokens,)](
        lookup, head_norm, out, tokens,
        DIM=16 * ENGRAM_TABLE_HEAD_DIM, HEADS=16, HEAD_DIM=ENGRAM_TABLE_HEAD_DIM,
        HEAD_PAD=128, BLOCK_HEADS=16, EPS=1e-5, FP8_MAX=448.0, num_warps=8)
    info = torch.finfo(torch.float8_e4m3fn)
    lk = lookup.float()
    scale = lk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    rounded = (lk / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).float() * scale
    heads = rounded.view(tokens, 16, ENGRAM_TABLE_HEAD_DIM)
    expected = (heads * torch.rsqrt(heads.pow(2).mean(-1, keepdim=True) + 1e-5)
                * head_norm).reshape(tokens, 16 * ENGRAM_TABLE_HEAD_DIM)
    assert torch.equal(out, expected.to(torch.bfloat16))

    # Edge values for the FP8 round-trip: zeros, subnormals, saturation, ties.
    edges = torch.zeros(1024, dtype=torch.bfloat16)
    edges[:20] = torch.tensor(
        [0.0, 1e-12, 0.0009765625, 0.001953125, 0.015625, 0.017578125, 0.5, 1.0,
         31.0, 31.9, 32.0, 100.0, 127.0, 127.25, 448.0, -448.0, -100.0, -31.0, 0.25, -0.0],
        dtype=torch.bfloat16)
    edge_lookup = edges.view(1, 1024)
    edge_norm = torch.ones(16, 96, dtype=torch.float32)
    edge_out = torch.zeros(1, 1024, dtype=torch.bfloat16)
    torch.library.wrap_triton(L._engram_fp8_head_norm_kernel)[(1,)](
        edge_lookup, edge_norm, edge_out, 1,
        DIM=1024, HEADS=16, HEAD_DIM=64, HEAD_PAD=64, BLOCK_HEADS=16, EPS=1e-5,
        FP8_MAX=448.0, num_warps=8)

    hidden = 32
    tokens = 3
    value = (torch.randn(tokens, hidden, generator=gen) * 2).to(torch.bfloat16)
    key_normed = torch.randn(4, tokens, hidden, generator=gen).to(torch.bfloat16)
    query_normed = torch.randn(4, tokens, hidden, generator=gen).to(torch.bfloat16)
    streams_in = torch.randn(tokens, 4, hidden, generator=gen).to(torch.bfloat16)
    gamma = (torch.randn(hidden, generator=gen) * 0.1 + 1.0).float()
    branch_scales = (torch.randn(4, hidden, generator=gen) * 0.05).float()
    mask = torch.tensor([True, False, True])
    out = torch.empty_like(streams_in)
    torch.library.wrap_triton(L._engram_gate_scatter_kernel)[(tokens, 4)](
        value, key_normed, query_normed, streams_in, mask, gamma, branch_scales, out,
        tokens, HIDDEN=hidden, BLOCK=hidden, EPS=1e-5, INV_SQRT_HIDDEN=hidden ** -0.5, num_warps=8)
    v = value.float()
    main = gamma * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5)
    gates = []
    for s in range(4):
        dot = (key_normed[s].float() * query_normed[s].float()).sum(-1) * hidden ** -0.5
        gates.append(torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign()))
    gate_tensor = torch.stack(gates, dim=1)
    delta = (gate_tensor.unsqueeze(-1) * main.unsqueeze(1)
             + branch_scales.unsqueeze(0) * main.unsqueeze(1)).to(torch.bfloat16)
    delta = delta * mask[:, None, None].to(delta.dtype)
    assert torch.equal(out, streams_in + delta)

    hidden, tokens = 64, 2
    streams = torch.randn(tokens, 4, hidden, generator=gen).to(torch.bfloat16)
    gates = torch.rand(tokens, 8, generator=gen) * 2.0
    branch = torch.randn(tokens, hidden, generator=gen).to(torch.bfloat16)
    got = L.ihc_scatter(streams, gates, branch)
    expected = L.ihc_scatter_torch(streams, gates, branch)
    assert torch.equal(got, expected)
    inplace = streams.clone()
    L.ihc_scatter(inplace, gates, branch, out=inplace)
    assert torch.equal(inplace, expected)


def _combine_and_query_cases():
    """Fused combine+norm and strided per-stream query norm match their torch oracles.

    The inputs are BF16 values with short mantissas so the FP32 variance sum is
    exact regardless of reduction order; the Triton interpreter and torch then
    agree bit for bit at both widths/token counts.
    """
    for hidden in (128, 3072):
        for tokens in (1, 8):
            gen = torch.Generator().manual_seed(73 + hidden + tokens)

            def small(shape):
                return (torch.randint(-8, 9, shape, generator=gen).float() * 0.125).to(torch.bfloat16)

            posted = small((tokens, hidden))
            shared = small((tokens, hidden))
            weight = (torch.randint(8, 17, (hidden,), generator=gen).float() * 0.125).to(torch.bfloat16)
            got = L.combine_norm(posted, shared, weight)
            expected = L.combine_norm_torch(posted, shared, weight)
            diff = (got.float() - expected.float()).abs().max().item()
            assert got.dtype == torch.bfloat16 and got.shape == (tokens, hidden)
            assert torch.equal(got, expected) or diff <= 1e-5, f"combine hidden={hidden} tokens={tokens} max_abs={diff}"
            # In-place out buffer.
            inplace = torch.empty_like(posted)
            L.combine_norm(posted, shared, weight, out=inplace)
            assert torch.equal(inplace, got)

            streams = small((tokens, 4, hidden))
            qweight = (torch.randint(8, 17, (4, hidden), generator=gen).float() * 0.125).to(torch.bfloat16)
            got_q = L.engram_query_norm(streams, qweight)
            expected_q = L.engram_query_norm_torch(streams, qweight)
            diff_q = (got_q.float() - expected_q.float()).abs().max().item()
            assert got_q.dtype == torch.bfloat16 and got_q.shape == (4, tokens, hidden)
            assert torch.equal(got_q, expected_q) or diff_q <= 1e-5, (
                f"query_norm hidden={hidden} tokens={tokens} max_abs={diff_q}")

            # Strided input view (e.g. a slice of a wider [tokens, 4, hidden+pad] buffer).
            padded = torch.zeros(tokens, 4, hidden + 64, dtype=torch.bfloat16)
            padded[:, :, :hidden] = streams
            strided = padded[:, :, :hidden]
            assert not strided.is_contiguous()
            got_s = L.engram_query_norm(strided, qweight)
            assert torch.equal(got_s, got_q)


def _ihc_collapse_norm_cases():
    """Fused iHC collapse+norm matches its torch oracle bit for bit.

    Short-mantissa BF16 inputs keep the FP32 variance sums exact regardless of
    reduction order, so the interpreter's Torch-order shuffle tree and the torch
    oracle agree bitwise at both widths and token counts. ``gates`` is exercised
    both as the layer's ``[tokens, 8]`` gate matrix and as the head's contiguous
    ``[tokens, 4]`` collapse weights (stride 4).
    """
    for hidden in (128, 3072):
        for tokens in (1, 8):
            gen = torch.Generator().manual_seed(73 + hidden + tokens)

            def small(shape):
                return (torch.randint(-8, 9, shape, generator=gen).float() * 0.125).to(torch.bfloat16)

            streams = small((tokens, 4, hidden))
            weight = (torch.randint(8, 17, (hidden,), generator=gen).float() * 0.125).to(torch.bfloat16)
            for gate_cols in (8, 4):
                gates = (torch.randint(0, 17, (tokens, gate_cols), generator=gen).float() * 0.0625)
                out = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16)
                collapsed = torch.full_like(out, float("nan"))
                got = L.ihc_collapse_norm(streams, gates, weight, out, collapsed=collapsed)
                expected_collapsed = L.ihc_collapse_torch(streams, gates)
                expected = L.ihc_collapse_norm_torch(streams, gates, weight)
                assert torch.equal(collapsed, expected_collapsed), (
                    f"collapse hidden={hidden} tokens={tokens} gates={gate_cols}")
                assert got is out and torch.equal(got, expected), (
                    f"collapse_norm hidden={hidden} tokens={tokens} gates={gate_cols}")
                # Default collapsed buffer allocates its own scratch.
                assert torch.equal(L.ihc_collapse_norm(streams, gates, weight, torch.empty_like(out)),
                                   expected)


def _combine_and_query_cpu_fallback():
    """The pure-torch fallback path (no Triton) matches the oracles."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        return
    gen = torch.Generator().manual_seed(74)
    posted = torch.randn(4, 128, generator=gen).to(torch.bfloat16)
    shared = torch.randn(4, 128, generator=gen).to(torch.bfloat16)
    weight = (torch.randn(128, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    assert torch.equal(L.combine_norm(posted, shared, weight),
                       L.combine_norm_torch(posted, shared, weight))
    streams = torch.randn(4, 4, 128, generator=gen).to(torch.bfloat16)
    qweight = (torch.randn(4, 128, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    assert torch.equal(L.engram_query_norm(streams, qweight),
                       L.engram_query_norm_torch(streams, qweight))
    # iHC collapse+norm fallback (no Triton).
    streams4 = torch.randn(4, 4, 128, generator=gen).to(torch.bfloat16)
    gates = torch.rand(4, 8, generator=gen, dtype=torch.float32) * 2
    w = (torch.randn(128, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    out = torch.empty(4, 128, dtype=torch.bfloat16)
    coll = torch.empty_like(out)
    assert torch.equal(L.ihc_collapse_norm(streams4, gates, w, out, collapsed=coll),
                       L.ihc_collapse_norm_torch(streams4, gates, w))
    assert torch.equal(coll, L.ihc_collapse_torch(streams4, gates))


def test_combine_and_query_torch_fallback():
    _combine_and_query_cpu_fallback()


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="run through the Triton CPU interpreter")
def test_glue_kernels_triton_interpreter_parity():
    _slot_cases()
    _qkv_cases()
    _engram_and_ihc_cases()
    _combine_and_query_cases()
    _ihc_collapse_norm_cases()


def test_glue_kernels_interpreter_subprocess():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _slot_cases()
        _qkv_cases()
        _engram_and_ihc_cases()
        _combine_and_query_cases()
        _ihc_collapse_norm_cases()
        return
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--glue-cases"], env=env,
                            text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HY41_CASE_OK" in result.stdout, "subprocess case did not execute: " + result.stdout + result.stderr


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1",
                    reason="offline PTX compilation is unavailable under TRITON_INTERPRET=1")
def test_glue_kernels_compile_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import compile as triton_compile

    target = GPUTarget("cuda", 120, 32)
    cases = (
        (D._rms_norm_rows_inplace_kernel,
         {"X": "*bf16", "W": "*bf16", "rows": "i32"},
         dict(WIDTH=512, STRIDE=576, BLOCK=512, EPS=1e-5)),
        (D._rotate_copy_q_rope_kernel,
         {"Q": "*bf16", "ANGLES": "*fp32", "OUT": "*bf16", "heads": "i32"},
         dict(Q_STRIDE=32 * 256, OUT_STRIDE=32 * 576, OFFSET=192,
              HEAD_IN_STRIDE=256, HEAD_OUT_STRIDE=576, DST_OFFSET=512, HEADS_PER_CTA=8)),
        (D._gated_merge_kernel,
         {"VALUES": "*bf16", "GATE": "*bf16", "OUT": "*bf16"},
         dict(WIDTH=1024, BLOCK=1024)),
        (M._sparse_slot_table_kernel,
         {"SELECTED": "*i64", "PAGE_TABLE": "*i32", "OUT": "*i32", "LENGTHS": "*i32"},
         dict(PAGE_TOKENS=128, WIDTH=2048, TABLE_COLS=8, TPT_STRIDE=8)),
        (M._expand_selected_slots_kernel,
         {"GROUPS": "*i32", "POSITIONS": "*i64", "OUT": "*i64"},
         dict(WIDTH=2048, GROUPS_K=512, PRIOR_GROUPS=511, KPOOL=4)),
        (L._ihc_scatter_kernel,
         {"HIDDEN": "*bf16", "POST": "*fp32", "BRANCH": "*bf16", "OUT": "*bf16"},
         dict(WIDTH=3072, BLOCK=1024)),
        (L._engram_fp8_head_norm_kernel,
         {"LOOKUP": "*bf16", "HEAD_NORM": "*fp32", "OUT": "*bf16", "tokens": "i32"},
         dict(DIM=16 * 96, HEADS=16, HEAD_DIM=96, HEAD_PAD=128, BLOCK_HEADS=16,
              EPS=1e-5, FP8_MAX=448.0)),
        (L._engram_gate_scatter_kernel,
         {"VALUE": "*bf16", "KEY_NORMED": "*bf16", "QUERY_NORMED": "*bf16", "STREAMS_IN": "*bf16",
          "MASK": "*i1", "GAMMA": "*fp32", "BRANCH_SCALES": "*fp32", "OUT": "*bf16", "tokens": "i32"},
         dict(HIDDEN=3072, BLOCK=4096, EPS=1e-5, INV_SQRT_HIDDEN=3072 ** -0.5)),
        (L._combine_norm_kernel,
         {"POSTED": "*bf16", "SHARED": "*bf16", "WEIGHT": "*bf16", "OUT": "*bf16"},
         dict(WIDTH=3072, BLOCK=4096, EPS=1e-5)),
        (L._ihc_collapse_norm_kernel,
         {"HIDDEN": "*bf16", "GATES": "*fp32", "WEIGHT": "*bf16", "COLLAPSED": "*bf16",
          "OUT": "*bf16", "GSTRIDE": "i32"},
         dict(H=3072, NVEC=6, EPS=1e-5)),
        (L._engram_query_norm_kernel,
         {"STREAMS": "*bf16", "WEIGHT": "*bf16", "OUT": "*bf16", "tokens": "i32"},
         dict(HIDDEN=3072, BLOCK=4096, EPS=1e-5, IN_ROW=4 * 3072, IN_STREAM=3072,
              OUT_STREAM=3072, OUT_ROW=3072)),
    )
    for fn, signature, constexprs in cases:
        triton_compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs), target=target)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--glue-cases":
    _slot_cases()
    _qkv_cases()
    _engram_and_ihc_cases()
    _combine_and_query_cases()
    _ihc_collapse_norm_cases()
    print("HY41_CASE_OK", flush=True)


def test_sparse_slot_table_stride0_page_table_cpu():
    """Metadata.allocate expands token_page_table (stride 0) when rows == 1; the torch
    fallback must still match the contiguous case and the CUDA kernel path must
    accept the expanded view (materialised in sparse_slot_table)."""
    pages = torch.tensor([[3, 4, 5, 6]], dtype=torch.int32)
    pt = pages.expand(4, -1)  # stride-0 rows
    assert pt.stride(0) == 0 and pt.shape == (4, 4)
    selected = torch.full((4, 2048), -1, dtype=torch.int64)
    for r in range(4):
        selected[r, :2] = torch.tensor([r * 128, r * 128 + 5])
    got_t, got_l = M.sparse_slot_table(selected, pt)
    ref_t, ref_l = M._sparse_slot_table_torch(selected, pt.contiguous())
    assert torch.equal(got_t, ref_t) and torch.equal(got_l, ref_l)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_ihc_collapse_norm_cuda_matches_two_launch_path():
    """The fused collapse+norm is bit-equal to ``ihc_apply`` + ``PreparedTorchRMSNorm``.

    Runs the exact production pair the fold replaces: b12x ``ihc_apply`` into the
    collapsed buffer, then ``PreparedTorchRMSNorm`` from that buffer; compared
    element-for-element with ``ihc_collapse_norm`` at tokens 1 and 8, hidden 3072.
    """
    from b12x.norm.mhc import ihc_apply
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm

    device = torch.device("cuda:0")
    hidden = 3072
    gen = torch.Generator(device=device).manual_seed(909)
    weight = (torch.randn(hidden, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    with PreparationSession(device=device, autotune=False) as session:
        for tokens in (1, 8):
            collapsed_old = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
            normed_old = torch.empty_like(collapsed_old)
            norm = PreparedTorchRMSNorm(collapsed_old, weight, normed_old, eps=1e-5,
                                        session=session, name=f"ihc_norm{tokens}")
            for _ in range(8):
                streams = (torch.randn(tokens, 4, hidden, device=device, generator=gen)
                           * torch.exp(torch.randn(1, device=device, generator=gen))).to(torch.bfloat16)
                gates = torch.rand(tokens, 8, device=device, generator=gen, dtype=torch.float32) * 2
                ihc_apply(streams, gates, out=collapsed_old)
                norm(collapsed_old)
                collapsed_new = torch.empty_like(collapsed_old)
                normed_new = torch.empty_like(collapsed_old)
                L.ihc_collapse_norm(streams, gates, weight, normed_new,
                                    collapsed=collapsed_new, eps=1e-5)
                assert torch.equal(collapsed_new, collapsed_old), f"collapse tokens={tokens}"
                assert torch.equal(normed_new, normed_old), f"norm tokens={tokens}"
