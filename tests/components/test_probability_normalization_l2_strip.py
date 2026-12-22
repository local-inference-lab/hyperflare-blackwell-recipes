# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""L2 batch-row striping in PreparedProbabilityNormalization preserves exact bits."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.probability_normalization import (
    PreparedProbabilityNormalization,
    _apply,
    _device_l2_bytes,
    _filter,
    _l2_row_strip,
    _maxima,
    _totals,
)

_CUDA_AVAILABLE = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
_CUDA_SKIP = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
_L2_96_MIB = 96 * 1024 * 1024
_VOCAB = 129280


def _unconditional_reference(probabilities: torch.Tensor, params: torch.Tensor,
                             valid: torch.Tensor, *, in_place: bool):
    from .probability_normalization_reference import UnconditionalProbabilityNormalization

    out = probabilities.clone() if in_place else torch.empty_like(probabilities)
    src = out if in_place else probabilities
    out_valid = valid.clone()
    ref = UnconditionalProbabilityNormalization(out, out_valid)
    ref.maxima.fill_(float("nan"))
    ref.masses.fill_(float("nan"))
    ref.totals.fill_(float("nan"))
    ref(src, params)
    return out, out_valid


def _make_inputs(batch: int, width: int, vocabulary: int, seed: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed)
    probs = torch.rand((batch, width, vocabulary), generator=gen, dtype=torch.float32, device=device)
    flat = probs.view(-1, vocabulary)
    rows = flat.shape[0]
    special_indices = (0, 1, 2, 3, 4, 63, 64, 65, rows - 1)
    for kind, row in enumerate(special_indices):
        if row >= rows:
            continue
        if kind % 6 == 0:
            flat[row, vocabulary // 2] = float("nan")
        elif kind % 6 == 1:
            flat[row, 0] = float("inf")
        elif kind % 6 == 2:
            flat[row, 0] = -float("inf")
        elif kind % 6 == 3:
            flat[row].zero_()
            flat[row, 0] = -0.0
        elif kind % 6 == 4:
            flat[row].fill_(-1.0)
        else:
            flat[row, :4] = torch.tensor([-1.0, -0.0, 0.0, 0.25], device=device)
    params = torch.zeros((batch, 12), dtype=torch.float32, device=device)[:, :6]
    params[:, 0] = 1.0
    min_pattern = torch.tensor([0.0, 0.05, -0.0, 0.5, 1.1, float("nan")], device=device)
    params[:, 2] = min_pattern[torch.arange(batch, device=device) % min_pattern.numel()]
    valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    if rows > 1:
        valid.view(-1)[1] = False
    if rows > 64:
        valid.view(-1)[64] = False
    valid.view(-1)[-1] = (batch % 2 == 1)
    return probs, params, valid


def _pytorch_reference(probabilities: torch.Tensor, params: torch.Tensor, valid: torch.Tensor):
    """Independent pure-PyTorch oracle for min-p filtering and normalization."""
    batch, width, vocab = probabilities.shape
    rows = batch * width
    flat = probabilities.reshape(rows, vocab).to(torch.float32)
    out = torch.empty_like(flat)
    out_valid = valid.reshape(rows).clone()
    min_p = params[:, 2].to(torch.float32)
    one_hot_zero = torch.zeros(vocab, dtype=torch.float32, device=probabilities.device)
    one_hot_zero[0] = 1.0
    for r in range(rows):
        row = flat[r]
        mp = float(min_p[r // width].item())
        if mp == 0.0:
            filtered = torch.where(row > 0.0, row, torch.zeros_like(row))
        else:
            largest = torch.max(row)
            filtered = torch.where((row > 0.0) & (row >= largest * mp), row, torch.zeros_like(row))
        mass = filtered.sum(dtype=torch.float32)
        is_valid = bool(out_valid[r].item()) and bool((mass > 0.0) and torch.isfinite(mass))
        out_valid[r] = is_valid
        if is_valid:
            out[r] = filtered / mass
        else:
            out[r] = one_hot_zero
    return out.reshape(batch, width, vocab), out_valid.reshape(valid.shape)


def test_l2_row_strip_sizing(monkeypatch):
    assert _device_l2_bytes(torch.device("cpu")) == 0
    # Partial get_device_properties stubs without L2_cache_size fall back cleanly to unstriped.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(major=12, minor=0))
    assert _device_l2_bytes(torch.device("cuda", 0)) == 0
    assert _l2_row_strip(128, _VOCAB, 4, 0) == 128
    assert _l2_row_strip(0, _VOCAB, 4, _L2_96_MIB) == 0
    assert _l2_row_strip(1, _VOCAB, 4, _L2_96_MIB) == 1
    # 128 rows in-place (63.1 MiB <= 64 MiB = 2/3 of 96 MiB L2) stays unstriped; out-of-place (126.25 MiB) strips.
    assert _l2_row_strip(128, _VOCAB, 4, _L2_96_MIB, in_place=True) == 128
    assert _l2_row_strip(128, _VOCAB, 4, _L2_96_MIB, in_place=False) == 64
    assert _l2_row_strip(48, _VOCAB, 4, _L2_96_MIB) == 48
    # qwen38 (64 rows, 60.6 MiB) and glm53 (96 rows, 56.7 MiB) fit in 2/3 of 96 MiB L2 in-place -> unstriped.
    assert _l2_row_strip(64, 248320, 4, _L2_96_MIB, in_place=True) == 64
    assert _l2_row_strip(96, 154880, 4, _L2_96_MIB, in_place=True) == 96
    assert _l2_row_strip(256, _VOCAB, 4, _L2_96_MIB, in_place=True) == 64
    assert _l2_row_strip(256, _VOCAB, 4, _L2_96_MIB, in_place=False) == 64
    assert _l2_row_strip(512, _VOCAB, 4, _L2_96_MIB) == 64
    assert _l2_row_strip(512, _VOCAB, 4, _L2_96_MIB, in_place=False) == 64
    # 1024 rows in-place stays within 2/3 L2 (63.1 MiB <= 64 MiB), while out-of-place spills and falls back.
    assert _l2_row_strip(1024, _VOCAB, 4, _L2_96_MIB, in_place=True) == 128
    assert _l2_row_strip(1024, _VOCAB, 4, _L2_96_MIB, in_place=False) == 1024
    # Small-L2 (24 MiB) large-vocab shapes that exceed 2/3 L2 fall back to unstriped instead of multiplying launches.
    assert _l2_row_strip(512, 154880, 4, 24 * 1024 * 1024) == 512
    assert _l2_row_strip(256, 248320, 4, 24 * 1024 * 1024) == 256
    assert _l2_row_strip(16, 248320, 4, 24 * 1024 * 1024, in_place=False) == 16
    assert _l2_row_strip(64, 154880, 4, 24 * 1024 * 1024, in_place=True) == 16
    assert _l2_row_strip(64, 154880, 4, 24 * 1024 * 1024, in_place=False) == 64
    assert _l2_row_strip(512, 17, 4, _L2_96_MIB) == 512
    # Huge-vocab strips exceeding L2 fall back cleanly to unstriped.
    assert _l2_row_strip(16, 64 * 1024 * 1024, 4, _L2_96_MIB) == 16
    assert _l2_row_strip(32, 64 * 1024 * 1024, 4, _L2_96_MIB) == 32


def test_prepared_scratch_covers_out_of_place_fallback_without_reallocation(monkeypatch):
    import hyperflare_recipes.components.probability_normalization as pn

    for rows, vocab, l2_bytes, expected_inplace_strip in (
        (64, 154880, 24 * 1024 * 1024, 16),
        (1024, _VOCAB, _L2_96_MIB, 128),
    ):
        monkeypatch.setattr(pn, "_device_l2_bytes", lambda _dev, b=l2_bytes: b)
        output = torch.empty((rows, 1, vocab), dtype=torch.float32, device="meta")
        valid = torch.ones((rows, 1), dtype=torch.bool, device="meta")
        op = pn.PreparedProbabilityNormalization(output, valid)
        assert op.strip_rows == expected_inplace_strip
        oop_strip = pn._l2_row_strip(rows, vocab, output.element_size(), l2_bytes, in_place=False)
        assert oop_strip == rows
        assert op.maxima.shape == (rows, op.blocks)
        assert op.masses.shape == (rows, op.blocks)
        assert op.totals.shape == (rows,)
        assert op.maxima.shape[0] >= oop_strip


def test_kernels_do_not_specialize_row_offset():
    for kernel in (_maxima, _filter, _totals, _apply):
        assert "row_offset" in kernel.do_not_specialize


def _run_interpreter_oracle_check():
    import hyperflare_recipes.components.probability_normalization as pn

    # Exercise both multi-strip execution (in-place and out-of-place) and out-of-place fallback reuse.
    cases = (
        (37, 1, 3200, 3 * 16 * 3200 * 4, 16, 16),
        (37, 1, 5000, 3 * 16 * 4000 * 4, 16, 37),
        (11, 3, 4100, 3 * 16 * 4000 * 4, 16, 33),
    )
    for batch, width, vocab, l2_bytes, exp_ip, exp_oop in cases:
        pn._device_l2_bytes = lambda _device, b=l2_bytes: b
        probs, params, valid = _make_inputs(
            batch, width, vocab, seed=700 + batch * 13 + width + vocab, device=torch.device("cpu")
        )
        ref_out, ref_valid = _pytorch_reference(probs, params, valid)
        assert pn._l2_row_strip(batch * width, vocab, 4, l2_bytes, in_place=True) == exp_ip
        assert pn._l2_row_strip(batch * width, vocab, 4, l2_bytes, in_place=False) == exp_oop
        for in_place in (True, False):
            cand_in = probs.clone()
            cand_out = cand_in if in_place else torch.full_like(probs, float("nan"))
            cand_valid = valid.clone()
            op = pn.PreparedProbabilityNormalization(cand_out, cand_valid)
            assert op.strip_rows == exp_ip
            assert op.maxima.shape == (batch * width, op.blocks)
            op.maxima.fill_(float("nan"))
            op.masses.fill_(float("nan"))
            op.totals.fill_(float("nan"))
            orig_empty = torch.empty
            empty_calls = []

            def _counting_empty(*args, **kwargs):
                empty_calls.append((args, kwargs))
                return orig_empty(*args, **kwargs)

            torch.empty = _counting_empty
            try:
                returned = op(cand_in, params)
            finally:
                torch.empty = orig_empty
            assert empty_calls == [], f"unexpected scratch reallocation for {(batch, width, vocab, in_place)}"
            assert returned is cand_out
            assert torch.equal(cand_valid, ref_valid), f"valid mismatch for {(batch, width, vocab, in_place)}"
            assert torch.allclose(cand_out, ref_out, atol=1e-6, rtol=1e-5), (
                f"out mismatch for {(batch, width, vocab, in_place)}"
            )
            if not in_place:
                assert torch.equal(cand_in.view(torch.int32), probs.view(torch.int32))


def test_striped_matches_independent_pytorch_oracle_in_interpreter():
    import subprocess
    import sys

    test_path = Path(__file__).resolve()
    repo_root = str(test_path.parents[2])
    py_path = os.environ.get("PYTHONPATH", "")
    full_py_path = repo_root if not py_path else f"{repo_root}{os.pathsep}{py_path}"
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": full_py_path}
    script = (
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('_l2_strip_oracle', {str(test_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod._run_interpreter_oracle_check()"
    )
    subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, check=True)


@_CUDA_SKIP
def test_scratch_sized_to_rows_for_zero_realloc_fallback():
    device = torch.device("cuda", 0)
    l2_bytes = _device_l2_bytes(device)
    expected_strip = _l2_row_strip(193, _VOCAB, 4, l2_bytes)
    oop_strip = _l2_row_strip(193, _VOCAB, 4, l2_bytes, in_place=False)
    output = torch.empty((193, 1, _VOCAB), dtype=torch.float32, device=device)
    valid = torch.ones((193, 1), dtype=torch.bool, device=device)
    op = PreparedProbabilityNormalization(output, valid)
    assert op.rows == 193
    assert op.strip_rows == expected_strip
    assert op.maxima.shape == (193, op.blocks)
    assert op.masses.shape == (193, op.blocks)
    assert op.totals.shape == (193,)
    assert op.maxima.shape[0] >= oop_strip
    assert expected_strip < 193 or l2_bytes == 0


@_CUDA_SKIP
@pytest.mark.parametrize(
    ("batch", "width"),
    [(1, 1), (64, 1), (65, 1), (96, 1), (128, 1), (193, 1), (32, 3), (1, 8), (8, 8), (11, 8), (16, 8)],
)
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_matches_unstriped_bitwise(batch, width, in_place):
    device = torch.device("cuda", 0)
    probs, params, valid = _make_inputs(batch, width, _VOCAB, seed=1000 + batch * 17 + width, device=device)
    ref_out, ref_valid = _unconditional_reference(probs, params, valid, in_place=in_place)
    cand_in = probs.clone()
    cand_out = cand_in if in_place else torch.full_like(probs, float("nan"))
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand_out, cand_valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    returned = op(cand_in, params)
    assert returned is cand_out
    assert torch.equal(cand_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)
    if not in_place:
        assert torch.equal(cand_in.view(torch.int32), probs.view(torch.int32))


@_CUDA_SKIP
@pytest.mark.parametrize("functional_mode", [False, True])
@pytest.mark.parametrize("valid_1d", [False, True])
@torch.no_grad()
def test_striped_functional_1d_valid_and_smaller_batch(functional_mode, valid_1d):
    device = torch.device("cuda", 0)
    probs, params, valid_2d = _make_inputs(130, 1, _VOCAB, seed=2026, device=device)
    valid = valid_2d.view(-1) if valid_1d else valid_2d
    ref_out, ref_valid = _unconditional_reference(probs, params, valid, in_place=True)
    cand = probs.clone()
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand, cand_valid)
    if functional_mode:
        op.functional()
        assert op.maxima is None and op.masses is None and op.totals is None
    op.run(cand, params, cand, cand_valid)
    assert torch.equal(cand.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)

    small_probs, small_params, small_valid_2d = _make_inputs(33, 1, _VOCAB, seed=2027, device=device)
    small_valid = small_valid_2d.view(-1) if valid_1d else small_valid_2d
    ref_s_out, ref_s_valid = _unconditional_reference(small_probs, small_params, small_valid, in_place=False)
    got_s_out = torch.full_like(small_probs, float("nan"))
    got_s_valid = small_valid.clone()
    op.run(small_probs, small_params, got_s_out, got_s_valid)
    assert torch.equal(got_s_out.view(torch.int32), ref_s_out.view(torch.int32))
    assert torch.equal(got_s_valid, ref_s_valid)


@_CUDA_SKIP
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_cuda_graph_and_inductor_compile(in_place):
    device = torch.device("cuda", 0)
    probs, params, valid = _make_inputs(130, 1, _VOCAB, seed=3031, device=device)
    ref_out, ref_valid = _unconditional_reference(probs, params, valid, in_place=in_place)

    def run_compiled(fn):
        work_in = probs.clone()
        work_out = work_in if in_place else torch.full_like(probs, float("nan"))
        work_valid = valid.clone()
        fn(work_in, params, work_out, work_valid)
        assert torch.equal(work_out.view(torch.int32), ref_out.view(torch.int32))
        assert torch.equal(work_valid, ref_valid)

    buf_out = torch.empty_like(probs)
    buf_valid = torch.empty_like(valid)
    op = PreparedProbabilityNormalization(buf_out, buf_valid)
    compiled = torch.compile(op.run, backend="inductor", dynamic=False, fullgraph=True)
    run_compiled(compiled)

    buf_in = probs.clone()
    graph_out = buf_in if in_place else buf_out
    buf_valid.copy_(valid)
    op.run(buf_in, params, graph_out, buf_valid)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.run(buf_in, params, graph_out, buf_valid)
    buf_in.copy_(probs)
    if not in_place:
        graph_out.fill_(float("nan"))
    buf_valid.copy_(valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(buf_valid, ref_valid)
    graph.reset()
