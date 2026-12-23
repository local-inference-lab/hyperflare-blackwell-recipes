# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA tests for the bounded tunable proposal vocabulary correction GEMV."""

from __future__ import annotations

import os
import pickle

import pytest
import torch
from flashinfer.experimental.b12x.gemm import bf16_gemv

from hyperflare_recipes.components.decode_gemv import (
    DECODE_GEMV_CONTRACT,
    DECODE_GEMV_TACTICS,
    DEFAULT_TRITON_TACTIC,
    SUPPORTED_CAPABILITIES,
    TORCH_TACTIC,
    DecodeGemvQuery,
    decode_gemv_kernel_and_schedule,
    decode_gemv_supported,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import RecordedPreparationSession

needs_cuda = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
pytestmark = needs_cuda

# BF16 has 7 explicit fraction bits (8 bits of significand precision): 1 ULP is
# 2**-7 and round-to-nearest error is at most 2**-8.
BF16_RTOL = 2**-8


def _capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability(0)


def _is_supported_cap() -> bool:
    return torch.cuda.is_available() and _capability() in SUPPORTED_CAPABILITIES


def _tensors(rows: int, inner: int, columns: int, *, with_bias: bool = True, seed: int = 7):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    source = (torch.randn((rows, inner), generator=gen, device="cuda", dtype=torch.bfloat16) / 4).contiguous()
    weight = (torch.randn((columns, inner), generator=gen, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    output = torch.full((rows, columns), float("nan"), device="cuda", dtype=torch.bfloat16)
    bias = (torch.randn((columns,), generator=gen, device="cuda", dtype=torch.bfloat16) / 4).contiguous() if with_bias else None
    return source, weight, output, bias


def _run_tactic(tactic, source, weight, output, bias):
    query = DecodeGemvQuery(
        rows=int(source.shape[0]),
        in_features=int(source.shape[1]),
        out_features=int(output.shape[1]),
        has_bias=bias is not None,
    )
    kernel, grid, options = decode_gemv_kernel_and_schedule(query, tactic)
    if kernel is None:
        torch.addmm(bias, source, weight.T, beta=1.0, alpha=1.0, out=output)
        return
    compiled = prepare_triton(kernel, (source, weight, output, bias), grid, **options).compiled
    launch_triton(kernel, compiled, (source, weight, output, bias), grid, **options)


def test_supported_bounds_only_match_sm120_and_sm121_single_row_short_inner_biased_vocab():
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    assert decode_gemv_supported(*_tensors(1, 256, 201024, with_bias=True))
    assert decode_gemv_supported(*_tensors(1, 512, 16384, with_bias=True))
    # Unbiased, multi-row, large-K, and narrow-output projections stay on b12x.
    assert not decode_gemv_supported(*_tensors(1, 256, 201024, with_bias=False))
    assert not decode_gemv_supported(*_tensors(2, 256, 201024, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 2304, 201024, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 256, 4096, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 128, 201024, with_bias=True))


def test_supported_rejects_bad_bias_non_contiguous_and_misaligned():
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    source, weight, output, bias = _tensors(1, 256, 16385, with_bias=True)
    assert not decode_gemv_supported(source, weight, output, bias.float())
    assert not decode_gemv_supported(source, weight, output, bias[:-1])
    assert not decode_gemv_supported(source, weight, output, bias[::2])
    assert not decode_gemv_supported(source, weight.t().contiguous().t(), output, bias)
    misaligned_out = torch.empty((2, 16385), device="cuda", dtype=torch.bfloat16)[1:2]
    assert misaligned_out.is_contiguous() and misaligned_out.data_ptr() % 16 != 0
    assert not decode_gemv_supported(source, weight, misaligned_out, bias)
    misaligned_bias = torch.empty((16386,), device="cuda", dtype=torch.bfloat16)[1:]
    assert misaligned_bias.is_contiguous() and misaligned_bias.data_ptr() % 16 != 0
    assert not decode_gemv_supported(source, weight, output, misaligned_bias)


@pytest.mark.parametrize(("inner", "columns"), [(256, 16480), (256, 201024), (384, 16480), (512, 16480)])
def test_all_candidate_tactics_match_float64_and_b12x_plan(inner, columns):
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    source, weight, output, bias = _tensors(1, inner, columns, with_bias=True, seed=19)
    exact = source.double() @ weight.double().t() + bias.double()
    atol = BF16_RTOL * exact.abs().max().item()

    ref_out = torch.full_like(output, float("nan"))
    b12x_query = bf16_gemv.query_from_call(source, weight, out=ref_out, bias=bias)
    plan = bf16_gemv.plan(b12x_query)
    bf16_gemv.mm(source, weight, out=ref_out, plan=plan, bias=bias)

    dg_query = DecodeGemvQuery(rows=1, in_features=inner, out_features=columns, has_bias=True)
    for _, cfg in DECODE_GEMV_CONTRACT.choices(dg_query, None):
        output.fill_(float("nan"))
        _run_tactic(cfg.tactic, source, weight, output, bias)
        assert (output.double() - exact).abs().max().item() <= atol, cfg.tactic
        assert (output.float() - ref_out.float()).abs().max().item() <= atol, cfg.tactic


@pytest.mark.parametrize(
    "tactic",
    [
        DEFAULT_TRITON_TACTIC,
        ("triton", 128, 64, 8, 3),
        ("triton_vec", 8, 256, 8),
        ("triton_vec", 1, 256, 2),
        TORCH_TACTIC,
    ],
)
def test_bias_is_added_in_fp32_before_bf16_rounding(tactic):
    """Verify FP32 bias addition precedes BF16 rounding on a rounding boundary."""
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    columns = 16384
    # Use 1.0 + 2**-7 (= 1.0078125, odd mantissa):
    #   sum = 1.0078125 + 3 * 2**-9 = 1.013671875 -> BF16(sum) = 1.015625
    #   bias = -2**-8 = -0.00390625
    #   FP32(sum + bias) = 1.009765625 -> BF16 = 1.0078125
    #   BF16(BF16(sum) + bias) = BF16(1.015625 - 0.00390625) = BF16(1.01171875, tie to even) = 1.015625
    source = torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((columns, 256), device="cuda", dtype=torch.bfloat16)
    source[0, 0] = 1.0078125
    weight[:, 0] = 1.0
    source[0, 1] = 2**-9
    weight[:, 1] = 3.0
    bias = torch.full((columns,), -(2**-8), device="cuda", dtype=torch.bfloat16)
    output = torch.full((1, columns), float("nan"), device="cuda", dtype=torch.bfloat16)

    _run_tactic(tactic, source, weight, output, bias)

    expected_fp32_bias = torch.tensor(1.0078125, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(output[0, :64], expected_fp32_bias.expand(64))


def test_prepared_functional_projection_replays_and_validates_inputs():
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    source, weight, output, bias = _tensors(1, 256, 201024, with_bias=True, seed=31)
    effort = "off" if _capability() == (12, 0) else "default"
    with RecordedPreparationSession(
        device=source.device,
        checkpoint="synthetic-decode-gemv",
        workload_schema="decode",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert proj.fused
        proj.functional(session=session)
        session.tune()
        assert proj.tactic in DECODE_GEMV_TACTICS
        if proj.tactic[0] in ("triton", "triton_vec"):
            assert proj._program is not None

        # Validate call-time guards against wrong shape / misaligned / non-contiguous inputs.
        with pytest.raises(ValueError, match="decode_gemv expected"):
            proj(torch.zeros((2, 256), device="cuda", dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="decode_gemv expected"):
            proj(source, weight=torch.zeros((16384, 256), device="cuda", dtype=torch.bfloat16))
        misaligned_out = torch.empty((201025,), device="cuda", dtype=torch.bfloat16)[1:].view(1, 201024)
        assert misaligned_out.is_contiguous() and misaligned_out.data_ptr() % 16 != 0
        with pytest.raises(ValueError, match="16-byte aligned"):
            proj(source, misaligned_out)

        direct = proj(source).clone()

        exact = source.double() @ weight.double().t() + bias.double()
        atol = BF16_RTOL * exact.abs().max().item()
        assert (direct.double() - exact).abs().max().item() <= atol

        captured_out = torch.full_like(direct, float("nan"))
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            proj(source, captured_out)
        torch.cuda.synchronize()
        session.freeze()

        captured_out.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated(source.device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(source.device) == allocated
        assert torch.equal(captured_out, direct)


def test_unfinalized_triton_projection_fails_closed_during_graph_capture():
    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    source, weight, output, bias = _tensors(1, 256, 16384, with_bias=True, seed=35)
    effort = "off" if _capability() == (12, 0) else "default"
    with RecordedPreparationSession(
        device=source.device,
        checkpoint="synthetic-decode-gemv-capture-guard",
        workload_schema="decode",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert proj.fused and proj._program is None
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="cannot lazily compile during CUDA graph capture"):
            with torch.cuda.graph(graph):
                proj(source, output)


def test_sm121_effort_off_stays_on_b12x():
    if _capability() != (12, 1):
        pytest.skip("SM121 effort-off guard test")
    source, weight, output, bias = _tensors(1, 256, 16384, with_bias=True, seed=37)
    with RecordedPreparationSession(
        device=source.device,
        checkpoint="synthetic-decode-gemv-sm121-off",
        workload_schema="decode",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert not proj.fused
        assert proj.plan.component_id == "gemm.bf16_gemv"
        session.tune()
        result = proj(source)
        exact = source.double() @ weight.double().t() + bias.double()
        atol = BF16_RTOL * exact.abs().max().item()
        assert (result.double() - exact).abs().max().item() <= atol


class _FusedForward:
    def __init__(self, projection, x):
        self.projection = projection
        self.x = x

    def __call__(self):
        return self.projection(self.x)


@pytest.mark.parametrize(
    "forced_tactic",
    [None, ("triton", 128, 64, 8, 3), ("triton_vec", 8, 256, 8), TORCH_TACTIC],
)
def test_fused_projection_pickles_and_compiles_with_aot_forward(tmp_path, forced_tactic):
    """Verify __getstate__ strips _program/plan, eager restores _program, and aot_forward serializes."""
    from ignition.preparation.aot import aot_forward

    if not _is_supported_cap():
        pytest.skip("route is SM120/SM121-only")
    torch._dynamo.reset()
    source, weight, output, bias = _tensors(1, 256, 16384, with_bias=True, seed=41)
    effort = "off" if _capability() == (12, 0) and forced_tactic is None else "default"
    with RecordedPreparationSession(
        device=source.device,
        checkpoint="synthetic-decode-gemv-aot",
        workload_schema="decode",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert proj.fused
        session.tune()
        if proj.tactic[0] in ("triton", "triton_vec"):
            assert proj._program is not None
        if forced_tactic is not None:
            proj._apply_decode_gemv_tactic(forced_tactic, program=None)
        direct = proj(source).clone()

        # Pickle round-trip strips _program and plan; eager call restores _program for Triton backends.
        restored = pickle.loads(pickle.dumps(proj))
        assert "_program" not in restored.__dict__
        assert restored.plan is None
        assert torch.equal(restored(source), direct)
        if restored.tactic[0] in ("triton", "triton_vec"):
            assert restored._program is not None

        # AOT forward compilation + guard serialization succeeds with no CompiledKernel in guards.
        artifact = aot_forward(_FusedForward(proj, source), options={"compile_threads": 1})
        tag = "tuned" if forced_tactic is None else forced_tactic[0]
        cache_path = tmp_path / f"fused_decode_gemv_{tag}.bin"
        artifact.save_compiled_function(str(cache_path))
        assert cache_path.stat().st_size > 0

        # torch.compile(fullgraph=True, dynamic=False) traces without graph breaks.
        compiled_fn = torch.compile(lambda x: proj(x), fullgraph=True, dynamic=False)
        compiled_out = compiled_fn(source)
        assert torch.equal(compiled_out, direct)
