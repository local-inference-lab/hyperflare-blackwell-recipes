# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared projection tuning fixtures and scratch finalization."""

from dataclasses import dataclass
from types import SimpleNamespace
import gc
import weakref

import pytest
import torch

from hyperflare_recipes.components import block_fp8, linear, tensor_fp8
from hyperflare_recipes.components import weights as linear_weights
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.fixtures import bf16_gemv, blockscaled_gemm
from hyperflare_recipes.fixtures.projection import input_factory


@dataclass
class Query:
    workspace_form: str = "provided"
    workspace_nbytes: int | None = None


def projection_fixture(monkeypatch):
    from b12x.gemm.blockscaled import _a16
    from b12x.gemm.blockscaled import _linear

    requests = []
    calls = []
    values = torch.arange(30, dtype=torch.float32).view(5, 6).to(torch.bfloat16) / 32
    weight = SimpleNamespace(out_features=values.shape[0])

    def check_fixture_tensor(name, tensor):
        assert isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu", name

    monkeypatch.setattr(_linear, "_check_gpu_tensor", check_fixture_tensor)
    monkeypatch.setattr(linear.blockscaled, "weight_parts", lambda value: (values, None, None, False))
    monkeypatch.setattr(linear.blockscaled, "query_from_call", lambda *args, **kwargs: Query())
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs),
                           memory_requirements=lambda: SimpleNamespace(scratch_nbytes=12))
    monkeypatch.setattr(linear.blockscaled, "plan", lambda query: plan)

    def run(source, values, scales, gain, *, out, workspace, activation_scale=None):
        calls.append((source, out, workspace))
        out.copy_(source @ values.T)
        return out

    state = SimpleNamespace(required_workspace=12, run=run)

    def prepare(batch):
        requests.extend(batch)
        for request in batch:
            request.prepare_call(state).invoke()

    session = SimpleNamespace(prepare=prepare)
    return session, weight, values, state, requests, calls


@pytest.mark.parametrize("storage", ["arena", "tensor", "none"])
def test_dense_benchmark_uses_finite_private_strided_inputs_and_planned_workspace(monkeypatch, storage):
    session, weight, values, state, requests, calls = projection_fixture(monkeypatch)
    source = torch.zeros((4, 12), dtype=torch.bfloat16)[:, ::2]
    output = torch.empty((4, 10), dtype=torch.bfloat16)[:, :5]
    bias = torch.arange(5, dtype=torch.bfloat16)
    workspace = (ScratchArena("cpu") if storage == "arena" else
                 torch.empty(64, dtype=torch.uint8) if storage == "tensor" else None)
    linear.QuantizedProjection(source, weight, output, session=session, name="projection",
                               workspace=workspace, bias=bias, activation_mode="a16")
    trial = requests[0].benchmark_call(state)
    operands, owned_workspace, owned_weight = trial.owners
    seed, owned_source, owned_output = operands.seed, operands.source, operands.output
    assert owned_weight is weight
    expected_seed = torch.randn(source.shape, dtype=source.dtype,
        generator=torch.Generator(device=source.device).manual_seed(0xB12)).mul_(0.125)
    assert torch.equal(seed, expected_seed)
    assert trial.output is owned_output
    assert trial.reset is None and trial.restore is None
    trial.produce()
    actual = trial.invoke()
    trial_source, trial_output, trial_workspace = calls[-1]
    assert trial_source is owned_source and trial_output is owned_output
    assert trial_workspace is owned_workspace
    assert trial_source.stride() == source.stride()
    assert trial_output.stride() == output.stride()
    assert trial_source.data_ptr() != source.data_ptr()
    if isinstance(workspace, ScratchArena):
        assert trial_workspace is workspace.tensor and workspace.nbytes == 256
    elif workspace is not None:
        assert trial_workspace is workspace
    assert trial_workspace is not None
    assert trial_workspace.nbytes >= state.required_workspace
    assert torch.isfinite(trial_source).all() and trial_source.count_nonzero() > 0
    torch.testing.assert_close(actual, trial_source @ values.T + bias, rtol=0, atol=0)
    assert source.count_nonzero() == 0 and output.count_nonzero() == 0
    saved = trial_source.clone()
    trial_source.zero_()
    trial.produce()
    torch.testing.assert_close(trial_source, saved, rtol=0, atol=0)


def test_selected_prime_and_finalizer_resolve_grown_arena(monkeypatch):
    session, weight, values, state, requests, calls = projection_fixture(monkeypatch)
    arena = ScratchArena("cpu")
    source = torch.zeros((4, 6), dtype=torch.bfloat16)
    output = torch.empty((4, 5), dtype=torch.bfloat16)
    projection = linear.QuantizedProjection(source, weight, output, session=session,
                                            name="projection", workspace=arena)
    original = arena.tensor
    assert calls[-1][2] is original and projection.workspace is original
    grown = arena.reserve(512)
    assert grown is not original
    requests[0].prepare_call(state).invoke()
    arena.finalize()
    arena.freeze()
    assert calls[-1][2] is grown and projection.workspace is grown
    too_large = SimpleNamespace(required_workspace=513, run=state.run)
    with pytest.raises(RuntimeError, match="frozen scratch arena"):
        requests[0].benchmark_call(too_large)


@pytest.mark.parametrize("family", ["bf16", "blockscaled"])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_projection_candidates_share_restored_operands_until_last_call_releases(family, output_dtype):
    source = torch.full((4, 12), 7, dtype=torch.bfloat16)[:, ::2]
    output = torch.full((4, 10), 13, dtype=output_dtype)[:, :5]
    weight = torch.arange(30, dtype=torch.bfloat16).view(5, 6) / 32
    bias = torch.arange(5, dtype=output_dtype)
    acquire = input_factory(source, output)
    workspaces = {}

    def candidate(multiplier):
        def run(values, matrix, *unused, out, bias=None, workspace=None, **kwargs):
            expected = (values.float() @ matrix.float().T * multiplier).to(out.dtype)
            out.copy_(expected if bias is None else expected + bias)
            if family == "blockscaled":
                assert workspace is workspaces[multiplier]
            return out
        state = SimpleNamespace(required_workspace=multiplier, run=run)
        if family == "bf16":
            return bf16_gemv.benchmark_call(state, inputs=acquire, weight=weight, bias=bias)
        workspaces[multiplier] = torch.empty(multiplier, dtype=torch.uint8)
        return blockscaled_gemm.benchmark_call(state, inputs=acquire, values=weight,
            scales=None, gain=None, bias=bias, weight=weight,
            selected_workspace=workspaces.__getitem__)

    champion, challenger = candidate(1), candidate(2)
    assert champion.owners[0] is challenger.owners[0]
    fixture = champion.owners[0]
    assert fixture.source.stride() == source.stride()
    assert fixture.output.stride() == output.stride()
    assert fixture.source.data_ptr() != source.data_ptr()
    assert fixture.output.data_ptr() != output.data_ptr()
    other = input_factory(source, output)()
    assert other.source.data_ptr() != fixture.source.data_ptr()
    for call, multiplier in ((champion, 1), (challenger, 2), (champion, 1)):
        fixture.source.fill_(float("nan"))
        fixture.output.fill_(float("nan"))
        call.produce()
        result = call.invoke()
        expected = (fixture.seed.float() @ weight.float().T * multiplier).to(output_dtype) + bias
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert torch.all(source == 7) and torch.all(output == 13)
    reference = weakref.ref(fixture)
    del fixture, challenger, call, result
    gc.collect()
    assert reference() is champion.owners[0]
    del champion
    gc.collect()
    assert reference() is None
    assert acquire().source.stride() == source.stride()


def test_projection_candidate_binding_failure_does_not_retain_fixture():
    source = torch.zeros((4, 6), dtype=torch.bfloat16)
    acquire = input_factory(source, source)
    references = []

    def observe():
        value = acquire()
        references.append(weakref.ref(value))
        return value

    def fail(_):
        raise RuntimeError("candidate workspace binding failed")

    with pytest.raises(RuntimeError, match="workspace binding failed"):
        blockscaled_gemm.benchmark_call(SimpleNamespace(required_workspace=12), inputs=observe,
            values=None, scales=None, gain=None, bias=None, weight=None, selected_workspace=fail)
    gc.collect()
    assert references and references[0]() is None


@pytest.mark.parametrize("native,requested,expected", [
    (False, "auto", "auto"), (True, "auto", "quantized"),
    (True, "a16", "a16"), (True, "quantized", "quantized"),
])
def test_native_dense_activations_only_override_auto(monkeypatch, native, requested, expected):
    session, weight, *_ = projection_fixture(monkeypatch)
    session.native_dense_activations = native
    modes = []

    def query(*args, activation_mode, **kwargs):
        modes.append(activation_mode)
        return Query()

    monkeypatch.setattr(linear.blockscaled, "query_from_call", query)
    source = torch.zeros((4, 6), dtype=torch.bfloat16)
    output = torch.empty((4, 5), dtype=torch.bfloat16)
    projection = linear.QuantizedProjection(source, weight, output, session=session,
                                            name="projection", activation_mode=requested)
    assert modes == [expected]
    assert projection.activation_mode == expected


@pytest.mark.parametrize("requested", ["auto", "a16", "quantized"])
def test_sm103_query_receives_explicit_activation_mode(monkeypatch, requested):
    session, weight, values, *_ = projection_fixture(monkeypatch)
    source = torch.zeros((4, 6), dtype=torch.bfloat16)
    output = torch.empty((4, 5), dtype=torch.bfloat16)
    scales = torch.empty(1, dtype=torch.uint8)
    modes = []
    plan = SimpleNamespace(
        request=lambda **kwargs: SimpleNamespace(**kwargs),
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=12),
    )

    def query(*args, activation_mode, **kwargs):
        modes.append(activation_mode)
        return Query()

    monkeypatch.setattr(linear.blockscaled, "weight_parts", lambda _: (values, scales, None, False))
    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda _: True)
    monkeypatch.setattr(linear.sm103_projection, "query_for", query)
    monkeypatch.setattr(linear.sm103_projection, "plan", lambda *args, **kwargs: plan)
    projection = linear.QuantizedProjection(
        source, weight, output, session=session, name="projection", activation_mode=requested
    )
    assert modes == [requested]
    assert projection.activation_mode == requested


@pytest.mark.parametrize("weight", [
    linear_weights.GroupedLinearWeights(parts=(torch.empty(2, 2),), widths=(2,)),
    block_fp8.BlockFP8Weight(values=torch.empty(2, 2), scales=torch.empty(1, 1)),
], ids=["grouped", "block_fp8"])
def test_prepare_projection_refuses_a_bias_it_would_drop(weight):
    with pytest.raises(ValueError, match="bias is not supported"):
        linear.prepare_projection(None, weight, None, session=None, name="projection", workspace=None,
                                  bias=torch.zeros(2))


@pytest.mark.parametrize("weight", [
    linear_weights.GroupedLinearWeights(parts=(torch.empty(2, 2),), widths=(2,)),
    torch.empty(2, 2, dtype=torch.bfloat16),
    block_fp8.BlockFP8Weight(values=torch.empty(2, 2), scales=torch.empty(1, 1)),
    tensor_fp8.TensorFP8Weight(packed=object(), input_scale=torch.ones(1)),
], ids=["grouped", "bf16", "block_fp8", "tensor_fp8"])
def test_prepare_projection_refuses_encoded_for_unsupported_weights(weight):
    with pytest.raises(ValueError, match="encoded requires a blockscaled QuantizedProjection"):
        linear.prepare_projection(None, weight, None, session=None, name="projection", workspace=None,
                                  encoded=object())


def test_mxfp8_scale_mma_storage_inverts_mma_permute():
    physical = (torch.arange(2 * 3 * 32 * 4 * 4, dtype=torch.int64) % 256).to(torch.uint8).reshape(1, 2, 3, 32, 4, 4)
    scale_mma = physical.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    recovered = linear.mxfp8_scale_mma_storage(scale_mma)
    assert recovered.dtype == torch.uint8
    assert recovered.shape == physical.shape
    assert recovered.is_contiguous()
    assert recovered.data_ptr() == physical.data_ptr()
    assert torch.equal(recovered, physical)


@pytest.mark.parametrize("shape,expected_m", [
    ((64, 6), 64),
    ((2, 8, 6), 16),
], ids=["2d", "3d"])
def test_quantized_projection_passes_fixed_row_count_as_expected_m(monkeypatch, shape, expected_m):
    session, weight, *_ = projection_fixture(monkeypatch)
    seen_expected_m = []

    def query(*args, expected_m=None, **kwargs):
        seen_expected_m.append(expected_m)
        return Query()

    monkeypatch.setattr(linear.blockscaled, "query_from_call", query)
    source = torch.zeros(shape, dtype=torch.bfloat16)
    output = torch.empty((*shape[:-1], 5), dtype=torch.bfloat16)
    linear.QuantizedProjection(source, weight, output, session=session, name="projection")
    assert seen_expected_m == [expected_m]


def test_preencoded_mxfp8_projection_passes_fixed_row_count_as_expected_m(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    rows, cols, out_features = 1024, 128, 128
    seen_expected_m = []

    def fake_query(*args, expected_m=None, **kwargs):
        seen_expected_m.append(expected_m)
        return Query()

    class FakePlan:
        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=0)

    def make_cpu_rows(m, k):
        v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(m, k)
        return mxfp8.MXFP8Rows(
            values=torch.zeros(v_shape, dtype=torch.float8_e4m3fn),
            scale_rows=torch.zeros(r_shape, dtype=torch.float8_e8m0fnu),
            scale_mma=torch.zeros(m_shape, dtype=torch.uint8).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        )

    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda _device: False)
    monkeypatch.setattr(linear.blockscaled, "validate_bias", lambda *args, **kwargs: None)
    monkeypatch.setattr(linear.blockscaled, "query_from_call", fake_query)
    monkeypatch.setattr(linear.blockscaled, "plan", lambda _query: FakePlan())
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", lambda v, sr, sm: mxfp8.MXFP8Rows(
        values=v,
        scale_rows=sr.view(torch.float8_e8m0fnu),
        scale_mma=sm.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    ))
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda sm: linear.mxfp8_scale_mma_storage(sm))

    encoded = make_cpu_rows(rows, cols)
    packed_weight = make_cpu_rows(out_features, cols)
    weight = object.__new__(MXFP8LinearWeight)
    object.__setattr__(weight, "weight", packed_weight)
    object.__setattr__(weight, "in_features", cols)
    object.__setattr__(weight, "padded_in_features", cols)
    object.__setattr__(weight, "out_features", out_features)

    source = torch.zeros((rows, cols), dtype=torch.bfloat16)
    output = torch.zeros((rows, out_features), dtype=torch.bfloat16)
    session = SimpleNamespace(prepare=lambda _batch: None)
    linear.QuantizedProjection(
        source,
        weight,
        output,
        session=session,
        name="projection",
        workspace=ScratchArena("cpu"),
        encoded=encoded,
    )
    assert seen_expected_m == [rows]


def test_slice_linear_weight_rows_cpu_and_value_error_fallbacks(monkeypatch):
    dense = torch.arange(256 * 16, dtype=torch.bfloat16).reshape(256, 16)
    sliced = linear.slice_linear_weight_rows(dense, 128, 256)
    assert sliced is not None
    assert sliced.shape == (128, 16)
    assert sliced.data_ptr() == dense[128:256].data_ptr()
    assert torch.equal(sliced, dense[128:256])

    # Bounds, contiguity, and unsupported object fallbacks.
    assert linear.slice_linear_weight_rows(dense, -1, 128) is None
    assert linear.slice_linear_weight_rows(dense, 128, 128) is None
    assert linear.slice_linear_weight_rows(dense, 128, 300) is None
    assert linear.slice_linear_weight_rows(dense.t(), 0, 8) is None
    assert linear.slice_linear_weight_rows(object(), 0, 128) is None

    # Exercise both MXFP8 scale_mma ValueError fallback branches without requiring CUDA.
    from types import SimpleNamespace
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    class _FakeCudaTensor:
        def __init__(self, shape=(256, 128)):
            self.ndim = len(shape)
            self.shape = shape
            self.device = SimpleNamespace(type="cuda")

        def is_contiguous(self):
            return True

        def __getitem__(self, item):
            return _FakeCudaTensor((128, 128))

        def data_ptr(self):
            return 256

    fake_weight = blockscaled.MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(
            values=_FakeCudaTensor((256, 128)),
            scale_rows=None,
            scale_mma=_FakeCudaTensor((32, 4, 2, 4, 1, 1)),
            values_tiled=None,
        ),
        in_features=128,
        padded_in_features=128,
        out_features=256,
    )

    def _raise_storage(_scale_mma):
        raise ValueError("incompatible scale_mma layout")

    monkeypatch.setattr(mxfp8, "dense_scale_storage", _raise_storage)
    assert linear.slice_linear_weight_rows(fake_weight, 128, 256) is None

    for bad_physical in (
        torch.zeros((2, 1, 32, 4, 4), dtype=torch.uint8),
        torch.zeros((2, 2, 1, 32, 4, 4), dtype=torch.uint8),
        torch.zeros((1, 2, 1, 16, 4, 4), dtype=torch.uint8),
    ):
        monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda _s, _p=bad_physical: _p)
        assert linear.slice_linear_weight_rows(fake_weight, 128, 256) is None

    physical = torch.zeros((1, 2, 1, 32, 4, 4), dtype=torch.uint8)
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda _s: physical)

    def _raise_view(_phys, _rows, _cols):
        raise ValueError("incompatible sub-view shape")

    monkeypatch.setattr(mxfp8, "dense_scale_view_from_storage", _raise_view)
    assert linear.slice_linear_weight_rows(fake_weight, 128, 256) is None
