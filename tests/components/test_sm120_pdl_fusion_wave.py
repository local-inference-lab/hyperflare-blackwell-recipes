# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring and contract tests for SM120 b12x PDL fusion wave components."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x.gemm import blockscaled
from b12x.preparation import device as b12x_device
from b12x.preparation.types import DeviceIdentity
from b12x.quantization import mxfp8, nvfp4
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components import expert_overlap
from hyperflare_recipes.components.dense_epilogues import (
    NVFP4_FUSED_ACT_MIN_AUTO_ROWS,
    NVFP4_FUSED_GATED_MIN_AUTO_ROWS,
    SWIGLU_QUANT_MIN_AUTO_ROWS,
    PreparedFusedActDown,
    supports_fused_act_mxfp8_down,
    supports_fused_act_nvfp4_down,
)
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.mhc import (
    PreparedMHCCombineNormMXFP8,
    supports_combine_norm_mxfp8,
)
from hyperflare_recipes.components.mlp import PreparedMLP, PreparedUngatedMLP
from hyperflare_recipes.components.moe import (
    PreparedMoeCombineNorm,
    supports_fused_moe_combine_norm,
)
from hyperflare_recipes.components.paged_attention import (
    PreparedFusedRoPENVFP4KVWriter,
    supports_fused_rope_nvfp4_kv_write,
)
from hyperflare_recipes.components.weights import MLPWeights


class _DummySession(RecordedPreparationSession):
    def __init__(self, *, native_dense_activations: bool = False):
        self.native_dense_activations = native_dense_activations
        self.requests = []
        self.finalizers = []
        self._benchmark_resources = {}

    def declare(self, requests, *, coordinator=None):
        del coordinator
        self.requests.extend(requests)

    def prepare(self, requests):
        self.requests.extend(requests)

    def register_finalizer(self, callback, **_kwargs):
        self.finalizers.append(callback)

    def benchmark_resource(self, key, factory):
        if key not in self._benchmark_resources:
            self._benchmark_resources[key] = factory()
        return self._benchmark_resources[key]


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed torch.Tensor subclass reporting a synthetic CUDA device for CPU tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, cuda_index: int = 0):
        tensor = torch.Tensor._make_subclass(cls, data, require_grad=False)
        tensor._fake_device = torch.device("cuda", int(cuda_index))
        return tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return self._fake_device

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        cuda_index = 0

        def _unwrap(value):
            nonlocal cuda_index
            if isinstance(value, _FakeCudaTensor):
                cuda_index = value._fake_device.index
                return value.as_subclass(torch.Tensor)
            if isinstance(value, tuple):
                return tuple(_unwrap(item) for item in value)
            if isinstance(value, list):
                return [_unwrap(item) for item in value]
            return value

        unwrapped_args = tuple(_unwrap(arg) for arg in args)
        unwrapped_kwargs = {key: _unwrap(val) for key, val in kwargs.items()}
        result = func(*unwrapped_args, **unwrapped_kwargs)
        if isinstance(result, torch.Tensor) and not isinstance(result, _FakeCudaTensor):
            return _FakeCudaTensor(result, cuda_index=cuda_index)
        return result


def _fake_cuda_empty(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    cuda_index: int = 0,
) -> _FakeCudaTensor:
    return _FakeCudaTensor(torch.empty(shape, dtype=dtype), cuda_index=cuda_index)


def _fake_sm120_device(_device=None):
    return b12x_device.DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=188,
            product_name="RTX PRO 6000",
        ),
    )


def _cpu_nvfp4_weight(
    out_features: int,
    in_features: int,
    *,
    with_act_scale: bool = True,
    global_scale_kind: str = "reciprocal",
) -> blockscaled.NVFP4LinearWeight:
    values = torch.zeros((out_features, in_features // 2), dtype=torch.uint8)
    scale_shape = nvfp4.fused_act_nvfp4_scale_shape(
        out_features, in_features, scale_layout="swizzled_128x4"
    )
    scale_bytes = torch.full(scale_shape, 0x38, dtype=torch.uint8)
    scale_mma = as_grouped_scale_view(
        scale_bytes.reshape(1, -1), out_features, in_features
    )
    global_scale = torch.ones((1,), dtype=torch.float32)
    act_scale = torch.ones((1,), dtype=torch.float32) if with_act_scale else None
    return blockscaled.NVFP4LinearWeight(
        values=values,
        scale_mma=scale_mma,
        global_scale=global_scale,
        global_scale_kind=global_scale_kind,
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act_scale,
    )


def _cpu_mxfp8_weight(
    out_features: int,
    in_features: int,
) -> blockscaled.MXFP8LinearWeight:
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
        out_features, in_features
    )
    values = torch.zeros(val_shape, dtype=torch.float8_e4m3fn)
    scale_rows = torch.full(row_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    scale_mma = (
        torch.full(mma_shape, 127, dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0)
    )
    packed = mxfp8.MXFP8Rows(
        values=values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
    )
    return blockscaled.MXFP8LinearWeight(
        weight=packed,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=in_features,
    )


def test_support_predicates_geometry_and_mode_gating() -> None:
    assert supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=128, rope_dim=128, page_size=64
    )
    assert not supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=512, rope_dim=128, page_size=64
    )
    assert not supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=128, rope_dim=128, page_size=8
    )

    assert supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype="fp32")
    assert supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype=None)
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=1, norm_dtype="fp32")
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=32, norm_dtype="fp32")
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype="bf16")

    assert supports_combine_norm_mxfp8(hidden_size=4096)
    assert not supports_combine_norm_mxfp8(hidden_size=100)

    w_nvfp4 = _cpu_nvfp4_weight(512, 1024, with_act_scale=True)
    w_nvfp4_no_scale = _cpu_nvfp4_weight(512, 1024, with_act_scale=False)
    inter_small = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS - 1, 1024), dtype=torch.bfloat16)
    out_small = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS - 1, 512), dtype=torch.bfloat16)
    inter_relu2_min = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS, 1024), dtype=torch.bfloat16)
    out_relu2_min = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS, 512), dtype=torch.bfloat16)
    inter_mid = torch.empty((NVFP4_FUSED_GATED_MIN_AUTO_ROWS - 1, 1024), dtype=torch.bfloat16)
    out_mid = torch.empty((NVFP4_FUSED_GATED_MIN_AUTO_ROWS - 1, 512), dtype=torch.bfloat16)
    inter_gated_min = torch.empty((NVFP4_FUSED_GATED_MIN_AUTO_ROWS, 1024), dtype=torch.bfloat16)
    out_gated_min = torch.empty((NVFP4_FUSED_GATED_MIN_AUTO_ROWS, 512), dtype=torch.bfloat16)

    # Ungated relu2 NVFP4 activates at NVFP4_FUSED_ACT_MIN_AUTO_ROWS (81);
    # gated silu_and_mul / swigluoai NVFP4 activates at NVFP4_FUSED_GATED_MIN_AUTO_ROWS (256).
    assert not supports_fused_act_nvfp4_down(
        inter_small, w_nvfp4, out_small, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_nvfp4_down(
        inter_relu2_min, w_nvfp4, out_relu2_min, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_relu2_min, w_nvfp4, out_relu2_min, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_mid, w_nvfp4, out_mid, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_nvfp4_down(
        inter_gated_min, w_nvfp4, out_gated_min, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_nvfp4_down(
        inter_small, w_nvfp4, out_small, activation="silu_and_mul", activation_mode="quantized", down_bias=None
    )
    native_session = SimpleNamespace(native_dense_activations=True)
    assert supports_fused_act_nvfp4_down(
        inter_small,
        w_nvfp4,
        out_small,
        activation="relu2",
        activation_mode="auto",
        down_bias=None,
        session=native_session,
    )
    assert not supports_fused_act_nvfp4_down(
        inter_gated_min, w_nvfp4, out_gated_min, activation="silu_and_mul", activation_mode="a16", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_gated_min, w_nvfp4_no_scale, out_gated_min, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_gated_min, w_nvfp4, out_gated_min, activation="gelu_and_mul", activation_mode="auto", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_gated_min,
        w_nvfp4,
        out_gated_min,
        activation="silu_and_mul",
        activation_mode="auto",
        down_bias=None,
        round_silu=False,
    )
    assert not supports_fused_act_nvfp4_down(
        inter_gated_min,
        w_nvfp4,
        out_gated_min,
        activation="swigluoai",
        activation_mode="auto",
        down_bias=None,
        clamp_after_silu=True,
    )

    w_mxfp8 = _cpu_mxfp8_weight(512, 1024)
    inter_mx_small = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS - 1, 1024), dtype=torch.bfloat16)
    out_mx_small = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS - 1, 512), dtype=torch.bfloat16)
    inter_mx_large = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS, 1024), dtype=torch.bfloat16)
    out_mx_large = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS, 512), dtype=torch.bfloat16)
    assert not supports_fused_act_mxfp8_down(
        inter_mx_small, w_mxfp8, out_mx_small, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_mxfp8_down(
        inter_mx_large, w_mxfp8, out_mx_large, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_mxfp8_down(
        inter_mx_small, w_mxfp8, out_mx_small, activation="relu2", activation_mode="quantized", down_bias=None
    )
    assert not supports_fused_act_mxfp8_down(
        inter_mx_large, w_mxfp8, out_mx_large, activation="relu2", activation_mode="a16", down_bias=None
    )
    assert not supports_fused_act_mxfp8_down(
        inter_mx_large,
        w_mxfp8,
        out_mx_large,
        activation="relu2",
        activation_mode="auto",
        down_bias=None,
        activation_scale=torch.ones((1,), dtype=torch.float32),
    )
    for unsupported_mx_act in ("silu_and_mul", "gelu_and_mul", "swigluoai"):
        assert not supports_fused_act_mxfp8_down(
            inter_mx_large,
            w_mxfp8,
            out_mx_large,
            activation=unsupported_mx_act,
            activation_mode="auto",
            down_bias=None,
        )


def test_prepared_mlp_and_ungated_mlp_select_fused_act_down() -> None:
    hidden, inter = 512, 1024
    w_gu_nvfp4 = _cpu_nvfp4_weight(2 * inter, hidden)
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    w_up_mxfp8 = _cpu_mxfp8_weight(inter, hidden)
    w_down_mxfp8 = _cpu_mxfp8_weight(hidden, inter)
    w_up_nvfp4 = _cpu_nvfp4_weight(inter, hidden)

    session = _DummySession()

    # 1) PreparedMLP NVFP4 large M (>= 256) -> selects PreparedFusedActDown (w31)
    m_gated = 256
    mlp_nvfp4 = PreparedMLP(
        torch.empty((m_gated, hidden), dtype=torch.bfloat16),
        MLPWeights(w_gu_nvfp4, w_down_nvfp4),
        torch.empty((m_gated, 2 * inter), dtype=torch.bfloat16),
        torch.empty((m_gated, inter), dtype=torch.bfloat16),
        torch.empty((m_gated, hidden), dtype=torch.bfloat16),
        session=session,
        name="mlp_nvfp4_large",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(mlp_nvfp4.fused_act_down, PreparedFusedActDown)
    assert mlp_nvfp4.down_projection is mlp_nvfp4.fused_act_down
    assert mlp_nvfp4.activation_plan is None
    assert mlp_nvfp4.fused_act_down.recipe == "nvfp4"
    assert mlp_nvfp4.fused_act_down.activation == "silu_and_mul"
    assert mlp_nvfp4.fused_act_down.act_plan.query.w13_layout == "w31"
    nvfp4_act_plan = mlp_nvfp4.fused_act_down.act_plan
    assert (
        len(
            tuple(
                nvfp4_act_plan.contract.iterate(
                    nvfp4_act_plan.contract.configure(nvfp4_act_plan.query, device=None)
                )
            )
        )
        == 1
    )

    # 2) PreparedMLP NVFP4 M=128 auto stays unfused (below gated crossover 256)
    m_mid = 128
    mlp_nvfp4_mid = PreparedMLP(
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        MLPWeights(w_gu_nvfp4, w_down_nvfp4),
        torch.empty((m_mid, 2 * inter), dtype=torch.bfloat16),
        torch.empty((m_mid, inter), dtype=torch.bfloat16),
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        session=session,
        name="mlp_nvfp4_mid",
        workspace=None,
        activation_mode="auto",
    )
    assert mlp_nvfp4_mid.fused_act_down is None
    assert mlp_nvfp4_mid.activation_plan is not None

    # 3) PreparedUngatedMLP relu2 NVFP4 at M=81 -> selects PreparedFusedActDown
    m_relu2 = NVFP4_FUSED_ACT_MIN_AUTO_ROWS
    ungated_nvfp4 = PreparedUngatedMLP(
        torch.empty((m_relu2, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m_relu2, inter), dtype=torch.bfloat16),
        torch.empty((m_relu2, inter), dtype=torch.bfloat16),
        torch.empty((m_relu2, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="ungated_nvfp4",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(ungated_nvfp4.fused_act_down, PreparedFusedActDown)
    assert ungated_nvfp4.activation_plan is None
    assert ungated_nvfp4.fused_act_down.recipe == "nvfp4"
    assert ungated_nvfp4.fused_act_down.activation == "relu2"

    # 4) PreparedUngatedMLP relu2 MXFP8 -> selects PreparedFusedActDown (w13)
    ungated_mxfp8 = PreparedUngatedMLP(
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        w_up_mxfp8,
        w_down_mxfp8,
        torch.empty((m_mid, inter), dtype=torch.bfloat16),
        torch.empty((m_mid, inter), dtype=torch.bfloat16),
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="ungated_mxfp8",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(ungated_mxfp8.fused_act_down, PreparedFusedActDown)
    assert ungated_mxfp8.activation_plan is None
    assert ungated_mxfp8.fused_act_down.recipe == "mxfp8"
    assert ungated_mxfp8.fused_act_down.act_plan.query.w13_layout == "w13"
    mxfp8_act_plan = ungated_mxfp8.fused_act_down.act_plan
    assert (
        len(
            tuple(
                mxfp8_act_plan.contract.iterate(
                    mxfp8_act_plan.contract.configure(mxfp8_act_plan.query, device=None)
                )
            )
        )
        == 1
    )

    # 5) PreparedUngatedMLP relu2 MXFP8 with explicit down_activation_scale falls back cleanly.
    ungated_mxfp8_scaled = PreparedUngatedMLP(
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        w_up_mxfp8,
        w_down_mxfp8,
        torch.empty((m_mid, inter), dtype=torch.bfloat16),
        torch.empty((m_mid, inter), dtype=torch.bfloat16),
        torch.empty((m_mid, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="ungated_mxfp8_scaled",
        workspace=None,
        activation_mode="auto",
        down_activation_scale=torch.ones((1,), dtype=torch.float32),
    )
    assert ungated_mxfp8_scaled.fused_act_down is None
    assert ungated_mxfp8_scaled.activation_plan is not None


def test_prepared_rope_kv_moe_combine_mhc_declarations(monkeypatch) -> None:
    session = _DummySession()

    # 1) PreparedFusedRoPENVFP4KVWriter
    m, hq, hkv, d, p = 8, 16, 4, 128, 64
    writer = PreparedFusedRoPENVFP4KVWriter(
        _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
        _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
        _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
        _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
        _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
        _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
        _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
        _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
        _fake_cuda_empty((m,), dtype=torch.int64),
        _fake_cuda_empty((m,), dtype=torch.int64),
        _fake_cuda_empty((d // 2,), dtype=torch.float32),
        session=session,
        name="rope_nvfp4_kv",
        q_norm_weight=_fake_cuda_empty((d,), dtype=torch.bfloat16),
        k_norm_weight=_fake_cuda_empty((d,), dtype=torch.bfloat16),
    )
    assert writer.plan.component_id == "attention.fused_rope_nvfp4_kv"
    assert writer.plan._device == torch.device("cuda", 0)
    assert len(tuple(writer.plan.contract.iterate(writer.plan.contract.configure(writer.plan.query, device=None)))) == 1
    writer_req = next(req for req in session.requests if req.name == "rope_nvfp4_kv")
    seen_writer_kwargs = []
    writer_call = writer_req.prepare_call(
        SimpleNamespace(run=lambda **kw: seen_writer_kwargs.append(kw))
    )
    writer_call.run()
    assert len(seen_writer_kwargs) == 1
    assert seen_writer_kwargs[0]["query"].device == torch.device("cuda", 0)
    assert tuple(seen_writer_kwargs[0]["q_out"].shape) == (m, hq, d)
    fn_writer = writer.functional()
    assert fn_writer.plan is writer.plan

    # Reject mismatched or unsupported QK norm weight dtypes.
    with pytest.raises(ValueError, match="k_norm_weight dtype"):
        PreparedFusedRoPENVFP4KVWriter(
            _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
            _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
            _fake_cuda_empty((m,), dtype=torch.int64),
            _fake_cuda_empty((m,), dtype=torch.int64),
            _fake_cuda_empty((d // 2,), dtype=torch.float32),
            session=session,
            name="rope_nvfp4_kv_bad_mismatch",
            q_norm_weight=_fake_cuda_empty((d,), dtype=torch.bfloat16),
            k_norm_weight=_fake_cuda_empty((d,), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="q_norm_weight dtype"):
        PreparedFusedRoPENVFP4KVWriter(
            _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hkv, d), dtype=torch.bfloat16),
            _fake_cuda_empty((m, hq, d), dtype=torch.bfloat16),
            _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 2), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
            _fake_cuda_empty((4, p, hkv, d // 16), dtype=torch.uint8),
            _fake_cuda_empty((m,), dtype=torch.int64),
            _fake_cuda_empty((m,), dtype=torch.int64),
            _fake_cuda_empty((d // 2,), dtype=torch.float32),
            session=session,
            name="rope_nvfp4_kv_bad_fp16",
            q_norm_weight=_fake_cuda_empty((d,), dtype=torch.float16),
            k_norm_weight=_fake_cuda_empty((d,), dtype=torch.float16),
        )

    # 2) PreparedMoeCombineNorm: priming synthesizes in-bounds unpermute_indices.
    h, top_k = 1024, 8
    bad_unpermute = _FakeCudaTensor(torch.full((m, top_k), 999999, dtype=torch.int32))
    moe_cn = PreparedMoeCombineNorm(
        _fake_cuda_empty((m * top_k, h), dtype=torch.bfloat16),
        bad_unpermute,
        _fake_cuda_empty((m, top_k), dtype=torch.float32),
        _fake_cuda_empty((m, h), dtype=torch.bfloat16),
        session=session,
        name="moe_combine_norm",
        shared_expert=_fake_cuda_empty((m, h), dtype=torch.bfloat16),
        residual=_fake_cuda_empty((m, h), dtype=torch.bfloat16),
        norm_weight=_fake_cuda_empty((h,), dtype=torch.bfloat16),
    )
    assert moe_cn.plan.component_id == "moe.combine_norm"
    assert moe_cn.plan._device == torch.device("cuda", 0)
    moe_candidates = tuple(
        moe_cn.plan.contract.iterate(moe_cn.plan.contract.configure(moe_cn.plan.query, device=None))
    )
    assert len(moe_candidates) == 4
    assert {cfg.num_warps for _, cfg in moe_candidates} == {4, 8, 16, 32}
    assert all(cfg.use_pdl is True for _, cfg in moe_candidates)
    moe_req = next(req for req in session.requests if req.name == "moe_combine_norm")
    seen_moe_indices = []
    seen_arange_devices = []
    real_arange = torch.arange

    def _cpu_backed_cuda_arange(*args, **kwargs):
        device = kwargs.get("device")
        if device is not None:
            parsed = torch.device(device)
            if parsed.type == "cuda":
                seen_arange_devices.append(parsed)
                cpu_kwargs = dict(kwargs)
                cpu_kwargs["device"] = "cpu"
                return _FakeCudaTensor(
                    real_arange(*args, **cpu_kwargs),
                    cuda_index=0 if parsed.index is None else parsed.index,
                )
        return real_arange(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "arange", _cpu_backed_cuda_arange)
        moe_call = moe_req.prepare_call(
            SimpleNamespace(run=lambda _eo, idx, *_a, **_kw: seen_moe_indices.append(idx))
        )
    moe_call.run()
    assert seen_arange_devices == [torch.device("cuda", 0)]
    assert len(seen_moe_indices) == 1
    assert seen_moe_indices[0].device == torch.device("cuda", 0)
    assert tuple(seen_moe_indices[0].shape) == (m, top_k)
    assert seen_moe_indices[0].dtype == torch.int32
    assert int(seen_moe_indices[0].min()) >= 0
    assert int(seen_moe_indices[0].max()) < m * top_k
    assert moe_call.priming_owners == (seen_moe_indices[0],)
    moe_cn.functional()
    assert moe_cn.output is None

    # 3) PreparedMHCCombineNormMXFP8: lazy priming outputs and bound/functional finalization.
    mhc_session = _DummySession()
    mhc_cn_fn = PreparedMHCCombineNormMXFP8(
        torch.empty((m, 4, h), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        session=mhc_session,
        name="mhc_combine_norm_mxfp8_fn",
        pre_mix=torch.empty((m, 4), dtype=torch.float32),
        emit_norm_bf16=True,
    )
    assert mhc_cn_fn.plan.component_id == "norm.mhc_combine_norm_mxfp8"
    assert len(tuple(mhc_cn_fn.plan.contract.iterate(mhc_cn_fn.plan.contract.configure(mhc_cn_fn.plan.query, device=None)))) == 1
    # No eager output allocation before priming/finalization.
    assert mhc_cn_fn._bound_outputs is None
    mhc_req = next(req for req in mhc_session.requests if req.name == "mhc_combine_norm_mxfp8_fn")
    mhc_call = mhc_req.prepare_call(SimpleNamespace(run=lambda *_a, **_kw: None))
    assert mhc_call.owners == ()
    assert len(mhc_call.priming_owners) == 3
    mhc_cn_fn.functional()
    for cb in mhc_session.finalizers:
        cb()
    assert mhc_cn_fn._bound_outputs is None

    mhc_bound_session = _DummySession()
    mhc_cn_bound = PreparedMHCCombineNormMXFP8(
        torch.empty((m, 4, h), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        session=mhc_bound_session,
        name="mhc_combine_norm_mxfp8_bound",
        pre_mix=torch.empty((m, 4), dtype=torch.float32),
        emit_norm_bf16=True,
    )
    assert mhc_cn_bound._bound_outputs is None
    for cb in mhc_bound_session.finalizers:
        cb()
    assert mhc_cn_bound._bound_outputs is not None
    assert mhc_cn_bound._bound_outputs[2] is not None
    assert mhc_cn_bound._bound_outputs[3] is None


def test_concurrent_shared_expert_accepts_fused_act_down_wiring(monkeypatch) -> None:
    monkeypatch.setattr(b12x_device, "detect_device", _fake_sm120_device)
    hidden, inter, m = 512, 1024, 16
    w_up_nvfp4 = _cpu_nvfp4_weight(inter, hidden)
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    w_up_mxfp8 = _cpu_mxfp8_weight(inter, hidden)
    w_down_mxfp8 = _cpu_mxfp8_weight(hidden, inter)

    class _FakeArena(ScratchArena):
        def __init__(self):
            super().__init__(torch.device("cpu"), overlap=True)
            self.registered = []

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=0x1234)

        def register_parallel(self, a, b):
            self.registered.append((a, b))
            super().register_parallel(a, b)

    arena = _FakeArena()
    session = _DummySession()

    mlp_nvfp4 = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="shared_nvfp4",
        workspace=arena,
        activation_mode="quantized",
    )
    cse_nvfp4 = ConcurrentSharedExpert(
        mlp_nvfp4,
        parallel_plans=(mlp_nvfp4.up_projection.plan,),
        session=session,
        workspace=arena,
    )
    assert cse_nvfp4.scale_kinds[1] == 4
    assert cse_nvfp4.quantizers[1] == mlp_nvfp4.fused_act_down.act_plan.handle
    assert cse_nvfp4.plans[-1] == 0

    mlp_mxfp8 = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_mxfp8,
        w_down_mxfp8,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="shared_mxfp8",
        workspace=arena,
        activation_mode="quantized",
    )
    cse_mxfp8 = ConcurrentSharedExpert(
        mlp_mxfp8,
        parallel_plans=(mlp_mxfp8.up_projection.plan,),
        session=session,
        workspace=arena,
    )
    assert cse_mxfp8.scale_kinds[1] == 5
    assert cse_mxfp8.quantizers[1] == mlp_mxfp8.fused_act_down.act_plan.handle
    assert cse_mxfp8.plans[-1] == 0

    # Exercise bound finalization under the RecordedPreparationSession trim/freeze lifecycle:
    # bound bases stay disjoint from arena.tensor so ConcurrentSharedExpert cannot alias
    # main-stream scratch and trimming to plan scratch cannot fail.
    required = max(
        max(req.plan.memory_requirements().scratch_nbytes for req in session.requests),
        arena.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes),
    )
    arena.reserve(required)
    arena.trim(required)
    arena.freeze()
    arena.finalize()
    for cse, mlp in ((cse_nvfp4, mlp_nvfp4), (cse_mxfp8, mlp_mxfp8)):
        assert len(cse.bound_encoded) == 2
        assert cse.bound_encoded == list(mlp.fused_act_down.encoded_bases)
        assert cse.streamk_offset == 0
        assert cse.streamk_nbytes == 0
        for base in cse.bound_encoded:
            assert base.untyped_storage().data_ptr() != arena.tensor.untyped_storage().data_ptr()

    # Exercise functional finalization with PreparedFusedActDown.
    arena_fn = _FakeArena()
    session_fn = _DummySession()
    mlp_fn = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session_fn,
        name="shared_nvfp4_fn",
        workspace=arena_fn,
        activation_mode="quantized",
    )
    cse_fn = ConcurrentSharedExpert(
        mlp_fn,
        parallel_plans=(mlp_fn.up_projection.plan,),
        session=session_fn,
        workspace=arena_fn,
    ).functional(session=session_fn)
    required_fn = max(
        max(req.plan.memory_requirements().scratch_nbytes for req in session_fn.requests),
        arena_fn.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes),
    )
    arena_fn.reserve(required_fn)
    arena_fn.trim(required_fn)
    arena_fn.freeze()
    arena_fn.finalize()
    assert cse_fn.outputs is None
    assert cse_fn.scale_kinds[1] == 4
    assert cse_fn.quantizers[1] == mlp_fn.fused_act_down.act_plan.handle
    assert cse_fn.encoding_offsets == [0, 0, 2]
    assert len(cse_fn.encoded_layouts) == 2
    assert cse_fn.streamk_offset == 0
    assert cse_fn.streamk_nbytes == 0

    # Exercise PreparedMLP with finite swiglu_limit and both GLM53 default (1.0, 0.0)
    # and OAI (1.702, 1.0) alpha/beta overrides inside ConcurrentSharedExpert.
    w_gu_nvfp4 = _cpu_nvfp4_weight(2 * inter, hidden)
    for tag, limit, alpha, beta in (
        ("glm53", 10.0, 1.0, 0.0),
        ("oai", 7.0, 1.702, 1.0),
    ):
        arena_swi = _FakeArena()
        session_swi = _DummySession()
        mlp_swi = PreparedMLP(
            torch.empty((m, hidden), dtype=torch.bfloat16),
            MLPWeights(w_gu_nvfp4, w_down_nvfp4),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16),
            torch.empty((m, inter), dtype=torch.bfloat16),
            torch.empty((m, hidden), dtype=torch.bfloat16),
            session=session_swi,
            name=f"shared_swigluoai_{tag}",
            workspace=arena_swi,
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            activation_mode="quantized",
        )
        assert isinstance(mlp_swi.fused_act_down, PreparedFusedActDown)
        assert mlp_swi.fused_act_down.activation == "swigluoai"
        cse_swi = ConcurrentSharedExpert(
            mlp_swi,
            parallel_plans=(mlp_swi.up_projection.plan,),
            session=session_swi,
            workspace=arena_swi,
        ).functional(session=session_swi)
        assert cse_swi.scale_kinds[1] == 4
        assert cse_swi.limit == limit
        assert cse_swi.swiglu_alpha == alpha
        assert cse_swi.swiglu_beta == beta
        req_swi = max(
            max(req.plan.memory_requirements().scratch_nbytes for req in session_swi.requests),
            arena_swi.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes),
        )
        arena_swi.reserve(req_swi)
        arena_swi.trim(req_swi)
        arena_swi.freeze()
        arena_swi.finalize()

        start_args = []
        join_args = []
        with monkeypatch.context() as mp:
            mp.setattr(expert_overlap, "_start_shared_expert", lambda *args: start_args.append(args))
            mp.setattr(expert_overlap, "_join_shared_expert", lambda *args: join_args.append(args))
            src = torch.empty((m, hidden), dtype=torch.bfloat16)
            pending = cse_swi.start(src)
            cse_swi.finish(pending, torch.zeros_like(src))
        assert start_args[0][-2:] == (alpha, beta)
        assert join_args[0][-2:] == (alpha, beta)


def test_prepared_fused_act_down_prepare_gemm_preserves_arena_envelope() -> None:
    hidden, inter, m = 512, 1024, 128
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    arena = ScratchArena(torch.device("cpu"), overlap=False)
    session = _DummySession()
    proj = PreparedFusedActDown(
        torch.empty((m, 2 * inter), dtype=torch.bfloat16),
        w_down_nvfp4,
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="silu_and_mul",
        session=session,
        name="fused_act_envelope",
        workspace=arena,
    )
    gemm_request = next(req for req in session.requests if req.name == "fused_act_envelope")
    arena.reserve(max(arena.nbytes, 4096))
    reserved_before = arena.nbytes

    call_zero = gemm_request.prepare_call(SimpleNamespace(required_workspace=0, run=lambda *a: None))
    assert arena.nbytes == reserved_before
    assert call_zero.owners == (arena,)
    assert call_zero.priming_owners == ()

    call_sk = gemm_request.prepare_call(SimpleNamespace(required_workspace=4096, run=lambda *a: None))
    assert arena.nbytes == reserved_before
    assert call_sk.owners == (arena,)
    assert len(call_sk.priming_owners) == 2
    for base in call_sk.priming_owners:
        assert base.untyped_storage().data_ptr() != arena.tensor.untyped_storage().data_ptr()
    assert proj.encoded_bases is not None

    # Fixed torch.Tensor workspace bounds query.workspace_nbytes, validates alignment/size,
    # and keeps priming-only activation bases out of owners.
    ws_fixed = torch.empty(4096, dtype=torch.uint8)
    session_fixed = _DummySession()
    proj_fixed = PreparedFusedActDown(
        torch.empty((m, 2 * inter), dtype=torch.bfloat16),
        w_down_nvfp4,
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="swigluoai",
        session=session_fixed,
        name="fused_act_fixed_ws",
        workspace=ws_fixed,
    )
    assert proj_fixed.plan.query.workspace_nbytes == 4096
    assert proj_fixed._oai_kwargs == {}
    gemm_req_fixed = next(req for req in session_fixed.requests if req.name == "fused_act_fixed_ws")
    call_fixed = gemm_req_fixed.prepare_call(SimpleNamespace(required_workspace=4096, run=lambda *a: None))
    assert len(call_fixed.priming_owners) == 2
    owner_ids = {id(obj) for obj in call_fixed.owners}
    for base in call_fixed.priming_owners:
        assert id(base) not in owner_ids
    with pytest.raises(ValueError, match="smaller than required candidate workspace"):
        gemm_req_fixed.prepare_call(SimpleNamespace(required_workspace=8192, run=lambda *a: None))

    # Benchmark call produces non-zero NVFP4 inputs (0x22 = +1.0) and exposes a produce callback.
    bench_call = gemm_req_fixed.benchmark_call(SimpleNamespace(required_workspace=0, run=lambda *a: None))
    assert bench_call.produce is not None
    bench_call.produce()
    tq_bench, tsf_bench = bench_call.owners[0], bench_call.owners[1]
    assert torch.all(tq_bench == 0x22)
    assert torch.all(tsf_bench == 0x38)

    # Off-arena workspace=None also keeps priming bases out of owners.
    session_none = _DummySession()
    PreparedFusedActDown(
        torch.empty((m, 2 * inter), dtype=torch.bfloat16),
        w_down_nvfp4,
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="silu_and_mul",
        session=session_none,
        name="fused_act_none_ws",
        workspace=None,
    )
    gemm_req_none = next(req for req in session_none.requests if req.name == "fused_act_none_ws")
    call_none = gemm_req_none.prepare_call(SimpleNamespace(required_workspace=0, run=lambda *a: None))
    assert len(call_none.priming_owners) == 2
    none_owner_ids = {id(obj) for obj in call_none.owners}
    for base in call_none.priming_owners:
        assert id(base) not in none_owner_ids

    # Invalid tensor workspaces (bad dtype / unaligned length) and MXFP8 activation_scale fail loudly.
    with pytest.raises(ValueError, match="4-byte-aligned"):
        PreparedFusedActDown(
            torch.empty((m, 2 * inter), dtype=torch.bfloat16),
            w_down_nvfp4,
            torch.empty((m, hidden), dtype=torch.bfloat16),
            activation="silu_and_mul",
            session=_DummySession(),
            name="bad_ws_len",
            workspace=torch.empty(10, dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="4-byte-aligned"):
        PreparedFusedActDown(
            torch.empty((m, 2 * inter), dtype=torch.bfloat16),
            w_down_nvfp4,
            torch.empty((m, hidden), dtype=torch.bfloat16),
            activation="silu_and_mul",
            session=_DummySession(),
            name="bad_ws_dtype",
            workspace=torch.empty(64, dtype=torch.float32),
        )
    w_down_mxfp8 = _cpu_mxfp8_weight(hidden, inter)
    with pytest.raises(ValueError, match="does not support activation_scale"):
        PreparedFusedActDown(
            torch.empty((m, inter), dtype=torch.bfloat16),
            w_down_mxfp8,
            torch.empty((m, hidden), dtype=torch.bfloat16),
            activation="relu2",
            session=_DummySession(),
            name="bad_mx_scale",
            workspace=None,
            activation_scale=torch.ones((1,), dtype=torch.float32),
        )
