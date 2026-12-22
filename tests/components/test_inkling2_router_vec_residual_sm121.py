# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and capability-gating tests for Inkling 2 split-K router and vectorized residual mix."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    inkling2_router_ops as router_ops,
    inkling2_vec_residual as vec_res_ops,
)


class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor for CPU eligibility and contract tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        device: str | torch.device = "cuda:0",
        ptr: int = 256,
        contiguous: bool = True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device(device)
        self.ndim = len(shape)
        self._ptr = ptr
        self._contiguous = contiguous
        numel = 1
        for dim in shape:
            numel *= dim
        self._numel = numel
        strides = []
        acc = 1
        for dim in reversed(shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def numel(self) -> int:
        return self._numel

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr


@pytest.mark.parametrize(
    "capability,expected",
    [
        ((12, 0), True),
        ((12, 1), True),
        ((10, 3), False),
        ((10, 0), False),
        ((9, 0), False),
        ((8, 9), False),
    ],
)
def test_capability_matrix_gates_splitk_router_and_vec_residual(monkeypatch, capability, expected):
    """Both operators accept SM120 (12, 0) and SM121 (12, 1) and reject other CUDA capabilities."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: capability)
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())

    src = _FakeCudaTensor((4, 2304), torch.bfloat16)
    weight = _FakeCudaTensor((128, 2304), torch.bfloat16)
    bias = _FakeCudaTensor((128,), torch.float32)

    assert router_ops.splitk_router_eligible(src, weight, bias, top_k=8) is expected
    assert vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cuda:0")) is expected


def test_cpu_device_returns_false_without_touching_cuda(monkeypatch):
    """CPU tensors and devices fail eligibility cleanly without invoking torch.cuda queries."""

    def _forbid_cuda(*_args, **_kwargs):
        raise AssertionError("CUDA device query must not run for CPU devices")

    monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _forbid_cuda)
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())

    src = torch.zeros((4, 2304), dtype=torch.bfloat16, device="cpu")
    weight = torch.zeros((128, 2304), dtype=torch.bfloat16, device="cpu")
    bias = torch.zeros((128,), dtype=torch.float32, device="cpu")

    assert not router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
    assert not vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cpu"))


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_unindexed_cuda_device_resolves_current_device(monkeypatch, capability):
    """Unindexed torch.device(cuda) resolves via torch.cuda.current_device() on SM120 and SM121."""
    queried_indices: list[int] = []

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    def _cap(index=None):
        queried_indices.append(index)
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", _cap)
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())

    src = _FakeCudaTensor((4, 2304), torch.bfloat16, device="cuda")
    weight = _FakeCudaTensor((128, 2304), torch.bfloat16, device="cuda")
    bias = _FakeCudaTensor((128,), torch.float32, device="cuda")

    assert router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
    assert vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cuda"))
    assert queried_indices and all(idx == 2 for idx in queried_indices)


def test_missing_b12x_symbols_disable_both_operators_on_sm121(monkeypatch):
    """Missing b12x kernel symbols cause clean fallback to False on SM121."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: None)
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: None)

    src = _FakeCudaTensor((4, 2304), torch.bfloat16)
    weight = _FakeCudaTensor((128, 2304), torch.bfloat16)
    bias = _FakeCudaTensor((128,), torch.float32)

    assert not router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
    assert not vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cuda:0"))


@pytest.mark.parametrize(
    "hidden,expected_splits",
    [
        (0, 0),
        (64, 1),
        (128, 2),
        (192, 3),
        (256, 4),
        (512, 8),
        (2304, 6),
        (4608, 8),
    ],
)
def test_splitk_router_splits_deterministic(hidden, expected_splits):
    assert router_ops._splitk_router_splits(hidden) == expected_splits


@pytest.mark.parametrize("tokens,hidden,experts,top_k,expected", [
    (1, 2304, 128, 8, True),
    (8, 2304, 128, 8, True),
    (4, 2304, 256, 8, True),
    (4, 4608, 128, 8, True),
    (4, 4608, 256, 8, False),
    (4, 256, 1024, 8, False),
    (4, 5120, 128, 8, False),
    (0, 2304, 128, 8, False),
    (9, 2304, 128, 8, False),
    (4, 2304, 128, 4, False),
    (4, 64, 128, 8, False),
    (4, 2304, 8, 8, False),
    (4, 2304, 1040, 8, False),
    (4, 2304, 20, 8, False),
])
def test_splitk_router_sm121_geometry_bounds(monkeypatch, tokens, hidden, experts, top_k, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())

    src = _FakeCudaTensor((tokens, hidden), torch.bfloat16)
    weight = _FakeCudaTensor((experts, hidden), torch.bfloat16)
    bias = _FakeCudaTensor((experts,), torch.float32)
    assert router_ops.splitk_router_eligible(src, weight, bias, top_k=top_k) is expected


def test_sm120_retains_wider_router_and_vec_residual_bounds(monkeypatch):
    """SM120 (12, 0) keeps its existing router weight ceiling and tokens <= 32 residual bound."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())

    for hidden, experts in ((4608, 256), (256, 1024)):
        src = _FakeCudaTensor((4, hidden), torch.bfloat16)
        weight = _FakeCudaTensor((experts, hidden), torch.bfloat16)
        bias = _FakeCudaTensor((experts,), torch.float32)
        assert router_ops.splitk_router_eligible(src, weight, bias, top_k=8)

    assert vec_res_ops.supports_vec_residual_mix(32, 2304, 2, torch.device("cuda:0"))
    assert not vec_res_ops.supports_vec_residual_mix(33, 2304, 2, torch.device("cuda:0"))


@pytest.mark.parametrize("tokens,hidden,sources,expected", [
    (1, 256, 2, True),
    (1, 2304, 2, True),
    (16, 2304, 2, True),
    (17, 2304, 2, False),
    (32, 2304, 2, False),
    (0, 2304, 2, False),
    (33, 2304, 2, False),
    (4, 0, 2, False),
    (4, 128, 2, False),
    (4, 2560, 2, False),
    (4, 4608, 2, False),
    (4, 2304, 1, False),
    (4, 2304, 3, False),
])
def test_vec_residual_sm121_geometry_bounds(monkeypatch, tokens, hidden, sources, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())
    assert vec_res_ops.supports_vec_residual_mix(tokens, hidden, sources, torch.device("cuda:0")) is expected


def test_prepared_loop_layer_routes_via_splitk_on_sm121_without_router_scratch(monkeypatch):
    """PreparedLoopLayer._build_router selects PreparedInkling2SplitKRouter on SM121 for tokens <= 8."""
    import hyperflare_recipes.recipes.inkling2.decoder as decoder_mod
    import hyperflare_recipes.recipes.inkling2.mini_decoder as mini_decoder

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())

    constructed: list[tuple] = []

    class _FakeSplitKRouter:
        def __init__(self, source, weight, bias, *, session, name, route_scale, num_valid_tokens, examples=None):
            assert source is not None and weight is not None and bias is not None
            assert session is not None and num_valid_tokens is not None
            constructed.append((source.shape, weight.shape, name, route_scale))

        def functional(self, *, session=None):
            assert session is not None
            return ("splitk_functional", session)

    monkeypatch.setattr(mini_decoder, "PreparedInkling2SplitKRouter", _FakeSplitKRouter)

    alloc_calls = 0

    def _forbid_or_count_alloc(cls, tokens, device, *, experts, top_k):
        nonlocal alloc_calls
        alloc_calls += 1
        return SimpleNamespace(ids="fallback_ids", weights="fallback_weights", tokens=tokens)

    monkeypatch.setattr(decoder_mod.RouterScratch, "allocate", classmethod(_forbid_or_count_alloc))
    monkeypatch.setattr(
        decoder_mod,
        "UnquantizedProjection",
        lambda *_a, **_kw: SimpleNamespace(functional=lambda **_fkw: "fallback_proj"),
    )
    monkeypatch.setattr(
        decoder_mod,
        "PreparedRouter",
        lambda *_a, **_kw: SimpleNamespace(functional=lambda **_fkw: "fallback_router"),
    )

    weights = SimpleNamespace(
        router=_FakeCudaTensor((128, 2304), torch.bfloat16),
        correction=_FakeCudaTensor((128,), torch.float32),
    )
    text = SimpleNamespace(experts=128, experts_per_token=8, route_scale=2.5)
    meta = SimpleNamespace(live_counts=torch.tensor([4], dtype=torch.int32))
    session = object()

    # Eligible SM121 decode/verify batch (tokens <= 8): uses SplitKRouter and allocates zero RouterScratch.
    layer = object.__new__(mini_decoder.PreparedLoopLayer)
    src_small = _FakeCudaTensor((8, 2304), torch.bfloat16)
    routes = layer._build_router(
        src_small,
        weights,
        text,
        meta,
        tokens=8,
        session=session,
        name="layer0",
        example=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected router_logits example")),
    )
    assert routes is None
    assert layer.splitk_router == ("splitk_functional", session)
    assert layer.router is None
    assert layer.router_projection is None
    assert alloc_calls == 0
    assert constructed == [((8, 2304), (128, 2304), "layer0.splitk_router", 2.5)]

    # Ineligible SM121 prefill batch (tokens > 8): falls back to PreparedRouter + 1 RouterScratch.
    wide_layer = object.__new__(mini_decoder.PreparedLoopLayer)
    src_wide = _FakeCudaTensor((16, 2304), torch.bfloat16)
    fallback_routes = wide_layer._build_router(
        src_wide,
        weights,
        text,
        meta,
        tokens=16,
        session=session,
        name="layer0_wide",
        example=lambda role, shape, dtype=torch.bfloat16: _FakeCudaTensor(shape, dtype),
    )
    assert fallback_routes is not None
    assert wide_layer.splitk_router is None
    assert wide_layer.router == "fallback_router"
    assert wide_layer.router_projection == "fallback_proj"
    assert alloc_calls == 1


def test_prepared_residual_mix_selects_vec_mix_on_sm121(monkeypatch):
    """PreparedResidualMix selects PreparedVecResidualMix on SM121 for eligible 2-source shapes."""
    import hyperflare_recipes.recipes.inkling2.residual as residual_mod

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    monkeypatch.setattr(residual_mod, "is_sm103", lambda _device: False)
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())
    monkeypatch.setattr(
        residual_mod,
        "prepare_triton",
        lambda *_args, **_kwargs: SimpleNamespace(compiled="triton_compiled"),
    )

    vec_calls: list[tuple[int, int, int, bool]] = []

    class _FakeVecMix:
        def __init__(self, source, queries, norms, *, sources, eps, addend, session, name, examples=None):
            assert source is not None and queries is not None and norms and session is not None
            vec_calls.append((source.shape[0], source.shape[1], sources, bool(addend)))

    monkeypatch.setattr(residual_mod, "PreparedVecResidualMix", _FakeVecMix)
    monkeypatch.setattr(
        residual_mod,
        "declaration_tensor",
        lambda cache, role, shape, dtype, device: cache.setdefault((role, shape, dtype), _FakeCudaTensor(shape, dtype, device=device)),
    )

    for tokens, hidden, sources, expect_vec in (
        (1, 2304, 2, True),
        (16, 2304, 2, True),
        (4, 256, 2, True),
        (17, 2304, 2, False),
        (32, 2304, 2, False),
        (4, 2304, 1, False),
        (4, 2304, 3, False),
        (4, 4608, 2, False),
    ):
        examples: dict = {}
        src = _FakeCudaTensor((tokens, hidden), torch.bfloat16, device="cuda:0")
        queries = _FakeCudaTensor((3, hidden), torch.float32, device="cuda:0")
        norms = tuple(_FakeCudaTensor((hidden,), torch.bfloat16, device="cuda:0") for _ in range(3))
        op = residual_mod.PreparedResidualMix(
            src,
            queries,
            norms,
            sources=sources,
            eps=1e-6,
            session=object(),
            name=f"sm121_mix_{tokens}_{hidden}_{sources}",
            addend=True,
            examples=examples,
        )
        assert (op._vec_mix is not None) is expect_vec
        assert (op.fused_compiled is None) is expect_vec
        roles = {k[0] for k in examples}
        if expect_vec:
            assert roles.isdisjoint({"inkling.residual.output0", "inkling.residual.output1", "inkling.residual.output2"})
        else:
            assert {"inkling.residual.output0", "inkling.residual.output1", "inkling.residual.output2"} <= roles

    assert vec_calls == [(1, 2304, 2, True), (16, 2304, 2, True), (4, 256, 2, True)]


def test_tuning_contracts_and_kernel_non_cooperative_invariants():
    """Both tuning contracts produce valid default configs and underlying kernels have zero SM-count lock-in."""
    router_query = router_ops.SplitKRouterQuery(
        operands=(),
        tokens=4,
        experts=128,
        hidden=2304,
        splits=6,
        route_scale=2.5,
        has_valid_tokens=True,
    )
    router_cfg = router_ops.SPLITK_ROUTER_CONTRACT.default_config(router_query, device=None)
    router_ops.SPLITK_ROUTER_CONTRACT.validate_query(router_query, device=None)
    router_ops.SPLITK_ROUTER_CONTRACT.validate_config(router_query, router_cfg, device=None)
    assert router_ops.SPLITK_ROUTER_CONTRACT.decode_config(
        router_ops.SPLITK_ROUTER_CONTRACT.encode_config(router_cfg)
    ) == router_cfg
    assert set(router_ops.SPLITK_ROUTER_CONTRACT.encode_query(router_query)) == router_ops.SPLITK_ROUTER_CONTRACT.query_fields

    vec_query = vec_res_ops.VecResidualMixQuery(
        hidden=2304,
        sources=2,
        has_addend=True,
        normalize=True,
        eps=1e-6,
        norm_eps=1e-6,
    )
    vec_cfg = vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.default_config(vec_query, device=None)
    vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.validate_query(vec_query, device=None)
    vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.validate_config(vec_query, vec_cfg, device=None)
    assert vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.decode_config(
        vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.encode_config(vec_cfg)
    ) == vec_cfg
    assert set(vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.encode_query(vec_query)) == vec_res_ops.VEC_RESIDUAL_MIX_CONTRACT.query_fields

    splitk_cls = router_ops.load_b12x_symbol("b12x.moe._inkling2_splitk_router", "SplitKRouterGemvKernel")
    if splitk_cls is not None:
        kernel = splitk_cls(128, 2304, 6)
        assert kernel.MAX_ROWS == 8
        assert kernel.chunks == 6
        assert not hasattr(kernel, "cooperative_grid_policy")

    vec_cls = vec_res_ops.load_b12x_symbol("b12x.norm.inkling2_residual", "VecResidualMixKernel")
    if vec_cls is not None:
        kernel = vec_cls(2304, 2, True, True, 1e-6, 1e-6)
        assert kernel.n_threads == 288
        assert kernel.warps == 9
        assert kernel.red_elems == 128
        assert not hasattr(kernel, "cooperative_grid_policy")
