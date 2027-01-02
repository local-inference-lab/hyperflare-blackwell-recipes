# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for Mistral 5 persistent-storage accounting and MXFP8 scale handling."""

from __future__ import annotations

import os
import subprocess
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import _mxfp4_source_reuse
from hyperflare_recipes.parameters import mxfp8_packed_bytes
from hyperflare_recipes.recipes.mistral5 import weights as weights_mod
from hyperflare_recipes.recipes.mistral5.config import GDPConfig, Mistral5Config, MoEConfig
from hyperflare_recipes.recipes.mistral5.recipe import (
    _FLASH_GDP_LAYERS,
    _FLASH_GDP_OUT_COLS,
    _FLASH_GDP_QKV_GATE_ROWS,
    _FLASH_HIDDEN_SIZE,
    _mxfp8_gdp_weight_savings,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    RoutedMXFP4Weights,
    mxfp8_scale_exponents,
    quantize_bf16_with_qscale_to_mxfp8,
)


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor subclass reporting ``is_cuda=True`` for CPU-only packer contract tests."""

    @property
    def is_cuda(self) -> bool:
        return True


class _RecordingAllocator:
    """CPU stand-in for ``persistent_empty`` that retains every allocated storage block."""

    def __init__(self) -> None:
        self._tensors: list[torch.Tensor] = []
        self.allocations: list[tuple[int, tuple[int, ...], torch.dtype, int]] = []

    def __call__(self, shape, *, dtype, device) -> torch.Tensor:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        # Keep every allocated block alive for the lifetime of the allocator, matching
        # bump-allocated CoreStorage so CPU malloc reuse cannot alias data_ptr().
        self._tensors.append(tensor)
        storage_ptr = int(tensor.untyped_storage().data_ptr())
        self.allocations.append((storage_ptr, tuple(int(d) for d in shape), dtype, int(tensor.nbytes)))
        return tensor

    @property
    def total_bytes(self) -> int:
        return sum(nbytes for _, _, _, nbytes in self.allocations)

    def leaked_bytes(self, retained_tensors: list[torch.Tensor]) -> int:
        retained_ptrs = {int(t.untyped_storage().data_ptr()) for t in retained_tensors}
        return sum(nbytes for ptr, _, _, nbytes in self.allocations if ptr not in retained_ptrs)


def _make_loader_for_moe(
    *,
    num_experts: int,
    expert_hidden_dim: int,
    expert_latent_dim: int,
    world_size: int,
    rank: int = 0,
    clamp_scale: float | None = 16.0,
) -> Mistral5WeightLoader:
    """Build a CPU ``Mistral5WeightLoader`` populated with synthetic MXFP4 routed experts."""
    moe = MoEConfig(
        num_experts=num_experts,
        num_experts_per_tok=1,
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=1.0,
        expert_hidden_dim=expert_hidden_dim,
        num_shared_experts=1,
        expert_latent_dim=expert_latent_dim,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        experts_fake_quant=None,
        renorm_strategy="NORMALIZED_SIGMOID",
        use_load_balancing_bias=True,
        router_bias_space="score",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    cfg = SimpleNamespace(
        dim=256,
        squared_relu_tanh_clamp_scale=clamp_scale,
        moe=moe,
        pruned_expert_hidden_dims=None,
    )
    cfg.partition_routed_experts = MethodType(Mistral5Config.partition_routed_experts, cfg)

    sources: dict[str, torch.Tensor] = {}
    for e in range(num_experts):
        ep = f"layers.0.experts.{e}"
        sources[f"{ep}.w1.weight"] = torch.zeros((expert_hidden_dim, expert_latent_dim // 2), dtype=torch.uint8)
        sources[f"{ep}.w1.weight_scale"] = torch.full(
            (expert_hidden_dim, expert_latent_dim // 32), 127, dtype=torch.uint8
        )
        sources[f"{ep}.w2.weight"] = torch.zeros((expert_latent_dim, expert_hidden_dim // 2), dtype=torch.uint8)
        sources[f"{ep}.w2.weight_scale"] = torch.full(
            (expert_latent_dim, expert_hidden_dim // 32), 127, dtype=torch.uint8
        )

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(rank, world_size)
    loader.device = torch.device("cpu")
    loader.expert_scale_compression = None
    loader.dense_quantization = None
    loader._expert_scale_scratch = None
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    return loader


@pytest.mark.parametrize(
    ("label", "inter", "latent", "world_size"),
    [
        # Flash TP4: local=1792 and latent=1536 match b12x W4A8 packed shapes in place.
        ("flash-tp4", 7168, 1536, 4),
        # Nano TP1/TP2/TP4: local in {4096, 2048, 1024}, latent=768 repack in place.
        ("nano-tp1", 4096, 768, 1),
        ("nano-tp2", 4096, 768, 2),
        ("nano-tp4", 4096, 768, 4),
    ],
)
def test_load_routed_experts_aligned_real_b12x_zero_persistent_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    inter: int,
    latent: int,
    world_size: int,
) -> None:
    """Verify aligned ``load_routed_experts`` geometries repack in place via real b12x with zero persistent leak."""
    recorder = _RecordingAllocator()
    copy_calls: list[torch.Tensor] = []

    def _forbid_persistent_copy(t: torch.Tensor) -> torch.Tensor:
        copy_calls.append(t)
        raise AssertionError("load_routed_experts must allocate ones directly via persistent_empty")

    monkeypatch.setattr(weights_mod, "persistent_empty", recorder)
    monkeypatch.setattr(weights_mod, "persistent_copy", _forbid_persistent_copy)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)

    loader = _make_loader_for_moe(
        num_experts=1,
        expert_hidden_dim=inter,
        expert_latent_dim=latent,
        world_size=world_size,
    )
    prepared = loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=False)

    assert not copy_calls
    impl = prepared._impl
    rep = impl.representation.value
    retained = [
        rep.w13_rp,
        rep.w13_sfb,
        rep.w2_rp,
        rep.w2_sfb,
        impl.w1_alphas,
        impl.a1_gscale,
    ]
    assert torch.equal(impl.w1_alphas, torch.ones((1,), dtype=torch.float32))
    assert impl.w2_alphas.untyped_storage().data_ptr() == impl.w1_alphas.untyped_storage().data_ptr()
    assert impl.a2_gscale.untyped_storage().data_ptr() == impl.a1_gscale.untyped_storage().data_ptr()
    assert recorder.leaked_bytes(retained) == 0, f"{label}: leaked persistent bytes"
    assert recorder.total_bytes == sum(t.nbytes for t in retained)


def test_load_routed_experts_flash_tp8_staging_contract_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Flash TP8 stages unaligned W1 transiently and aligned W2 persistently per b12x shape helpers."""
    assert _mxfp4_source_reuse(896, 1536, activation_mode="a8", packing=None, n64_repack=False) == (False, False)
    assert _mxfp4_source_reuse(1536, 896, activation_mode="a8", packing=None, n64_repack=False) == (True, True)

    recorder = _RecordingAllocator()
    captured: dict[str, object] = {}

    def _capture_prepare(*, plan, weights, allocate=None, **_kwargs):
        captured["plan"] = plan
        captured["weights"] = weights
        captured["allocate"] = allocate
        return SimpleNamespace(_impl=SimpleNamespace(plan=plan, weights=weights))

    monkeypatch.setattr(weights_mod, "persistent_empty", recorder)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(weights_mod, "prepare_experts_weights", _capture_prepare)

    loader = _make_loader_for_moe(
        num_experts=2,
        expert_hidden_dim=7168,
        expert_latent_dim=1536,
        world_size=8,
    )
    loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=False)

    packed = captured["weights"]
    assert captured["allocate"] is recorder
    persistent_ptrs = {ptr for ptr, _, _, _ in recorder.allocations}
    # W1 (local=896, latent=1536) requires CUDA tail-padded repack outputs; staging inputs stay transient.
    assert int(packed.w13.untyped_storage().data_ptr()) not in persistent_ptrs
    assert int(packed.w13_block_scales.untyped_storage().data_ptr()) not in persistent_ptrs
    # W2 (latent=1536, local=896) repacks in place and global scales are retained directly.
    assert int(packed.w2.untyped_storage().data_ptr()) in persistent_ptrs
    assert int(packed.w2_block_scales.untyped_storage().data_ptr()) in persistent_ptrs
    assert int(packed.w13_global_scales.untyped_storage().data_ptr()) in persistent_ptrs
    assert torch.equal(packed.w13_global_scales, torch.ones((2,), dtype=torch.float32))
    expected_staged_persistent = (
        packed.w2.nbytes + packed.w2_block_scales.nbytes + packed.w13_global_scales.nbytes
    )
    assert recorder.total_bytes == expected_staged_persistent


def test_load_routed_experts_unprepared_and_temporary_allocations_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``prepare_b12x=False`` keeps logical buffers persistent and ``temporary=True`` uses zero persistent bytes."""
    flash_tp8_loader = _make_loader_for_moe(
        num_experts=2,
        expert_hidden_dim=7168,
        expert_latent_dim=1536,
        world_size=8,
    )

    recorder_raw = _RecordingAllocator()
    monkeypatch.setattr(weights_mod, "persistent_empty", recorder_raw)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)
    raw = flash_tp8_loader.load_routed_experts("layers.0", prepare_b12x=False, temporary=False)
    assert isinstance(raw, RoutedMXFP4Weights)
    retained_raw = [raw.w1_weight, raw.w1_scale, raw.w2_weight, raw.w2_scale]
    assert recorder_raw.leaked_bytes(retained_raw) == 0
    assert recorder_raw.total_bytes == sum(t.nbytes for t in retained_raw)

    nano_loader = _make_loader_for_moe(
        num_experts=1,
        expert_hidden_dim=4096,
        expert_latent_dim=768,
        world_size=4,
    )
    recorder_temp = _RecordingAllocator()
    monkeypatch.setattr(weights_mod, "persistent_empty", recorder_temp)
    _ = nano_loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=True)
    assert recorder_temp.total_bytes == 0


@pytest.mark.parametrize(
    ("rows", "cols", "retain_scale_rows"),
    [
        (128, 256, False),
        (128, 256, True),
        (128, 160, False),
        (128, 160, True),
    ],
)
def test_quantize_bf16_with_qscale_to_mxfp8_real_b12x_zero_persistent_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    cols: int,
    retain_scale_rows: bool,
) -> None:
    """Verify ``quantize_bf16_with_qscale_to_mxfp8`` against real b12x ``pack_weight`` leaks zero persistent bytes."""
    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.blockscaled import MXFP8LinearWeight, _linear

    monkeypatch.setattr(_linear, "_check_gpu_tensor", lambda *args: None)
    monkeypatch.setattr(wo_mxfp8, "_check_gpu_tensor", lambda *args: None)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)

    torch.manual_seed(0)
    weight = torch.randn((rows, cols), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    qscale = torch.full((rows, cols // 32), 0.5, dtype=torch.float32)

    recorder = _RecordingAllocator()
    packed = quantize_bf16_with_qscale_to_mxfp8(
        weight,
        qscale,
        allocate=recorder,
        retain_scale_rows=retain_scale_rows,
    )
    reference = quantize_bf16_with_qscale_to_mxfp8(
        weight,
        qscale,
        allocate=None,
        retain_scale_rows=retain_scale_rows,
    )
    assert isinstance(packed, MXFP8LinearWeight)
    assert torch.equal(packed.weight.values.view(torch.uint8), reference.weight.values.view(torch.uint8))
    assert torch.equal(packed.weight.scale_mma.view(torch.uint8), reference.weight.scale_mma.view(torch.uint8))

    if retain_scale_rows:
        assert packed.weight.scale_rows is not None
        assert reference.weight.scale_rows is not None
        assert torch.equal(
            packed.weight.scale_rows.view(torch.uint8),
            reference.weight.scale_rows.view(torch.uint8),
        )
        retained = [packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma]
    else:
        assert packed.weight.scale_rows is None
        retained = [packed.weight.values, packed.weight.scale_mma]

    assert recorder.leaked_bytes(retained) == 0
    assert recorder.total_bytes == sum(t.nbytes for t in retained)


def test_loaders_pass_retain_scale_rows_false_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``load_mxfp8_linear_group`` and ``load_gdp`` disable retained ``scale_rows`` on linear weights."""
    mxfp8_calls: list[dict[str, object]] = []
    prequant_calls: list[dict[str, object]] = []
    gdp_calls: list[dict[str, object]] = []

    def _capture_qscale(weight, qscale, **kwargs):
        mxfp8_calls.append({"shape": tuple(weight.shape), "qscale_shape": tuple(qscale.shape), **kwargs})
        return SimpleNamespace(weight=SimpleNamespace(values=weight, scale_rows=None, scale_mma=qscale))

    def _capture_prequant(weight, qscale, **kwargs):
        prequant_calls.append({"shape": tuple(weight.shape), "qscale_shape": tuple(qscale.shape), **kwargs})
        return SimpleNamespace(weight=SimpleNamespace(values=weight, scale_rows=None, scale_mma=qscale))

    def _capture_bf16_mxfp8(weight, **kwargs):
        gdp_calls.append({"shape": tuple(weight.shape), **kwargs})
        return SimpleNamespace(weight=SimpleNamespace(values=weight, scale_rows=None, scale_mma=weight))

    monkeypatch.setattr(weights_mod, "quantize_bf16_with_qscale_to_mxfp8", _capture_qscale)
    monkeypatch.setattr(weights_mod, "pack_prequantized_mxfp8_with_qscale", _capture_prequant)
    monkeypatch.setattr(weights_mod, "quantize_bf16_linear_as_mxfp8", _capture_bf16_mxfp8)
    monkeypatch.setattr(weights_mod, "persistent_empty", _RecordingAllocator())
    monkeypatch.setattr(weights_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)

    cfg = SimpleNamespace(
        dim=256,
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="mamba2",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=1,
        ),
    )

    attn = "layers.0.attention"
    sources: dict[str, torch.Tensor] = {
        "proj.weight": torch.zeros((128, 256), dtype=torch.bfloat16),
        "proj.qscale_weight": torch.ones((128, 8), dtype=torch.float32),
        "prequant.weight": torch.zeros((128, 256), dtype=torch.float8_e4m3fn),
        "prequant.qscale_weight": torch.ones((128, 8), dtype=torch.float32),
        f"{attn}.wq.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wk.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wv.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wo_gate.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.w_decay.weight": torch.zeros((4, 256), dtype=torch.bfloat16),
        f"{attn}.w_beta.weight": torch.zeros((4, 256), dtype=torch.bfloat16),
        f"{attn}.wo.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.q_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.k_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.v_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.decay.A_log": torch.zeros((4,), dtype=torch.float32),
        f"{attn}.decay.dt_bias": torch.zeros((4,), dtype=torch.float32),
        f"{attn}.o_norm.weight": torch.ones((256,), dtype=torch.bfloat16),
    }

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(0, 1)
    loader.device = torch.device("cpu")
    loader.validate_scales = True
    loader.expert_scale_compression = None
    loader.dense_quantization = None
    loader._expert_scale_scratch = None
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader.load_tensor = lambda name, extent=None, temporary=False: (
        sources[name].clone() if extent is None else sources[name][extent].clone()
    )

    loader.load_mxfp8_linear("proj", temporary=False)
    assert len(mxfp8_calls) == 1
    assert mxfp8_calls[0]["retain_scale_rows"] is False

    loader.load_mxfp8_linear("prequant", temporary=False)
    assert len(prequant_calls) == 1
    assert prequant_calls[0]["retain_scale_rows"] is False

    loader.load_gdp("layers.0", quantize_mxfp8=True, temporary=False)
    assert len(gdp_calls) == 2
    assert all(call["retain_scale_rows"] is False for call in gdp_calls)


def test_mxfp8_scale_exponents_single_sync_and_errors_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``mxfp8_scale_exponents`` uses one host-sync read when valid and preserves exact errors."""
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    sync_calls = 0

    def _counting_item(self: torch.Tensor):
        nonlocal sync_calls
        sync_calls += 1
        return orig_item(self)

    def _counting_tolist(self: torch.Tensor):
        nonlocal sync_calls
        sync_calls += 1
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _counting_tolist)

    # Full normal E8M0 exponent range [1, 254] -> exponents 2^-126 through 2^127.
    exponents = torch.arange(1, 255, dtype=torch.int32)
    valid = (exponents << 23).view(torch.float32)

    sync_calls = 0
    out = mxfp8_scale_exponents(valid, validate=True)
    assert sync_calls == 1
    assert out.dtype == torch.uint8
    assert torch.equal(out, exponents.to(torch.uint8))

    sync_calls = 0
    out_unchecked = mxfp8_scale_exponents(valid, validate=False)
    assert sync_calls == 0
    assert torch.equal(out_unchecked, exponents.to(torch.uint8))

    # Non-power-of-two, negative power-of-two, NaN, -0.0, -inf, subnormal, and mixed invalid inputs.
    for bad in (
        torch.tensor([1.0, 1.5], dtype=torch.float32),
        torch.tensor([1.0, -1.0], dtype=torch.float32),
        torch.tensor([1.0, float("nan")], dtype=torch.float32),
        torch.tensor([1.0, -0.0], dtype=torch.float32),
        torch.tensor([1.0, float("-inf")], dtype=torch.float32),
        torch.tensor([1.0, 2.0**-127], dtype=torch.float32),
        torch.tensor([1.5, 0.0], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="positive powers of two"):
            mxfp8_scale_exponents(bad, validate=True)

    # Exponent out of normal E8M0 range [1, 254]: +0.0 (exp=0) and +inf (exp=255).
    for bad_range in (
        torch.tensor([1.0, 0.0], dtype=torch.float32),
        torch.tensor([1.0, float("inf")], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match=r"normal E8M0 range \[1, 254\]"):
            mxfp8_scale_exponents(bad_range, validate=True)

    with pytest.raises(ValueError, match="Expected float32 qscale_weight"):
        mxfp8_scale_exponents(torch.ones((4,), dtype=torch.bfloat16))


def test_mxfp8_packed_bytes_and_gdp_savings_no_scale_rows_cpu() -> None:
    """Verify ``mxfp8_packed_bytes`` and ``_mxfp8_gdp_weight_savings`` reflect ``retain_scale_rows=False``."""
    rows, cols = 256, 512
    assert mxfp8_packed_bytes(rows, cols) == rows * cols + 2 * (rows * cols // 32)
    assert mxfp8_packed_bytes(rows, cols, retain_scale_rows=False) == rows * cols + (rows * cols // 32)

    assert _mxfp8_gdp_weight_savings(1) == 1_901_592_576
    assert _mxfp8_gdp_weight_savings(2) == 950_796_288
    assert _mxfp8_gdp_weight_savings(4) == 475_398_144

    flash_tp1 = _mxfp8_gdp_weight_savings(
        1,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    )
    assert flash_tp1 == 7_263_027_200
    assert _mxfp8_gdp_weight_savings(
        4,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    ) == flash_tp1 // 4


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_mistral5_weight_loaders_core_storage_and_parity_cuda() -> None:
    """Verify real b12x + CoreStorage.transient() zero-leak lifetimes and QuantizedProjection parity on GPU."""
    script = r"""
from types import MethodType, SimpleNamespace
import torch
from b12x.moe.fused_moe import w4a8_rp_shape, w4a8_sfb_shape
from b12x.preparation import PreparationSession
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.mistral5.config import GDPConfig, Mistral5Config, MoEConfig
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    quantize_bf16_with_qscale_to_mxfp8,
)

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
torch.manual_seed(17)


def _persistent_payload_bytes(storage: CoreStorage) -> int:
    arenas = getattr(storage, "_persistent_arenas", None)
    if not arenas:
        arena = getattr(storage, "_persistent_arena", None)
        arenas = [] if arena is None else [arena]
    return sum(
        arena.used - sum(hi - lo for lo, hi in arena.padding)
        for arena in arenas
    )


def _make_cuda_loader(cfg, sources, *, world_size: int = 1) -> Mistral5WeightLoader:
    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(0, world_size)
    loader.device = device
    loader.validate_scales = True
    loader.expert_scale_compression = None
    loader.dense_quantization = None
    loader._expert_scale_scratch = None
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)

    def _load_tensor(name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        src = sources[name]
        view = src if extent is None else src[extent]
        alloc = torch.empty if temporary else persistent_empty
        dst = alloc(tuple(view.shape), dtype=view.dtype, device=device)
        dst.copy_(view)
        return dst

    loader.load_tensor = _load_tensor
    return loader


def _make_moe_loader(*, count: int, inter: int, latent: int, world_size: int) -> Mistral5WeightLoader:
    moe = MoEConfig(
        num_experts=count,
        num_experts_per_tok=1,
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=1.0,
        expert_hidden_dim=inter,
        num_shared_experts=1,
        expert_latent_dim=latent,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        experts_fake_quant=None,
        renorm_strategy="NORMALIZED_SIGMOID",
        use_load_balancing_bias=True,
        router_bias_space="score",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    cfg = SimpleNamespace(
        dim=256,
        squared_relu_tanh_clamp_scale=16.0,
        moe=moe,
        pruned_expert_hidden_dims=None,
    )
    cfg.partition_routed_experts = MethodType(Mistral5Config.partition_routed_experts, cfg)
    sources = {}
    for e in range(count):
        ep = f"layers.0.experts.{e}"
        sources[f"{ep}.w1.weight"] = torch.randint(0, 256, (inter, latent // 2), dtype=torch.uint8)
        sources[f"{ep}.w1.weight_scale"] = torch.randint(120, 134, (inter, latent // 32), dtype=torch.uint8)
        sources[f"{ep}.w2.weight"] = torch.randint(0, 256, (latent, inter // 2), dtype=torch.uint8)
        sources[f"{ep}.w2.weight_scale"] = torch.randint(120, 134, (latent, inter // 32), dtype=torch.uint8)
    return _make_cuda_loader(cfg, sources, world_size=world_size)


storage = CoreStorage(device=0)
try:
    with storage:
        # 1. Real b12x load_routed_experts across unaligned Flash TP8 (local=896) and aligned Flash TP4 (local=1792).
        for label, world_size in (("flash-tp8", 8), ("flash-tp4", 4)):
            inter, latent, count = 7168, 1536, 2
            local = inter // world_size
            loader = _make_moe_loader(count=count, inter=inter, latent=latent, world_size=world_size)
            before = _persistent_payload_bytes(storage)
            with storage.transient():
                prepared = loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=False)
            after = _persistent_payload_bytes(storage)

            impl = prepared._impl
            rep = impl.representation.value
            assert tuple(rep.w13_rp.shape) == (count, *w4a8_rp_shape(local, latent)), label
            assert tuple(rep.w13_sfb.shape) == (count, *w4a8_sfb_shape(local, latent)), label
            assert tuple(rep.w2_rp.shape) == (count, *w4a8_rp_shape(latent, local)), label
            assert tuple(rep.w2_sfb.shape) == (count, *w4a8_sfb_shape(latent, local)), label
            assert torch.equal(impl.w1_alphas.cpu(), torch.ones((count,), dtype=torch.float32)), label
            retained = [rep.w13_rp, rep.w13_sfb, rep.w2_rp, rep.w2_sfb, impl.w1_alphas, impl.a1_gscale]
            assert after - before == sum(t.nbytes for t in retained), (
                f"{label}: persistent delta {after - before} != retained {sum(t.nbytes for t in retained)}"
            )
            del prepared

        # Temporary routed-expert preparation must allocate zero persistent bytes and exit transient() cleanly.
        before = _persistent_payload_bytes(storage)
        with storage.transient():
            temp_loader = _make_moe_loader(count=2, inter=7168, latent=1536, world_size=8)
            temp_prepared = temp_loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=True)
            del temp_prepared
        assert _persistent_payload_bytes(storage) == before

        # 2. Real b12x quantize_bf16_with_qscale_to_mxfp8 across aligned (256) and unaligned (160) K widths.
        for cols in (256, 160):
            for retain_scale_rows in (False, True):
                before = _persistent_payload_bytes(storage)
                with storage.transient():
                    w_bf16 = torch.randn((128, cols), dtype=torch.bfloat16, device=device) * 0.25
                    qscale = torch.full((128, cols // 32), 0.5, dtype=torch.float32, device=device)
                    packed = quantize_bf16_with_qscale_to_mxfp8(
                        w_bf16,
                        qscale,
                        allocate=persistent_empty,
                        retain_scale_rows=retain_scale_rows,
                    )
                    del w_bf16, qscale
                after = _persistent_payload_bytes(storage)
                if retain_scale_rows:
                    assert packed.weight.scale_rows is not None
                    retained = [packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma]
                else:
                    assert packed.weight.scale_rows is None
                    retained = [packed.weight.values, packed.weight.scale_mma]
                assert after - before == sum(t.nbytes for t in retained), (
                    f"cols={cols} retain={retain_scale_rows}: delta {after - before} != {sum(t.nbytes for t in retained)}"
                )
                del packed

        # 3. Real load_mxfp8_linear and load_gdp(quantize_mxfp8=True) inside CoreStorage.transient().
        cfg = SimpleNamespace(
            dim=256,
            gdp=GDPConfig(
                n_qk_heads=4,
                n_v_heads=4,
                qk_head_dim=64,
                v_head_dim=64,
                conv_kernel_size=4,
                output_gate="mamba2",
                decay_activation="softplus",
                decay_lower_bound=None,
                num_householder=1,
            ),
        )
        attn = "layers.0.attention"
        sources = {
            "proj.weight": torch.randn((128, 256), dtype=torch.bfloat16) * 0.2,
            "proj.qscale_weight": torch.full((128, 8), 0.25, dtype=torch.float32),
            f"{attn}.wq.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.wk.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.wv.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.wo_gate.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.w_decay.weight": torch.randn((4, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.w_beta.weight": torch.randn((4, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.wo.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 0.1,
            f"{attn}.q_conv1d.weight": torch.randn((256, 4), dtype=torch.bfloat16) * 0.1,
            f"{attn}.k_conv1d.weight": torch.randn((256, 4), dtype=torch.bfloat16) * 0.1,
            f"{attn}.v_conv1d.weight": torch.randn((256, 4), dtype=torch.bfloat16) * 0.1,
            f"{attn}.decay.A_log": torch.full((4,), -1.0, dtype=torch.float32),
            f"{attn}.decay.dt_bias": torch.zeros((4,), dtype=torch.float32),
            f"{attn}.o_norm.weight": torch.ones((256,), dtype=torch.bfloat16),
        }
        lin_loader = _make_cuda_loader(cfg, sources, world_size=1)

        before = _persistent_payload_bytes(storage)
        with storage.transient():
            mxfp8_lin = lin_loader.load_mxfp8_linear("proj", temporary=False)
        after = _persistent_payload_bytes(storage)
        assert mxfp8_lin.weight.scale_rows is None
        expected_lin_bytes = mxfp8_lin.weight.values.nbytes + mxfp8_lin.weight.scale_mma.nbytes
        assert after - before == expected_lin_bytes

        before = _persistent_payload_bytes(storage)
        with storage.transient():
            gdp = lin_loader.load_gdp("layers.0", quantize_mxfp8=True, temporary=False)
        after = _persistent_payload_bytes(storage)
        assert gdp.wqkv_gate.weight.scale_rows is None
        assert gdp.wo.weight.scale_rows is None
        gdp_retained = [
            gdp.wqkv_gate.weight.values,
            gdp.wqkv_gate.weight.scale_mma,
            gdp.w_decay_beta,
            gdp.wo.weight.values,
            gdp.wo.weight.scale_mma,
            gdp.conv1d,
            gdp.A_log,
            gdp.dt_bias,
            gdp.o_norm,
        ]
        assert after - before == sum(t.nbytes for t in gdp_retained), (
            f"load_gdp: delta {after - before} != {sum(t.nbytes for t in gdp_retained)}"
        )

        # 4. Real QuantizedProjection numerical parity: retain_scale_rows=False vs retain_scale_rows=True.
        with storage.transient():
            ref_lin = quantize_bf16_with_qscale_to_mxfp8(
                sources["proj.weight"].to(device),
                sources["proj.qscale_weight"].to(device),
                allocate=persistent_empty,
                retain_scale_rows=True,
            )
            wqkv_bf16 = torch.cat(
                [
                    sources[f"{attn}.wq.weight"],
                    sources[f"{attn}.wk.weight"],
                    sources[f"{attn}.wv.weight"],
                    sources[f"{attn}.wo_gate.weight"],
                ],
                dim=0,
            ).to(device)
            ref_wqkv = quantize_bf16_linear_as_mxfp8(
                wqkv_bf16, allocate=persistent_empty, rows_per_chunk=1024, retain_scale_rows=True
            )
            ref_wo = quantize_bf16_linear_as_mxfp8(
                sources[f"{attn}.wo.weight"].to(device),
                allocate=persistent_empty,
                rows_per_chunk=1024,
                retain_scale_rows=True,
            )
            del wqkv_bf16

        x = torch.randn((16, 256), dtype=torch.bfloat16, device=device) * 0.5
        ws = ScratchArena(device)
        ws.reserve(32 << 20)
        for tag, w_no_rows, w_with_rows in (
            ("mxfp8_linear", mxfp8_lin, ref_lin),
            ("gdp_wqkv_gate", gdp.wqkv_gate, ref_wqkv),
            ("gdp_wo", gdp.wo, ref_wo),
        ):
            out_a = torch.empty((16, w_no_rows.out_features), dtype=torch.bfloat16, device=device)
            out_b = torch.empty((16, w_with_rows.out_features), dtype=torch.bfloat16, device=device)
            with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
                proj_a = QuantizedProjection(
                    x, w_no_rows, out_a, session=session, name=f"{tag}_no_rows", workspace=ws
                )
                proj_b = QuantizedProjection(
                    x, w_with_rows, out_b, session=session, name=f"{tag}_with_rows", workspace=ws
                )
            proj_a(x)
            proj_b(x)
            torch.cuda.synchronize(device)
            assert torch.equal(out_a, out_b), f"{tag}: retain_scale_rows=False diverged from True"
            del proj_a, proj_b, out_a, out_b
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=180)
