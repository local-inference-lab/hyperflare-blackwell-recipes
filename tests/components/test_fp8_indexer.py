# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 index declarations reject invalid head-weight multipliers and avoid wrap_triton aliasing."""

import os

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.fp8_indexer import (
    PreparedFP8Indexer,
    _norm_and_write_keys,
    _write_keys,
    norm_and_write_fp8_index_keys,
    write_fp8_index_keys,
)


@pytest.mark.parametrize("scale", [0, -1, float("inf"), -float("inf"), float("nan"), True, "1", [1]])
def test_head_weight_scale_requires_a_finite_positive_scalar(scale):
    with pytest.raises(ValueError, match="finite positive scalar"):
        PreparedFP8Indexer(None, None, None, None, None, None, None, mode="decode", session=None,
            name="index", workspace=None, buffers=None, head_weight_scale=scale)


@pytest.mark.parametrize("field", ["hadamard", "key_power_of_two"])
@pytest.mark.parametrize("value", [0, 1, None, "false"])
def test_quantization_declarations_require_booleans(field, value):
    with pytest.raises(ValueError, match="must be booleans"):
        PreparedFP8Indexer(None, None, None, None, None, None, None, mode="decode", session=None,
            name="index", workspace=None, buffers=None, **{field: value})


def _assert_disjoint_tensor_storages(args, kwargs):
    tensors = [arg for arg in (*args, *kwargs.values()) if isinstance(arg, torch.Tensor)]
    assert tensors, "expected at least one tensor operand"
    seen = set()
    for tensor in tensors:
        storage_key = tensor.untyped_storage().data_ptr()
        assert storage_key not in seen, (
            f"aliased storage passed to torch.library.wrap_triton: shape={tuple(tensor.shape)} dtype={tensor.dtype}"
        )
        seen.add(storage_key)


def test_wrap_triton_callsites_pass_disjoint_storages_cpu(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41.attention import mla_norm_quantize_swa_mxfp8

    recorded = []

    def _capture_wrap(kernel):
        class _GridProxy:
            def __getitem__(self, _grid):
                def _invoke(*args, **kwargs):
                    _assert_disjoint_tensor_storages(args, kwargs)
                    recorded.append((kernel, args, kwargs))

                return _invoke

        return _GridProxy()

    monkeypatch.setattr(torch.library, "wrap_triton", _capture_wrap)

    keys = torch.zeros((4, 128), dtype=torch.bfloat16)
    weight = torch.ones((128,), dtype=torch.bfloat16)
    bias = torch.zeros((128,), dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    cache = torch.zeros((2, 64 * 132), dtype=torch.uint8)

    write_fp8_index_keys(keys, slots, cache, hadamard=True, power_of_two=True)
    norm_and_write_fp8_index_keys(keys, weight, bias, 1e-6, slots, cache, hadamard=True, power_of_two=True, out=None)
    norm_out = torch.empty_like(keys)
    norm_and_write_fp8_index_keys(
        keys, weight, bias, 1e-6, slots, cache, hadamard=False, power_of_two=False, out=norm_out
    )

    projected = torch.zeros((4, 1280 + 512), dtype=torch.bfloat16)
    qw = torch.ones((1280,), dtype=torch.bfloat16)
    kw = torch.ones((512,), dtype=torch.bfloat16)
    angles = torch.zeros((4, 64), dtype=torch.float32)

    q_unused, swa_u8, _ = mla_norm_quantize_swa_mxfp8(
        projected, qw, kw, None, eps=1e-6, write_qbf=False, write_scale_rows=False
    )
    assert q_unused.untyped_storage().data_ptr() != projected.untyped_storage().data_ptr()
    assert swa_u8.shape == (4, 528)
    mla_norm_quantize_swa_mxfp8(
        projected, qw, kw, angles, eps=1e-6, write_qbf=True, write_scale_rows=True
    )
    assert len(recorded) == 5
    for kernel, args, kwargs in recorded[3:]:
        bound_names = set(kernel.arg_names[: len(args)]) | set(kwargs)
        assert set(kernel.arg_names).issubset(bound_names), (
            f"missing optional kernel args for wrap_triton: {set(kernel.arg_names) - bound_names}"
        )
        for ptr_name in ("ANGLES", "COS", "SIN", "KV_SWA_OUT"):
            assert isinstance(kwargs[ptr_name], torch.Tensor)


@pytest.mark.parametrize("hadamard", [False, True])
@pytest.mark.parametrize("power_of_two", [False, True])
def test_fp8_indexer_single_cache_kernels_compile_offline_sm120_ptx(hadamard, power_of_two):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation requires native Triton compiler")

    target = GPUTarget("cuda", 120, 32)
    write_src = ASTSource(
        fn=_write_keys,
        signature={
            "Keys": "*bf16",
            "Cache": "*u8",
            "Slots": "*i64",
            "stride": "i64",
        },
        constexprs={
            "HADAMARD": hadamard,
            "POWER_OF_TWO_SCALE": power_of_two,
        },
    )
    compiled_write = triton.compiler.compile(write_src, target=target, options={"num_warps": 4})
    assert "st.global" in compiled_write.asm["ptx"]

    for write_out in (False, True):
        norm_src = ASTSource(
            fn=_norm_and_write_keys,
            signature={
                "RawKeys": "*bf16",
                "Weight": "*bf16",
                "Bias": "*bf16",
                "NormOut": "*bf16",
                "Cache": "*u8",
                "Slots": "*i64",
                "raw_stride": "i64",
                "out_stride": "i64",
                "cache_stride": "i64",
                "eps": "fp32",
            },
            constexprs={
                "HADAMARD": hadamard,
                "POWER_OF_TWO_SCALE": power_of_two,
                "WRITE_OUT": write_out,
            },
        )
        compiled_norm = triton.compiler.compile(norm_src, target=target, options={"num_warps": 4})
        assert "st.global" in compiled_norm.asm["ptx"]
