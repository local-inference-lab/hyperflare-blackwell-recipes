# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU contract tests for BVT HYB-E4M3 and dense-on-BVT-MoE LoRA weight-patching primitives."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components import bvt_lora_patch_kernel as kernel_builder
from hyperflare_recipes.components.bvt_lora_adapter import (
    EXACT_SUPPORTED_RATES,
    RATE_KSTEP,
    RATE_SB_BYTES,
    BvtLoraPatchRuntime,
    BvtTargetQuantMeta,
    accumulate_lora_to_staging,
    apply_dense_lora_patch,
    bvt_scratch_sizes,
    parse_bvt_core_rate_table,
    resolve_bvt_dense_views,
    resolve_dense_float_views,
    validate_bvt_target_quant_meta,
)


def test_parse_bvt_core_rate_table_and_validate_target_quant_meta() -> None:
    meta = {
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_k_step": [3, 4, 5, 6, 7, 8],
        "rate_s_bits": [11, 11, 11, 10, 9, 8],
    }
    table = parse_bvt_core_rate_table(meta)
    assert table == {0: (3, 11), 1: (4, 11), 3: (5, 11), 5: (6, 10), 6: (7, 9), 7: (8, 8)}

    # Also accepts JSON-encoded strings persisted in safetensors/manifest metadata, including R250 s_bits=10.
    fast_meta = {
        "rate_ids": "[3, 7]",
        "rate_k_step": "[5, 8]",
        "rate_s_bits": "[10, 8]",
    }
    assert parse_bvt_core_rate_table(fast_meta) == {3: (5, 10), 7: (8, 8)}

    n, k = 128, 256
    n_sb = (n // 32) * (k // 64)
    for rid, (ks, sb) in table.items():
        q = BvtTargetQuantMeta(
            in_features=k, rate_id=rid, k_step=ks, s_bits=sb, apply_fwht128=True
        )
        validate_bvt_target_quant_meta(q, codes_nbytes=n_sb * RATE_SB_BYTES[rid], out_features=n)

    # Disambiguate (5, 10) vs (5, 11) via explicit metadata, never by default schedule guessing.
    validate_bvt_target_quant_meta(
        BvtTargetQuantMeta(in_features=k, rate_id=3, k_step=5, s_bits=10, apply_fwht128=False),
        codes_nbytes=n_sb * RATE_SB_BYTES[3],
        out_features=n,
    )

    # Reject unsupported sign_xor_mode, mismatched byte length, invalid FWHT alignment, and unsupported rates.
    with pytest.raises(ValueError, match="sign_xor_mode"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(
                in_features=k,
                rate_id=7,
                k_step=8,
                s_bits=8,
                apply_fwht128=True,
                sign_xor_mode="pair_msb_swap",
            ),
            codes_nbytes=n_sb * RATE_SB_BYTES[7],
            out_features=n,
        )
    with pytest.raises(ValueError, match="in_features % 128 == 0"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(in_features=192, rate_id=7, k_step=8, s_bits=8, apply_fwht128=True),
            codes_nbytes=(n // 32) * (192 // 64) * RATE_SB_BYTES[7],
            out_features=n,
        )
    # K=192 (divisible by 64, not 128) is valid when apply_fwht128=False.
    validate_bvt_target_quant_meta(
        BvtTargetQuantMeta(in_features=192, rate_id=7, k_step=8, s_bits=8, apply_fwht128=False),
        codes_nbytes=(n // 32) * (192 // 64) * RATE_SB_BYTES[7],
        out_features=n,
    )
    with pytest.raises(ValueError, match="does not match declared metadata"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(in_features=k, rate_id=5, k_step=6, s_bits=10, apply_fwht128=True),
            codes_nbytes=n_sb * RATE_SB_BYTES[7],
            out_features=n,
        )
    with pytest.raises(ValueError, match="Unsupported BVT rate"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(in_features=k, rate_id=7, k_step=8, s_bits=11, apply_fwht128=True),
            codes_nbytes=n_sb * RATE_SB_BYTES[7],
            out_features=n,
        )
    # Fail closed on bool/float/string type coercion in metadata fields.
    with pytest.raises(TypeError, match="only ints"):
        parse_bvt_core_rate_table({"rate_ids": [True], "rate_k_step": [3], "rate_s_bits": [11]})
    with pytest.raises(TypeError, match="only ints"):
        parse_bvt_core_rate_table({"rate_ids": [7], "rate_k_step": [8.5], "rate_s_bits": [8]})
    with pytest.raises(TypeError, match="apply_fwht128 must be a bool"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(
                in_features=k,
                rate_id=7,
                k_step=8,
                s_bits=8,
                apply_fwht128="false",  # type: ignore[arg-type]
            ),
            codes_nbytes=n_sb * RATE_SB_BYTES[7],
            out_features=n,
        )
    with pytest.raises(TypeError, match="rate_id must be an int"):
        validate_bvt_target_quant_meta(
            BvtTargetQuantMeta(
                in_features=k,
                rate_id=True,  # type: ignore[arg-type]
                k_step=4,
                s_bits=11,
                apply_fwht128=True,
            ),
            codes_nbytes=n_sb * RATE_SB_BYTES[1],
            out_features=n,
        )
    assert len(EXACT_SUPPORTED_RATES) == 7
    assert set(RATE_KSTEP.keys()) == {0, 1, 3, 5, 6, 7}


def test_resolve_bvt_dense_views_requires_authoritative_metadata_and_checks_layout() -> None:
    n, k = 128, 256
    n_sb = (n // 32) * (k // 64)
    r400_bytes = n_sb * RATE_SB_BYTES[7]
    r300_bytes = n_sb * RATE_SB_BYTES[5]
    r250_bytes = n_sb * RATE_SB_BYTES[3]

    allocs = [
        {"name": "weights_a", "address": 0x8000_0000, "nbytes": 0x20_0000},
        {"name": "lut_alloc", "address": 0x9000_0000, "nbytes": 0x4000},
    ]
    views = [
        {
            "name": "layers.0.self_attn.qkv.codes",
            "dtype": "uint8",
            "shape": (r400_bytes,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0,
            "nbytes": r400_bytes,
        },
        {
            "name": "layers.0.self_attn.qkv.row_scale",
            "dtype": "float16",
            "shape": (n,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0x10000,
            "nbytes": n * 2,
        },
        {
            "name": "layers.0.self_attn.qkv.lut_u8",
            "dtype": "uint8",
            "shape": (8192,),
            "stride": (1,),
            "allocation": "lut_alloc",
            "offset": 0,
            "nbytes": 8192,
        },
        {
            "name": "layers.0.mlp.down.codes",
            "dtype": "uint8",
            "shape": (r300_bytes,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0x20000,
            "nbytes": r300_bytes,
        },
        {
            "name": "layers.0.mlp.down.row_scale",
            "dtype": "float16",
            "shape": (n,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0x30000,
            "nbytes": n * 2,
        },
        {
            "name": "layers.0.mlp.down.lut_u8",
            "dtype": "uint8",
            "shape": (8192,),
            "stride": (1,),
            "allocation": "lut_alloc",
            "offset": 0,
            "nbytes": 8192,
        },
        {
            "name": "layers.0.mlp.up.codes",
            "dtype": "uint8",
            "shape": (r250_bytes,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0x40000,
            "nbytes": r250_bytes,
        },
        {
            "name": "layers.0.mlp.up.row_scale",
            "dtype": "float16",
            "shape": (n,),
            "stride": (1,),
            "allocation": "weights_a",
            "offset": 0x50000,
            "nbytes": n * 2,
        },
        {
            "name": "layers.0.mlp.up.lut_u8",
            "dtype": "uint8",
            "shape": (8192,),
            "stride": (1,),
            "allocation": "lut_alloc",
            "offset": 0,
            "nbytes": 8192,
        },
    ]

    # Omitting metadata for any complete BVT triplet fails closed instead of guessing R400.
    with pytest.raises(KeyError, match="Missing authoritative BVT quantization metadata"):
        resolve_bvt_dense_views(
            views,
            allocs,
            target_meta_by_prefix={
                "layers.0.self_attn.qkv": BvtTargetQuantMeta(
                    in_features=k, rate_id=7, k_step=8, s_bits=8, apply_fwht128=True
                ),
            },
        )

    target_meta = {
        "layers.0.self_attn.qkv": BvtTargetQuantMeta(
            in_features=k, rate_id=7, k_step=8, s_bits=8, apply_fwht128=True
        ),
        "layers.0.mlp.down": BvtTargetQuantMeta(
            in_features=k, rate_id=5, k_step=6, s_bits=10, apply_fwht128=False
        ),
        "layers.0.mlp.up": BvtTargetQuantMeta(
            in_features=k, rate_id=3, k_step=5, s_bits=10, apply_fwht128=True
        ),
    }
    targets = resolve_bvt_dense_views(views, allocs, target_meta_by_prefix=target_meta)
    assert set(targets.keys()) == set(target_meta.keys())

    qkv = targets["layers.0.self_attn.qkv"]
    assert (qkv.out_features, qkv.in_features) == (n, k)
    assert (qkv.rate_id, qkv.k_step, qkv.s_bits) == (7, 8, 8)
    assert qkv.apply_fwht128 is True
    assert qkv.base_spans == (qkv.codes_span, qkv.row_scale_span)
    assert qkv.read_only_spans == (qkv.lut_u8_span,)
    assert qkv.codes_span.base_va == 0x8000_0000
    assert qkv.row_scale_span.base_va == 0x8001_0000
    assert qkv.lut_u8_span.base_va == 0x9000_0000

    # Explicit apply_fwht128=False on K % 128 == 0 is preserved rather than overridden.
    down = targets["layers.0.mlp.down"]
    assert (down.rate_id, down.k_step, down.s_bits) == (5, 6, 10)
    assert down.apply_fwht128 is False

    # Explicit s_bits=10 on R250 is preserved rather than defaulted to 11.
    up = targets["layers.0.mlp.up"]
    assert (up.rate_id, up.k_step, up.s_bits) == (3, 5, 10)

    # Truncated row_scale nbytes and non-contiguous 1-D stride must fail closed.
    bad_rs = [dict(v) for v in views[:3]]
    bad_rs[1]["nbytes"] = n * 2 - 2
    with pytest.raises(ValueError, match="nbytes"):
        resolve_bvt_dense_views(
            bad_rs,
            allocs,
            target_meta_by_prefix={"layers.0.self_attn.qkv": target_meta["layers.0.self_attn.qkv"]},
        )

    bad_stride = [dict(v) for v in views[:3]]
    bad_stride[0]["stride"] = (2,)
    with pytest.raises(ValueError, match="contiguous 1-D"):
        resolve_bvt_dense_views(
            bad_stride,
            allocs,
            target_meta_by_prefix={"layers.0.self_attn.qkv": target_meta["layers.0.self_attn.qkv"]},
        )


def test_resolve_dense_float_views_validates_layout_and_bounds() -> None:
    allocs = [{"name": "dense_alloc", "address": 0x7000_0000, "nbytes": 0x20000}]
    views = [
        {
            "name": "layers.0.self_attn.o_proj.weight",
            "dtype": "bfloat16",
            "shape": (64, 128),
            "stride": (128, 1),
            "allocation": "dense_alloc",
            "offset": 0,
            "nbytes": 64 * 128 * 2,
        },
        {
            "name": "layers.0.non_contiguous.weight",
            "dtype": "bfloat16",
            "shape": (64, 128),
            "stride": (1, 64),
            "allocation": "dense_alloc",
            "offset": 0x8000,
            "nbytes": 64 * 128 * 2,
        },
    ]

    found = resolve_dense_float_views(views, allocs)
    assert list(found.keys()) == ["layers.0.self_attn.o_proj.weight"]
    tgt = found["layers.0.self_attn.o_proj.weight"]
    assert tgt.dtype == torch.bfloat16
    assert (tgt.out_features, tgt.in_features) == (64, 128)
    assert tgt.base_spans == (tgt.weight_span,)
    assert tgt.weight_span.base_va == 0x7000_0000

    with pytest.raises(ValueError, match="contiguous row-major"):
        resolve_dense_float_views(
            views, allocs, target_names=["layers.0.non_contiguous.weight"]
        )
    with pytest.raises(KeyError, match="not found"):
        resolve_dense_float_views(views, allocs, target_names=["missing.weight"])


def test_dense_and_staged_lora_accumulation_full_and_row_slice_parity() -> None:
    gen = torch.Generator().manual_seed(42)
    base = torch.randn((96, 64), generator=gen, dtype=torch.bfloat16)
    lora_a1 = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
    lora_b1 = torch.randn((32, 8), generator=gen, dtype=torch.bfloat16)
    lora_a2 = torch.randn((4, 64), generator=gen, dtype=torch.bfloat16)
    lora_b2 = torch.randn((32, 4), generator=gen, dtype=torch.bfloat16)

    patched = base.clone()
    scale1 = torch.tensor([0.75], dtype=torch.float32)
    apply_dense_lora_patch(patched, lora_a1, lora_b1, scale1, row_start=32, row_end=64)
    expected = base.clone()
    expected[32:64] = (
        base[32:64].float() + 0.75 * (lora_b1.float() @ lora_a1.float())
    ).to(torch.bfloat16)
    assert torch.equal(patched, expected)

    zero_patched = base.clone()
    apply_dense_lora_patch(
        zero_patched,
        lora_a1,
        lora_b1,
        torch.tensor([0.0], dtype=torch.float32),
        row_start=32,
        row_end=64,
    )
    assert torch.equal(zero_patched, base)

    staged = base.float().clone()
    scale2 = torch.tensor([0.5], dtype=torch.float32)
    accumulate_lora_to_staging(staged, lora_a1, lora_b1, scale1, row_start=32, row_end=64)
    accumulate_lora_to_staging(staged, lora_a2, lora_b2, scale2, row_start=32, row_end=64)
    ref_staged = base.float().clone()
    ref_staged[32:64] += 0.75 * (lora_b1.float() @ lora_a1.float())
    ref_staged[32:64] += 0.5 * (lora_b2.float() @ lora_a2.float())
    assert torch.allclose(staged, ref_staged, atol=1e-5, rtol=1e-5)
    assert torch.equal(staged[:32], base[:32].float())
    assert torch.equal(staged[64:], base[64:].float())

    with pytest.raises(ValueError, match="exactly 1 element"):
        apply_dense_lora_patch(
            base.clone(), lora_a1, lora_b1, torch.tensor([0.5, 0.5]), row_start=32, row_end=64
        )
    with pytest.raises(ValueError, match="2-D"):
        apply_dense_lora_patch(
            base.clone(), lora_a1.reshape(-1), lora_b1, scale1, row_start=32, row_end=64
        )
    with pytest.raises(ValueError, match="exactly 1 element"):
        accumulate_lora_to_staging(
            base.float().clone(),
            lora_a1,
            lora_b1,
            torch.tensor([0.5, 0.5]),
            row_start=32,
            row_end=64,
        )


def test_bvt_scratch_sizes_validates_grid_ctas_and_exact_vs_sbeam() -> None:
    sbeam = bvt_scratch_sizes(4096, 4096, commit_mode="sbeam")
    exact_gb10 = bvt_scratch_sizes(4096, 4096, commit_mode="exact", grid_ctas=48, max_s_bits=8)
    assert sbeam["bp_bytes"] == 0
    assert exact_gb10["bp_bytes"] == 48 * 8 * 64 * 256
    assert sbeam["v_bytes"] == exact_gb10["v_bytes"] == (4096 // 32) * (4096 // 32) * 8 * 64
    assert sbeam["dot_elems"] == exact_gb10["dot_elems"] == 4096 * (4096 // 32)
    assert sbeam["total_bytes"] < exact_gb10["total_bytes"]

    # Reject omitted or non-positive grid_ctas to prevent uncapped exact-commit OOB scratch writes.
    with pytest.raises(ValueError, match="explicit positive grid_ctas"):
        bvt_scratch_sizes(4096, 4096, commit_mode="exact")
    for bad_ctas in (0, -1, -16):
        with pytest.raises(ValueError, match="grid_ctas must be positive"):
            bvt_scratch_sizes(4096, 4096, commit_mode="exact", grid_ctas=bad_ctas)
        with pytest.raises(ValueError, match="grid_ctas must be positive"):
            bvt_scratch_sizes(4096, 4096, commit_mode="sbeam", grid_ctas=bad_ctas)
        with pytest.raises(ValueError, match="grid_ctas must be positive"):
            BvtLoraPatchRuntime("/nonexistent.so", grid_ctas=bad_ctas)


def test_kernel_builder_derives_sm121_arch_scopes_capture_and_rebuilds_deleted_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel_builder._PREPARED_LIBRARIES.clear()
    seen_contexts: list[object] = []
    compile_calls: list[str] = []
    state = {"cap": (12, 1), "capturing": False}

    def fake_ctx(dev, **_kwargs):
        seen_contexts.append(dev)
        return nullcontext()

    def fake_compile(source: Path, kernel_cache: Path, *, tag: str, arch: str, nvcc=None) -> Path:
        compile_calls.append(arch)
        out = kernel_cache / f"lib{tag}_{arch}.so"
        out.write_bytes(b"fake-so")
        return out

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: state["cap"])
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state["capturing"]
    )
    monkeypatch.setattr(kernel_builder, "cuda_device_context", fake_ctx)
    monkeypatch.setattr(kernel_builder, "_compile_shared_library", fake_compile)

    # 1. Default arch on SM121 resolves to sm_121a and runs capture check inside device context.
    so_path = kernel_builder.prepare_exact_library(tmp_path, device="cuda:1")
    assert so_path.name == "libbvt_lora_patch_sm_121a.so"
    assert compile_calls == ["sm_121a"]
    assert seen_contexts[-1] == torch.device("cuda", 1)

    # 2. Explicit mismatched sm_120a on SM121 fails closed instead of producing unloadable cubin.
    with pytest.raises(ValueError, match="incompatible with target device SM121"):
        kernel_builder.prepare_exact_library(tmp_path, device="cuda:1", arch="sm_120a")

    # 3. Guard runs BEFORE cache hit: graph capture or CPU device still raises even after warm cache.
    state["capturing"] = True
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        kernel_builder.prepare_exact_library(tmp_path, device="cuda:1")
    state["capturing"] = False
    with pytest.raises(RuntimeError, match="require a CUDA device"):
        kernel_builder.prepare_exact_library(tmp_path, device="cpu")

    # 4. Deleting an on-disk cached .so triggers a clean rebuild instead of returning a deleted path.
    so_path.unlink()
    rebuilt = kernel_builder.prepare_exact_library(tmp_path, device="cuda:1")
    assert rebuilt.is_file()
    assert compile_calls == ["sm_121a", "sm_121a"]
    kernel_builder._PREPARED_LIBRARIES.clear()


def test_fake_tensor_mode_cross_device_scale_skips_physical_cuda_capture_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    def _boom() -> bool:
        raise AssertionError("physical torch.cuda.is_current_stream_capturing() must not be queried under FakeTensorMode")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _boom)
    with FakeTensorMode():
        staged = torch.empty((32, 64), device="cuda:1", dtype=torch.float32)
        lora_a = torch.empty((4, 64), device="cuda:1", dtype=torch.bfloat16)
        lora_b = torch.empty((32, 4), device="cuda:1", dtype=torch.bfloat16)
        scale_cpu = torch.empty((1,), device="cpu", dtype=torch.float32)
        accumulate_lora_to_staging(staged, lora_a, lora_b, scale_cpu)
