# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline SM120 PTX, and CUDA tests for batched streaming FP8_WO vision dequantization."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.recipes.nemotron_h import vision as nemotron_vision
from hyperflare_recipes.recipes.nemotron_h.vision import (
    FINAL_NORM_PREFIX,
    HIDDEN,
    PIXEL_WIDTH,
    PREFIX,
    VISION_HIDDEN,
    VisionWeights,
    _FP8_DEQUANT_BLOCK_SIZE,
    _dequant_fp8_e4m3_bf16_kernel,
    _dequantize_fp8_e4m3_to_bf16,
)


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _radio_config_json(*, final_layernorm: bool = False) -> dict:
    return {
        "downsample_ratio": 0.5,
        "patch_size": 16,
        "ps_version": "v2",
        "vit_hidden_size": VISION_HIDDEN,
        "projector_hidden_size": 20480,
        "vision_final_layernorm": final_layernorm,
        "llm_config": {"hidden_size": HIDDEN, "num_nextn_predict_layers": 0},
        "vision_config": {
            "hidden_size": VISION_HIDDEN,
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "mlp_ratio": 4.0,
            "patch_size": 16,
            "num_channels": 3,
            "max_img_size": 2048,
            "num_cls_tokens": 3,
            "num_registers": 7,
            "hidden_act": "gelu",
            "qkv_bias": True,
            "use_swiglu_ffn": False,
            "layerscale_value": 1.0,
            "drop_path_rate": 0.0,
            "layer_norm_eps": 1e-6,
        },
    }


def _eager_fp8_ref(src: torch.Tensor, scale: float) -> torch.Tensor:
    return (src.to(torch.float32) * scale).to(torch.bfloat16)


def test_fp8_vision_dequant_offline_sm120_ptx_evict_first() -> None:
    """Compile _dequant_fp8_e4m3_bf16_kernel offline for SM120 and verify streaming evict-first PTX."""
    target = GPUTarget("cuda", 120, 32)
    src = ASTSource(
        fn=_dequant_fp8_e4m3_bf16_kernel,
        signature={
            "Src": "*fp8e4nv",
            "Dst": "*bf16",
            "numel": "i64",
            "scale": "fp32",
        },
        constexprs={"BLOCK_SIZE": _FP8_DEQUANT_BLOCK_SIZE},
        attrs={},
    )
    compiled = triton.compile(src, target=target, options={"num_warps": 4})
    ptx = compiled.asm["ptx"]
    assert "L2::cache_hint" in ptx or ".cs." in ptx
    assert "ld.global" in ptx
    assert "st.global" in ptx


def test_dequantize_fp8_cpu_fallback_and_validation() -> None:
    """CPU fallback matches eager FP32->BF16 bit-for-bit across all finite FP8 E4M3FN codes."""
    raw_u8 = torch.arange(256, dtype=torch.uint8)
    # Exclude NaN encodings (0x7F and 0xFF) for exact equality check.
    finite_u8 = raw_u8[(raw_u8 != 0x7F) & (raw_u8 != 0xFF)]
    src = finite_u8.view(torch.float8_e4m3fn)
    out = torch.empty_like(src, dtype=torch.bfloat16)
    _dequantize_fp8_e4m3_to_bf16(src, 0.375, out)
    ref = _eager_fp8_ref(src, 0.375)
    assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16))

    # 0-element tensor is a no-op.
    empty_src = torch.empty((0, 16), dtype=torch.float8_e4m3fn)
    empty_dst = torch.empty((0, 16), dtype=torch.bfloat16)
    _dequantize_fp8_e4m3_to_bf16(empty_src, 1.0, empty_dst)

    # Rejects dtype, shape, and contiguity mismatches.
    with pytest.raises(ValueError, match="invalid contiguous FP8"):
        _dequantize_fp8_e4m3_to_bf16(torch.empty((4, 8), dtype=torch.bfloat16), 1.0, torch.empty((4, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="invalid contiguous FP8"):
        _dequantize_fp8_e4m3_to_bf16(torch.empty((4, 8), dtype=torch.float8_e4m3fn), 1.0, torch.empty((4, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="invalid contiguous FP8"):
        _dequantize_fp8_e4m3_to_bf16(torch.empty((8, 4), dtype=torch.float8_e4m3fn).t(), 1.0, torch.empty((4, 8), dtype=torch.bfloat16))


def test_vision_weights_load_batches_fp8_and_streams_large_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify byte-budgeted FP8 batching, large-tensor chunk streaming, and bit-exact parity on CPU."""
    (tmp_path / "config.json").write_text(json.dumps(_radio_config_json(final_layernorm=True)))
    g = torch.Generator().manual_seed(20261229)

    def fp8(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    # Use a small budget (2048 B) so small tensors pack across multiple batches and a large tensor chunks.
    monkeypatch.setattr(nemotron_vision, "_FP8_BATCH_BUDGET_BYTES", 2048)

    sources: dict[str, torch.Tensor] = {
        PREFIX + "patch_generator.embedder.weight": bf16((VISION_HIDDEN, PIXEL_WIDTH)),
        PREFIX + "patch_generator.pos_embed": bf16((1, 4, VISION_HIDDEN)),
        FINAL_NORM_PREFIX + "weight": bf16((VISION_HIDDEN,)),
        FINAL_NORM_PREFIX + "bias": bf16((VISION_HIDDEN,)),
        # 4 small FP8 weights (768 B each -> 2 per 2048 B batch = 2 batches!)
        PREFIX + "blocks.0.attn.qkv.weight": fp8((24, 32)),
        PREFIX + "blocks.0.attn.qkv.weight_scale": torch.tensor([0.25], dtype=torch.float32),
        PREFIX + "blocks.0.attn.proj.weight": fp8((24, 32)),
        PREFIX + "blocks.0.attn.proj.weight_scale": torch.tensor([0.5], dtype=torch.float32),
        PREFIX + "blocks.0.mlp.fc1.weight": fp8((24, 32)),
        PREFIX + "blocks.0.mlp.fc1.weight_scale": torch.tensor([0.125], dtype=torch.float32),
        PREFIX + "blocks.0.mlp.fc2.weight": fp8((24, 32)),
        PREFIX + "blocks.0.mlp.fc2.weight_scale": torch.tensor([0.75], dtype=torch.float32),
        # 1 large FP8 weight (50 * 64 = 3200 B > 2048 B -> chunk_rows = 2048 // 64 = 32 -> 2 chunks: 32 + 18)
        "mlp1.1.weight": fp8((50, 64)),
        "mlp1.1.weight_scale": torch.tensor([0.2], dtype=torch.float32),
    }

    batch_calls: list[tuple[bool, tuple[str, ...]]] = []
    chunk_flushes: list[int] = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, prefixes=None, progress=None):
            del manifest, device, prefixes, progress
            self._sources = sources
            self._pending = 0
            self._session = SimpleNamespace(flush=self._flush)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def _selected_names(self):
            return set(self._sources)

        def _flush(self):
            chunk_flushes.append(self._pending)
            self._pending = 0

        def _copy(self, dst, src, *, numeric=True):
            del numeric
            dst.copy_(src)
            self._pending += dst.shape[0]

        def load_tensor(self, name, *args, **kwargs):
            raise AssertionError(f"unbatched load_tensor({name!r}) must not be called")

        def load_tensors(self, names, *, temporary=False):
            batch_calls.append((bool(temporary), tuple(names)))
            return tuple(self._sources[n].clone() for n in names)

    monkeypatch.setattr(nemotron_vision, "DirectWeightLoader", _FakeLoader)
    monkeypatch.setattr(nemotron_vision, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(nemotron_vision, "record_numeric_tensor", lambda _t: None)

    manifest = SimpleNamespace(snapshot=tmp_path)
    loaded = VisionWeights.load(manifest, torch.device("cpu"))

    # 1 plain persistent batch + 2 small FP8 temporary batches (2 tensors each) + 2 chunk flushes (32 + 18 rows)
    assert [t for t, _ in batch_calls] == [False, True, True]
    assert [len(n) for _, n in batch_calls] == [4, 2, 2]
    assert chunk_flushes == [32, 18]

    assert torch.equal(loaded.patch, sources[PREFIX + "patch_generator.embedder.weight"])
    assert torch.equal(loaded.tensors[FINAL_NORM_PREFIX + "weight"], sources[FINAL_NORM_PREFIX + "weight"])
    for key in (
        PREFIX + "blocks.0.attn.qkv.weight",
        PREFIX + "blocks.0.attn.proj.weight",
        PREFIX + "blocks.0.mlp.fc1.weight",
        PREFIX + "blocks.0.mlp.fc2.weight",
        "mlp1.1.weight",
    ):
        scale = float(sources[key.removesuffix(".weight") + ".weight_scale"].item())
        ref = _eager_fp8_ref(sources[key], scale)
        assert torch.equal(loaded.tensors[key].view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.skipif(not _cuda_enabled(), reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize(
    ("shape", "scale"),
    [
        ((3840, 1280), 0.125),
        ((5120, 1280), 0.375),
        ((4096, 5120), 0.0625),
        ((313, 129), 1.75),
        ((), 0.5),
    ],
    ids=["radio_qkv", "radio_fc1", "mlp1_chunk", "odd_non_multiple", "scalar_0d"],
)
def test_dequantize_fp8_cuda_bit_exact_parity(shape: tuple[int, ...], scale: float) -> None:
    """Verify Triton FP8_E4M3FN -> BF16 dequantizer is bitwise-identical to eager PyTorch on CUDA."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261229 + len(shape) + (shape[0] if shape else 0))
    raw = (torch.randn(shape, dtype=torch.float32, device=device) * 12.0).clamp(-448.0, 448.0)
    src = raw.to(torch.float8_e4m3fn)
    out = torch.full(shape, float("nan"), dtype=torch.bfloat16, device=device)
    _dequantize_fp8_e4m3_to_bf16(src, scale, out)
    torch.cuda.synchronize(device)
    ref = _eager_fp8_ref(src, scale)
    assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.skipif(not _cuda_enabled(), reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
def test_dequantize_fp8_cuda_all_254_finite_codes() -> None:
    """Verify bitwise equality across all 254 finite FP8 E4M3FN encodings including -0.0 and subnormals."""
    device = torch.device("cuda", torch.cuda.current_device())
    raw_u8 = torch.arange(256, dtype=torch.uint8, device=device)
    finite_u8 = raw_u8[(raw_u8 != 0x7F) & (raw_u8 != 0xFF)]
    src = finite_u8.view(torch.float8_e4m3fn)
    out = torch.empty_like(src, dtype=torch.bfloat16)
    for scale in (1.0, 0.03125, 0.375, 3.1415927, 1e-4):
        _dequantize_fp8_e4m3_to_bf16(src, scale, out)
        torch.cuda.synchronize(device)
        ref = _eager_fp8_ref(src, scale)
        assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16)), f"mismatch at scale={scale}"


@pytest.mark.skipif(not _cuda_enabled(), reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
def test_vision_weights_load_real_safetensors_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run real DirectWeightLoader + safetensors VisionWeights.load on CUDA across small + chunked FP8 weights."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", torch.cuda.current_device())
    (tmp_path / "config.json").write_text(json.dumps(_radio_config_json(final_layernorm=True)))
    g = torch.Generator().manual_seed(20261230)

    def fp8(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 2.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    # Cap budget at 4 MiB so both batched small weights and multi-chunk large weight execute on real DirectWeightLoader.
    monkeypatch.setattr(nemotron_vision, "_FP8_BATCH_BUDGET_BYTES", 4 << 20)
    raw_tensors = {
        PREFIX + "patch_generator.embedder.weight": bf16((VISION_HIDDEN, PIXEL_WIDTH)),
        FINAL_NORM_PREFIX + "weight": bf16((VISION_HIDDEN,)),
        FINAL_NORM_PREFIX + "bias": bf16((VISION_HIDDEN,)),
        PREFIX + "blocks.0.attn.proj.weight": fp8((1280, 1280)),
        PREFIX + "blocks.0.attn.proj.weight_scale": torch.tensor([0.25], dtype=torch.float32),
        PREFIX + "blocks.0.mlp.fc1.weight": fp8((1024, 1280)),
        PREFIX + "blocks.0.mlp.fc1.weight_scale": torch.tensor([0.5], dtype=torch.float32),
        "mlp1.1.weight": fp8((4096, 1536)),  # 6 MiB > 4 MiB budget -> 2 streaming chunks
        "mlp1.1.weight_scale": torch.tensor([0.125], dtype=torch.float32),
    }
    save_file(raw_tensors, tmp_path / "model.safetensors")

    loaded = VisionWeights.load(inspect_indexed_checkpoint(tmp_path), device)
    torch.cuda.synchronize(device)

    for key in (
        PREFIX + "blocks.0.attn.proj.weight",
        PREFIX + "blocks.0.mlp.fc1.weight",
        "mlp1.1.weight",
    ):
        scale = float(raw_tensors[key.removesuffix(".weight") + ".weight_scale"].item())
        ref = _eager_fp8_ref(raw_tensors[key].to(device), scale)
        assert torch.equal(loaded.tensors[key].view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.skipif(not _cuda_enabled(), reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
def test_dequantize_fp8_cuda_single_cubin_and_sass(tmp_path: Path) -> None:
    """Isolated subprocess verifies 1 cubin across shapes, STACK:0, LDG.E*.EF, and STG.E*.EF."""
    cache_dir = tmp_path / "triton_cache"
    cache_dir.mkdir()
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    code = """
import torch
from hyperflare_recipes.recipes.nemotron_h.vision import _dequantize_fp8_e4m3_to_bf16
dev = torch.device("cuda", torch.cuda.current_device())
for shape in ((3840, 1280), (5120, 1280), (4096, 5120), (313, 129)):
    src = torch.zeros(shape, dtype=torch.float8_e4m3fn, device=dev)
    dst = torch.empty(shape, dtype=torch.bfloat16, device=dev)
    _dequantize_fp8_e4m3_to_bf16(src, 0.25, dst)
torch.cuda.synchronize(dev)
"""
    subprocess.check_call([sys.executable, "-c", code], env=env)
    cubins = sorted(cache_dir.rglob("*.cubin"))
    assert len(cubins) == 1, f"expected 1 cubin across all shapes, got {len(cubins)}: {cubins}"
    cuobjdump = subprocess.check_output(["which", "cuobjdump"], text=True).strip()
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubins[0])], text=True)
    res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubins[0])], text=True)
    m_stk = re.search(r"STACK:(\d+)", res)
    assert m_stk is not None and int(m_stk.group(1)) == 0, res
    ldg_ef = len(re.findall(r"\bLDG\.E[^\n]*\.EF\b", sass))
    stg_ef = len(re.findall(r"\bSTG\.E[^\n]*\.EF\b", sass))
    assert ldg_ef >= 1 and stg_ef >= 1, f"expected LDG.EF>=1 & STG.EF>=1, got {ldg_ef}/{stg_ef}"
