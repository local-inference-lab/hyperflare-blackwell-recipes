# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation build for SM103 PDL F8_128x4 scale swizzle and BF16 quantizer kernels."""

from functools import cache
import hashlib
import os
from pathlib import Path

from hyperflare_recipes.components._cuda_device import guard_sm103_extension_load

_LOADED_MODULE = None


def default_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        return Path(base).resolve()
    return (Path.home() / ".cache" / "flare-sm103-kernels").resolve()


def initialize(kernel_cache: Path | None = None, device=None):
    """Build the SM103 PDL swizzle/quantize extension before CUDA graph capture."""
    global _LOADED_MODULE
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    guard_sm103_extension_load(
        device,
        capability_error="the SM103 PDL scale swizzle requires an SM103 device",
        capture_error="the SM103 PDL scale swizzle must be prepared before CUDA graph capture",
    )
    resolved = default_cache_dir() if kernel_cache is None else Path(kernel_cache).resolve()
    _LOADED_MODULE = _build(resolved)
    return _LOADED_MODULE


@cache
def _build(kernel_cache: Path):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.cu")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    build = Path(kernel_cache) / "sm103-swizzle" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_sm103_swizzle",
        sources=[
            str(root / "csrc/sm103_swizzle.cu"),
            str(root / "csrc/sm103_batched_wv_kernel.cu"),
        ],
        extra_cflags=["-DFLARE_SWIZZLE_EMBEDDED"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-lineinfo",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            "-DFLARE_SWIZZLE_EMBEDDED",
            "-gencode=arch=compute_103a,code=sm_103a",
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(build),
        verbose=False,
    )


def prepare(kernel_cache: Path | None = None, device=None):
    """Return the prepared SM103 PDL swizzle/quantize extension, building it if needed before capture."""
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    return initialize(kernel_cache, device=device)
