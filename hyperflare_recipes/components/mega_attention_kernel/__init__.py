# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation binding for the ds41 SM103 fused decode attention kernels."""

from functools import cache
import hashlib
from pathlib import Path

from hyperflare_recipes.components._cuda_device import (
    cuda_device_context,
    guard_sm103_extension_load,
)


def initialize(kernel_cache: Path, device=None):
    """Build the source with Ignition's Torch ABI before compiling or capturing forwards.

    The caller retains this module until captured work drains. Exported cores
    retain its CUDA kernels and do not load this Python extension when serving.
    """
    guard_sm103_extension_load(
        device,
        capability_error="the reference fused attention build requires an SM103 device",
        capture_error="fused attention must be prepared before CUDA graph capture",
    )
    return _build(Path(kernel_cache).resolve())


@cache
def _build(kernel_cache: Path):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted((*root.rglob("*.cuh"), *root.rglob("*.cu"))):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    build = Path(kernel_cache) / "mega-attention" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_mega_attention", sources=[str(root / "csrc/w1_attn.cu")],
        extra_include_paths=[str(root / "include")],
        extra_cuda_cflags=[
            "-O3", "-std=c++20", "-lineinfo",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            "-gencode=arch=compute_103a,code=sm_103a",
        ],
        build_directory=str(build), verbose=False,
    )


def prepare(kernel_cache: Path, num_sms: int = 0, device=None):
    """Configure shared-memory limits and optional SM cap on the target device before capture."""
    if type(num_sms) is not int or num_sms < 0:
        raise ValueError("fused attention num_sms must be a non-negative integer")
    module = initialize(kernel_cache, device=device)
    with cuda_device_context(device):
        if num_sms > 0:
            module.set_num_sms(num_sms)
        module.w1_attn_prepare()
    return module
