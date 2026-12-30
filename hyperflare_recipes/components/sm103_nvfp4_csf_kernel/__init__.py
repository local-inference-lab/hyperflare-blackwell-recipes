# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation-only CUDA extension loader for SM103 NVFP4-CSF expansion and dynamic routing kernels."""

from functools import cache
import hashlib
from pathlib import Path

from hyperflare_recipes.components._cuda_device import guard_sm103_extension_load

_LOADED_MODULES: dict[Path, object] = {}


def prepare(kernel_cache: Path, device=None):
    resolved = Path(kernel_cache).resolve()
    loaded = _LOADED_MODULES.get(resolved)
    if loaded is not None:
        return loaded
    guard_sm103_extension_load(
        device,
        capability_error="SM103 NVFP4-CSF kernels require an SM103 device",
        capture_error="SM103 NVFP4-CSF kernels must be compiled before capture",
    )
    module = _build(resolved)
    _LOADED_MODULES[resolved] = module
    return module


@cache
def _build(kernel_cache: Path):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    source = root / "nvfp4_csf_kernels.cu"
    mover_header = root.parent / "sm103_mover_kernel"
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    key = digest.hexdigest()
    build = Path(kernel_cache) / "sm103-nvfp4-csf" / key
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_sm103_nvfp4_csf_" + key[:16],
        sources=[str(source)],
        extra_include_paths=[str(mover_header)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_103a,code=sm_103a",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build),
        verbose=False,
    )
