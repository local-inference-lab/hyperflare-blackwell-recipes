# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation build for the SM120 Q8_0 dense decode GEMV with a deep PDL prologue."""

from functools import cache
import hashlib
import os
from pathlib import Path
import sys

_LOADED_MODULE = None


def default_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        return Path(base).resolve()
    return (Path.home() / ".cache" / "flare-q8cute-kernels").resolve()


def supported(device=None) -> bool:
    """Whether this device runs the SM120 Q8_0 cute GEMV."""
    import torch

    if not torch.cuda.is_available():
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        index = dev.index
    else:
        index = torch.cuda.current_device()
    return torch.cuda.get_device_capability(index) == (12, 0)


def initialize(kernel_cache: Path | None = None, device=None):
    """Build the SM120 Q8_0 cute GEMV extension before CUDA graph capture."""
    global _LOADED_MODULE
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    import torch

    if not supported(device):
        raise ValueError("the SM120 Q8_0 cute GEMV requires an SM120 device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the SM120 Q8_0 cute GEMV must be prepared before CUDA graph capture")
    resolved = default_cache_dir() if kernel_cache is None else Path(kernel_cache).resolve()
    _LOADED_MODULE = _build(resolved)
    # Dynamo stores a module reference in a compiled forward's guard state as the
    # module name, and restores it with `importlib.import_module`. A loaded extension
    # module is not registered under its name by `cpp_extension.load`, so the guard
    # state of a core whose forward reaches this extension could not be unpickled.
    sys.modules.setdefault(_LOADED_MODULE.__name__, _LOADED_MODULE)
    return _LOADED_MODULE


def loaded():
    """The prepared extension, or None on a process that has not built it.

    A compiler worker traces a prepared forward without running the launch, so it
    never needs the extension; the owning process prepares it before capture and
    the registered operator reads it here when the launch runs.
    """
    return _LOADED_MODULE


@cache
def _build(kernel_cache: Path):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted((*root.rglob("*.cuh"), *root.rglob("*.cu"))):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    build = Path(kernel_cache) / "q8cute-gemv" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_q8cute_gemv_" + digest.hexdigest()[:16],
        sources=[str(root / "csrc/q8_gemv_sm120.cu")],
        extra_include_paths=[str(root / "csrc")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-lineinfo",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            "-gencode=arch=compute_120,code=sm_120",
        ],
        build_directory=str(build),
        verbose=False,
    )
