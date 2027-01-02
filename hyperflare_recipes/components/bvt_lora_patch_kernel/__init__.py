# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation-only SM120/SM121 CUDA shared-library builder for BVT HYB-E4M3 LoRA patching kernels."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import torch

from hyperflare_recipes.components._cuda_device import cuda_device_context

_CSRC_DIR = Path(__file__).parent / "csrc"
EXACT_KERNEL_SOURCE = _CSRC_DIR / "bvt_lora_patch_kernels.cu"
SBEAM_KERNEL_SOURCE = _CSRC_DIR / "bvt_sbeam_kernels.cu"

_PREPARED_LIBRARIES: dict[tuple[str, Path], Path] = {}
_ARCH_ACCEL_RE = re.compile(r"^sm_(\d+)(\d)a$")


def _resolve_nvcc(nvcc: str | None = None) -> str:
    candidate = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if not candidate:
        raise FileNotFoundError("nvcc not found on PATH; set NVCC or install CUDA toolkit")
    return str(candidate)


def _guard_sm120_compile(device=None) -> tuple[torch.device, int, int]:
    if not torch.cuda.is_available():
        raise RuntimeError("BVT HYB-E4M3 LoRA patch kernels require an SM120+ CUDA device")
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        raise RuntimeError(f"BVT HYB-E4M3 LoRA patch kernels require a CUDA device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", int(torch.cuda.current_device()))
    with cuda_device_context(dev):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "BVT HYB-E4M3 LoRA patch kernels must be compiled before CUDA graph capture"
            )
        major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) < (12, 0):
        raise RuntimeError(
            f"BVT HYB-E4M3 LoRA patch kernels require SM120+ (compute capability >= 12.0), "
            f"got SM{major}{minor}"
        )
    return dev, int(major), int(minor)


def _resolve_compile_arch(arch: str | None, major: int, minor: int) -> str:
    native = f"sm_{major}{minor}a"
    if arch is None:
        return native
    match = _ARCH_ACCEL_RE.fullmatch(arch)
    if match is not None and (int(match.group(1)), int(match.group(2))) != (major, minor):
        raise ValueError(
            f"Architecture-accelerated target {arch!r} is incompatible with target device "
            f"SM{major}{minor} (use arch=None or {native!r})"
        )
    return arch


def _compile_shared_library(
    source: Path,
    kernel_cache: Path,
    *,
    tag: str,
    arch: str,
    nvcc: str | None = None,
) -> Path:
    nvcc_bin = _resolve_nvcc(nvcc)
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update(f"{arch}:{torch.__version__}:{torch.version.cuda}".encode())
    key = digest.hexdigest()[:16]
    build_dir = Path(kernel_cache).resolve() / "bvt-lora-patch" / f"{tag}-{key}"
    build_dir.mkdir(parents=True, exist_ok=True)
    out_so = build_dir / f"lib{tag}_{arch}.so"
    if out_so.is_file():
        return out_so
    tmp_so = build_dir / f".{out_so.name}.{os.getpid()}.tmp"
    cmd = [
        nvcc_bin,
        "-O3",
        f"-arch={arch}",
        "--ptxas-options=-v",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        str(source),
        "-o",
        str(tmp_so),
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed (rc={proc.returncode}) for {source.name}:\n"
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        if proc.stderr:
            log_path = out_so.with_suffix(".ptxas.log")
            tmp_log = build_dir / f".{log_path.name}.{os.getpid()}.tmp"
            tmp_log.write_text(proc.stderr, encoding="utf-8")
            os.replace(tmp_log, log_path)
        os.replace(tmp_so, out_so)
    finally:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
    return out_so


def _prepare_library(
    tag: str,
    source: Path,
    kernel_cache: Path,
    *,
    device=None,
    arch: str | None = None,
) -> Path:
    _, major, minor = _guard_sm120_compile(device)
    compile_arch = _resolve_compile_arch(arch, major, minor)
    resolved = Path(kernel_cache).resolve()
    key = (f"{tag}:{compile_arch}", resolved)
    cached = _PREPARED_LIBRARIES.get(key)
    if cached is not None and cached.is_file():
        return cached
    out = _compile_shared_library(source, resolved, tag=tag, arch=compile_arch)
    _PREPARED_LIBRARIES[key] = out
    return out


def prepare_exact_library(
    kernel_cache: Path, *, device=None, arch: str | None = None
) -> Path:
    """Compile or reuse the SM120/SM121 shared library providing PATCH_BEGIN and exact Viterbi PATCH_COMMIT."""
    return _prepare_library(
        "bvt_lora_patch", EXACT_KERNEL_SOURCE, kernel_cache, device=device, arch=arch
    )


def prepare_sbeam_library(
    kernel_cache: Path, *, device=None, arch: str | None = None
) -> Path:
    """Compile or reuse the SM120/SM121 shared library providing Warp-Register Stratified Beam PATCH_COMMIT."""
    return _prepare_library(
        "bvt_sbeam_patch", SBEAM_KERNEL_SOURCE, kernel_cache, device=device, arch=arch
    )
