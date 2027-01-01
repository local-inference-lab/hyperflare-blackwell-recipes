# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build, spill-gate, and cache SM120/SM121 CUDA/PTX kernels for FITQ 2.0 routed MoE experts."""

from __future__ import annotations

import hashlib
import re
from functools import cache
from pathlib import Path

__all__ = [
    "DECODE_BM",
    "DEFAULT_PREFILL_THRESHOLD",
    "PREFILL_BM",
    "initialize",
    "parse_ptxas_spills",
    "required_scratch_bytes",
    "verify_zero_ptxas_spills",
]

DEFAULT_PREFILL_THRESHOLD = 128
DECODE_BM = 8
PREFILL_BM = 128
_LOADED: dict[tuple[str, int, int], object] = {}
_RESOLVED_KEYS: dict[str, str] = {}

_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)


def _align_up_256(n: int) -> int:
    return (n + 255) & ~255


def _decode_split_k(num_tokens: int, hidden_size: int) -> int:
    n_blocks = hidden_size // 128
    sk = 4 if num_tokens <= 1 else (2 if num_tokens == 2 else 1)
    if sk > n_blocks:
        sk = n_blocks
    return max(sk, 1)


def required_scratch_bytes(
    num_tokens: int,
    hidden_size: int,
    local_intermediate_size: int,
    num_experts: int,
    top_k: int,
    *,
    include_prefill: bool = True,
    include_a16: bool = True,
) -> int:
    """Mirror ``fitq2::compute_scratch_layout`` in ``csrc/fitq2_types.cuh`` exactly."""
    if num_tokens <= 0:
        return 256
    if hidden_size % 128 != 0 or local_intermediate_size % 128 != 0:
        raise ValueError("FITQ 2.0 scratch layout requires hidden_size and local_intermediate_size divisible by 128")

    m = int(num_tokens)
    h = int(hidden_size)
    il = int(local_intermediate_size)
    e = int(num_experts)
    slots = m * int(top_k)
    h_blocks = h // 128
    il_blocks = il // 128

    off = 0
    off = _align_up_256(off + m * h * 1)            # act_i8
    off = _align_up_256(off + m * h_blocks * 4)     # act_scale
    off = _align_up_256(off + m * h_blocks * 4)     # act_block_cterm
    off = _align_up_256(off + m * 4)                # act_cterm
    if include_a16:
        off = _align_up_256(off + m * h * 4)        # act_f32
    off = _align_up_256(off + slots * il * 1)       # mid_i8
    off = _align_up_256(off + slots * il_blocks * 4)  # mid_scale
    off = _align_up_256(off + slots * il_blocks * 4)  # mid_sum
    if include_a16:
        off = _align_up_256(off + slots * il * 4)   # mid_f32

    sk = _decode_split_k(m, h) if (not include_prefill and not include_a16) else 1
    if not include_prefill and not include_a16 and sk > 1:
        off = _align_up_256(off + slots * sk * (2 * il) * 4)  # decode_gu_partials

    bm = PREFILL_BM if include_prefill else DECODE_BM
    max_tiles = min(slots, (slots + bm - 1) // bm + e)
    off = _align_up_256(off + e * 4)                # counts
    off = _align_up_256(off + (e + 1) * 4)          # offsets
    off = _align_up_256(off + max_tiles * 4)        # tile_expert
    off = _align_up_256(off + max_tiles * 4)        # tile_rows
    off = _align_up_256(off + max_tiles * 4)        # tile_slot_start
    off = _align_up_256(off + slots * 4)            # sorted_slots
    off = _align_up_256(off + slots * 4)            # sorted_tokens
    off = _align_up_256(off + slots * 4)            # sorted_weights
    off = _align_up_256(off + 4)                    # total_tiles
    slot_out_bytes = slots * h * 2
    if include_prefill:
        slot_out_bytes = max(slot_out_bytes, slots * (2 * il) * 4)
    off = _align_up_256(off + slot_out_bytes)       # slot_out (BF16; aliases FP32 gu_out in prefill)

    return off


def parse_ptxas_spills(build_log: str) -> list[tuple[str, int, int, int]]:
    """Parse ``nvcc --ptxas-options=-v`` output into ``(kernel_name, stack_bytes, spill_stores, spill_loads)``."""
    results: list[tuple[str, int, int, int]] = []
    current_fn = "<unknown>"
    for line in build_log.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            current_fn = m_fn.group(1)
            continue
        m_sp = _PTXAS_SPILL_RE.search(line)
        if m_sp:
            results.append((current_fn, int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))))
    return results


def verify_zero_ptxas_spills(build_log: str) -> list[tuple[str, int, int, int]]:
    """Assert that every compiled kernel in ``build_log`` has 0 bytes spill stores and 0 bytes spill loads."""
    parsed = parse_ptxas_spills(build_log)
    offenders = [(fn, st, sl) for fn, _stk, st, sl in parsed if st > 0 or sl > 0]
    if offenders:
        detail = "; ".join(f"{fn} ({st} B stores, {sl} B loads)" for fn, st, sl in offenders)
        raise RuntimeError(f"FITQ 2.0 kernel register spill gate FAILED: {detail}")
    return parsed


def initialize(kernel_cache: Path | str, *, device=None):
    """Compile or load the cached FITQ 2.0 MoE CUDA extension before CUDA graph capture."""
    raw_key = str(kernel_cache)
    key = _RESOLVED_KEYS.get(raw_key)
    if key is None:
        key = str(Path(kernel_cache).resolve())
        _RESOLVED_KEYS[raw_key] = key

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("FITQ 2.0 MoE kernels require a CUDA device")
    target = None if device is None else torch.device(device)
    if target is not None and target.type != "cuda":
        raise ValueError(f"FITQ 2.0 MoE kernels require a CUDA device, got {target!r}")
    if target is not None and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    major, minor = (
        torch.cuda.get_device_capability()
        if target is None
        else torch.cuda.get_device_capability(target)
    )
    if (major, minor) not in ((9, 0), (10, 0), (12, 0), (12, 1)):
        raise ValueError(
            f"FITQ 2.0 MoE kernels require SM90 / SM100 / SM120 / SM121 GPU, got sm_{major}{minor}"
        )
    load_key = (key, major, minor)
    cached = _LOADED.get(load_key)
    if cached is not None:
        return cached
    if target is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FITQ 2.0 MoE kernels must be compiled before CUDA graph capture")
    else:
        with torch.cuda.device(target):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FITQ 2.0 MoE kernels must be compiled before CUDA graph capture")
    mod = _build(Path(key), major, minor)
    _LOADED[load_key] = mod
    return mod


@cache
def _build(kernel_cache: Path, major: int, minor: int):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    csrc_dir = root / "csrc"
    digest = hashlib.sha256()
    source_globs = ("*.cu", "*.cuh", "*.cpp", "*.h")
    hashed_paths = sorted({p for pat in source_globs for p in csrc_dir.rglob(pat)})
    for path in hashed_paths:
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update(f"{torch.__version__}|{torch.version.cuda}|sm_{major}{minor}".encode())
    build = Path(kernel_cache) / "fitq2-moe" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (12, 0), (12, 1)) else ""
    gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
    sources = [
        str(csrc_dir / "fitq2_fwht_act.cu"),
        str(csrc_dir / "fitq2_decode_sm121.cu"),
        str(csrc_dir / "fitq2_prefill_sm121.cu"),
        str(csrc_dir / "bindings.cpp"),
    ]
    cuda_cflags = [
        "-O3",
        "-std=c++20",
        "-lineinfo",
        "--ptxas-options=-v",
        "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
        gencode,
    ]
    return load(
        name="flare_fitq2_moe",
        sources=sources,
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=cuda_cflags,
        build_directory=str(build),
        verbose=False,
    )
