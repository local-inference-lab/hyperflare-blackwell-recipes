# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 split-tier ReLU2 sparse down_proj + branchless 4-bit scale decode + fused post-expert RMSNorm/combine."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path

import torch
from b12x.preparation import get_active_sm_count

from ._cuda_device import cuda_device_context

_LOADED_MODULE = None
DECODE_MAX_BLOCK_M = 16


@dataclass(frozen=True)
class ScalePackStats:
    """Observed 4-bit UE8M0 delta scale clamping statistics for one packing call."""

    observed_max_delta: int
    clamped_count: int
    total_scales: int


@cache
def _prepare_cached(kernel_cache: str):
    from torch.utils.cpp_extension import load

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("ergo_split_down CUDA kernels must be compiled before graph capture")
    source = Path(__file__).parent / "csrc" / "ergo_split_down.cu"
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    key = digest.hexdigest()
    build = Path(kernel_cache) / "ergo-split-down" / key
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_ergo_split_down_" + key[:16],
        sources=[str(source)],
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


def _resolve_prepare_device(device: torch.device | int) -> tuple[torch.device, int]:
    if isinstance(device, bool):
        raise ValueError(f"ergo_split_down preparation requires a CUDA device, got {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"ergo_split_down preparation requires a CUDA device, got {device!r}")
        return torch.device("cuda", device), device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"ergo_split_down preparation requires a CUDA device, got {dev}")
    ordinal = torch.cuda.current_device() if dev.index is None else int(dev.index)
    return torch.device("cuda", ordinal), ordinal


def prepare(kernel_cache: Path | str | None = None, *, device: torch.device | int | None = None):
    """Compile and cache the SM103 split-tier down_proj CUDA extension.

    When ``device`` is given, also runs per-device persistent-prefill shared-memory
    opt-in on that CUDA ordinal before graph capture.
    """
    global _LOADED_MODULE
    if kernel_cache is None:
        kernel_cache = Path("/tmp/flare-ergo-split-down-cache")
    target_dev: torch.device | None = None
    ordinal: int | None = None
    if device is not None:
        target_dev, ordinal = _resolve_prepare_device(device)
    cache_key = str(Path(kernel_cache).resolve())
    with cuda_device_context(target_dev):
        mod = _prepare_cached(cache_key)
        _LOADED_MODULE = mod
        if ordinal is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("ergo_split_down per-device setup must run before graph capture")
            mod.prepare_persistent_prefill(ordinal)
    return mod


def _require_module():
    if _LOADED_MODULE is None:
        return prepare()
    return _LOADED_MODULE


def pack_down_neuron_major(down_u8: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Pack checkpoint MXFP4 down_proj [E, 8192, 2048] uint8 into neuron-major tile [E, 4096, 4096] uint8."""
    if down_u8.ndim != 3 or down_u8.shape[1:] != (8192, 2048) or down_u8.dtype != torch.uint8:
        raise ValueError(f"pack_down_neuron_major expects [E, 8192, 2048] uint8, got {tuple(down_u8.shape)} {down_u8.dtype}")
    if out is None:
        out = torch.empty((down_u8.shape[0], 4096, 4096), dtype=torch.uint8, device=down_u8.device)
    _require_module().pack_down_neuron_major(down_u8.contiguous(), out)
    return out


def validate_scale_pack_stats(
    clamp_stats: torch.Tensor,
    *,
    total_scales: int,
    max_clamp_delta: int = 0,
    max_clamped_count: int | None = None,
    max_clamped_fraction: float = 0.0,
) -> ScalePackStats:
    """Read accumulated ``[max_clamp_delta, clamped_count]`` stats once and enforce bounds."""
    if clamp_stats.dtype != torch.int32 or clamp_stats.numel() < 2:
        raise ValueError(
            f"validate_scale_pack_stats expects an int32 tensor with >=2 elements, got {tuple(clamp_stats.shape)} {clamp_stats.dtype}"
        )
    if type(total_scales) is not int or total_scales < 0:
        raise ValueError(f"validate_scale_pack_stats total_scales must be a nonnegative int, got {total_scales!r}")
    if type(max_clamp_delta) is not int or max_clamp_delta < 0:
        raise ValueError(f"pack_down_scales_4bit max_clamp_delta must be a nonnegative int, got {max_clamp_delta!r}")
    if max_clamped_count is not None and (type(max_clamped_count) is not int or max_clamped_count < 0):
        raise ValueError(
            f"pack_down_scales_4bit max_clamped_count must be None or a nonnegative int, got {max_clamped_count!r}"
        )
    if not (0.0 <= float(max_clamped_fraction) <= 1.0):
        raise ValueError(
            f"pack_down_scales_4bit max_clamped_fraction must be in [0, 1], got {max_clamped_fraction!r}"
        )
    observed_delta, clamped_count = clamp_stats.reshape(-1)[:2].tolist()
    if max_clamp_delta == 0:
        max_allowed_clamped = 0
    elif max_clamped_count is not None:
        max_allowed_clamped = max_clamped_count
    else:
        max_allowed_clamped = int(total_scales * float(max_clamped_fraction))
    if observed_delta > max_clamp_delta or clamped_count > max_allowed_clamped:
        raise ValueError(
            f"pack_down_scales_4bit exponent clamping exceeded bound: "
            f"max_clamp_delta={observed_delta} (limit {max_clamp_delta}), "
            f"clamped={clamped_count}/{total_scales} (limit {max_allowed_clamped}); "
            "disable sm103_split_tier to preserve full 8-bit UE8M0 scales"
        )
    return ScalePackStats(
        observed_max_delta=int(observed_delta),
        clamped_count=int(clamped_count),
        total_scales=total_scales,
    )


def pack_down_scales_4bit(
    scales_u8: torch.Tensor,
    *,
    s_base: torch.Tensor | None = None,
    s_delta: torch.Tensor | None = None,
    max_clamp_delta: int = 0,
    max_clamped_count: int | None = None,
    max_clamped_fraction: float = 0.0,
    return_stats: bool = False,
    clamp_stats: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, ScalePackStats]:
    """Pack checkpoint down_proj_scale [E, 8192, 128] uint8 into branchless 4-bit delta tables.

    Defaults to strictly lossless packing (``max_clamp_delta=0``). Callers that explicitly
    enable bounded outlier clamping (``max_clamp_delta > 0``) must also provide either
    ``max_clamped_count`` or ``max_clamped_fraction``; any channel exponent below
    ``max_exp - 15`` in its 32-element group is clamped up to ``max_exp - 15`` and rejected
    with ``ValueError`` if either observed delta or count exceeds its bound.

    When ``clamp_stats`` (a zero-initialized CUDA int32 tensor with at least 2 elements) is
    supplied, this function accumulates ``[max_clamp_delta, clamped_count]`` atomically on
    device without a host sync; the caller validates the accumulated tensor once via
    :func:`validate_scale_pack_stats`.
    """
    if scales_u8.ndim != 3 or scales_u8.shape[1:] != (8192, 128) or scales_u8.dtype != torch.uint8:
        raise ValueError(f"pack_down_scales_4bit expects [E, 8192, 128] uint8, got {tuple(scales_u8.shape)} {scales_u8.dtype}")
    if clamp_stats is not None:
        if return_stats:
            raise ValueError("pack_down_scales_4bit cannot combine return_stats=True with deferred clamp_stats")
        if not clamp_stats.is_cuda or clamp_stats.dtype != torch.int32 or clamp_stats.numel() < 2 or not clamp_stats.is_contiguous():
            raise ValueError(
                "pack_down_scales_4bit clamp_stats must be a contiguous CUDA int32 tensor with >=2 elements"
            )
    e = scales_u8.shape[0]
    if s_base is None:
        s_base = torch.empty((e, 128), dtype=torch.uint8, device=scales_u8.device)
    if s_delta is None:
        s_delta = torch.empty((e, 128, 4096), dtype=torch.uint8, device=scales_u8.device)
    if clamp_stats is not None:
        _require_module().pack_down_scales_4bit(scales_u8.contiguous(), s_base, s_delta, clamp_stats)
        return s_base, s_delta
    local_stats = torch.zeros((2,), dtype=torch.int32, device=scales_u8.device)
    _require_module().pack_down_scales_4bit(scales_u8.contiguous(), s_base, s_delta, local_stats)
    stats = validate_scale_pack_stats(
        local_stats,
        total_scales=int(scales_u8.numel()),
        max_clamp_delta=max_clamp_delta,
        max_clamped_count=max_clamped_count,
        max_clamped_fraction=max_clamped_fraction,
    )
    if return_stats:
        return s_base, s_delta, stats
    return s_base, s_delta


@torch.library.custom_op(
    "flare::ergo_sparse_down_decode",
    mutates_args=("sparse_act_cnt", "sparse_num_blocks", "v_buf", "slot_out", "y_out"),
)
def _ergo_sparse_down_decode_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    split_k: int,
    eps: float,
) -> None:
    _require_module().run_sparse_down_decode(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        split_k,
        eps,
    )


@_ergo_sparse_down_decode_op.register_fake
def _ergo_sparse_down_decode_op_fake(*args, **kwargs):
    return None


@torch.library.custom_op(
    "flare::ergo_sparse_down_decode_pdl",
    mutates_args=(
        "sparse_act_cnt",
        "sparse_tile_done",
        "sparse_ready_chunks",
        "sparse_ready_chunk_tail",
        "sparse_published_blocks",
        "sparse_task_cursor",
        "sparse_num_blocks",
        "v_buf",
        "slot_out",
        "y_out",
    ),
)
def _ergo_sparse_down_decode_pdl_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    sparse_tile_done: torch.Tensor,
    sparse_ready_chunks: torch.Tensor,
    sparse_ready_chunk_tail: torch.Tensor,
    sparse_published_blocks: torch.Tensor,
    sparse_task_cursor: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    persistent_ctas: int,
    eps: float,
) -> None:
    _require_module().run_sparse_down_decode_pdl(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        sparse_tile_done,
        sparse_ready_chunks,
        sparse_ready_chunk_tail,
        sparse_published_blocks,
        sparse_task_cursor,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        persistent_ctas,
        eps,
    )


@_ergo_sparse_down_decode_pdl_op.register_fake
def _ergo_sparse_down_decode_pdl_op_fake(*args, **kwargs):
    return None


@torch.library.custom_op(
    "flare::ergo_prefill_down",
    mutates_args=("sparse_num_blocks", "slot_out", "sum_sq_buf", "y_out", "v_buf"),
)
def _ergo_prefill_down_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    dense_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_out: torch.Tensor,
    sum_sq_buf: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    block_m: int,
    eps: float,
    v_buf: torch.Tensor | None = None,
    active_sms: int = 0,
) -> None:
    if active_sms < 0:
        raise ValueError(f"ergo_prefill_down active_sms must be nonnegative, got {active_sms!r}")
    resolved_sms = int(active_sms) if active_sms > 0 else int(get_active_sm_count(y_out.device))
    _require_module().run_prefill_down(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        dense_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        slot_out,
        sum_sq_buf,
        shared_out,
        y_out,
        block_m,
        eps,
        v_buf,
        resolved_sms,
    )


@_ergo_prefill_down_op.register_fake
def _ergo_prefill_down_op_fake(*args, **kwargs):
    return None


def run_sparse_down_decode(
    *,
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    split_k: int = 4,
    eps: float = 1e-12,
    block_m: int = DECODE_MAX_BLOCK_M,
) -> torch.Tensor:
    """Execute sparse 1D-TMA down_proj + post-expert RMSNorm + weighted combine for producer ``block_m <= 16``.

    Metadata entries in ``sparse_meta[:, 1]`` must originate from a producer configured with
    ``block_m <= 16``; wider blocks must be dispatched to :func:`run_prefill_down`.
    """
    if type(block_m) is not int or not 1 <= block_m <= DECODE_MAX_BLOCK_M:
        raise ValueError(
            f"run_sparse_down_decode requires producer block_m in [1, {DECODE_MAX_BLOCK_M}], "
            f"got {block_m!r}; dispatch wider blocks to run_prefill_down"
        )
    if sparse_act_val.ndim != 3 or sparse_act_val.shape[2] != DECODE_MAX_BLOCK_M:
        raise ValueError(
            f"run_sparse_down_decode requires sparse_act_val shape [max_blocks, 4096, {DECODE_MAX_BLOCK_M}], "
            f"got {tuple(sparse_act_val.shape)}"
        )
    if v_buf.ndim != 3 or v_buf.shape[1] != DECODE_MAX_BLOCK_M:
        raise ValueError(
            f"run_sparse_down_decode requires v_buf shape [max_blocks, {DECODE_MAX_BLOCK_M}, 8192], "
            f"got {tuple(v_buf.shape)}"
        )
    _ergo_sparse_down_decode_op(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        int(split_k),
        float(eps),
    )
    return y_out


def run_prefill_down(
    *,
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    dense_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_out: torch.Tensor,
    sum_sq_buf: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    block_m: int,
    eps: float = 1e-12,
    v_buf: torch.Tensor | None = None,
    active_sms: int | None = None,
) -> torch.Tensor:
    """Execute Tensor Core down_proj + post-expert RMSNorm + weighted combine for prefill (T > 32)."""
    if active_sms is not None and (type(active_sms) is not int or active_sms <= 0):
        raise ValueError(f"run_prefill_down active_sms must be a positive integer or None, got {active_sms!r}")
    _ergo_prefill_down_op(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        dense_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        slot_out,
        sum_sq_buf,
        shared_out,
        y_out,
        int(block_m),
        float(eps),
        v_buf,
        0 if active_sms is None else int(active_sms),
    )
    return y_out
