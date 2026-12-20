# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared native EXL3 (Trellis) dense linear projections via b12x W4A16 CuTeDSL kernels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import numbers
import weakref

import torch
import triton
import triton.language as tl
from b12x.gemm import trellis_linear as _b12x_trellis
from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements
from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
from b12x.preparation import Plan, PreparedCall, plan_from_handle, require_prepared

from ignition.preparation.persistent import (
    active_core_storage,
    persistent_copy,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_MCG_SENTINEL = 0xCBAC1FED
EXL3_NATIVE_CODEBOOKS: tuple[str, ...] = ("mul1", "mcg")
EXL3_DENSE_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_MCG_BITS: tuple[int, ...] = (2, 3, 4, 5, 6)
_INV_SQRT_128 = 1.0 / math.sqrt(EXL3_HADAMARD_BLOCK_SIZE)
_SUPPORTED_BLOCK_ROWS = (8, 16, 32, 48, 64)

_SESSION_C_TMPS: weakref.WeakKeyDictionary[object, dict[int, torch.Tensor]] = (
    weakref.WeakKeyDictionary()
)
_SESSION_HADAMARD: weakref.WeakKeyDictionary[object, dict[int, Hadamard128Transform]] = (
    weakref.WeakKeyDictionary()
)


def normalize_exl3_codebook(codebook: object) -> str:
    """Validate and normalize a supported native dense EXL3 codebook name."""
    if not isinstance(codebook, str):
        raise ValueError(
            f"unsupported EXL3 codebook {codebook!r}; expected one of {EXL3_NATIVE_CODEBOOKS}"
        )
    normalized = codebook.strip().lower()
    if normalized not in EXL3_NATIVE_CODEBOOKS:
        raise ValueError(
            f"unsupported EXL3 codebook {codebook!r}; expected one of {EXL3_NATIVE_CODEBOOKS}"
        )
    return normalized


def normalize_exl3_bits(
    bits: object, *, codebook: str = "mul1"
) -> int | float:
    """Validate and canonicalize an EXL3 bitrate for a native dense codebook."""
    cb = normalize_exl3_codebook(codebook)
    allowed: tuple[int | float, ...] = EXL3_DENSE_BITS if cb == "mul1" else EXL3_MCG_BITS
    if isinstance(bits, bool):
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, numbers.Real):
        value = float(bits)
        if not math.isfinite(value):
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        doubled = value * 2.0
        if not doubled.is_integer():
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(doubled)
        if value != half / 2.0:
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    return canonical


def exl3_half_bits(bits: int | float, *, codebook: str = "mul1") -> int:
    """Return ``2 * bits`` as an exact integer (e.g. ``3.5 -> 7``, ``4 -> 8``)."""
    canonical = normalize_exl3_bits(bits, codebook=codebook)
    return canonical * 2 if type(canonical) is int else int(canonical * 2)


def exl3_tile_i16(bits: int | float, *, codebook: str = "mul1") -> int:
    """Return the int16 width of one 16x16 EXL3 trellis tile (``8 * half_bits``)."""
    return 8 * exl3_half_bits(bits, codebook=codebook)


def exl3_bits_from_tile_i16(
    tile_i16: int, *, codebook: str = "mul1", name: str = "EXL3 trellis"
) -> int | float:
    """Decode and validate canonical EXL3 bitrate from a tile's int16 width."""
    cb = normalize_exl3_codebook(codebook)
    if isinstance(tile_i16, bool) or not isinstance(tile_i16, int) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(
            f"{name}: invalid EXL3 tile width {tile_i16}; expected a positive multiple of 8"
        )
    half_bits = tile_i16 // 8
    raw: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    return normalize_exl3_bits(raw, codebook=cb)


def validate_exl3_sentinel(
    value: torch.Tensor | int,
    *,
    codebook: str = "mul1",
    name: str = "EXL3 linear",
) -> str:
    """Validate an EXL3 codebook sentinel tensor (``mul1`` or ``mcg``) and return its codebook."""
    cb = normalize_exl3_codebook(codebook)
    expected = EXL3_MUL1_SENTINEL if cb == "mul1" else EXL3_MCG_SENTINEL
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}.{cb}: expected scalar sentinel tensor, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise ValueError(
                f"{name}.{cb}: expected integer sentinel tensor, got {value.dtype}"
            )
        raw = int(value.reshape(()).item()) & 0xFFFFFFFF
    elif isinstance(value, numbers.Integral) and not isinstance(value, bool):
        raw = int(value) & 0xFFFFFFFF
    else:
        raise TypeError(
            f"{name}.{cb}: expected integer or scalar sentinel tensor, got {type(value).__name__}"
        )
    if raw != expected:
        raise ValueError(
            f"{name}.{cb}: unexpected sentinel 0x{raw:08X}; expected 0x{expected:08X}"
        )
    return cb


def detect_exl3_codebook(sources: Mapping[str, object], prefix: str) -> str | None:
    """Identify the EXL3 codebook marker present for ``prefix`` in checkpoint sources."""
    has_mul1 = f"{prefix}.mul1" in sources
    has_mcg = f"{prefix}.mcg" in sources
    if has_mul1 and has_mcg:
        raise ValueError(f"{prefix}: ambiguous EXL3 markers (both .mul1 and .mcg present)")
    if has_mul1:
        return "mul1"
    if has_mcg:
        return "mcg"
    return None


def is_exl3_linear_prefix(sources: Mapping[str, object], prefix: str) -> bool:
    """Return True when ``prefix`` has native EXL3 dense tensors (trellis, suh, svh)."""
    return (
        f"{prefix}.trellis" in sources
        and f"{prefix}.suh" in sources
        and f"{prefix}.svh" in sources
    )


def exl3_linear_dims(
    trellis_shape: tuple[int, ...],
    suh_shape: tuple[int, ...],
    svh_shape: tuple[int, ...],
    *,
    codebook: str = "mul1",
    name: str = "EXL3 linear",
) -> tuple[int, int, int | float]:
    """Validate EXL3 dense tensor shapes and return ``(out_features, in_features, bits)``."""
    if len(trellis_shape) != 3:
        raise ValueError(
            f"{name}: expected 3D trellis [K/16, N/16, 8*half_bits], got shape {trellis_shape}"
        )
    k_tiles, n_tiles, tile_i16 = (int(v) for v in trellis_shape)
    bits = exl3_bits_from_tile_i16(tile_i16, codebook=codebook, name=name)
    in_features = k_tiles * 16
    out_features = n_tiles * 16
    if (
        in_features <= 0
        or out_features <= 0
        or in_features % EXL3_HADAMARD_BLOCK_SIZE != 0
        or out_features % EXL3_HADAMARD_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"{name}: EXL3 dense linear requires positive 128-aligned K and N, "
            f"got K={in_features}, N={out_features}"
        )
    if tuple(suh_shape) != (in_features,):
        raise ValueError(
            f"{name}: suh shape {suh_shape} disagrees with K={in_features}"
        )
    if tuple(svh_shape) != (out_features,):
        raise ValueError(
            f"{name}: svh shape {svh_shape} disagrees with N={out_features}"
        )
    return out_features, in_features, bits


def hadamard_128_sign_matrix(
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.float16,
    persistent: bool = False,
) -> torch.Tensor:
    """Build the unscaled ``+-1`` symmetric Sylvester Hadamard matrix of order 128."""
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    dev = torch.device(device)
    mat = h.to(device=dev, dtype=dtype).contiguous()
    if persistent and dev.type == "cuda":
        mat = persistent_copy(mat)
        record_numeric_tensor(mat)
    return mat


class Hadamard128Transform:
    """Zero-allocation 128-point orthonormal Hadamard transform matching ``exllamav3_ext.had_r_128``.

    Stores exact ``+-1`` FP16 Sylvester Hadamard entries and applies ``scale / sqrt(128)``
    through cuBLAS FP32 epilogue scaling (``torch.addmm``) on CUDA, or FP32 matmul on CPU,
    so CUDA graph capture requires neither ``exllamav3_ext`` nor per-call allocations.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        scratch: torch.Tensor | None = None,
        persistent: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.h128_fp16 = hadamard_128_sign_matrix(
            self.device,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            persistent=persistent,
        )
        self.scratch = scratch

    def bind_scratch(self, scratch: torch.Tensor | None) -> None:
        """Bind or clear a caller-owned contiguous FP16 scratch buffer for pre-scaled transforms."""
        if scratch is not None:
            if scratch.device != self.device or scratch.dtype != torch.float16 or not scratch.is_contiguous():
                raise ValueError(
                    "Hadamard128Transform scratch must be a contiguous FP16 tensor on the transform device"
                )
        self.scratch = scratch

    def __call__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        pre_scale: torch.Tensor | None = None,
        post_scale: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        if src.ndim != 2 or dst.shape != src.shape or src.shape[1] % EXL3_HADAMARD_BLOCK_SIZE != 0:
            raise ValueError(
                f"had_r_128 requires matching 2D [M, D] tensors with D % 128 == 0, "
                f"got src={tuple(src.shape)} dst={tuple(dst.shape)}"
            )
        if src.device != self.device or dst.device != self.device:
            raise ValueError(
                f"had_r_128 tensors must live on {self.device}, got src={src.device} dst={dst.device}"
            )
        m, d = int(src.shape[0]), int(src.shape[1])
        alpha = float(scale) * _INV_SQRT_128

        if self.device.type != "cuda":
            x = src.float()
            if pre_scale is not None:
                x = x * pre_scale.float()
            y = (x.reshape(-1, EXL3_HADAMARD_BLOCK_SIZE) @ self.h128_fp16.float()).mul(alpha).reshape(m, d)
            if post_scale is not None:
                y = y * post_scale.float()
            dst.copy_(y.to(dst.dtype))
            return

        if src.dtype != torch.float16 or dst.dtype != torch.float16:
            raise TypeError(
                f"CUDA had_r_128 expects FP16 src and dst, got {src.dtype} and {dst.dtype}"
            )
        if pre_scale is not None:
            needed = m * d
            if self.scratch is not None and self.scratch.numel() >= needed:
                scaled = self.scratch.view(-1)[:needed].view(m, d)
            else:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Hadamard128Transform pre-scale scratch is not initialized for CUDA graph capture"
                    )
                scaled = torch.empty((m, d), dtype=torch.float16, device=self.device)
            torch.mul(src, pre_scale, out=scaled)
            lhs = scaled.view(-1, EXL3_HADAMARD_BLOCK_SIZE)
        else:
            lhs = src.view(-1, EXL3_HADAMARD_BLOCK_SIZE)

        dst_blocks = dst.view(-1, EXL3_HADAMARD_BLOCK_SIZE)
        torch.addmm(dst_blocks, lhs, self.h128_fp16, beta=0.0, alpha=alpha, out=dst_blocks)
        if post_scale is not None:
            dst.mul_(post_scale)

    had_r_128 = __call__


def prepare_trellis_dense_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    mcg: torch.Tensor | None = None,
    mul1: torch.Tensor | None = None,
    codebook: str | None = None,
    params_dtype: torch.dtype = torch.float16,
) -> PreparedTrellis256DenseWeight:
    """Wrap one native EXL3 dense weight in ``PreparedTrellis256DenseWeight`` with strict pool scoping.

    Immutable metadata tensors (``dummy_scale``, ``global_scale``) are allocated in
    persistent storage and the mutable split-K ``workspace`` is moved into
    ``CoreStorage.retained_storage()`` when a strict transient scope is active.
    """
    from hyperflare_recipes.components.weights import retained_storage_context

    device = trellis.device
    dummy_scale = persistent_zeros((4,), dtype=torch.uint8, device=device)
    prepared = _b12x_trellis.prepare_weight(
        trellis,
        suh,
        svh,
        mcg=mcg,
        mul1=mul1,
        codebook=codebook,
        params_dtype=params_dtype,
        dummy_scale=dummy_scale,
    )
    if active_core_storage() is not None and device.type == "cuda":
        global_scale = persistent_copy(prepared.global_scale)
        with retained_storage_context():
            workspace = torch.empty_like(prepared.workspace)
            workspace.copy_(prepared.workspace)
        prepared = replace(prepared, global_scale=global_scale, workspace=workspace)
    for tensor in (
        prepared.trellis,
        prepared.suh,
        prepared.svh,
        prepared.scale,
        prepared.global_scale,
        prepared.mcg,
        prepared.mul1,
    ):
        if tensor is not None:
            record_numeric_tensor(tensor)
    return prepared


def trellis_c_tmp_elements(
    max_rows: int,
    out_features: int,
    *,
    sms: int = 256,
) -> int:
    """Return the float32 element count covering every legal b12x trellis_linear block-row tile."""
    return max(
        packed_gemm_scratch_elements(
            size_n=int(out_features),
            route_slots=((int(max_rows) + br - 1) // br) * br,
            moe_block_size=br,
            sms=int(sms),
        )
        for br in _SUPPORTED_BLOCK_ROWS
    )


def _device_sm_count(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 256


def reserve_shared_c_tmp(session, device: torch.device, elements: int) -> torch.Tensor:
    """Pre-allocate one exact-sized shared FP32 split-K buffer for a session and device."""
    ordinal = 0 if device.index is None else int(device.index)
    target = max(int(elements), 1)
    if session is None:
        return torch.empty(target, dtype=torch.float32, device=device)
    by_device = _SESSION_C_TMPS.get(session)
    if by_device is None:
        by_device = {}
        _SESSION_C_TMPS[session] = by_device
    buf = by_device.get(ordinal)
    if buf is None or buf.numel() < target:
        buf = torch.empty(target, dtype=torch.float32, device=device)
        by_device[ordinal] = buf
    return buf


def _shared_c_tmp(session, device: torch.device, min_elements: int) -> torch.Tensor:
    """Share one contiguous FP32 split-K accumulation buffer across all trellis plans in a session."""
    ordinal = 0 if device.index is None else int(device.index)
    needed = int(min_elements)
    if session is not None:
        by_device = _SESSION_C_TMPS.get(session)
        if by_device is not None:
            buf = by_device.get(ordinal)
            if buf is not None and buf.numel() >= needed:
                return buf
    # 8,388,608 float32 elements (32 MiB) avoids reallocation when callers do not pre-reserve.
    return reserve_shared_c_tmp(session, device, max(needed, 8 * 1024 * 1024))


def release_shared_hadamard_scratch(session, device: torch.device) -> None:
    """Unbind tuning-only FP16 pre-scale scratch from the session's shared Hadamard128Transform."""
    if session is None:
        return
    by_device = _SESSION_HADAMARD.get(session)
    if by_device is None:
        return
    ordinal = 0 if device.index is None else int(device.index)
    transform = by_device.get(ordinal)
    if transform is not None:
        transform.bind_scratch(None)


def _shared_hadamard(session, device: torch.device) -> Hadamard128Transform:
    """Share one persistent Hadamard128Transform per device within a preparation session."""
    ordinal = 0 if device.index is None else int(device.index)
    if session is None:
        return Hadamard128Transform(device)
    by_device = _SESSION_HADAMARD.get(session)
    if by_device is None:
        by_device = {}
        _SESSION_HADAMARD[session] = by_device
    transform = by_device.get(ordinal)
    if transform is None:
        transform = Hadamard128Transform(device)
        by_device[ordinal] = transform
    return transform


@dataclass(frozen=True)
class TrellisStaging:
    """Shared caller-owned FP16 staging buffers and FP32 ``c_tmp`` for bound EXL3 projections."""

    c_tmp: torch.Tensor
    input_f16: torch.Tensor
    rotated_f16: torch.Tensor
    gemm_output: torch.Tensor
    output_f16: torch.Tensor
    hadamard_tmp: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_in_elements: int,
        max_out_elements: int,
        device: torch.device,
        *,
        max_rows: int = 4096,
        max_out_features: int = 202112,
        c_tmp_elements: int | None = None,
        buffers=None,
    ) -> TrellisStaging:
        if c_tmp_elements is not None:
            c_tmp_elems = max(int(c_tmp_elements), 1)
        else:
            sms = _device_sm_count(device)
            aligned_out = ((int(max_out_features) + 511) // 512) * 512
            c_tmp_elems = max(
                trellis_c_tmp_elements(max_rows, max_out_features, sms=sms),
                trellis_c_tmp_elements(max_rows, aligned_out, sms=sms),
            )

        def alloc(shape, dtype):
            if buffers is None:
                return torch.empty(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        return cls(
            c_tmp=alloc((c_tmp_elems,), torch.float32),
            input_f16=alloc((max_in_elements,), torch.float16),
            rotated_f16=alloc((max_in_elements,), torch.float16),
            gemm_output=alloc((max_out_elements,), torch.float16),
            output_f16=alloc((max_out_elements,), torch.float16),
            hadamard_tmp=alloc((max_in_elements,), torch.float16),
        )

    def views(self, rows: int, in_features: int, out_features: int) -> dict[str, torch.Tensor]:
        in_elems = rows * in_features
        out_elems = rows * out_features
        if self.input_f16.numel() < in_elems or self.rotated_f16.numel() < in_elems:
            raise ValueError("TrellisStaging input buffers are too small for projection shape")
        if self.gemm_output.numel() < out_elems or self.output_f16.numel() < out_elems:
            raise ValueError("TrellisStaging output buffers are too small for projection shape")
        return {
            "input_f16": self.input_f16.view(-1)[:in_elems].view(rows, in_features),
            "rotated_f16": self.rotated_f16.view(-1)[:in_elems].view(rows, in_features),
            "gemm_output": self.gemm_output.view(-1)[:out_elems].view(rows, out_features),
            "output_f16": self.output_f16.view(-1)[:out_elems].view(rows, out_features),
        }

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.c_tmp,
            self.input_f16,
            self.rotated_f16,
            self.gemm_output,
            self.output_f16,
            self.hadamard_tmp,
        )


@triton.jit(do_not_specialize=["in_features", "num_blocks"])
def _had128_pre_scale_kernel(
    Src,
    Suh,
    Dst,
    in_features,
    num_blocks,
):
    """Fused BF16/FP16 -> * suh -> 128-point Sylvester FWHT -> FP16 in one register warp."""
    bid = tl.program_id(0)
    row = bid // num_blocks
    blk = bid % num_blocks
    dim = tl.arange(0, 128)
    col = blk * 128 + dim
    off = row * in_features + col
    val = tl.load(Src + off).to(tl.float32) * tl.load(Suh + col).to(tl.float32)
    for bit in tl.static_range(7):
        other = tl.gather(val, dim ^ (1 << bit), axis=0)
        val = tl.where((dim & (1 << bit)) == 0, val + other, other - val)
    tl.store(Dst + off, (val * 0.08838834764831845).to(tl.float16))


@triton.jit(do_not_specialize=["out_features", "num_blocks"])
def _had128_post_scale_kernel(
    Src,
    Svh,
    Dst,
    out_features,
    num_blocks,
):
    """Fused FP16 -> 128-point Sylvester FWHT -> * svh -> BF16/FP16 in one register warp."""
    bid = tl.program_id(0)
    row = bid // num_blocks
    blk = bid % num_blocks
    dim = tl.arange(0, 128)
    col = blk * 128 + dim
    off = row * out_features + col
    val = tl.load(Src + off).to(tl.float32)
    for bit in tl.static_range(7):
        other = tl.gather(val, dim ^ (1 << bit), axis=0)
        val = tl.where((dim & (1 << bit)) == 0, val + other, other - val)
    res = val * 0.08838834764831845 * tl.load(Svh + col).to(tl.float32)
    tl.store(Dst + off, res.to(Dst.dtype.element_ty))


_WARMED_HAD128: set[tuple[int, torch.dtype]] = set()


def _warmup_had128_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compile the shape-polymorphic fused H128 Triton kernels before no-compile tuning."""
    if device.type != "cuda":
        return
    key = (0 if device.index is None else int(device.index), dtype)
    if key in _WARMED_HAD128:
        return
    src = torch.empty((1, EXL3_HADAMARD_BLOCK_SIZE), dtype=dtype, device=device)
    vec = torch.ones((EXL3_HADAMARD_BLOCK_SIZE,), dtype=torch.float16, device=device)
    mid = torch.empty((1, EXL3_HADAMARD_BLOCK_SIZE), dtype=torch.float16, device=device)
    dst = torch.empty((1, EXL3_HADAMARD_BLOCK_SIZE), dtype=dtype, device=device)
    had128_pre_scale(src, vec, mid)
    had128_post_scale(mid, vec, dst)
    _WARMED_HAD128.add(key)


def had128_pre_scale(src: torch.Tensor, suh: torch.Tensor, dst: torch.Tensor) -> None:
    """Apply ``dst = H128(src * suh)`` in one fused Triton launch (BF16/FP16 -> FP16)."""
    rows, in_features = int(src.shape[0]), int(src.shape[1])
    num_blocks = in_features // EXL3_HADAMARD_BLOCK_SIZE
    _had128_pre_scale_kernel[(rows * num_blocks,)](
        src,
        suh,
        dst,
        in_features,
        num_blocks,
        num_warps=1,
    )


def had128_post_scale(src: torch.Tensor, svh: torch.Tensor, dst: torch.Tensor) -> None:
    """Apply ``dst = H128(src) * svh`` in one fused Triton launch (FP16 -> BF16/FP16)."""
    rows, out_features = int(src.shape[0]), int(src.shape[1])
    num_blocks = out_features // EXL3_HADAMARD_BLOCK_SIZE
    _had128_post_scale_kernel[(rows * num_blocks,)](
        src,
        svh,
        dst,
        out_features,
        num_blocks,
        num_warps=1,
    )


def _run_trellis_gemm_only(
    rotated_f16: torch.Tensor,
    gemm_output: torch.Tensor,
    state,
) -> None:
    """Execute one prepared b12x W4A16 Trellis GEMM from pre-rotated FP16 input to raw FP16 output."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.trellis_codebooks import codebook_requires_lut

    weight = state.weight
    launch = state.launch
    m = int(rotated_f16.shape[0])
    size_n = int(weight.out_features)
    moe_block_size = int(launch.kernel.moe_block_size)
    route_blocks = (m + moe_block_size - 1) // moe_block_size
    tile_n = int(launch.kernel.tile_n)
    n_tiles = size_n // tile_n
    grid_x = min(int(state.grid_cap), max(route_blocks * n_tiles, 1))
    trellis_u32 = weight.trellis.reshape(-1).view(torch.int32)
    dummy_i32 = weight.workspace[:1]
    cutlass_dtype = cutlass.Float16
    lut = (
        state.execution_lut
        if codebook_requires_lut(str(weight.trellis_codebook).lower())
        else dummy_i32
    )
    launch.kernel.compiled(
        make_ptr(cutlass_dtype, rotated_f16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass_dtype, rotated_f16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        trellis_u32,
        make_ptr(cutlass_dtype, gemm_output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        weight.scale.view(torch.uint8).view(torch.int32).view(-1),
        weight.global_scale,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        weight.global_scale,
        launch.c_tmp,
        weight.workspace,
        lut,
        m,
        grid_x,
        current_cuda_stream(),
    )


def _trellis_mul1_view_i16(weight) -> tuple[int, torch.Tensor] | None:
    """Return ``(tile_i16, trellis_3d_i16_view)`` for contiguous EXL3 MUL1 weights (1D int32 or 3D int16/uint16)."""
    if str(weight.trellis_codebook).lower() != "mul1":
        return None
    k = int(weight.in_features)
    n = int(weight.out_features)
    if k <= 0 or n <= 0 or (k & 15) != 0 or (n & 127) != 0:
        return None
    t = weight.trellis
    if t.dtype not in (torch.int16, torch.uint16, torch.int32) or not t.is_contiguous():
        return None
    tiles = (k // 16) * (n // 16)
    nbytes = t.numel() * t.element_size()
    if (nbytes & 1) != 0:
        return None
    total_i16 = nbytes // 2
    if total_i16 % tiles != 0:
        return None
    tile_i16 = total_i16 // tiles
    if (tile_i16 & 7) != 0 or (tile_i16 // 8) not in (6, 7, 8, 10, 12):
        return None
    if t.ndim == 3 and tuple(t.shape) == (k // 16, n // 16, tile_i16) and t.dtype in (torch.int16, torch.uint16):
        return tile_i16, t
    if t.ndim == 1:
        return tile_i16, t.view(torch.int16).view(k // 16, n // 16, tile_i16)
    return None


def _match_sm121_k6_quad_gemv(weight, m: int, output: torch.Tensor) -> bool:
    if m != 1 or output.dtype != torch.bfloat16:
        return False
    parsed = _trellis_mul1_view_i16(weight)
    if parsed is None or parsed[0] != 96:
        return False
    dev = output.device
    # On SM120 (82+ SMs), autotuned b12x reaches ~800 GB/s (89% roof) on lm_head; keep k6_quad for SM121.
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev) == (12, 1)


def _narrow_batched_tc_params(
    weight, m: int, output: torch.Tensor, c_tmp: torch.Tensor | None
) -> tuple[int, int, torch.Tensor] | None:
    """Return ``(half_bits, split_k, trellis_3d)`` for narrow EXL3 projections (e.g. GQA k_proj/v_proj) using split-K Tensor-Core decode."""
    if not (1 <= m <= 32) or output.dtype != torch.bfloat16:
        return None
    parsed = _trellis_mul1_view_i16(weight)
    if parsed is None:
        return None
    tile_i16, trellis_3d = parsed
    k = int(weight.in_features)
    n = int(weight.out_features)
    if n > 512 or k < 1024:
        return None
    half_bits = tile_i16 // 8
    dev = output.device
    # On SM120 (82+ SMs), N <= 512 underfills b12x; split-K TC saturates SMs (+1.43x-1.67x).
    # On SM121 (48 SMs, GB10), autotuned b12x + fused epilogue avoids 1.4-2.2% E2E concurrency regression.
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (12, 0):
        return None
    if c_tmp is None or c_tmp.dtype != torch.float32 or not c_tmp.is_contiguous():
        return None
    n_tiles = n // 128
    sms = _device_sm_count(dev)
    target_sk = max(1, (sms + n_tiles - 1) // n_tiles)
    max_sk = min(k // 16, 52, int(c_tmp.numel()) // (m * n))
    split_k = min(target_sk, max_sk)
    if split_k < 2:
        return None
    return half_bits, split_k, trellis_3d


def _match_sm121_wide_gemv(weight, m: int, output: torch.Tensor) -> tuple[int, torch.Tensor] | None:
    """Return ``(half_bits, trellis_3d)`` for SM121 M=1 wide EXL3 MUL1 GEMV+Had128 (beats b12x on q_proj/gate_proj)."""
    if m != 1 or output.dtype != torch.bfloat16:
        return None
    parsed = _trellis_mul1_view_i16(weight)
    if parsed is None:
        return None
    tile_i16, trellis_3d = parsed
    k = int(weight.in_features)
    n = int(weight.out_features)
    if n < 2048 or n > 16384 or k < 4096 or k > 8192:
        return None
    dev = output.device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (12, 1):
        return None
    return tile_i16 // 8, trellis_3d


def _run_from_rotated_state(
    rotated_f16: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    state,
) -> torch.Tensor:
    """Execute one prepared EXL3 dense linear from pre-rotated FP16 input using arch-aware dispatch."""
    weight = state.weight
    m = int(rotated_f16.shape[0])
    narrow = _narrow_batched_tc_params(weight, m, output, state.launch.c_tmp)
    if narrow is not None:
        from hyperflare_recipes.components.muse_glimmer_kernels import (
            fused_exl3_trellis_batched_tc,
        )

        half_bits, split_k, trellis_3d = narrow
        fused_exl3_trellis_batched_tc(
            rotated_f16,
            trellis_3d,
            weight.svh,
            output,
            half_bits=half_bits,
            split_k=split_k,
            c_tmp=state.launch.c_tmp,
        )
        return output
    if _match_sm121_k6_quad_gemv(weight, m, output):
        from hyperflare_recipes.components.muse_glimmer_kernels import (
            fused_exl3_trellis_gemv_k6_lmhead_quad_argmax,
        )

        _, k6_trellis = _trellis_mul1_view_i16(weight)
        fused_exl3_trellis_gemv_k6_lmhead_quad_argmax(
            rotated_f16, k6_trellis, weight.svh, out_bf16=output
        )
        return output
    wide = _match_sm121_wide_gemv(weight, m, output)
    if wide is not None:
        from hyperflare_recipes.components.muse_glimmer_kernels import (
            fused_exl3_trellis_gemv_had128,
        )

        wide_hb, trellis_3d = wide
        fused_exl3_trellis_gemv_had128(
            rotated_f16, trellis_3d, weight.svh, output, half_bits=wide_hb
        )
        return output
    _run_trellis_gemm_only(rotated_f16, gemm_output, state)
    had128_post_scale(gemm_output, weight.svh, output)
    return output


def _run_fused_trellis_state(
    source: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    rotated_f16: torch.Tensor,
    state,
) -> torch.Tensor:
    """Execute one prepared EXL3 dense linear, dispatching narrow K/V (SM120) and M=1 GEMVs (SM121)."""
    had128_pre_scale(source, state.weight.suh, rotated_f16)
    return _run_from_rotated_state(rotated_f16, output, gemm_output, state)


def _sm120_wave_filling_override(
    query, device: torch.device, sms: int
) -> dict[str, object] | None:
    """Pick a wave-filling tile on SM120 when autotune is disabled so narrow projections saturate SMs."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability(device) != (12, 0):
        return None
    rows = int(query.max_rows)
    in_features = int(query.in_features)
    out_features = int(query.out_features)
    if rows <= 64:
        block_rows = next((br for br in _SUPPORTED_BLOCK_ROWS if rows <= br), 64)
        # Prefer narrow tile_n=64 when tile_n=256 underfills the SM count (e.g. N=256/4096/6656 on 82-SM SM120).
        if out_features // 256 < sms and out_features % 64 == 0 and in_features % 128 == 0:
            return {"backend": "cutedsl", "block_rows": block_rows, "tile_k": 128, "tile_n": 64}
        if out_features % 128 == 0 and in_features % 64 == 0 and out_features // 256 < sms:
            return {"backend": "cutedsl", "block_rows": block_rows, "tile_k": 64, "tile_n": 128}
    return None


@torch.library.custom_op(
    "flare::trellis_linear_bf16",
    mutates_args=("output", "gemm_output", "input_f16", "rotated_f16", "output_f16"),
)
def _trellis_linear_bf16(
    source: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    input_f16: torch.Tensor,
    rotated_f16: torch.Tensor,
    output_f16: torch.Tensor,
    handle: int,
) -> None:
    del input_f16, output_f16
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    _run_fused_trellis_state(source, output, gemm_output, rotated_f16, state)


@_trellis_linear_bf16.register_fake
def _fake_trellis_linear_bf16(
    source, output, gemm_output, input_f16, rotated_f16, output_f16, handle
):
    pass


@torch.library.custom_op(
    "flare::trellis_linear_fp16",
    mutates_args=("output", "gemm_output", "rotated_f16"),
)
def _trellis_linear_fp16(
    source: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    rotated_f16: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    _run_fused_trellis_state(source, output, gemm_output, rotated_f16, state)


@_trellis_linear_fp16.register_fake
def _fake_trellis_linear_fp16(source, output, gemm_output, rotated_f16, handle):
    pass


@torch.library.custom_op(
    "flare::trellis_gemm_raw",
    mutates_args=("gemm_output", "rotated_f16"),
)
def _trellis_gemm_raw(
    source: torch.Tensor,
    gemm_output: torch.Tensor,
    rotated_f16: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    had128_pre_scale(source, state.weight.suh, rotated_f16)
    _run_trellis_gemm_only(rotated_f16, gemm_output, state)


@_trellis_gemm_raw.register_fake
def _fake_trellis_gemm_raw(source, gemm_output, rotated_f16, handle):
    pass


@torch.library.custom_op(
    "flare::trellis_gemm_from_rotated_raw",
    mutates_args=("gemm_output",),
)
def _trellis_gemm_from_rotated_raw(
    rotated_f16: torch.Tensor,
    gemm_output: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", rotated_f16.device)
    _run_trellis_gemm_only(rotated_f16, gemm_output, state)


@_trellis_gemm_from_rotated_raw.register_fake
def _fake_trellis_gemm_from_rotated_raw(rotated_f16, gemm_output, handle):
    pass


@torch.library.custom_op(
    "flare::trellis_gemm_from_rotated_bf16",
    mutates_args=("output", "gemm_output"),
)
def _trellis_gemm_from_rotated_bf16(
    rotated_f16: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", rotated_f16.device)
    _run_from_rotated_state(rotated_f16, output, gemm_output, state)


@_trellis_gemm_from_rotated_bf16.register_fake
def _fake_trellis_gemm_from_rotated_bf16(rotated_f16, output, gemm_output, handle):
    pass


class PreparedTrellisProjection:
    """Prepared native EXL3 dense linear projection backed by ``b12x.gemm.trellis_linear``."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: PreparedTrellis256DenseWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace=None,
        staging: TrellisStaging | None = None,
        plan_override=None,
    ) -> None:
        del workspace
        if not isinstance(weight, PreparedTrellis256DenseWeight):
            raise TypeError(
                f"{name}: PreparedTrellisProjection requires PreparedTrellis256DenseWeight"
            )
        if weight.params_dtype != torch.float16:
            raise ValueError(
                f"{name}: PreparedTrellisProjection requires FP16 compute weights (params_dtype=torch.float16)"
            )
        if (
            source.ndim != 2
            or source.dtype not in (torch.bfloat16, torch.float16)
            or source.shape[1] != weight.in_features
            or output.shape != (source.shape[0], weight.out_features)
            or output.dtype != source.dtype
            or output.device != source.device
            or not source.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"{name}: EXL3 dense projection requires contiguous matching BF16/FP16 "
                f"[{source.shape[0]}, {weight.in_features}] -> [{source.shape[0]}, {weight.out_features}] tensors"
            )
        self.weight = weight
        self.output: torch.Tensor | None = output
        self.output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self.rows = int(source.shape[0])
        self.in_features = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.dtype = source.dtype
        self.device = source.device
        self.staging = staging
        self._bound_views: dict[str, torch.Tensor] | None = None
        _warmup_had128_kernels(source.device, source.dtype)

        sms = _device_sm_count(source.device)
        needed_c_tmp = trellis_c_tmp_elements(self.rows, self.out_features, sms=sms)
        if staging is not None:
            if staging.c_tmp.numel() < needed_c_tmp:
                raise ValueError(f"{name}: TrellisStaging.c_tmp is too small for launch")
            self.c_tmp = staging.c_tmp
            self.hadamard = Hadamard128Transform(source.device, scratch=staging.hadamard_tmp)
            self._bound_views = staging.views(self.rows, self.in_features, self.out_features)
        else:
            self.c_tmp = _shared_c_tmp(session, source.device, needed_c_tmp)
            self.hadamard = _shared_hadamard(session, source.device)
            if self.hadamard.scratch is None or self.hadamard.scratch.numel() < self.rows * self.in_features:
                self.hadamard.bind_scratch(
                    torch.empty((self.rows * self.in_features,), dtype=torch.float16, device=source.device)
                )

            def _bind_local_staging() -> None:
                if self.output is not None and self._bound_views is None:
                    from hyperflare_recipes.components.weights import retained_storage_context

                    with retained_storage_context():
                        self._bound_views = self._allocate_views(self.device)

            register_finalizer(session, _bind_local_staging)

        is_bf16 = source.dtype == torch.bfloat16
        query = _b12x_trellis.query_from_weight(
            weight,
            max_rows=self.rows,
            input_dtype=source.dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=self.hadamard,
            gemm_output_provided=True,
            input_f16_provided=is_bf16,
            rotated_f16_provided=True,
            rotated_compute_provided=False,
            gemm_output_f16_provided=False,
            output_f16_provided=is_bf16,
        )
        override = None
        if plan_override is not None:
            from collections.abc import Mapping as _Mapping

            if not isinstance(plan_override, _Mapping):
                raise TypeError("a trellis projection plan override must be a mapping")
            override = _b12x_trellis._tuning.TUNING.decode_config(dict(plan_override))
        elif getattr(session, "autotune_effort", "default") == "off":
            sm120_default = _sm120_wave_filling_override(query, source.device, sms)
            if sm120_default is not None:
                override = _b12x_trellis._tuning.TUNING.decode_config(sm120_default)
        self.plan: Plan = _b12x_trellis.plan(
            query,
            weight=weight,
            override=override,
            c_tmp=self.c_tmp,
            hadamard_128=self.hadamard,
        )

        def _prepare_call(state):
            def _run():
                views = self._bound_views or self._allocate_views(source.device)
                dest = self.output
                if dest is None:
                    dest = torch.empty((self.rows, self.out_features), dtype=self.dtype, device=source.device)
                return state.run(source, output=dest, **views)

            return PreparedCall(run=_run, owners=(weight, self.c_tmp))

        def _benchmark_call(state):
            def _make_inputs():
                x = torch.randn((self.rows, self.in_features), dtype=self.dtype, device=source.device)
                seed = x.clone()
                out = torch.empty((self.rows, self.out_features), dtype=self.dtype, device=source.device)
                views = self._allocate_views(source.device)
                return x, seed, out, views

            x, seed, out, views = benchmark_resource(session, ("trellis_linear", name), _make_inputs)
            return PreparedCall(
                run=lambda: state.run(x, output=out, **views),
                output=out,
                produce=lambda: x.copy_(seed),
                owners=(weight, self.c_tmp, x, seed, out, *views.values()),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )

    def _allocate_views(self, device: torch.device) -> dict[str, torch.Tensor]:
        views = {
            "gemm_output": torch.empty((self.rows, self.out_features), dtype=torch.float16, device=device),
            "rotated_f16": torch.empty((self.rows, self.in_features), dtype=torch.float16, device=device),
        }
        if self.dtype == torch.bfloat16:
            views["input_f16"] = torch.empty((self.rows, self.in_features), dtype=torch.float16, device=device)
            views["output_f16"] = torch.empty((self.rows, self.out_features), dtype=torch.float16, device=device)
        return views

    def functional(self, *, session, release_weight: bool = False) -> PreparedTrellisProjection:
        """Allocate projection outputs and FP16 staging inside each traced forward."""
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self._bound_views = None
        if release_weight:
            register_finalizer(session, lambda: setattr(self, "weight", None))
        return self

    def allocate(self, device: torch.device) -> torch.Tensor:
        shape, stride, dtype = self.output_layout
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)

    def run_into(self, source: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        views = self._bound_views
        if views is None:
            views = self._allocate_views(source.device)
        if self.dtype == torch.bfloat16:
            _trellis_linear_bf16(
                source,
                output,
                views["gemm_output"],
                views["input_f16"],
                views["rotated_f16"],
                views["output_f16"],
                self.plan.handle,
            )
        else:
            _trellis_linear_fp16(
                source,
                output,
                views["gemm_output"],
                views["rotated_f16"],
                self.plan.handle,
            )
        return output

    def __call__(
        self, source: torch.Tensor, output: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.output is None:
            shape, stride, dtype = self.output_layout
            if output is None:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            elif (
                tuple(output.shape) != shape
                or output.stride() != stride
                or output.dtype != dtype
                or output.device != source.device
            ):
                raise ValueError(
                    "trellis projection output must preserve prepared shape, strides, dtype, and device"
                )
            return self.run_into(source, output)
        if output is not None and output is not self.output:
            raise ValueError("bound trellis projection output cannot be overridden")
        return self.run_into(source, self.output)

    def run_raw(self, source: torch.Tensor) -> torch.Tensor:
        """Run pre-Had128 + b12x Trellis GEMM returning raw FP16 [M, N] (skipping post-Had128)."""
        gemm_output = torch.empty((self.rows, self.out_features), dtype=torch.float16, device=source.device)
        rotated_f16 = torch.empty((self.rows, self.in_features), dtype=torch.float16, device=source.device)
        _trellis_gemm_raw(source, gemm_output, rotated_f16, self.plan.handle)
        return gemm_output

    def run_from_rotated_raw(self, rotated_f16: torch.Tensor) -> torch.Tensor:
        """Run b12x Trellis GEMM directly on pre-rotated FP16 input, returning raw FP16 [M, N]."""
        gemm_output = torch.empty((self.rows, self.out_features), dtype=torch.float16, device=rotated_f16.device)
        _trellis_gemm_from_rotated_raw(rotated_f16, gemm_output, self.plan.handle)
        return gemm_output

    def run_from_rotated(self, rotated_f16: torch.Tensor) -> torch.Tensor:
        """Run b12x Trellis GEMM + post-Had128 directly from pre-rotated FP16 input to BF16 [M, N]."""
        gemm_output = torch.empty((self.rows, self.out_features), dtype=torch.float16, device=rotated_f16.device)
        output = torch.empty((self.rows, self.out_features), dtype=self.dtype, device=rotated_f16.device)
        _trellis_gemm_from_rotated_bf16(rotated_f16, output, gemm_output, self.plan.handle)
        return output


class WidenedTrellisProjection:
    """Project BF16 rows through a native EXL3 weight and widen the result to FP32."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: PreparedTrellis256DenseWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace=None,
        staging: TrellisStaging | None = None,
        rounded: torch.Tensor | None = None,
        plan_override=None,
    ) -> None:
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened trellis projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened trellis projection requires BF16 kernel output storage")
        self.output: torch.Tensor | None = output
        self.dtype = output.dtype
        self.projection = PreparedTrellisProjection(
            source,
            weight,
            rounded,
            session=session,
            name=name,
            workspace=workspace,
            staging=staging,
            plan_override=plan_override,
        )

    def functional(self, *, session) -> WidenedTrellisProjection:
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        projected = self.projection(source)
        return projected.float() if self.output is None else self.output.copy_(projected)
