# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-side causal sliding-window physical slot builder for dual-bank sparse MLA."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ignition.preparation.triton import warmup_triton


DEFAULT_SWA_WINDOW: int = 128

# Key order matches ignition.preparation.triton._launch_options so warmup and runtime share one cache key.
_BASE_LAUNCH_OPTIONS: dict[str, int] = {
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 3,
}


@triton.jit(
    do_not_specialize=(
        "pt_stride_row",
        "max_requests",
        "max_pages",
        "page_size",
        "window_size",
        "ring_capacity",
        "out_width",
    )
)
def _swa_slot_builder_kernel(
    positions_ptr,
    requests_ptr,
    page_tables_ptr,
    out_indices_ptr,
    out_lengths_ptr,
    pos_stride,
    req_stride,
    pt_stride_row,
    out_stride_row,
    out_len_stride,
    max_requests,
    max_pages,
    page_size,
    window_size,
    ring_capacity,
    out_width,
    BLOCK_W: tl.constexpr,
):
    """Build causal sliding-window physical KV slot indices and lengths, one CTA per token."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_W)
    out_mask = k < out_width
    out_row_ptr = out_indices_ptr + row * out_stride_row
    len_ptr = out_lengths_ptr + row * out_len_stride

    pos = tl.load(positions_ptr + row * pos_stride).to(tl.int64)
    req = tl.load(requests_ptr + row * req_stride).to(tl.int64)
    active = (pos >= 0) & (req >= 0) & (req < max_requests)

    if not active:
        tl.store(out_row_ptr + k, tl.full((BLOCK_W,), -1, dtype=tl.int32), mask=out_mask)
        tl.store(len_ptr, tl.zeros((), dtype=tl.int32))
        return

    start = tl.maximum(pos - window_size + 1, 0)
    count = (pos - start + 1).to(tl.int32)

    valid_k = k < count
    p = start + k.to(tl.int64)
    if ring_capacity > 0:
        mapped_p = p % ring_capacity
    else:
        mapped_p = p

    page_idx = mapped_p // page_size
    page_off = mapped_p % page_size
    in_table = valid_k & (page_idx >= 0) & (page_idx < max_pages)
    safe_page_idx = tl.where(in_table, page_idx, 0)
    page_id = tl.load(
        page_tables_ptr + req * pt_stride_row + safe_page_idx,
        mask=in_table,
        other=-1,
    ).to(tl.int64)
    slot_valid = in_table & (page_id >= 0)
    physical_slot = tl.where(slot_valid, page_id * page_size + page_off, -1).to(tl.int32)

    tl.store(out_row_ptr + k, physical_slot, mask=out_mask)
    tl.store(len_ptr, count)


def _block_width(out_width: int) -> int:
    return max(16, int(triton.next_power_of_2(out_width)))


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SWA slot builder {name} must be a positive int, got {value!r}")
    return value


def _validate_ring_capacity(ring_capacity: int, window_size: int) -> int:
    if isinstance(ring_capacity, bool) or not isinstance(ring_capacity, int) or ring_capacity < 0:
        raise ValueError(f"SWA slot builder ring_capacity must be a non-negative int, got {ring_capacity!r}")
    if ring_capacity > 0 and ring_capacity < window_size:
        raise ValueError(
            f"SWA slot builder ring_capacity ({ring_capacity}) must be 0 or >= window_size ({window_size})"
        )
    return ring_capacity


def _is_fake_or_tracing(*tensors: torch.Tensor) -> bool:
    return (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or detect_fake_mode() is not None
        or any(isinstance(t, FakeTensor) or getattr(t, "is_meta", False) for t in tensors)
    )


def _cuda_is_available() -> bool:
    return torch.cuda.is_available()


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index: int | None) -> bool:
    if not _cuda_is_available():
        return False
    count = torch.cuda.device_count()
    if device_index is None:
        return count > 0
    return 0 <= device_index < count


def _launch_device_context(device: torch.device, *tensors: torch.Tensor):
    from torch._subclasses.fake_tensor import is_fake

    if device.type != "cuda" or not _has_cuda_device(device.index):
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    unwrapped = tuple(_unwrap_functional(t) for t in tensors if isinstance(t, torch.Tensor))
    if (
        get_proxy_mode() is not None
        or detect_fake_mode(unwrapped) is not None
        or any(is_fake(t) or getattr(t, "is_meta", False) for t in unwrapped)
    ):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _unwrap_functional(tensor: torch.Tensor) -> torch.Tensor:
    while torch._is_functional_tensor(tensor):
        torch._sync(tensor)
        tensor = torch._from_functional_tensor(tensor)
    elem = getattr(tensor, "elem", None)
    while isinstance(elem, torch.Tensor):
        tensor = elem
        elem = getattr(tensor, "elem", None)
    return tensor


def _validate_swa_operands(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    *,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> tuple[int | torch.SymInt, int]:
    _validate_positive_int("page_size", page_size)
    _validate_positive_int("window_size", window_size)
    _validate_ring_capacity(ring_capacity, window_size)

    if positions.ndim != 1 or positions.dtype not in (torch.int64, torch.int32) or not positions.is_contiguous():
        raise ValueError(
            f"SWA slot builder positions must be contiguous 1D int64 or int32, "
            f"got {tuple(positions.shape)} {positions.dtype}"
        )
    tokens = positions.shape[0]
    if (
        requests.shape != (tokens,)
        or requests.dtype not in (torch.int32, torch.int64)
        or not requests.is_contiguous()
    ):
        raise ValueError(
            f"SWA slot builder requests must be contiguous 1D int32 or int64 [{tokens}], "
            f"got {tuple(requests.shape)} {requests.dtype}"
        )
    if (
        page_tables.ndim != 2
        or page_tables.shape[0] <= 0
        or page_tables.shape[1] <= 0
        or page_tables.dtype != torch.int32
        or page_tables.stride(1) != 1
    ):
        raise ValueError(
            "SWA slot builder page_tables must be 2D int32 [max_requests, max_pages] "
            f"with positive dimensions and unit inner stride, got {tuple(page_tables.shape)} {page_tables.dtype}"
        )
    if (
        extra_selected_indices.ndim != 2
        or extra_selected_indices.shape[0] != tokens
        or extra_selected_indices.shape[1] < window_size
        or extra_selected_indices.dtype != torch.int32
        or extra_selected_indices.stride(1) != 1
    ):
        raise ValueError(
            f"SWA slot builder extra_selected_indices must be int32 [{tokens}, >= {window_size}] "
            f"with unit inner stride, got {tuple(extra_selected_indices.shape)} {extra_selected_indices.dtype}"
        )
    if (
        not statically_known_true(tokens <= 1)
        and isinstance(extra_selected_indices.stride(0), int)
        and extra_selected_indices.stride(0) < extra_selected_indices.shape[1]
    ):
        raise ValueError(
            f"SWA slot builder extra_selected_indices row stride ({extra_selected_indices.stride(0)}) "
            f"must be >= width ({extra_selected_indices.shape[1]})"
        )
    if (
        extra_selected_lengths.shape != (tokens,)
        or extra_selected_lengths.dtype != torch.int32
        or not extra_selected_lengths.is_contiguous()
    ):
        raise ValueError(
            f"SWA slot builder extra_selected_lengths must be contiguous int32 [{tokens}], "
            f"got {tuple(extra_selected_lengths.shape)} {extra_selected_lengths.dtype}"
        )
    if not (
        positions.device
        == requests.device
        == page_tables.device
        == extra_selected_indices.device
        == extra_selected_lengths.device
    ):
        raise ValueError("SWA slot builder operands must reside on the same CUDA device")
    if positions.device.type != "cuda":
        raise ValueError(f"SWA slot builder requires CUDA tensors, got {positions.device}")
    return tokens, int(extra_selected_indices.shape[1])


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    tensor = _unwrap_functional(tensor)
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


def _spans_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    a0, a1 = _byte_span(left)
    b0, b1 = _byte_span(right)
    return a0 < b1 and b0 < a1


def _launch_swa_slot_builder(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    tokens = positions.shape[0]
    if statically_known_true(tokens == 0):
        return
    out_width = int(extra_selected_indices.shape[1])
    block_w = _block_width(out_width)
    with _launch_device_context(
        positions.device,
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
    ):
        _swa_slot_builder_kernel[(tokens,)](
            positions,
            requests,
            page_tables,
            extra_selected_indices,
            extra_selected_lengths,
            positions.stride(0),
            requests.stride(0),
            page_tables.stride(0),
            extra_selected_indices.stride(0),
            extra_selected_lengths.stride(0),
            int(page_tables.shape[0]),
            int(page_tables.shape[1]),
            page_size,
            window_size,
            ring_capacity,
            out_width,
            BLOCK_W=block_w,
            **_BASE_LAUNCH_OPTIONS,
        )


@torch.library.custom_op(
    "flare::build_swa_slots",
    mutates_args=("extra_selected_indices", "extra_selected_lengths"),
)
def _build_swa_slots_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    _launch_swa_slot_builder(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size,
        window_size,
        ring_capacity,
    )


@_build_swa_slots_op.register_fake
def _build_swa_slots_fake(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    _validate_swa_operands(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size=page_size,
        window_size=window_size,
        ring_capacity=ring_capacity,
    )


def build_swa_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    *,
    page_size: int,
    window_size: int = DEFAULT_SWA_WINDOW,
    ring_capacity: int = 0,
    max_window: int | None = None,
    extra_selected_indices: torch.Tensor | None = None,
    extra_selected_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build causal sliding-window physical KV slot indices and lengths on device.

    In paged mode (``ring_capacity == 0``), each logical position ``p`` in
    ``[max(0, pos - window_size + 1), pos]`` maps to
    ``page_tables[req, p // page_size] * page_size + (p % page_size)``.
    In ring mode (``ring_capacity > 0``), ``p`` is reduced modulo ``ring_capacity``
    before the page-table lookup. Unused trailing entries and all entries for
    inactive rows (``pos < 0``) are written as ``-1`` with length ``0``.
    """
    _validate_positive_int("page_size", page_size)
    _validate_positive_int("window_size", window_size)
    _validate_ring_capacity(ring_capacity, window_size)

    if positions.ndim != 1:
        raise ValueError(
            f"SWA slot builder positions must be contiguous 1D int64 or int32, got {tuple(positions.shape)}"
        )
    tokens = positions.shape[0]
    if max_window is not None:
        _validate_positive_int("max_window", max_window)
        if max_window < window_size:
            raise ValueError(
                f"SWA slot builder max_window ({max_window}) must be >= window_size ({window_size})"
            )

    if extra_selected_indices is None:
        width = _block_width(window_size) if max_window is None else max_window
        extra_selected_indices = torch.empty((tokens, width), dtype=torch.int32, device=positions.device)
    elif max_window is not None and extra_selected_indices.shape[1] != max_window:
        raise ValueError(
            f"SWA slot builder extra_selected_indices width ({extra_selected_indices.shape[1]}) "
            f"does not match max_window ({max_window})"
        )

    if extra_selected_lengths is None:
        extra_selected_lengths = torch.empty((tokens,), dtype=torch.int32, device=positions.device)

    _validate_swa_operands(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size=page_size,
        window_size=window_size,
        ring_capacity=ring_capacity,
    )

    if not _is_fake_or_tracing(
        positions, requests, page_tables, extra_selected_indices, extra_selected_lengths
    ):
        inputs = (positions, requests, page_tables)
        if _spans_overlap(extra_selected_indices, extra_selected_lengths):
            raise ValueError("SWA slot builder outputs extra_selected_indices and extra_selected_lengths must not overlap")
        for output_name, output in (
            ("extra_selected_indices", extra_selected_indices),
            ("extra_selected_lengths", extra_selected_lengths),
        ):
            if any(_spans_overlap(output, src) for src in inputs):
                raise ValueError(f"SWA slot builder output {output_name} must not overlap input tensors")

    _build_swa_slots_op(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size,
        window_size,
        ring_capacity,
    )
    return extra_selected_indices, extra_selected_lengths


class PreparedSwaSlotBuilder:
    """Prepared causal SWA physical slot builder with pre-warmed Triton specialization.

    Supports both paged (``ring_capacity == 0``) and ring-mapped (``ring_capacity > 0``)
    addressing, caller-owned buffers for static CUDA graph capture, and invocation-local
    allocations for ``torch.compile`` whole-forward compilation.
    """

    def __init__(
        self,
        *,
        page_size: int,
        window_size: int = DEFAULT_SWA_WINDOW,
        max_window: int | None = None,
        ring_capacity: int = 0,
        device: torch.device | str | None = None,
        positions_dtype: torch.dtype = torch.int64,
        requests_dtype: torch.dtype = torch.int32,
        extra_selected_indices: torch.Tensor | None = None,
        extra_selected_lengths: torch.Tensor | None = None,
        warmup: bool = True,
    ) -> None:
        self.page_size = _validate_positive_int("page_size", page_size)
        self.window_size = _validate_positive_int("window_size", window_size)
        self.ring_capacity = _validate_ring_capacity(ring_capacity, self.window_size)

        if positions_dtype not in (torch.int64, torch.int32):
            raise ValueError(f"PreparedSwaSlotBuilder positions_dtype must be int64 or int32, got {positions_dtype}")
        if requests_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"PreparedSwaSlotBuilder requests_dtype must be int32 or int64, got {requests_dtype}")
        self.positions_dtype = positions_dtype
        self.requests_dtype = requests_dtype

        if extra_selected_indices is not None:
            if (
                extra_selected_indices.ndim != 2
                or extra_selected_indices.dtype != torch.int32
                or extra_selected_indices.stride(1) != 1
                or extra_selected_indices.shape[1] < self.window_size
            ):
                raise ValueError(
                    f"PreparedSwaSlotBuilder extra_selected_indices must be int32 [tokens, >= {self.window_size}] "
                    f"with unit inner stride, got {tuple(extra_selected_indices.shape)} {extra_selected_indices.dtype}"
                )
            if max_window is not None and extra_selected_indices.shape[1] != max_window:
                raise ValueError(
                    f"PreparedSwaSlotBuilder max_window ({max_window}) does not match "
                    f"extra_selected_indices width ({extra_selected_indices.shape[1]})"
                )
            self.max_window = int(extra_selected_indices.shape[1])
        else:
            if max_window is None:
                self.max_window = _block_width(self.window_size)
            else:
                self.max_window = _validate_positive_int("max_window", max_window)
                if self.max_window < self.window_size:
                    raise ValueError(
                        f"PreparedSwaSlotBuilder max_window ({self.max_window}) must be >= window_size ({self.window_size})"
                    )

        if extra_selected_lengths is not None:
            if (
                extra_selected_lengths.ndim != 1
                or extra_selected_lengths.dtype != torch.int32
                or not extra_selected_lengths.is_contiguous()
            ):
                raise ValueError(
                    "PreparedSwaSlotBuilder extra_selected_lengths must be contiguous 1D int32"
                )
            if extra_selected_indices is not None and extra_selected_lengths.shape[0] != extra_selected_indices.shape[0]:
                raise ValueError(
                    "PreparedSwaSlotBuilder extra_selected_indices and extra_selected_lengths must share token capacity"
                )

        inferred_device = device
        for tensor in (extra_selected_indices, extra_selected_lengths):
            if tensor is not None:
                if inferred_device is None:
                    inferred_device = tensor.device
                elif torch.device(inferred_device) != tensor.device:
                    raise ValueError("PreparedSwaSlotBuilder output buffers must match the configured device")
        self.device = None if inferred_device is None else torch.device(inferred_device)
        if self.device is not None and self.device.type != "cuda":
            raise ValueError(f"PreparedSwaSlotBuilder requires a CUDA device, got {self.device}")

        self.extra_selected_indices = extra_selected_indices
        self.extra_selected_lengths = extra_selected_lengths

        if warmup and self.device is not None and not _is_fake_or_tracing():
            self._warmup()

    def _warmup(self) -> None:
        assert self.device is not None
        block_w = _block_width(self.max_window)
        positions = torch.empty((1,), dtype=self.positions_dtype, device=self.device)
        requests = torch.empty((1,), dtype=self.requests_dtype, device=self.device)
        page_tables = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        indices = torch.empty((1, self.max_window), dtype=torch.int32, device=self.device)
        lengths = torch.empty((1,), dtype=torch.int32, device=self.device)
        with _launch_device_context(self.device, positions, requests, page_tables, indices, lengths):
            warmup_triton(
                _swa_slot_builder_kernel,
                (
                    positions,
                    requests,
                    page_tables,
                    indices,
                    lengths,
                    positions.stride(0),
                    requests.stride(0),
                    page_tables.stride(0),
                    indices.stride(0),
                    lengths.stride(0),
                    1,
                    1,
                    self.page_size,
                    self.window_size,
                    self.ring_capacity,
                    self.max_window,
                ),
                (1,),
                BLOCK_W=block_w,
                **_BASE_LAUNCH_OPTIONS,
            )

    def functional(self) -> PreparedSwaSlotBuilder:
        """Release caller-owned output buffers so calls allocate invocation-local tensors."""
        self.extra_selected_indices = None
        self.extra_selected_lengths = None
        return self

    def __call__(
        self,
        positions: torch.Tensor,
        requests: torch.Tensor,
        page_tables: torch.Tensor,
        *,
        extra_selected_indices: torch.Tensor | None = None,
        extra_selected_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate and return ``(extra_selected_indices, extra_selected_lengths)``."""
        dst_indices = extra_selected_indices
        if dst_indices is None and self.extra_selected_indices is not None:
            if self.extra_selected_indices.shape[0] != positions.shape[0]:
                raise ValueError(
                    f"PreparedSwaSlotBuilder prepared extra_selected_indices rows "
                    f"({self.extra_selected_indices.shape[0]}) do not match positions rows ({positions.shape[0]})"
                )
            dst_indices = self.extra_selected_indices

        dst_lengths = extra_selected_lengths
        if dst_lengths is None and self.extra_selected_lengths is not None:
            if self.extra_selected_lengths.shape[0] != positions.shape[0]:
                raise ValueError(
                    f"PreparedSwaSlotBuilder prepared extra_selected_lengths rows "
                    f"({self.extra_selected_lengths.shape[0]}) do not match positions rows ({positions.shape[0]})"
                )
            dst_lengths = self.extra_selected_lengths

        return build_swa_slots(
            positions,
            requests,
            page_tables,
            page_size=self.page_size,
            window_size=self.window_size,
            ring_capacity=self.ring_capacity,
            max_window=self.max_window,
            extra_selected_indices=dst_indices,
            extra_selected_lengths=dst_lengths,
        )


__all__ = [
    "DEFAULT_SWA_WINDOW",
    "PreparedSwaSlotBuilder",
    "build_swa_slots",
]
