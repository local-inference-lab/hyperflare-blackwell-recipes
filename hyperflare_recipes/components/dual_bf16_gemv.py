# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable shared-input DualBf16TCGemv projection wrapper and auxiliary-stream launch op.

Wraps ``b12x.gemm.bf16_gemv.bf16_dual_gemv_out`` for paired small-batch
(``1 <= M <= 32``) BF16 projections sharing an input activation matrix ``A``
without duplicating weights (for example, paired KV compressor value/gate
projections or paired MLP down/router projections).
"""

from __future__ import annotations

import importlib

import torch

from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

from . import sm103_projection

DUAL_BF16_GEMV_MAX_ROWS = 32


def dual_bf16_gemv_supported(
    device: torch.device | str,
    rows: int,
    hidden: int,
    weight_a: object,
    weight_b: object,
    *,
    source_dtype: torch.dtype = torch.bfloat16,
    out_a_fp32: bool = True,
    max_rows: int = DUAL_BF16_GEMV_MAX_ROWS,
) -> bool:
    """Return True when ``b12x.gemm.bf16_gemv.bf16_dual_gemv_out`` supports this paired BF16 projection."""
    dev = torch.device(device)
    if (
        dev.type != "cuda"
        or not (1 <= int(rows) <= int(max_rows))
        or int(hidden) <= 0
        or (int(hidden) % 64) != 0
        or source_dtype != torch.bfloat16
    ):
        return False
    if not (isinstance(weight_a, torch.Tensor) and isinstance(weight_b, torch.Tensor)):
        return False
    if (
        weight_a.ndim != 2
        or weight_b.ndim != 2
        or weight_a.shape[1] != int(hidden)
        or weight_b.shape[1] != int(hidden)
        or weight_a.dtype != torch.bfloat16
        or weight_b.dtype != torch.bfloat16
        or weight_a.device != dev
        or weight_b.device != dev
        or not weight_a.is_contiguous()
        or not weight_b.is_contiguous()
        or (weight_a.data_ptr() % 16) != 0
        or (weight_b.data_ptr() % 16) != 0
    ):
        return False
    if not torch.cuda.is_available() or sm103_projection.is_sm103(dev):
        return False
    try:
        bf16_gemv_mod = importlib.import_module("b12x.gemm.bf16_gemv")
    except ImportError:
        return False
    if not hasattr(bf16_gemv_mod, "bf16_dual_gemv_out"):
        return False
    if out_a_fp32 and not getattr(bf16_gemv_mod, "DUAL_TC_SUPPORTS_FP32_OUT_A", False):
        return False
    return True


@torch.library.custom_op("flare::start_dual_bf16_gemv", mutates_args=("out_a", "out_b", "scratch", "flags"))
def _start_dual_bf16_gemv(
    source: torch.Tensor,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    max_rows: int,
    split_k: int,
    stream_handle: int,
) -> None:
    """Launch ``bf16_dual_gemv_out`` on an auxiliary CUDA stream (waiting on the current stream)."""
    from b12x.gemm.bf16_gemv import bf16_dual_gemv_out

    dev = source.device
    if int(stream_handle) == 0:
        bf16_dual_gemv_out(source, weight_a, weight_b, out_a, out_b, scratch, flags, int(max_rows), int(split_k))
        return
    main = torch.cuda.current_stream(dev)
    aux = torch.cuda.ExternalStream(int(stream_handle), device=dev)
    ev = torch.cuda.Event()
    ev.record(main)
    aux.wait_event(ev)
    with torch.cuda.stream(aux):
        bf16_dual_gemv_out(source, weight_a, weight_b, out_a, out_b, scratch, flags, int(max_rows), int(split_k))


@_start_dual_bf16_gemv.register_fake
def _fake_start_dual_bf16_gemv(
    source: torch.Tensor,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    max_rows: int,
    split_k: int,
    stream_handle: int,
) -> None:
    return None


def run_dual_bf16_gemv_on_stream(
    source: torch.Tensor,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    *,
    max_rows: int,
    split_k: int,
    stream_handle: int = 0,
) -> None:
    """Invoke ``flare::start_dual_bf16_gemv`` on ``stream_handle`` (0 runs on the active stream)."""
    _start_dual_bf16_gemv(
        source,
        weight_a,
        weight_b,
        out_a,
        out_b,
        scratch,
        flags,
        int(max_rows),
        int(split_k),
        int(stream_handle),
    )


class PreparedDualBf16Projection:
    """Prepared shared-A paired BF16 GEMV wrapper with zero weight duplication.

    Binds two contiguous BF16 weight matrices ``weight_a`` (``[N_a, K]``) and
    ``weight_b`` (``[N_b, K]``), allocates persistent split-K synchronization flags,
    and precompiles the exact ``DualBf16TCGemv`` program on the active CUDA context
    so AOT export captures the cubin.
    """

    def __init__(
        self,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        *,
        max_rows: int,
        out_a_fp32: bool = True,
        sm_count: int | None = None,
    ) -> None:
        if not dual_bf16_gemv_supported(
            weight_a.device,
            max_rows,
            int(weight_a.shape[1]) if weight_a.ndim == 2 else 0,
            weight_a,
            weight_b,
            out_a_fp32=out_a_fp32,
        ):
            raise ValueError(
                "PreparedDualBf16Projection requires aligned contiguous CUDA BF16 weights on non-SM103 "
                f"with K % 64 == 0 and 1 <= max_rows <= {DUAL_BF16_GEMV_MAX_ROWS}"
            )
        from b12x.gemm.bf16_gemv import (
            compile_dual_tc_projection,
            dual_tc_flags_numel,
            dual_tc_scratch_numel,
            dual_tc_split_k,
        )

        record_numeric_tensor(weight_a)
        record_numeric_tensor(weight_b)
        self.weight_a = weight_a
        self.weight_b = weight_b
        self.device = weight_a.device
        self.n_a = int(weight_a.shape[0])
        self.n_b = int(weight_b.shape[0])
        self.hidden = int(weight_a.shape[1])
        self.max_rows = int(max_rows)
        self.out_a_fp32 = bool(out_a_fp32)
        self.out_a_dtype = torch.float32 if self.out_a_fp32 else torch.bfloat16
        self.out_b_dtype = torch.float32
        resolved_sms = (
            int(sm_count)
            if sm_count is not None
            else int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        )
        self.split_k = int(dual_tc_split_k(self.n_a, self.n_b, self.hidden, self.max_rows, sm_count=resolved_sms))
        self.flags = persistent_zeros((int(dual_tc_flags_numel(self.n_a, self.n_b)),), torch.uint32, self.device)
        self.scratch_numel = int(dual_tc_scratch_numel(self.n_a, self.n_b, self.max_rows, self.split_k))
        self.program = compile_dual_tc_projection(
            int(self.device.index or 0),
            self.max_rows,
            self.split_k,
            self.n_a,
            self.n_b,
            self.hidden,
            out_a_fp32=self.out_a_fp32,
        )

    def as_tuple(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int]:
        """Return ``(weight_a, weight_b, flags, n_a, n_b, max_rows, split_k, scratch_numel)``."""
        return (
            self.weight_a,
            self.weight_b,
            self.flags,
            self.n_a,
            self.n_b,
            self.max_rows,
            self.split_k,
            self.scratch_numel,
        )

    def allocate_outputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Allocate ``(out_a, out_b, scratch)`` buffers for ``rows`` tokens on ``self.device``."""
        m = int(rows)
        if not 1 <= m <= self.max_rows:
            raise ValueError(f"dual BF16 projection received {m} rows, exceeding prepared max_rows={self.max_rows}")
        out_a = torch.empty((m, self.n_a), dtype=self.out_a_dtype, device=self.device)
        out_b = torch.empty((m, self.n_b), dtype=self.out_b_dtype, device=self.device)
        scratch = torch.empty((self.scratch_numel,), dtype=torch.float32, device=self.device)
        return out_a, out_b, scratch

    def run_into(
        self,
        source: torch.Tensor,
        out_a: torch.Tensor,
        out_b: torch.Tensor,
        scratch: torch.Tensor,
        *,
        stream_handle: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the paired BF16 GEMV into pre-allocated outputs (optionally on an auxiliary stream)."""
        from b12x.gemm.bf16_gemv import bf16_dual_gemv_out

        if source.ndim != 2 or source.shape[1] != self.hidden:
            raise ValueError(
                f"dual BF16 projection expected source [M, {self.hidden}], got {tuple(source.shape)}"
            )
        if source.shape[0] > self.max_rows:
            raise ValueError(
                f"dual BF16 projection received {source.shape[0]} rows, exceeding prepared max_rows={self.max_rows}"
            )
        if int(stream_handle) != 0:
            run_dual_bf16_gemv_on_stream(
                source,
                self.weight_a,
                self.weight_b,
                out_a,
                out_b,
                scratch,
                self.flags,
                max_rows=self.max_rows,
                split_k=self.split_k,
                stream_handle=stream_handle,
            )
        else:
            bf16_dual_gemv_out(
                source,
                self.weight_a,
                self.weight_b,
                out_a,
                out_b,
                scratch,
                self.flags,
                self.max_rows,
                self.split_k,
            )
        return out_a, out_b

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate outputs and scratch on ``self.device`` and compute ``(source @ weight_a.T, source @ weight_b.T)``."""
        out_a, out_b, scratch = self.allocate_outputs(int(source.shape[0]))
        return self.run_into(source, out_a, out_b, scratch)


__all__ = [
    "DUAL_BF16_GEMV_MAX_ROWS",
    "PreparedDualBf16Projection",
    "dual_bf16_gemv_supported",
    "run_dual_bf16_gemv_on_stream",
]
