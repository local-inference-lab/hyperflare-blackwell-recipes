# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepGEMM projection of native-delivered FP8 rows after their readiness event."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from ignition.components.readiness import wait_for_readiness
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor


class DeliveredFP8Rows(NamedTuple):
    values: torch.Tensor
    scale_bytes: torch.Tensor
    valid: torch.Tensor
    hashes: torch.Tensor
    mailbox: torch.Tensor


class DeliveredFP8SplitRows(NamedTuple):
    values_parts: tuple[torch.Tensor, ...]
    scale_parts: tuple[torch.Tensor, ...]
    valid: torch.Tensor
    hashes_parts: tuple[torch.Tensor, ...]
    mailbox_parts: tuple[torch.Tensor, ...]


@torch.library.custom_op("flare::delivered_fp8_projection", mutates_args=("output", "timestamps"))
def _project(values: torch.Tensor, scale_bytes: torch.Tensor, valid: torch.Tensor,
             hashes: torch.Tensor, mailbox: torch.Tensor, weight: torch.Tensor,
             weight_scales: torch.Tensor, output: torch.Tensor, timestamps: torch.Tensor,
             frame: torch.Tensor, interval: int, event: int) -> None:
    import deep_gemm

    # Hashes and the published mailbox are explicit reads: native delivery must
    # observe those requests before the captured consumer waits for their data.
    wait_for_readiness(values, event, timestamps, frame, interval, frame, frame, 0)
    rows = values.shape[0]
    packed = scale_bytes.view(torch.int32)
    storage = torch.empty((packed.shape[1], (rows + 3) // 4 * 4), dtype=torch.int32, device=values.device)
    scales = storage[:, :rows].mT
    scales.copy_(packed)
    deep_gemm.fp8_fp4_gemm_nt((values, scales), (weight, weight_scales), output, recipe=(1, 1, 32))
    # Native delivery may upload fewer rows than the graph's physical capacity.
    # Those trailing bytes can belong to an earlier invocation.
    output.masked_fill_(~valid[:, None], 0)


@_project.register_fake
def _project_fake(values, scale_bytes, valid, hashes, mailbox, weight, weight_scales,
                  output, timestamps, frame, interval, event):
    pass


@torch.library.custom_op("flare::delivered_fp8_projection_split", mutates_args=("output", "timestamps"))
def _project_split(
    values_parts: list[torch.Tensor],
    scale_parts: list[torch.Tensor],
    valid: torch.Tensor,
    hashes_parts: list[torch.Tensor],
    mailbox_parts: list[torch.Tensor],
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    timestamps: torch.Tensor,
    frame: torch.Tensor,
    intervals: list[int],
    events: list[int],
) -> None:
    import deep_gemm

    for values_part, interval, event in zip(values_parts, intervals, events, strict=True):
        wait_for_readiness(values_part, event, timestamps, frame, interval, frame, frame, 0)
    values = torch.cat(values_parts, dim=1)
    rows = values.shape[0]
    packed_parts = [part.view(torch.int32) for part in scale_parts]
    total_scale_cols = sum(part.shape[1] for part in packed_parts)
    storage = torch.empty((total_scale_cols, (rows + 3) // 4 * 4), dtype=torch.int32, device=values.device)
    scales = storage[:, :rows].mT
    col = 0
    for part in packed_parts:
        next_col = col + part.shape[1]
        scales[:, col:next_col].copy_(part)
        col = next_col
    deep_gemm.fp8_fp4_gemm_nt((values, scales), (weight, weight_scales), output, recipe=(1, 1, 32))
    output.masked_fill_(~valid[:, None], 0)


@_project_split.register_fake
def _project_split_fake(values_parts, scale_parts, valid, hashes_parts, mailbox_parts,
                        weight, weight_scales, output, timestamps, frame, intervals, events):
    pass


@torch.library.custom_op(
    "flare::delivered_fp8_projection_sm103_dg",
    mutates_args=("v_packed", "sf_storage", "output", "timestamps"),
)
def _project_sm103_dg(
    v0: torch.Tensor,
    v1: torch.Tensor | None,
    s0: torch.Tensor,
    s1: torch.Tensor | None,
    valid: torch.Tensor,
    hashes0: torch.Tensor,
    hashes1: torch.Tensor | None,
    mailbox0: torch.Tensor,
    mailbox1: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    v_packed: torch.Tensor,
    sf_storage: torch.Tensor,
    output: torch.Tensor,
    timestamps: torch.Tensor,
    frame: torch.Tensor,
    interval0: int,
    interval1: int,
    event0: int,
    event1: int,
    aligned_m: int,
    kernel_cache: str,
) -> None:
    import deep_gemm
    from .sm103_swizzle_kernel import prepare as prepare_swizzle

    del hashes0, hashes1, mailbox0, mailbox1
    wait_for_readiness(v0, event0, timestamps, frame, interval0, frame, frame, 0)
    if v1 is not None:
        wait_for_readiness(v1, event1, timestamps, frame, interval1, frame, frame, 0)
    lib = prepare_swizzle(Path(kernel_cache) if kernel_cache else None, device=v0.device)
    lib.launch_pack_engram_f8_pdl(v0, v1, s0, s1, valid, v_packed, sf_storage, aligned_m, False)
    rows = v0.shape[0]
    scales = sf_storage[:, :rows].mT
    deep_gemm.fp8_fp4_gemm_nt((v_packed, scales), (weight, weight_scales), output, recipe=(1, 1, 32))


@_project_sm103_dg.register_fake
def _project_sm103_dg_fake(
    v0, v1, s0, s1, valid, hashes0, hashes1, mailbox0, mailbox1,
    weight, weight_scales, v_packed, sf_storage, output, timestamps, frame,
    interval0, interval1, event0, event1, aligned_m, kernel_cache,
):
    pass


@torch.library.custom_op(
    "flare::delivered_fp8_projection_sm103_ll",
    mutates_args=("v_packed", "sf_f8", "workspace", "output", "timestamps"),
)
def _project_sm103_ll(
    v0: torch.Tensor,
    v1: torch.Tensor | None,
    s0: torch.Tensor,
    s1: torch.Tensor | None,
    valid: torch.Tensor,
    hashes0: torch.Tensor,
    hashes1: torch.Tensor | None,
    mailbox0: torch.Tensor,
    mailbox1: torch.Tensor | None,
    weight: torch.Tensor,
    weight_sf_f8: torch.Tensor,
    v_packed: torch.Tensor,
    sf_f8: torch.Tensor,
    workspace: torch.Tensor | None,
    output: torch.Tensor,
    timestamps: torch.Tensor,
    frame: torch.Tensor,
    interval0: int,
    interval1: int,
    event0: int,
    event1: int,
    plan_handle: int,
    kernel_cache: str,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared
    from .sm103_projection import LOW_LATENCY_FP8_COMPONENT
    from .sm103_swizzle_kernel import prepare as prepare_swizzle

    del hashes0, hashes1, mailbox0, mailbox1
    wait_for_readiness(v0, event0, timestamps, frame, interval0, frame, frame, 0)
    if v1 is not None:
        wait_for_readiness(v1, event1, timestamps, frame, interval1, frame, frame, 0)
    lib = prepare_swizzle(Path(kernel_cache) if kernel_cache else None, device=v0.device)
    lib.launch_pack_engram_f8_pdl(v0, v1, s0, s1, valid, v_packed, sf_f8, 0, True)
    state = require_prepared(plan_from_handle(plan_handle), LOW_LATENCY_FP8_COMPONENT, v0.device)
    ws = workspace if state.needs_workspace else None
    state.runner(
        inputs=[v_packed, weight.T, sf_f8.view(torch.uint8), weight_sf_f8, torch.bfloat16, output, ws],
        tactic=state.tactic,
    )


@_project_sm103_ll.register_fake
def _project_sm103_ll_fake(
    v0, v1, s0, s1, valid, hashes0, hashes1, mailbox0, mailbox1,
    weight, weight_sf_f8, v_packed, sf_f8, workspace, output, timestamps, frame,
    interval0, interval1, event0, event1, plan_handle, kernel_cache,
):
    pass


def _readiness_max_intervals(timings) -> int:
    timestamps = getattr(timings, "timestamps", None)
    if not isinstance(timestamps, torch.Tensor):
        raise ValueError("delivered projection requires readiness timings with a tensor timestamps buffer")
    intervals_attr = getattr(timings, "intervals", None)
    if intervals_attr is not None:
        if type(intervals_attr) is not int or intervals_attr <= 0:
            raise ValueError("readiness timings intervals must be a positive integer")
        if timestamps.numel() > 0:
            if timestamps.ndim < 2 or timestamps.shape[1] // 3 < intervals_attr:
                raise ValueError("readiness timestamps buffer is too small for the declared intervals")
        return intervals_attr
    if timestamps.ndim < 2:
        raise ValueError("readiness timestamps buffer must be at least 2D")
    return timestamps.shape[1] // 3


class DeliveredFP8Projection(nn.Module):
    """Consume FP8/E8M0 row planes without a BF16 gather or activation recast.

    The native table owner retains row buffers and the external readiness event
    until graph drain. Scale packing is lossless and uses graph-local storage.
    ``weight`` is the reference projection's packed FP8 weight/scale pair.
    This component targets single-device preparation; it performs no collective.
    """

    def __init__(self, weight, *, ready=None, timings, interval=None, ready_parts=None, intervals=None):
        from .sm103_projection import is_sm103

        super().__init__()
        values, scales = weight
        if (values.ndim != 2 or values.dtype != torch.float8_e4m3fn or not values.is_cuda
                or not values.is_contiguous() or values.shape[1] % 128
                or scales.dtype != torch.int32 or scales.device != values.device
                or scales.shape != (values.shape[0], values.shape[1] // 128)):
            raise ValueError("delivered projection requires reference-packed FP8 weights and int32 scales")
        max_intervals = _readiness_max_intervals(timings)
        if ready_parts is not None or intervals is not None:
            if ready is not None or interval is not None or ready_parts is None or intervals is None:
                raise ValueError("split delivered projection requires ready_parts and intervals without scalar ready/interval")
            ready_tuple = tuple(ready_parts)
            interval_tuple = tuple(intervals)
            if (len(ready_tuple) < 2 or len(ready_tuple) != len(interval_tuple)
                    or len(set(interval_tuple)) != len(interval_tuple)
                    or any(type(idx) is not int or not 0 <= idx < max_intervals for idx in interval_tuple)):
                raise ValueError("split delivered projection requires distinct intervals within readiness storage")
            self.ready = ready_tuple[0]
            self.ready_parts = ready_tuple
            self.intervals = interval_tuple
            self.interval = interval_tuple[0]
            self.events = tuple(ev.cuda_event for ev in ready_tuple)
            self.event = self.events[0]
        else:
            if ready is None or type(interval) is not int or not 0 <= interval < max_intervals:
                raise ValueError("delivered projection interval is outside readiness storage")
            self.ready = ready
            self.ready_parts = (ready,)
            self.intervals = (interval,)
            self.interval = interval
            self.event = ready.cuda_event
            self.events = (self.event,)
        self.register_buffer("weight", values)
        self.register_buffer("weight_scales", scales)
        self.timings = timings
        self._sm103 = bool(is_sm103(values.device))
        self._kernel_cache_str = ""
        self._plans = None
        record_numeric_tensor(values)
        record_numeric_tensor(scales)

    def bind_low_latency_fp8(self, rows_list, *, session, name: str, kernel_cache=None):
        """Attach SM103 small-M FlashInfer MXFP8/CuTe-DSL plans without altering declared weight views."""
        from b12x.preparation import PreparedCall
        from ignition.preparation.tuning import declare
        from .sm103_projection import (
            LOW_LATENCY_FP8_MAX_ROWS, LowLatencyFP8Query,
            _f8_128x4_scale_int32_numel, deepgemm_weight_sf_to_f8_128x4,
            is_sm103, low_latency_fp8_plan,
        )
        from .sm103_swizzle_kernel import prepare as prepare_swizzle

        device = self.weight.device
        if not is_sm103(device):
            return
        cache_path = None if kernel_cache is None else Path(kernel_cache).resolve()
        prepare_swizzle(cache_path, device=device)
        self._sm103 = True
        self._kernel_cache_str = "" if cache_path is None else str(cache_path)
        out_features, in_features = self.weight.shape
        sf_f8 = persistent_copy(deepgemm_weight_sf_to_f8_128x4(self.weight_scales, out_features, in_features))
        # Store outside nn.Module._buffers so declared_views remains identical for --reuse-weights.
        self.__dict__["_weight_sf_f8"] = sf_f8
        record_numeric_tensor(sf_f8)
        plans = {}
        requests = []
        for rows in sorted({r for r in rows_list if 1 <= r <= LOW_LATENCY_FP8_MAX_ROWS}):
            query = LowLatencyFP8Query(rows, in_features, out_features, pre_swizzled_input=True, bf16_input=False)
            op_plan = low_latency_fp8_plan(query, device, kernel_cache=cache_path)
            plans[rows] = op_plan

            def make_prepare(rows=rows, k=in_features, n=out_features):
                def prepare(state):
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                    out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
                    workspace = (torch.empty(DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
                                 if state.needs_workspace else None)
                    sf_numel = _f8_128x4_scale_int32_numel(rows, k)
                    x_fp8 = torch.zeros((rows, k), dtype=torch.float8_e4m3fn, device=device)
                    if state.backend != "deep_gemm":
                        x_sf = torch.full((sf_numel * 4,), 0x7F, dtype=torch.uint8, device=device)

                        def produce():
                            x_fp8.zero_()
                            x_sf.fill_(0x7F)

                        return PreparedCall(
                            run=lambda: state.run(x_fp8, x_sf, self.weight, sf_f8, self.weight_scales,
                                                  out, None, workspace),
                            produce=produce,
                            output=out,
                            owners=(self.weight, self.weight_scales, sf_f8),
                        )
                    aligned_m = ((rows * 4 + 15) // 16) * 16 // 4
                    x_sf = torch.empty_strided((rows, k // 128), (1, aligned_m), dtype=torch.int32, device=device)
                    x_sf.fill_(0x7F7F7F7F)

                    def produce_dg():
                        x_fp8.zero_()
                        x_sf.fill_(0x7F7F7F7F)

                    return PreparedCall(
                        run=lambda: state.run(x_fp8, x_sf, self.weight, sf_f8, self.weight_scales,
                                              out, None, workspace),
                        produce=produce_dg,
                        output=out,
                        owners=(self.weight, self.weight_scales, sf_f8),
                    )
                return prepare

            prep = make_prepare()
            requests.append(op_plan.request(name=f"{name}.m{rows}", prepare_call=prep, benchmark_call=prep))
        self._plans = plans
        if requests:
            declare(session, tuple(requests))

    def _run_sm103_fast(self, v0, v1, s0, s1, valid, h0, h1, m0, m1, rows: int, width: int,
                        i0: int, i1: int, e0: int, e1: int, output: torch.Tensor) -> torch.Tensor:
        from b12x.preparation.types import require_prepared
        from .sm103_projection import LOW_LATENCY_FP8_COMPONENT, _f8_128x4_scale_int32_numel

        plans = self._plans
        op_plan = None if plans is None else plans.get(rows)
        if op_plan is not None:
            state = require_prepared(op_plan, LOW_LATENCY_FP8_COMPONENT, self.weight.device)
            if state.backend != "deep_gemm":
                v_packed = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.weight.device)
                sf_f8 = torch.empty((_f8_128x4_scale_int32_numel(rows, width),),
                                    dtype=torch.int32, device=self.weight.device)
                workspace = None
                if state.needs_workspace:
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
                    workspace = torch.empty(DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=self.weight.device)
                _project_sm103_ll(
                    v0, v1, s0, s1, valid, h0, h1, m0, m1,
                    self.weight, self.__dict__["_weight_sf_f8"],
                    v_packed, sf_f8, workspace, output,
                    self.timings.timestamps, self.timings.frame,
                    i0, i1, e0, e1, op_plan.handle, self._kernel_cache_str,
                )
                return output
        aligned_m = (rows + 3) // 4 * 4
        v_packed = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.weight.device)
        sf_storage = torch.empty((width // 128, aligned_m), dtype=torch.int32, device=self.weight.device)
        _project_sm103_dg(
            v0, v1, s0, s1, valid, h0, h1, m0, m1,
            self.weight, self.weight_scales,
            v_packed, sf_storage, output,
            self.timings.timestamps, self.timings.frame,
            i0, i1, e0, e1, aligned_m, self._kernel_cache_str,
        )
        return output

    def forward(self, inputs: DeliveredFP8Rows | DeliveredFP8SplitRows):
        if isinstance(inputs, DeliveredFP8SplitRows):
            values_parts, scale_parts, valid, hashes_parts, mailbox_parts = inputs
            part_count = len(self.events)
            if (part_count < 2 or len(values_parts) != part_count or len(scale_parts) != part_count
                    or len(hashes_parts) != part_count or len(mailbox_parts) != part_count):
                raise ValueError("split delivered projection inputs must match the prepared partition count")
            rows = valid.shape[0] if valid.ndim == 1 else -1
            if rows <= 0 or valid.dtype != torch.bool or valid.device != self.weight.device:
                raise ValueError("split delivered projection requires one boolean validity flag per row")
            total_width = 0
            for values_p, scales_p, hashes_p, mailbox_p in zip(
                values_parts, scale_parts, hashes_parts, mailbox_parts, strict=True
            ):
                if (values_p.ndim != 2 or values_p.shape[0] != rows or values_p.dtype != torch.float8_e4m3fn
                        or not values_p.is_contiguous() or values_p.shape[1] <= 0 or values_p.shape[1] % 128
                        or scales_p.shape != (rows, values_p.shape[1] // 32)
                        or scales_p.dtype != torch.uint8 or not scales_p.is_contiguous()
                        or hashes_p.ndim != 2 or hashes_p.shape[0] != rows or hashes_p.dtype != torch.int64
                        or mailbox_p.ndim != 1 or mailbox_p.numel() < hashes_p.numel() + 1
                        or mailbox_p.dtype != torch.int64
                        or any(t.device != self.weight.device for t in (values_p, scales_p, hashes_p, mailbox_p))):
                    raise ValueError("split delivered projection part geometry or device mismatch")
                total_width += values_p.shape[1]
            if total_width != self.weight.shape[1]:
                raise ValueError("split delivered projection part widths must sum to the projection input width")
            output = torch.empty((rows, self.weight.shape[0]), dtype=torch.bfloat16, device=self.weight.device)
            if getattr(self, "_sm103", False) and part_count == 2:
                return self._run_sm103_fast(
                    values_parts[0], values_parts[1], scale_parts[0], scale_parts[1], valid,
                    hashes_parts[0], hashes_parts[1], mailbox_parts[0], mailbox_parts[1],
                    rows, total_width,
                    self.intervals[0], self.intervals[1], self.events[0], self.events[1], output,
                )
            _project_split(
                list(values_parts), list(scale_parts), valid, list(hashes_parts), list(mailbox_parts),
                self.weight, self.weight_scales, output, self.timings.timestamps, self.timings.frame,
                list(self.intervals), list(self.events),
            )
            return output
        if len(self.events) != 1:
            raise ValueError("multi-part delivered projection requires DeliveredFP8SplitRows inputs")
        values, scales, valid, hashes, mailbox = inputs
        rows, width = values.shape
        if (values.dtype != torch.float8_e4m3fn or width != self.weight.shape[1]
                or not values.is_contiguous() or scales.shape != (rows, width // 32)
                or scales.dtype != torch.uint8 or not scales.is_contiguous()
                or valid.shape != (rows,) or valid.dtype != torch.bool
                or hashes.ndim != 2 or hashes.shape[0] != rows or hashes.dtype != torch.int64
                or mailbox.ndim != 1 or mailbox.numel() < hashes.numel() + 1
                or mailbox.dtype != torch.int64
                or any(t.device != self.weight.device for t in (values, scales, valid, hashes, mailbox))):
            raise ValueError("delivered projection inputs must match FP8 rows, scales and request geometry")
        output = torch.empty((rows, self.weight.shape[0]), dtype=torch.bfloat16, device=values.device)
        if getattr(self, "_sm103", False):
            return self._run_sm103_fast(
                values, None, scales, None, valid,
                hashes, None, mailbox, None,
                rows, width,
                self.interval, 0, self.event, 0, output,
            )
        _project(values, scales, valid, hashes, mailbox, self.weight, self.weight_scales, output,
                 self.timings.timestamps, self.timings.frame, self.interval, self.event)
        return output
