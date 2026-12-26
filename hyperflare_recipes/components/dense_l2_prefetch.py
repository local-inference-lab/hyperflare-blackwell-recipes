# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preload persistent dense weights until the next compute phase starts."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from .side_streams import side_stream


@cache
def _prepare(device: torch.device):
    from torch.utils.cpp_extension import load

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare dense L2 prefetch before graph capture")
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"{major}{minor}a"
    module = load(
        name="flare_dense_l2_prefetch",
        sources=[str(Path(__file__).parent / "csrc" / "dense_l2_prefetch.cu")],
        extra_cuda_cflags=[
            "-O3", "-std=c++20", "--expt-relaxed-constexpr", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
    )
    return module, _preload_stream(device, "dense-l2-prefetch")


@cache
def _preload_stream(device, purpose):
    from cuda.bindings import driver as cuda

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare dense L2 prefetch streams before graph capture")
    side = side_stream(device, purpose, low_priority=True)
    with torch.cuda.device(device):
        handle = cuda.CUstream(side.cuda_stream)
        flags_status, flags = cuda.cuStreamGetFlags(handle)
        priority_status, priority = cuda.cuStreamGetPriority(handle)
        range_status, least, _ = cuda.cuCtxGetStreamPriorityRange()
        if (any(s != cuda.CUresult.CUDA_SUCCESS for s in (flags_status, priority_status, range_status))
                or not (int(flags) & int(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING))
                or priority != least or side.cuda_stream == torch.cuda.current_stream(device).cuda_stream):
            raise RuntimeError("dense L2 prefetch requires a dedicated nonblocking stream at lowest priority")
    return side


def _expert_stream(device):
    return _preload_stream(device, "dense-l2-prefetch-experts")


# The declared writes order the markers with their consumers. The kernels
# never change the activations, route IDs or logits.
@torch.library.custom_op("flare::dense_l2_fork", mutates_args=("anchor",))
def _fork(
    anchor: torch.Tensor, weights: list[torch.Tensor], demand: list[torch.Tensor], position: int, sms: int,
    fused: bool = False, rows: int = 0, misses: torch.Tensor | None = None, head: bool = False,
) -> None:
    module, side = _prepare(anchor.device)
    main = torch.cuda.current_stream(anchor.device)
    if not fused:
        module.mark(anchor, position, demand)
    elif position == 0 or not weights:
        # Reset must precede both forks, including in a one-layer graph.
        # An empty final demand only stops reads.
        module.mark(anchor, position, [])
        if position == 0:
            _expert_stream(anchor.device).wait_stream(main)
    if weights:
        # Adjacent preloads must be able to interrupt one another.
        if fused and position & 1:
            side = _expert_stream(anchor.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if fused:
                module.launch_fused(weights, position, sms, rows, misses, head)
            else:
                module.launch(weights, position, sms)


@_fork.register_fake
def _fork_meta(anchor, weights, demand, position, sms, fused=False, rows=0, misses=None, head=False):
    return None


@torch.library.custom_op("flare::dense_l2_join", mutates_args=("logits",))
def finish_dense_l2_prefetch(logits: torch.Tensor, fused: bool = False) -> None:
    _, side = _prepare(logits.device)
    main = torch.cuda.current_stream(logits.device)
    main.wait_stream(side)
    if fused:
        main.wait_stream(_expert_stream(logits.device))


@finish_dense_l2_prefetch.register_fake
def _join_meta(logits, fused=False):
    return None


def weight_ranges(*matrices) -> tuple[torch.Tensor, ...]:
    from ._l2_prefetch_cute import extract_linear_prefetch_tensors

    ranges = []
    for matrix in matrices:
        tensors = extract_linear_prefetch_tensors(matrix)
        if not tensors:
            raise ValueError("dense L2 prefetch requires contiguous weight storage")
        ranges.extend(tensors)
    if len(ranges) > 8:
        raise ValueError("dense L2 prefetch accepts at most eight weight ranges")
    return tuple(ranges)


@dataclass(frozen=True)
class DenseL2Prefetch:
    """Workers get the schemas at import; only the preparing rank binds the module and streams."""

    layer: int
    sms: int
    during_dense: tuple[torch.Tensor, ...]
    during_experts: tuple[torch.Tensor, ...]
    fused: bool = False
    rows: int = 0
    misses: torch.Tensor | None = None
    head: bool = False
    after_index: tuple[torch.Tensor, ...] = ()
    dense_sms: int = 0

    @classmethod
    def prepare(cls, layer, during_dense, during_experts, *, fused=False, rows=0, head=False,
                after_index=(), dense_sms=0):
        device = (during_dense or after_index)[0].device
        if rows and not (fused and 1 <= rows <= 16):
            raise ValueError("short L2 prefetch requires fused streams and one to sixteen rows")
        if (head or after_index) and not rows:
            raise ValueError("the extended L2 schedule requires a short forward")
        if len(during_experts) > 24:
            raise ValueError("short L2 prefetch accepts at most 24 ranges per launch")
        misses = None
        if rows and not head and during_experts:
            from ignition.preparation.persistent import persistent_zeros

            misses = persistent_zeros((2,), dtype=torch.int32, device=device)
        _, side = _prepare(device)
        if fused and _expert_stream(device).cuda_stream == side.cuda_stream:
            raise RuntimeError("fused L2 prefetch requires distinct dense and expert streams")
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return cls(layer, sms, during_dense, during_experts, fused, rows, misses, head, after_index, dense_sms)

    def dense(self, anchor):
        if self.during_dense:
            _fork(anchor, list(self.during_dense), [], 2 * self.layer, self.dense_sms or self.sms, self.fused, self.rows)

    def indexed(self, selected):
        _fork(selected, list(self.after_index), [], 2 * self.layer, self.sms, self.fused, self.rows)

    def experts(self, anchor, *demand):
        # The head publishes the final position. Without a head, the last
        # demand publishes a stop marker on the compute stream.
        slots = list(demand) if self.during_experts and not self.rows else []
        _fork(anchor, list(self.during_experts), slots, 2 * self.layer + 1, self.sms, self.fused,
              self.rows, self.misses, self.head)
