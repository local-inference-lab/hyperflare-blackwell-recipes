# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated pooling with read-only history and explicit accepted-prefix commit."""

import contextlib
import math

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer


@triton.jit
def _pool(
    Values,
    Scores,
    Ape,
    StateValues,
    StateScores,
    Requests,
    Positions,
    Starts,
    Begins,
    StateRows,
    Output,
    SS: tl.constexpr,
    TS: tl.constexpr,
    HEAD: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    dim = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(Requests + token)
    position = tl.load(Positions + token)
    start = tl.load(Starts + request)
    begin = tl.load(Begins + request)
    state = tl.load(StateRows + request)
    emitted = (position >= 0) & ((position + 1) % RATIO == 0) & (state > 0)
    if emitted:
        extent: tl.constexpr = RATIO * (2 if OVERLAP else 1)
        width: tl.constexpr = HEAD * (2 if OVERLAP else 1)
        offsets = tl.arange(0, extent)
        absolute = position + 1 - extent + offsets
        channel = dim[None, :] + (tl.where(offsets[:, None] < RATIO, 0, HEAD) if OVERLAP else 0)
        valid = (absolute[:, None] >= 0) & (dim[None, :] < HEAD)
        local = absolute[:, None] >= start
        source = (begin + absolute[:, None] - start) * TS + channel
        history = state * SS + (absolute[:, None] % extent) * width + channel
        values = tl.load(Values + source, valid & local, other=0)
        values += tl.load(StateValues + history, valid & ~local, other=0)
        scores = tl.load(Scores + source, valid & local, other=0)
        scores += tl.load(StateScores + history, valid & ~local, other=0)
        scores += tl.load(Ape + (absolute[:, None] % RATIO) * width + channel, valid, other=0)
        scores = tl.where(valid, scores, -float("inf"))
        maximum = tl.max(scores, 0)
        probabilities = tl.exp(scores - maximum[None, :])
        pooled = tl.sum(values * probabilities, 0) / tl.sum(probabilities, 0)
        tl.store(Output + token * HEAD + dim, pooled, dim < HEAD)
    else:
        tl.store(Output + token * HEAD + dim, 0, dim < HEAD)


@triton.jit
def _commit(
    Values,
    Scores,
    StateValues,
    StateScores,
    Starts,
    Begins,
    Counts,
    StateRows,
    SS: tl.constexpr,
    TS: tl.constexpr,
    WIDTH: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request, distance = tl.program_id(0), tl.program_id(1)
    dim = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    start, count = tl.load(Starts + request), tl.load(Counts + request)
    begin, state = tl.load(Begins + request), tl.load(StateRows + request)
    end = start + count
    absolute = end - 1 - distance
    ring_row = absolute % EXTENT
    valid = (state > 0) & (count > 0) & (absolute >= start) & (dim < WIDTH)
    source = (begin + absolute - start) * TS + dim
    destination = state * SS + ring_row * WIDTH + dim
    values = tl.load(Values + source, valid, other=0., eviction_policy="evict_first")
    scores = tl.load(Scores + source, valid, other=0., eviction_policy="evict_first")
    tl.store(StateValues + destination, values, valid, eviction_policy="evict_first")
    tl.store(StateScores + destination, scores, valid, eviction_policy="evict_first")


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


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    tensor = _unwrap_functional(tensor)
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    lu, ru = _unwrap_functional(left), _unwrap_functional(right)
    a0, a1 = _byte_span(lu)
    b0, b1 = _byte_span(ru)
    if not (a0 < b1 and b0 < a1):
        return False
    # Allow side-by-side fields sharing one outer row pitch in a continuation record
    # (e.g. state_values and state_scores sliced from the same parent state buffer).
    if (
        lu.ndim >= 2
        and ru.ndim >= 2
        and lu.shape[0] == ru.shape[0]
        and lu.shape[0] > 1
        and lu.stride(0) * lu.element_size() == ru.stride(0) * ru.element_size()
        and lu.stride(0) > 0
    ):
        pitch = lu.stride(0) * lu.element_size()
        row_a = (1 + sum((s - 1) * st for s, st in zip(lu.shape[1:], lu.stride()[1:]))) * lu.element_size()
        row_b = (1 + sum((s - 1) * st for s, st in zip(ru.shape[1:], ru.stride()[1:]))) * ru.element_size()
        if abs(b0 - a0) < pitch:
            if b0 >= a0 + row_a and a0 + pitch >= b0 + row_b:
                return False
            if a0 >= b0 + row_b and b0 + pitch >= a0 + row_a:
                return False
    return True


def _check_inner_contiguous(tensor: torch.Tensor, name: str) -> int:
    expected = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        size = tensor.shape[dim]
        stride = tensor.stride(dim)
        if isinstance(size, int) and size > 1 and isinstance(stride, int) and stride != expected:
            raise ValueError(
                f"{name} inner dimensions must be contiguous, got shape {tuple(tensor.shape)} stride {tensor.stride()}"
            )
        if isinstance(size, int):
            expected *= size
    if (
        not statically_known_true(tensor.shape[0] <= 1)
        and isinstance(tensor.stride(0), int)
        and tensor.stride(0) < expected
    ):
        raise ValueError(
            f"{name} outer stride ({tensor.stride(0)}) must be >= inner slot elements ({expected})"
        )
    return expected


def _validate_pool_operands(values, scores, ape, state_values, state_scores, metadata, output, *, ratio):
    if type(ratio) is not int or ratio not in (4, 128):
        raise ValueError(f"pool_gated ratio must be 4 or 128, got {ratio!r}")
    overlap = ratio == 4
    extent = ratio * (2 if overlap else 1)
    if output.ndim != 2 or not output.is_contiguous():
        raise ValueError(f"pool_gated output must be contiguous 2D [tokens, head], got {tuple(output.shape)}")
    tokens, head = output.shape
    if isinstance(head, int) and head <= 0:
        raise ValueError(f"pool_gated output head dim must be positive, got {head}")
    width = head * (2 if overlap else 1)
    for name, tensor in (("values", values), ("scores", scores)):
        if tensor.ndim != 2 or tensor.shape != (tokens, width) or tensor.stride(1) != 1:
            raise ValueError(
                f"pool_gated {name} must have shape [{tokens}, {width}] with unit inner stride, "
                f"got {tuple(tensor.shape)} stride {tensor.stride()}"
            )
    if values.stride(0) != scores.stride(0):
        raise ValueError(
            f"pool_gated values and scores must share row stride, got {values.stride(0)} vs {scores.stride(0)}"
        )
    if ape.ndim != 2 or ape.shape != (ratio, width) or not ape.is_contiguous():
        raise ValueError(f"pool_gated ape must be contiguous [{ratio}, {width}], got {tuple(ape.shape)}")
    for name, tensor in (("state_values", state_values), ("state_scores", state_scores)):
        if (
            tensor.ndim != 3
            or tensor.shape[0] <= 0
            or tensor.shape[1:] != (extent, width)
        ):
            raise ValueError(
                f"pool_gated {name} must have shape [slots>=1, {extent}, {width}], got {tuple(tensor.shape)}"
            )
        _check_inner_contiguous(tensor, f"pool_gated {name}")
    if state_values.shape != state_scores.shape or state_values.stride(0) != state_scores.stride(0):
        raise ValueError("pool_gated state_values and state_scores must share shape and slot stride")
    requests, positions = metadata.requests, metadata.positions
    starts, begins, state_rows = metadata.starts, metadata.query_start_loc, metadata.state_rows
    for name, tensor in (("requests", requests), ("positions", positions)):
        if tensor.ndim != 1 or tensor.shape != (tokens,) or not tensor.is_contiguous():
            raise ValueError(f"pool_gated metadata.{name} must be contiguous 1D [{tokens}], got {tuple(tensor.shape)}")
    for name, tensor in (("starts", starts), ("query_start_loc", begins), ("state_rows", state_rows)):
        if tensor.ndim != 1 or not tensor.is_contiguous():
            raise ValueError(f"pool_gated metadata.{name} must be contiguous 1D, got {tuple(tensor.shape)}")
    if starts.shape != state_rows.shape or begins.shape[0] < starts.shape[0]:
        raise ValueError("pool_gated metadata starts, state_rows, and query_start_loc must align")
    operands = (values, scores, ape, state_values, state_scores, requests, positions, starts, begins, state_rows, output)
    device = values.device
    if device.type != "cuda" or any(t.device != device for t in operands):
        raise ValueError("pool_gated operands must reside on the same CUDA device")
    if not _is_fake_or_tracing(*operands):
        for name, src in (
            ("values", values),
            ("scores", scores),
            ("ape", ape),
            ("state_values", state_values),
            ("state_scores", state_scores),
            ("requests", requests),
            ("positions", positions),
            ("starts", starts),
            ("query_start_loc", begins),
            ("state_rows", state_rows),
        ):
            if _tensors_overlap(output, src):
                raise ValueError(f"pool_gated output must not overlap {name}")
    return tokens, head


def _validate_commit_operands(values, scores, state_values, state_scores, metadata, counts):
    if values.ndim != 2 or values.stride(1) != 1:
        raise ValueError(f"commit_gated values must be 2D with unit inner stride, got {tuple(values.shape)}")
    tokens, width = values.shape
    if isinstance(width, int) and width <= 0:
        raise ValueError(f"commit_gated width must be positive, got {width}")
    if scores.ndim != 2 or scores.shape != (tokens, width) or scores.stride(1) != 1:
        raise ValueError(
            f"commit_gated scores must match values shape [{tokens}, {width}] with unit inner stride, "
            f"got {tuple(scores.shape)} stride {scores.stride()}"
        )
    if values.stride(0) != scores.stride(0):
        raise ValueError(
            f"commit_gated values and scores must share row stride, got {values.stride(0)} vs {scores.stride(0)}"
        )
    if state_values.ndim < 3 or state_values.shape != state_scores.shape:
        raise ValueError(
            f"commit_gated state_values and state_scores must share >=3D shape, "
            f"got {tuple(state_values.shape)} vs {tuple(state_scores.shape)}"
        )
    if state_values.shape[0] <= 0 or state_values.shape[1] <= 0:
        raise ValueError(f"commit_gated state slots and extent must be positive, got {tuple(state_values.shape)}")
    if math.prod(state_values.shape[2:]) != width:
        raise ValueError(
            f"commit_gated state trailing width ({math.prod(state_values.shape[2:])}) "
            f"must match values width ({width})"
        )
    _check_inner_contiguous(state_values, "commit_gated state_values")
    _check_inner_contiguous(state_scores, "commit_gated state_scores")
    if state_values.stride(0) != state_scores.stride(0):
        raise ValueError(
            f"commit_gated state_values and state_scores must share slot stride, "
            f"got {state_values.stride(0)} vs {state_scores.stride(0)}"
        )
    starts, begins, state_rows = metadata.starts, metadata.query_start_loc, metadata.state_rows
    for name, tensor in (
        ("counts", counts),
        ("starts", starts),
        ("query_start_loc", begins),
        ("state_rows", state_rows),
    ):
        if tensor.ndim != 1 or not tensor.is_contiguous():
            raise ValueError(f"commit_gated {name} must be contiguous 1D, got {tuple(tensor.shape)}")
    if counts.shape != starts.shape or counts.shape != state_rows.shape or begins.shape[0] < counts.shape[0]:
        raise ValueError("commit_gated counts, starts, state_rows, and query_start_loc must align")
    operands = (values, scores, state_values, state_scores, starts, begins, counts, state_rows)
    device = values.device
    if device.type != "cuda" or any(t.device != device for t in operands):
        raise ValueError("commit_gated operands must reside on the same CUDA device")
    if not _is_fake_or_tracing(*operands):
        if _tensors_overlap(state_values, state_scores):
            raise ValueError("commit_gated state_values and state_scores must not overlap")
        for out_name, out_tensor in (("state_values", state_values), ("state_scores", state_scores)):
            for in_name, in_tensor in (
                ("values", values),
                ("scores", scores),
                ("starts", starts),
                ("query_start_loc", begins),
                ("counts", counts),
                ("state_rows", state_rows),
            ):
                if _tensors_overlap(out_tensor, in_tensor):
                    raise ValueError(f"commit_gated {out_name} must not overlap {in_name}")
    return tokens, width


def pool_gated(values, scores, ape, state_values, state_scores, metadata, output, *, ratio):
    """Emit each complete group without changing committed compressor history."""
    tokens, head = _validate_pool_operands(
        values, scores, ape, state_values, state_scores, metadata, output, ratio=ratio
    )
    if statically_known_true(tokens == 0):
        return
    with _launch_device_context(
        values.device,
        values,
        scores,
        ape,
        state_values,
        state_scores,
        metadata.requests,
        metadata.positions,
        metadata.starts,
        metadata.query_start_loc,
        metadata.state_rows,
        output,
    ):
        torch.library.wrap_triton(_pool)[(tokens, triton.cdiv(head, 32))](
            values,
            scores,
            ape,
            state_values,
            state_scores,
            metadata.requests,
            metadata.positions,
            metadata.starts,
            metadata.query_start_loc,
            metadata.state_rows,
            output,
            state_values.stride(0),
            values.stride(0),
            head,
            ratio,
            ratio == 4,
            32,
            enable_fp_fusion=False,
        )


def commit_gated(values, scores, state_values, state_scores, metadata, counts):
    """Update ring slots touched by the accepted prefix, preserving inactive rows."""
    tokens, width = _validate_commit_operands(
        values, scores, state_values, state_scores, metadata, counts
    )
    if statically_known_true(counts.shape[0] == 0) or statically_known_true(tokens == 0):
        return
    distance_tiles = state_values.shape[1] if isinstance(tokens, torch.SymInt) else min(state_values.shape[1], tokens)
    with _launch_device_context(
        values.device,
        values,
        scores,
        state_values,
        state_scores,
        metadata.starts,
        metadata.query_start_loc,
        counts,
        metadata.state_rows,
    ):
        torch.library.wrap_triton(_commit)[
            (counts.shape[0], distance_tiles, triton.cdiv(width, 256))
        ](
            values,
            scores,
            state_values,
            state_scores,
            metadata.starts,
            metadata.query_start_loc,
            counts,
            metadata.state_rows,
            state_values.stride(0),
            values.stride(0),
            width,
            state_values.shape[1],
            256,
        )


class PreparedGatedCompressor:
    """Gate and pool C4/C128 compression windows with explicit runtime intermediates."""

    def __init__(self, spec, weights, source, metadata, pool, slots, *, session, name, deferred=False,
                 buffers=None, emitted=None, emitted_slots=None, projected=None, examples=None, example_role=None):
        if spec.ratio not in (4, 128) or spec.head_dim not in (128, 512):
            raise ValueError("gated compression requires C4/C128 and a 128/512-dimensional head")
        self.spec, self.metadata, self.deferred = spec, metadata, deferred
        self.state_values = pool.reserved_region(f"{spec.prefix}.values")
        self.state_scores = pool.reserved_region(f"{spec.prefix}.scores")
        self.ape = weights["ape"]
        tokens, device = source.shape[0], source.device

        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared compressor declarations require an explicit operand role")

        def zeros(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, example_role + "." + role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        # A caller projecting several compressors' values and gates in one GEMM passes their outputs.
        self.projected = projected is not None
        if self.projected:
            self.values, self.scores = projected
            if any(t.shape != (tokens, spec.state_shape[1]) or t.dtype != torch.float32
                   or t.device != source.device or t.stride(1) != 1 for t in projected):
                raise ValueError("projected compressor values and scores require FP32 rows on the input device")
            if self.values.stride() != self.scores.stride():
                raise ValueError("projected compressor values and scores require matching strides")
        else:
            self.values = zeros("values", (tokens, spec.state_shape[1]), torch.float32)
            self.scores = zeros("scores", (tokens, spec.state_shape[1]), torch.float32)
        self.pooled = zeros("pooled", (tokens, spec.head_dim), torch.bfloat16)
        self.output = zeros("output", (tokens, spec.head_dim), torch.bfloat16)
        # A caller computing emission flags and slots once for several compressors passes them in.
        self.shared_slots = emitted is not None
        if self.shared_slots:
            if emitted_slots is None or emitted.shape != (tokens,) or emitted_slots.shape != slots.shape:
                raise ValueError("shared emission flags and slots must cover every source row")
            self.emitted, self.slots = emitted, emitted_slots
        else:
            self.emitted = zeros("emitted", (tokens,), torch.bool)
            self.slots = (zeros("slots", slots.shape, slots.dtype).fill_(-1) if examples is not None
                          else torch.full_like(slots, -1) if buffers is None
                          else buffers.full(slots.shape, -1, slots.dtype))
        self.destinations = slots
        self.project_values = self.project_scores = None
        if not self.projected:
            self.project_values = UnquantizedProjection(
                source, weights["values"], self.values, session=session, name=name + ".values"
            )
            self.project_scores = UnquantizedProjection(
                source, weights["gates"], self.scores, session=session, name=name + ".gates"
            )
        self.normalize = PreparedRMSNorm(
            self.pooled,
            weights["norm"],
            self.output,
            eps=pool.config.text["rms_norm_eps"],
            session=session,
            name=name + ".norm",
        )

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        if not self.projected:
            self.project_values.functional(session=session)
            self.project_scores.functional(session=session)
        self.normalize = self.normalize.functional()
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.metadata = self.values = self.scores = self.pooled = self.output = None
        self.emitted = self.slots = self.destinations = None

    def __call__(self, source, metadata=None, slots=None, *, projected=None, emitted=None, emitted_slots=None):
        if self.metadata is None:
            values, scores = (projected if self.projected else
                              (self.project_values(source), self.project_scores(source)))
            pooled = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=source.device)
            pool_gated(values, scores, self.ape, self.state_values, self.state_scores,
                       metadata, pooled, ratio=self.spec.ratio)
            output = self.normalize(pooled)
            if emitted is None:
                positions = metadata.positions
                emitted = (positions >= 0) & ((positions + 1) % self.spec.ratio == 0)
                emitted_slots = torch.where(emitted, slots, -1)
            if not self.deferred:
                self.commit(metadata.lengths, (values, scores), metadata)
            return output, values, scores, emitted, emitted_slots
        if not self.projected:
            self.project_values(source)
            self.project_scores(source)
        pool_gated(
            self.values,
            self.scores,
            self.ape,
            self.state_values,
            self.state_scores,
            self.metadata,
            self.pooled,
            ratio=self.spec.ratio,
        )
        self.normalize(self.pooled)
        if not self.shared_slots:
            positions = self.metadata.positions
            self.emitted.copy_((positions >= 0) & ((positions + 1) % self.spec.ratio == 0))
            self.slots.copy_(torch.where(self.emitted, self.destinations, -1))
        if not self.deferred:
            self.commit(self.metadata.lengths)
        return self.output

    def commit(self, counts, records=None, metadata=None):
        values, scores = (self.values, self.scores) if records is None else records
        commit_gated(values, scores, self.state_values, self.state_scores,
                     self.metadata if metadata is None else metadata, counts)
