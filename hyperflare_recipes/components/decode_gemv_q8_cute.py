# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 Q8_0 dense decode GEMV with a deep programmatic-dependent-launch prologue.

One decode step reads the dense weight group of every layer once, so a Q8_0
projection of that group is a bandwidth-bound read of an immutable weight tile
followed by a tiny activation vector. The launch also sits in a serial chain of
small kernels, and the part of its work that is independent of its producer is
the whole weight read.

The SM120 kernel in ``q8cute_kernel`` runs that part before it resolves the
producer dependency: it prefetches the Q8_0 payload and FP16 block bases of its
own column slice into L2 with ``cp.async.bulk.prefetch.L2.global``, takes its
first Q8_0 cell and block base into registers, and only then executes
``griddepcontrol.wait``. After its stores are visible it fires
``griddepcontrol.launch_dependents``, so the next kernel of the chain may start
early. The launch carries ``CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION``,
the dependent side of programmatic dependent launch.

The kernel consumes b12x's resident Q8_0 storage unchanged (INT8 payload tiles
and FP16 block bases), writes BF16 rows, and keeps no partial-output buffer, so a
projection stays one launch at every output width. One and two rows run the
scalar launch, which decodes every payload value it reads. Three to six rows run
the tensor-core launch, which decodes each Q8_0 cell into the BF16 fragments of a
16x8x16 tensor-core dot and accumulates the whole round from one read of the
tile; the tactic table below records which launch ships for each row range and
``tactic_heuristic`` covers the shapes the table does not name.

A projection whose output width cannot fill the device at one CTA per column tile
additionally splits the inner dimension over several CTAs (``splits``): the
splits of a column tile publish FP32 column sums, and the CTA that arrives last
for that tile sums them in ascending order and writes the BF16 rows. The
reduction runs in the same launch, so a projection is still one launch and one
kernel, and the ascending sum makes the product independent of which CTA arrived
last.

``tests/components/test_q8_gemv_cute_cuda.py`` bounds the result of every shipped
row count against a float64 reference computed from the packed weight, replays it
from a CUDA graph, and compares it with the Q8_0 A16 plan b12x prepares for the
same shapes.
"""

from __future__ import annotations

import torch

from ignition.preparation.tensor_metadata import record_numeric_tensor

# Decode row counts: the prepared graphs run one to eight rows.
MAX_ROWS = 8
# Below this many output columns one launch cannot occupy the device.
MIN_COLUMNS = 512
# Q8_0 stores one FP16 block base and 32 INT8 values per block.
BLOCK_WEIGHTS = 32
# The output width of a Q8_0 value tile: 128 columns when the width is aligned,
# 8 otherwise. It is the geometry b12x's resident packing uses.
ALIGNED_COLUMNS = 128
UNALIGNED_COLUMNS = 8

# Deep-prologue bits: the work a launch runs before it resolves its programmatic
# dependency. Prefetching an inner block whose demand load follows immediately reads
# it twice, so the halves and the block-base plane are separable and measured.
PROLOGUE_HEAD = 1
PROLOGUE_TAIL = 2
PROLOGUE_BASES = 4
PROLOGUE_CELL = 8
PROLOGUE_CELL2 = 16
# The v6 payload stage: the CTA's whole immutable Q8_0 slice (every inner block of
# its columns and the block bases) moves into shared memory before the dependency
# wait, so the wait covers the activation row only. It is the first prologue bit
# whose work is large enough to cover a heavy producer's tail.
PROLOGUE_STAGE = 32
# The prepared prologue of the decode shapes: the measured cell preload plus the
# whole-slice stage. The stage is the part of the launch's work that a heavy producer
# tail can actually cover.
STAGED_PROLOGUE = PROLOGUE_CELL | PROLOGUE_STAGE
# The inner-dimension split of a launch: how many CTAs reduce one column tile, each
# over its own contiguous block range. One is the unsplit launch.
SPLITS_NONE = 1
# The cell preload on its own: the measured prologue work that costs nothing at any
# producer tail, and the fallback for a shape whose staged slice does not fit.
DEEP_PROLOGUE = PROLOGUE_CELL

# Signal placements of `griddepcontrol.launch_dependents` (kernel-side v6 knob).
# `end` is the v5 placement, after the stores; `early` fires once the last activation
# read is done; `entry` fires as soon as the grid is resident. The memory contract
# is the dependent's `griddepcontrol.wait` in all three, so the placement only moves
# the launch of the dependent, never the visibility of these stores.
SIGNAL_END = 0
SIGNAL_EARLY = 1
SIGNAL_ENTRY = 2


# The prepared launch geometry per (rows, inner, columns), with (columns per CTA,
# threads per CTA, programmatic dependent launch, prologue mask, signal placement,
# inner splits). The keys are the Inkling 2 Mini dense group and its target head,
# measured on an SM120 device (RTX PRO 4500 Blackwell); `tactic_heuristic` covers
# every other shape. One and two rows run the scalar launch with the cell preload
# before the dependency wait and an early signal. Three to six rows run the
# tensor-core launch, which loads its fragments per inner step and therefore ships
# no cell preload: the three-row rows signal at entry because their placement is
# decided by the chain of launches a round issues, and four to six rows signal after
# their stores.
#
# The split count and the thread geometry of the narrow rows are the fastest
# measured launches of those widths: three splits of the 1024- and 1056-column scalar
# rows, and 128 threads instead of 256 on the 2304-column scalar row. Wider rows and
# the target head keep the split off, because they already launch enough CTAs and a
# split only adds a partial-sum plane and an arrival round per tile.
#
# The target head stays on the streamed eight-column geometry. Its 464 MiB read is
# the one dense launch that reaches the device's measured read bandwidth (0.78 TB/s,
# the same 0.77 TB/s a full-tensor reduction of this card reaches), so widening the
# CTA or staging the slice cannot shorten it: every measured wider or staged variant
# of the head is between equal and 20 % slower.
_TACTICS: dict[tuple[int, int, int], tuple[int, int, bool, int, int, int]] = {
    (1, 2304, 1024): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, 3),
    (1, 2304, 1056): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, 3),
    (1, 2304, 2304): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (1, 2304, 3072): (16, 256, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (1, 2304, 6552): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (1, 2304, 8600): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (1, 2304, 201024): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (2, 2304, 1024): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, 3),
    (2, 2304, 1056): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, 3),
    (2, 2304, 2304): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (2, 2304, 3072): (16, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (2, 2304, 6552): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (2, 2304, 8600): (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    (2, 2304, 201024): (16, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE),
    # The multi-row launches are the measured tensor-core geometry of the same widths:
    # eight output columns per warp over eight inner ranges, no cell preload, and the
    # dependent attribute for an overlapped chain. A three-row round is a chain of 172
    # of these launches that reads 1.2 GiB of dense weight, so the placement of the
    # dependent launch is decided by the chain rather than by one launch: the entry
    # placement shortens the measured group by 3 % and leaves the product
    # bit-identical.
    (3, 2304, 1024): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 1056): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 2304): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 3072): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    # The output projection of the decode attention reads the 3072-wide head output
    # as its inner dimension, which the heuristic served with the same geometry.
    (3, 3072, 2304): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 6552): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 8600): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (3, 2304, 201024): (8, 256, True, 0, SIGNAL_ENTRY, SPLITS_NONE),
    (4, 2304, 1024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 1056): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 2304): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 3072): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 6552): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 8600): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (4, 2304, 201024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 1024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 1056): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 2304): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 3072): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 6552): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 8600): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (5, 2304, 201024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 1024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 1056): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 2304): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 3072): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 6552): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 8600): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
    (6, 2304, 201024): (8, 256, True, 0, SIGNAL_END, SPLITS_NONE),
}


# Decode row counts this kernel is selected for: one and two rows run the scalar
# launch, three to six rows the tensor-core launch whose fragments accumulate the
# whole round from one read of the weight tile.
SELECTED_ROWS = (1, 2, 3, 4, 5, 6)
# The row count at which a launch stops being the scalar one.
SCALAR_ROWS = 2
# The tensor-core families: eight columns per sub-tile, over the warps that split
# the inner dimension of that sub-tile.
MULTI_ROW_TACTICS = ((8, 32), (8, 128), (8, 256), (16, 128), (16, 256), (32, 512))


def column_tile(columns: int) -> int:
    """The value tile of this output width: 128 columns, or 8 for unaligned widths."""
    return ALIGNED_COLUMNS if columns % ALIGNED_COLUMNS == 0 else UNALIGNED_COLUMNS


@torch.library.custom_op("flare::q8_gemv_cute", mutates_args=("output", "partials", "arrivals"))
def _q8_gemv_cute(source: torch.Tensor, values: torch.Tensor, bases: torch.Tensor,
                  output: torch.Tensor, partials: torch.Tensor, arrivals: torch.Tensor,
                  columns: int, threads: int, pdl: bool, prologue: int, signal: int,
                  grid_cap: int, splits: int, kernel_cache: str = "") -> None:
    """Launch one prepared SM120 Q8_0 GEMV on the current stream.

    The launch is a registered operator rather than a direct extension call
    because a compiled forward is traced in a compiler worker, where the native
    extension module is a process-local resource that tracing may not touch. The
    worker records the operator; the owning process runs its body during warmup
    and capture, where the prepared extension is loaded.

    `partials` and `arrivals` are the split-K workspace of this projection, which
    the kernel writes and reduces inside the launch; an unsplit projection passes
    empty tensors, and the kernel reads neither.
    """
    from .q8cute_kernel import initialize, loaded

    library = loaded()
    if library is None:
        # A forward replayed from an AOT-compiled artifact or from an unpickled
        # projection runs this body in a process that has not built the extension.
        # Preparing it here is the lazy restore; `initialize` still refuses during
        # CUDA graph capture, so a captured forward requires preparation beforehand.
        from pathlib import Path

        library = initialize(
            kernel_cache=Path(kernel_cache) if kernel_cache else None,
            device=source.device,
        )
    library.q8_gemv(source, values, bases, output, int(columns), int(threads), bool(pdl),
                    int(prologue), int(signal), int(grid_cap), 0, int(splits),
                    partials.data_ptr(), arrivals.data_ptr(), partials.numel(), arrivals.numel())


@_q8_gemv_cute.register_fake
def _fake_q8_gemv_cute(source, values, bases, output, partials, arrivals, columns, threads,
                       pdl, prologue, signal, grid_cap, splits, kernel_cache=""):
    pass


def cute_supported(source: torch.Tensor, weight, output: torch.Tensor,
                   bias: torch.Tensor | None = None) -> bool:
    """Whether the SM120 Q8_0 cute GEMV implements this projection."""
    from .q8cute_kernel import supported as device_supported

    if bias is not None or getattr(weight, "codec", None) != "q8_0":
        return False
    values, bases = getattr(weight, "values", None), getattr(weight, "metadata", None)
    if values is None or bases is None:
        return False
    if any(tensor.dtype is not torch.bfloat16 or tensor.device.type != "cuda"
           for tensor in (source, output)):
        return False
    if not (source.device == output.device == values.device == bases.device):
        return False
    if any(not tensor.is_contiguous() for tensor in (source, output, values, bases)):
        return False
    if source.ndim != 2 or output.ndim != 2:
        return False
    rows, inner = source.shape
    columns = weight.out_features
    if rows not in SELECTED_ROWS or inner % BLOCK_WEIGHTS:
        return False
    if weight.in_features != inner or output.shape != (rows, columns):
        return False
    if values.dtype is not torch.uint8 or bases.dtype is not torch.uint8:
        return False
    if bases.shape != (inner // BLOCK_WEIGHTS, columns, 2):
        return False
    if values.numel() != columns * inner:
        return False
    if not MIN_COLUMNS <= columns <= 1 << 20 or columns % UNALIGNED_COLUMNS:
        return False
    return device_supported(source.device)


def tactic(rows: int, inner: int, columns: int) -> tuple[int, int, bool, int, int, int]:
    """The prepared launch of one Q8_0 cute GEMV.

    The tuple is (columns per CTA, threads per CTA, programmatic dependent launch,
    prologue mask, signal placement, inner splits). Prologue bit 0 prefetches the first
    half of the inner blocks, bit 1 the second half, bit 2 the block bases, bit 3 loads
    the first Q8_0 cell of every thread into registers before `griddepcontrol.wait`, bit
    4 the second, and bit 5 stages the CTA's whole immutable slice into shared memory
    before that wait. The signal placement selects where the launch publishes its own
    dependents: 0 after its stores, 1 after its last activation read, 2 at entry. The
    split count divides the inner dimension over that many CTAs per column tile, which
    the kernel reduces inside the same launch; one is the unsplit launch. Only legal
    geometries are returned: the columns per CTA divide the output width, the threads
    divide into a power-of-two number of inner block groups, and a split owns at least
    one inner block.
    """
    key = (int(rows), int(inner), int(columns))
    prepared = _TACTICS.get(key)
    if prepared is not None:
        return prepared
    return tactic_heuristic(rows, inner, columns)


def tactic_heuristic(rows: int, inner: int, columns: int) -> tuple[int, int, bool, int, int, int]:
    """A legal launch geometry for a shape outside the measured table.

    The measured widths put one column per thread over 128 to 256 threads of four to
    sixteen inner-block groups closest to the device's read bandwidth, and lose two to
    three microseconds with 512 threads. The candidates are ordered that way, so a
    width the table does not name still gets the family the sweep selected, with the
    prologue and signal placement the pair-chain sweep selected for the decode
    widths. A width outside the table keeps the unsplit launch: which split count is
    worth its partial-sum plane depends on the output width, and that is a measurement
    rather than a rule. A round wider than two rows selects the tensor-core family of
    eight inner ranges per column tile over the eight-column sub-tile.
    """
    inner_blocks = inner // BLOCK_WEIGHTS
    if rows > SCALAR_ROWS:
        # A multi-row launch keeps the measured eight-column sub-tile over eight inner
        # ranges: that family serves every width the table does not name, and the
        # inner dimension of a decode projection has the blocks for it.
        ranges = 8
        threads = 32 * ranges
        if inner_blocks >= ranges:
            return 8, threads, True, 0, SIGNAL_END, SPLITS_NONE
        return 8, 32, True, 0, SIGNAL_END, SPLITS_NONE
    for per_cta, threads in ((8, 128), (8, 256), (16, 128), (16, 256), (32, 256), (32, 128)):
        if columns % per_cta or threads // per_cta > inner_blocks:
            continue
        return per_cta, threads, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE
    return 8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLITS_NONE


class Q8CuteProjection:
    """One launch for a decode-sized Q8_0 projection over b12x's packed weight.

    The kernel reads the INT8 payload and the FP16 block bases of the resident Q8_0
    storage directly, so no dequantized copy exists and the projection owns no b12x
    plan, and one launch covers the whole inner dimension. `prepare_projection`
    selects this launch for an explicit `a16` Q8_0 projection of one to six rows with
    at least 512 output columns and no bias on an SM120 device, and
    `WidenedQuantizedProjection` selects it for a Q8_0 vocabulary shard whose BF16
    rows it widens into FP32 logits; every other shape keeps the b12x blockscaled plan.
    """

    def __init__(self, source: torch.Tensor, weight, output: torch.Tensor, *, name: str,
                 kernel_cache=None) -> None:
        from .q8cute_kernel import initialize

        if source.ndim != 2 or source.shape[1] != weight.in_features:
            raise ValueError(f"{name}: the SM120 Q8_0 GEMV reads rows of the packed inner dimension")
        if weight.in_features % BLOCK_WEIGHTS:
            raise ValueError(f"{name}: the Q8_0 GEMV inner dimension must contain complete blocks")
        self.rows = int(source.shape[0])
        if not 1 <= self.rows <= MAX_ROWS:
            raise ValueError(f"{name}: the SM120 Q8_0 GEMV reads one to {MAX_ROWS} rows, got {self.rows}")
        self.columns, self.inner = weight.out_features, weight.in_features
        self.kernel_cache = None if kernel_cache is None else str(kernel_cache)
        if output is not None and (tuple(output.shape) != (self.rows, self.columns)
                                   or output.dtype is not torch.bfloat16):
            raise ValueError(f"{name}: the bound output must be ({self.rows}, {self.columns}) of BF16")
        self.name, self.device = name, source.device
        # The extension is a process-local native module, so it is prepared here
        # before any capture and dropped by `__getstate__` for a serialized forward.
        self.library = initialize(kernel_cache, device=source.device)
        self.weight, self.output = weight, output
        # The payload and bases are the export dependencies of the projection.
        record_numeric_tensor(weight.values)
        record_numeric_tensor(weight.metadata)
        self.values = weight.values.view(torch.int8)
        self.bases = weight.metadata.view(torch.float16)
        self.geometry = tactic(self.rows, self.inner, self.columns)
        if self.columns % self.geometry[0]:
            raise ValueError(f"{name}: the prepared Q8_0 GEMV tactic does not divide the output width")
        # The split-K workspace of this projection: the FP32 partial plane one CTA's
        # column tile sums, and the arrival counters that elect the reducing CTA. It is
        # prepared storage, so a replay only writes it. A projection that splits must not
        # be launched twice in immediate succession: two launches sharing one partial
        # plane overlap under a programmatic dependent launch, and the second would
        # overwrite the plane the first is still reducing. A prepared graph launches
        # every projection once per token.
        self.splits = int(self.geometry[5])
        if self.splits > 1:
            partial_count, tile_count = self.library.split_workspace_shape(
                self.rows, self.columns, int(self.geometry[0]), self.splits)
            self.partials = torch.zeros(partial_count, dtype=torch.float32, device=source.device)
            self.arrivals = torch.zeros(tile_count, dtype=torch.int32, device=source.device)
        else:
            self.partials = torch.empty(0, dtype=torch.float32, device=source.device)
            self.arrivals = torch.empty(0, dtype=torch.int32, device=source.device)

    def __getstate__(self):
        """Serialize the projection without the process-local native extension.

        `initialize` returns a module the C++ extension loader built, and no pickle
        can carry it. A serialized forward that replays in a process without the
        extension reaches the launch anyway: `_q8_gemv_cute` builds it when its
        process has not done so.
        """
        state = dict(self.__dict__)
        state["library"] = None
        return state

    def _validate_source(self, source: torch.Tensor, target_device: torch.device | None = None) -> None:
        """Reject a source this prepared launch cannot read."""
        if target_device is None:
            target_device = self.device
        if source.dtype is not torch.bfloat16 or source.device.type != "cuda":
            raise ValueError("the SM120 Q8_0 GEMV reads a BF16 CUDA source")
        if source.device != target_device:
            raise ValueError("the source must live on the prepared device")
        if self.partials is not None and self.partials.device != source.device:
            raise ValueError("the split-K partials workspace must live on the source device")
        if self.arrivals is not None and self.arrivals.device != source.device:
            raise ValueError("the split-K arrivals workspace must live on the source device")
        if not source.is_contiguous():
            raise ValueError("the SM120 Q8_0 GEMV reads a contiguous source")
        if tuple(source.shape) != (self.rows, self.inner):
            raise ValueError(f"the SM120 Q8_0 GEMV reads {self.rows} rows of {self.inner} values")

    def _validate_weight(self, weight, source: torch.Tensor) -> None:
        """Reject a substituted weight that is not the prepared Q8_0 storage."""
        if getattr(weight, "codec", None) != "q8_0":
            raise ValueError("a substituted weight must be Q8_0 block storage")
        if (weight.out_features, weight.in_features) != (self.columns, self.inner):
            raise ValueError("a substituted weight must keep the prepared projection geometry")
        values, bases = weight.values, weight.metadata
        if values.dtype is not torch.uint8 or bases.dtype is not torch.uint8:
            raise ValueError("the Q8_0 storage of a substituted weight is not uint8 block payload")
        if (bases.shape != (self.inner // BLOCK_WEIGHTS, self.columns, 2)
                or values.numel() != self.columns * self.inner):
            raise ValueError("the Q8_0 storage of a substituted weight does not match the prepared geometry")
        if not (values.is_contiguous() and bases.is_contiguous()):
            raise ValueError("the Q8_0 storage of a substituted weight must be contiguous")
        if values.device != source.device or bases.device != source.device:
            raise ValueError("the Q8_0 storage of a substituted weight must live on the source device")

    def runner(self, source: torch.Tensor, values: torch.Tensor, bases: torch.Tensor,
               output: torch.Tensor) -> None:
        """Launch this projection on the current stream."""
        columns, threads, pdl, prologue, signal, splits = self.geometry
        _q8_gemv_cute(source, values, bases, output, self.partials, self.arrivals, columns,
                      threads, bool(pdl), int(prologue), int(signal), 0, int(splits),
                      str(self.kernel_cache) if getattr(self, "kernel_cache", None) else "")

    def _release_weight(self) -> None:
        self.weight = None
        self.values = None
        self.bases = None

    def functional(self, *, session, release_weight=False):
        """Allocate the projection result inside each forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if release_weight:
            from ignition.preparation.tuning import register_finalizer

            register_finalizer(session, self._release_weight)
        return self

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None,
                 *, weight=None) -> torch.Tensor:
        from .linear import _resolve_projection_output

        if weight is not None:
            self._validate_weight(weight, source)
            values = weight.values.view(torch.int8)
            bases = weight.metadata.view(torch.float16)
        else:
            if self.values is None or self.bases is None:
                raise ValueError("Q8CuteProjection weight was released; pass weight=... explicitly")
            values, bases = self.values, self.bases
        self._validate_source(source, values.device)
        output = _resolve_projection_output(
            self.output, getattr(self, "output_layout", None), output, source.device)
        self.runner(source, values, bases, output)
        return output
