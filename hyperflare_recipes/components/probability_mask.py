# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared masked stores into caller-owned verification probability buffers."""

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton

_MASK_BLOCK = 4096


@triton.jit
def _mask_probabilities(Source, Destination, Valid, Limits, Dummy,
                        COLUMNS: tl.constexpr, VOCAB: tl.constexpr,
                        LIMITED: tl.constexpr, LIMIT_OFFSET: tl.constexpr, BLOCK: tl.constexpr):
    row_col = tl.program_id(0)
    block = tl.program_id(1)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    if valid:
        value = tl.load(Source + offset, inside, other=0., eviction_policy="evict_first")
        tl.store(Destination + offset, value, inside)
    else:
        dummy = tl.load(Dummy + token, inside, other=0.)
        tl.store(Destination + offset, dummy, inside)


@triton.jit
def _mask_invalid_probabilities(
    Probabilities, Valid, Limits, Dummy,
    COLUMNS: tl.constexpr, VOCAB: tl.constexpr,
    LIMITED: tl.constexpr, LIMIT_OFFSET: tl.constexpr, BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    if valid:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    dummy = tl.load(Dummy + token, inside, other=0.)
    tl.store(Probabilities + offset, dummy, inside)


@triton.jit
def _mask_probabilities_inplace(
    Buffer, Valid, Limits,
    COLUMNS: tl.constexpr, VOCAB: tl.constexpr,
    LIMITED: tl.constexpr, LIMIT_OFFSET: tl.constexpr, BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    if valid:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    tl.store(Buffer + offset, (token == 0).to(tl.float32), inside)


class PreparedProbabilityMask:
    """Copy admitted columns and fill all others with a valid dummy distribution.

    Probability and destination tensors are contiguous FP32 views. The owner
    retains their storage and the row-validity, limit and dummy tensors through
    replay; validation of those operands belongs to the verification component.
    """

    def __init__(self, source, destination, valid, limits, dummy, *, limit_offset, outputs):
        self.source, self.destination = source, destination
        self.valid, self.limits, self.dummy = valid, limits, dummy
        self.limit_offset = limit_offset
        self.kernel = None
        begin, end = source.data_ptr(), source.data_ptr() + source.numel() * source.element_size()
        overlaps = any(source.numel() and output.numel() and source.device == output.device
            and begin < output.data_ptr() + output.numel() * output.element_size()
            and output.data_ptr() < end for output in outputs)
        # Explicit workspace views may overlap probability inputs. Preserve the
        # functional snapshot before the corresponding destination is written.
        self.snapshot = torch.empty_like(source) if overlaps else None
        self.prepared = False

    def prepare(self):
        batch, columns, vocab = self.source.shape
        self.prepared = True
        if not columns:
            return
        self.kernel = prepare_triton(_mask_probabilities,
            (self.source if self.snapshot is None else self.snapshot, self.destination, self.valid,
             self.valid if self.limits is None else self.limits, self.dummy),
            (batch * columns, triton.cdiv(vocab, _MASK_BLOCK), 1),
            COLUMNS=columns, VOCAB=vocab,
            LIMITED=self.limits is not None, LIMIT_OFFSET=self.limit_offset,
            BLOCK=_MASK_BLOCK, num_warps=8)

    def stage(self):
        if self.snapshot is not None:
            self.snapshot.copy_(self.source)

    def __call__(self):
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if self.kernel is not None:
            self.kernel()

    def run_disjoint(self, source, destination, valid, limits, dummy):
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if self.kernel is not None:
            args = (source, destination, valid, valid if limits is None else limits, dummy)
            launch_triton(self.kernel.kernel, self.kernel.compiled, args, self.kernel.grid,
                          **self.kernel.options)
