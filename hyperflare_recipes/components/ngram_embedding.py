# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash n-gram memory lookup over the K=4 MUL1 trellis host table.

The table is the ExLlamaV3 ``exl3_ngram_trellis`` format: one 25-int16 ring per
96-dim head row (FP16 scale word, then a tail-biting 4-bit symbol bitstream).
The checkpoint supplies per-layer head offsets/moduli, two multipliers, a
per-head bias ``[16, 96]``, and a token ``lookup_table``. A position whose
shifted n-gram window crosses the segment start reads ``pad_id``; the forward
also zeroes the stream addition at padding positions.
"""

from dataclasses import dataclass

import torch

# ExLlamaV3 ``exl3_ngram_trellis`` row geometry. Kept as literals so this module
# imports without the b12x Engram kernels; see _b12x_ngram().
NGRAM_HEAD_DIM = 96
NGRAM_HEADS = 16
NGRAM_WORDS = 25


def _b12x_ngram():
    """Import the b12x Engram n-gram kernels, or fail with the fix."""
    try:
        from b12x.sequence.engram import _ngram as kernels
    except ImportError as exc:
        raise RuntimeError(
            "Hy4.1 Engram n-gram needs b12x.sequence.engram._ngram "
            "from local-inference-lab/flashinfer@main"
        ) from exc
    return kernels

__all__ = [
    "NGRAM_HEAD_DIM",
    "NGRAM_HEADS",
    "NGRAM_WORDS",
    "PreparedNgramTable",
    "build_ngram_windows",
    "lookup_rows",
]


def build_ngram_windows(input_ids: torch.Tensor, pad_id: int, *, max_order: int = 3) -> torch.Tensor:
    """Return shifted token windows ``[tokens, max_order]`` (current token first)."""
    if input_ids.ndim != 1 or input_ids.dtype != torch.int64:
        raise ValueError("input_ids must be int64 [tokens]")
    count = int(input_ids.shape[0])
    windows = torch.full((count, max_order), int(pad_id), dtype=torch.int64, device=input_ids.device)
    for offset in range(max_order):
        if offset == 0:
            windows[:, 0] = input_ids
        elif count > offset:
            windows[offset:, offset] = input_ids[: count - offset]
    return windows


@dataclass(frozen=True)
class PreparedNgramTable:
    """One Engram layer's table shard plus hash parameters."""

    table: torch.Tensor
    bias: torch.Tensor
    multipliers: torch.Tensor
    offsets: torch.Tensor
    sizes: torch.Tensor
    lookup_table: torch.Tensor | None = None
    row_start: int = 0
    row_end: int = 0
    pad_id: int = 120002
    raw_pad_id: int | None = None  # set in __post_init__ to the unmapped input pad id

    def __post_init__(self):
        if self.table.ndim != 2 or self.table.shape[1] != NGRAM_WORDS or self.table.dtype != torch.int16:
            raise ValueError("table must be int16 [rows, 25]")
        if tuple(self.bias.shape) != (NGRAM_HEADS, NGRAM_HEAD_DIM):
            raise ValueError("bias must be [16, 96]")
        if self.multipliers.numel() != 3 or self.offsets.numel() != 16 or self.sizes.numel() != 16:
            raise ValueError("hash geometry requires 3 multipliers and 16 offsets/sizes")
        end = int(self.table.shape[0]) if self.row_end == 0 else int(self.row_end)
        if not 0 <= int(self.row_start) <= end <= int(self.table.shape[0]):
            raise ValueError("row shard bounds exceed the table")
        object.__setattr__(self, "row_end", end)
        # ``raw_pad_id`` keeps the unmapped checkpoint token id (history defaults
        # and masking compare raw ids against it); ``pad_id`` becomes its image
        # under ``lookup_table``, which ``map_ids`` returns for n-gram hashing.
        object.__setattr__(self, "raw_pad_id", int(self.pad_id))
        if self.lookup_table is not None:
            table_len = int(self.lookup_table.shape[0])
            if 0 <= int(self.pad_id) < table_len:
                object.__setattr__(self, "pad_id",
                                   int(self.lookup_table[int(self.pad_id)].item()))

    def map_ids(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Apply the checkpoint token map; return ``(mapped_ids, mapped_pad_id)``.

        The published checkpoint compresses vocabulary ids through ``lookup_table``
        before hashing its n-gram multipliers were drawn against the compressed
        vocabulary size (``max(lookup_table) + 1``). ``__post_init__`` maps ``pad_id``
        through the same table once at construction time (graph-safe: no host sync in
        the forward) and keeps the unmapped input id as ``raw_pad_id`` (what history
        defaults and masking compare against). Without a lookup table the ids pass
        through.
        """
        ids = input_ids.to(torch.int64)
        pad_value = int(self.pad_id)
        if self.lookup_table is None:
            return ids, pad_value
        table = self.lookup_table.to(device=ids.device, dtype=torch.int64)
        table_len = int(table.shape[0])
        in_table = (ids >= 0) & (ids < table_len)
        mapped = torch.where(in_table, table[ids.clamp(0, max(table_len - 1, 0))],
                             torch.full_like(ids, pad_value))
        return mapped, pad_value

    def hashes(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 1 or input_ids.dtype != torch.int64:
            raise ValueError("input_ids must be int64 [tokens]")
        ids, pad_value = self.map_ids(input_ids)
        windows = build_ngram_windows(ids, pad_value)
        return _b12x_ngram().ngram_hash(windows, self.multipliers, self.offsets, self.sizes, pad_id=pad_value)

    def lookup(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return BF16 ``[tokens, 16*96]`` embeddings for every n-gram head."""
        hashes = self.hashes(input_ids)
        return _b12x_ngram().ngram_dequant(self.table, hashes, self.bias, row_start=int(self.row_start),
                                            row_end=int(self.row_end), table_rows=int(self.table.shape[0]))


def lookup_rows(table: PreparedNgramTable, hashes: torch.Tensor) -> torch.Tensor:
    """Decode explicit ``[tokens, 16]`` global row ids."""
    return _b12x_ngram().ngram_dequant(table.table, hashes, table.bias, row_start=int(table.row_start),
                                       row_end=int(table.row_end), table_rows=int(table.table.shape[0]))
