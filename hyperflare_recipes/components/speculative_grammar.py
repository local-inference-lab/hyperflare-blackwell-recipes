# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bitmask width helper for per-position speculative grammar masks."""

from __future__ import annotations


def grammar_mask_words(vocab_size: int) -> int:
    """Return the number of 32-bit bitmask words required for ``vocab_size`` tokens."""
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    return (vocab_size + 31) // 32
