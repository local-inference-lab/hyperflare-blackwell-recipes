# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Multimodal SM120 FLARE recipes for Nemotron-3.5 Embed & Rerank (1B / 8B NVFP4)."""

from .recipe import (
    EMBED_1B_RECIPE,
    EMBED_8B_RECIPE,
    RERANK_1B_RECIPE,
    RERANK_8B_RECIPE,
)

__all__ = [
    "EMBED_1B_RECIPE",
    "EMBED_8B_RECIPE",
    "RERANK_1B_RECIPE",
    "RERANK_8B_RECIPE",
]
