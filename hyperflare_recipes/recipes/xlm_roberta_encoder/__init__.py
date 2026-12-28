# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""XLM-RoBERTa-Large SM120 MXFP8 + FP8-FMHA encoder & cross-encoder Flare recipes."""

from .recipe import EMBED_RECIPE, RERANK_RECIPE

__all__ = ("EMBED_RECIPE", "RERANK_RECIPE")
