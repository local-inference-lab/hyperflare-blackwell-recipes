# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: MIT

"""Standalone SM103 NVFP4 MegaMoE component for single-GPU GB300 GLM-5.3 Parallax."""

from .glm53_megamoe import (
    Glm53MegaRuntime,
    MegaWeightsView,
    PreparedKuiperMegaLayer,
    PreparedKuiperMegaMoE,
)

__all__ = [
    "Glm53MegaRuntime",
    "MegaWeightsView",
    "PreparedKuiperMegaLayer",
    "PreparedKuiperMegaMoE",
]
