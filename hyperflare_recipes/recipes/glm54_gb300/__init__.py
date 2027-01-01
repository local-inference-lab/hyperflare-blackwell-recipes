# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 SM103 + Grace Parallax recipe (native FP8 D576 KV, 4-bit inline CSF, image & video vision)."""

from .config import Glm54Config
from .recipe import Glm54Parameters, RECIPE

__all__ = ["Glm54Config", "Glm54Parameters", "RECIPE"]
