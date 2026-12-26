# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Calibration mode shared by the embedding and recurrent prediction heads."""


def calibration_mode(alpha: float, policy: str) -> int:
    if not alpha > 0.0:
        return 0
    return 2 if policy == "single-strict" else 1
