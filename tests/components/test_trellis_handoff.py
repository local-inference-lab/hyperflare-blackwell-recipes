# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the prompt transfer bounds without a CUDA device."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_prompt_transfer_bounds(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++17 compiler")
    src = Path(__file__).with_suffix(".cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    exe = tmp_path / "handoff"
    subprocess.run([compiler, "-std=c++17", "-pipe", "-I", include, src, "-o", exe], check=True)
    subprocess.run([exe], check=True)
