# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""JIT loader for SM103 vectorized 1-bit MXFP4-CSF scale expansion CUDA kernels."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from torch.utils.cpp_extension import load

_SRC = Path(__file__).with_name("mxfp4_csf_kernels.cu")


@cache
def load_mxfp4_csf_ext():
    """Compile and cache the SM103 MXFP4-CSF expansion CUDA extension."""
    return load(
        name="flare_sm103_mxfp4_csf",
        sources=[str(_SRC)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_103a"],
        verbose=False,
    )
