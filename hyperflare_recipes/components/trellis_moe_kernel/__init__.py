# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load the CUDA extension for coupled TrellisMX projections before capture."""

from __future__ import annotations

from functools import cache
import hashlib
from pathlib import Path


@cache
def initialize(cache_dir: str, device: int, world_size: int = 1, derived: bool = False):
    import torch
    from torch.utils.cpp_extension import load

    if world_size not in (1, 2):
        raise ValueError("TrellisMX direct projection requires TP1 or TP2")
    width = f"-DFLARE_TRELLIS_INTERMEDIATE={2304 // world_size}"
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the TrellisMX projection extension before capture")
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) not in ((12, 0), (12, 1)):
            raise RuntimeError("TrellisMX projections require SM120 or SM121")
        arch = f"{major}{minor}a"
        flags = [width, "-O3", "-std=c++20", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                 f"-gencode=arch=compute_{arch},code=sm_{arch}"]
        root = Path(__file__).parent / "csrc"
        sources = [root / "bindings.cpp", root / "experts.cu"]
        cflags = [width]
        headers = []
        if derived:
            sources.append(root / "derived.cu")
            headers = [root / name for name in ("derived.cuh", "derived_launch.cuh", "derived_bindings.cuh")]
            flags.append("-DFLARE_DERIVED_SCALES")
            cflags.append("-DFLARE_DERIVED_SCALES")
        digest = hashlib.sha256()
        routes = root.parents[1] / "tiered_moe_kernel" / "csrc" / "routes.cuh"
        scheduler = "single_pass.cuh" if world_size == 1 else "sharded_pass.cuh"
        for path in [*sources, *headers, root / "launch.cuh", root / "decode.cuh", root / scheduler,
                     routes, routes.with_name("arrival.cuh")]:
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
        digest.update(f"{torch.__version__}|{torch.version.cuda}|{flags}".encode())
        build = Path(cache_dir) / "trellis-experts" / digest.hexdigest()
        build.mkdir(parents=True, exist_ok=True)
        return load(
            name=f"flare_trellis_experts_{digest.hexdigest()[:16]}",
            sources=[str(path) for path in sources],
            extra_cflags=cflags,
            extra_cuda_cflags=flags,
            build_directory=str(build),
            verbose=False,
        )
