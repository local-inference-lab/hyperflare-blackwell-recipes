# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-rank speculative target filtering. Sampling and RNG reservations stay in FlashInfer."""

from functools import cache
import hashlib
from pathlib import Path

import torch


@cache
def initialize(device: int):
    from torch.utils.cpp_extension import load

    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare target sampling before CUDA graph capture")
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) not in ((12, 0), (12, 1)):
            raise RuntimeError("Target sampling requires SM120 or SM121")
        arch = f"{major}{minor}a"
        flags = ["-O3", "-std=c++20", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                 f"-gencode=arch=compute_{arch},code=sm_{arch}"]
        root = Path(__file__).parent / "csrc"
        sources = [root / "bindings.cpp", root / "distribution.cu"]
        digest = hashlib.sha256()
        for path in [*sources, root / "launch.cuh"]:
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
        digest.update(f"{torch.__version__}|{torch.version.cuda}|{flags}".encode())
        return load(
            name=f"flare_target_sampling_{digest.hexdigest()[:16]}",
            sources=[str(path) for path in sources],
            extra_cuda_cflags=flags,
            verbose=False,
        )


@torch.library.custom_op("flare::target_distribution",
                         mutates_args=("scores", "probabilities", "maximum", "valid", "workspace"))
def distribution(
    logits: torch.Tensor, histogram: torch.Tensor, candidates: torch.Tensor, slots: torch.Tensor,
    parameters: torch.Tensor, grammar: torch.Tensor, enabled: torch.Tensor, limits: torch.Tensor,
    generations: torch.Tensor, live: torch.Tensor, generation: torch.Tensor, status: torch.Tensor,
    top_k: torch.Tensor, indices: torch.Tensor | None, offsets: torch.Tensor | None,
    mask_index: torch.Tensor | None, masks: torch.Tensor | None, scores: torch.Tensor,
    probabilities: torch.Tensor, maximum: torch.Tensor, valid: torch.Tensor, workspace: torch.Tensor,
    running: int,
) -> None:
    initialize(logits.device.index).run(
        logits, histogram, candidates, slots, parameters, grammar, enabled, limits,
        generations, live, generation, status, top_k, indices, offsets, mask_index, masks,
        scores, probabilities, maximum, valid, workspace, running,
    )


@distribution.register_fake
def _distribution_fake(
    logits, histogram, candidates, slots, parameters, grammar, enabled, limits,
    generations, live, generation, status, top_k, indices, offsets, mask_index, masks,
    scores, probabilities, maximum, valid, workspace, running,
):
    return None
