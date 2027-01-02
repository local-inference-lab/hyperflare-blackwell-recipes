# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Hy4.1-flash inspection: EXL3 byte estimator against shard headers and token budget.

Run ``python -m hyperflare_recipes.recipes.hy41.inspect --snapshot <dir> [--free-bytes N]``
to print the measured EXL3 device bytes, the 1M-token page budget, the host-VMM
spill pages needed by ``flare run --kv-cache-extend``, and the capture plan
summary. No CUDA device is touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .budget import token_budget
from .config import ModelConfig, PAGE_TOKENS
from .exl3 import estimate_exl3_checkpoint_bytes
from .recipe import RECIPE
from .capture_plan import capture_plan

__all__ = ["inspect_snapshot"]

# RTX PRO 6000 Blackwell Max-Q reported total (97,887 MiB).
DEFAULT_GPU_TOTAL_BYTES = 97887 << 20


def inspect_snapshot(snapshot: str | Path, *, free_bytes: int = DEFAULT_GPU_TOTAL_BYTES,
                     concurrency: int = 4, context: int | None = None) -> dict:
    """Return the measured EXL3 bytes, page budget, and capture plan summary for one snapshot."""
    root = Path(snapshot)
    raw = json.loads((root / "config.json").read_text())
    model_config = ModelConfig.from_dict(raw)
    estimate = estimate_exl3_checkpoint_bytes(root, raw, include_vision=False)
    declared = RECIPE.checkpoints[0]
    budget = token_budget(free_bytes, concurrency=concurrency, context=context)
    plan = capture_plan(model_config, max_concurrency=concurrency,
                        prefill_chunk=RECIPE.parameters.prefill_chunk)
    return {
        "recipe": RECIPE.name,
        "alias": declared.alias,
        "checkpoint_device_bytes": declared.device_bytes,
        "estimator_device_bytes": estimate.device_bytes_no_vision,
        "estimator_matches_declared": declared.device_bytes == estimate.device_bytes_no_vision,
        "estimator_breakdown": {
            "routed_experts_bytes": estimate.routed_experts_bytes,
            "expert_scale_bytes": estimate.expert_scale_bytes,
            "dense_backbone_bytes": estimate.dense_backbone_bytes,
            "dense_head_bytes": estimate.dense_head_bytes,
            "engr_head_bytes": estimate.engr_head_bytes,
            "engram_table_bytes_host_ram": estimate.engram_table_bytes,
        },
        "page_tokens": PAGE_TOKENS,
        "budget": budget.to_dict(),
        "capture_plan": {
            "layers": plan.layer_count,
            "graphs": plan.graph_count,
            "ready_layers": list(plan.ready_layers),
            "missing_kernels": [kernel.name for kernel in plan.missing_kernels],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True, help="local Hy4.1-flash EXL3 checkpoint root")
    parser.add_argument("--free-bytes", type=int, default=DEFAULT_GPU_TOTAL_BYTES,
                        help="free GPU bytes to plan for (default: RTX PRO 6000 Max-Q total)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--context", type=int, default=None)
    args = parser.parse_args(argv)
    print(json.dumps(inspect_snapshot(args.snapshot, free_bytes=args.free_bytes,
                                      concurrency=args.concurrency, context=args.context),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
