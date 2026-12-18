# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120/SM121 CUDA parity tests for W4A8 canonical_presplit through DirectWeightLoader."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from b12x.preparation import PreparationSession

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.weights import DirectWeightLoader, supports_w4a8_canonical_presplit
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] != 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120/SM121 CUDA GPU",
)


def _write_checkpoint(path: Path, tensors: dict[str, torch.Tensor]):
    save_file(tensors, str(path / "weights.safetensors"))
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                "weight_map": {name: "weights.safetensors" for name in tensors},
            }
        )
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {},
                }
            }
        )
    )
    return inspect_indexed_checkpoint(path)


@pytest.mark.parametrize(
    "activation,w13_layout,inter,tokens",
    [
        ("silu", "w13", 128, 1),
        ("silu", "w13", 128, 16),
        ("silu", "w13", 192, 4),
        ("situ", "w31", 128, 4),
        ("relu2", "w13", 128, 4),
    ],
)
@torch.no_grad()
def test_w4a8_canonical_presplit_loader_and_prepared_experts_parity(
    tmp_path: Path, activation: str, w13_layout: str, inter: int, tokens: int
) -> None:
    """DirectWeightLoader + PreparedRoutedExperts matches standard pack numerically on SM120/SM121."""
    assert supports_w4a8_canonical_presplit()
    gen = torch.Generator(device="cpu").manual_seed(7000 + inter + tokens)
    num_experts = 4
    hidden = 256
    ungated = activation == "relu2"
    proj_names = ("up_proj", "down_proj") if ungated else ("up_proj", "gate_proj", "down_proj")

    tensors: dict[str, torch.Tensor] = {}
    for e in range(num_experts):
        for p in proj_names:
            rows, cols = (hidden, inter) if p == "down_proj" else (inter, hidden)
            tensors[f"experts.{e}.{p}.weight"] = torch.randint(
                0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen
            )
            tensors[f"experts.{e}.{p}.weight_scale"] = torch.randint(
                120, 134, (rows, cols // 32), dtype=torch.uint8, generator=gen
            )

    manifest = _write_checkpoint(tmp_path, tensors)
    prefixes = tuple(f"experts.{e}" for e in range(num_experts))
    device = torch.device("cuda:0")

    with DirectWeightLoader(manifest, device) as loader:
        exp_std = loader.load_fp4_experts(
            prefixes,
            hidden_size=hidden,
            intermediate_size=inter,
            format="mxfp4",
            activation_mode="a8",
            activation=activation,
            w13_layout=w13_layout,
            projection_names=proj_names,
            weight_pack="standard",
        )
        exp_default = loader.load_fp4_experts(
            prefixes,
            hidden_size=hidden,
            intermediate_size=inter,
            format="mxfp4",
            activation_mode="a8",
            activation=activation,
            w13_layout=w13_layout,
            projection_names=proj_names,
        )

    assert exp_std.w4a8_weight_pack == "standard"
    assert exp_default.w4a8_weight_pack == "canonical_presplit"

    source = (torch.randn((tokens, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ids = torch.randint(0, num_experts, (tokens, 2), dtype=torch.int32, generator=gen).to(device)
    weights = torch.full((tokens, 2), 0.5, dtype=torch.float32, device=device)

    def _run(experts, expected_pack: str) -> torch.Tensor:
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            prepared = PreparedRoutedExperts(
                source, experts, ids, weights, out, session=session, name="moe",
                weight_pack=expected_pack,
            )
            prepared()
            torch.cuda.synchronize()
        return out

    out_std = _run(exp_std, "standard").float()
    out_pre = _run(exp_default, "canonical_presplit").float()
    cos = torch.nn.functional.cosine_similarity(out_std.reshape(1, -1), out_pre.reshape(1, -1)).item()
    assert cos >= 0.9999, f"cosine similarity {cos} below 0.9999"
