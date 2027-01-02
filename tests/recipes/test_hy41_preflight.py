# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash shard-header preflight: uniform K=4 routed experts and the Engram table format."""

from pathlib import Path
import os

import pytest
import torch

from hyperflare_recipes.recipes.hy41.config import ENGRAM_WEIGHT_LAYERS
from hyperflare_recipes.recipes.hy41.exl3 import (
    ENGRAM_TRELLIS_ROW_WIDTH,
    EXL3_MUL1_SENTINEL,
    _engram_table_bytes,
    _expert_trellis_bytes,
    inspect_exl3_layer_bits,
)

SNAPSHOT = os.environ.get("FLARE_HY41_EXL3_SNAPSHOT", "")
_HAS_SNAPSHOT = bool(SNAPSHOT) and (Path(SNAPSHOT) / "model.safetensors.index.json").is_file()


def test_routed_layer_headers_are_uniform_k4_mul1(tmp_path):
    latent = hidden = 32
    inter = 32
    trellis = torch.zeros((latent // 16, inter // 16, 64), dtype=torch.int16)
    tensors = {}
    for layer in range(1, 42):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.{layer}.mlp.experts.0.{proj}"
            tensors[f"{prefix}.trellis"] = trellis.clone() if proj != "down_proj" else trellis.transpose(0, 1).contiguous()
            tensors[f"{prefix}.suh"] = torch.ones(hidden, dtype=torch.float16)
            tensors[f"{prefix}.svh"] = torch.ones(inter, dtype=torch.float16)
            tensors[f"{prefix}.mul1"] = torch.tensor(EXL3_MUL1_SENTINEL - 2**32, dtype=torch.int32)
    root = tmp_path / "ckpt"
    root.mkdir()
    from safetensors.torch import save_file

    save_file(tensors, str(root / "model.safetensors"))
    bits = inspect_exl3_layer_bits(root, hidden_size=latent, intermediate_size=inter)
    assert bits is not None and bits[0] is None and set(bits[1:]) == {4}


def test_mixed_bitrate_and_layer0_experts_are_rejected(tmp_path):
    from safetensors.torch import save_file

    tensors = {}
    for layer in range(0, 42):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.{layer}.mlp.experts.0.{proj}"
            tensors[f"{prefix}.trellis"] = torch.zeros((2, 2, 64), dtype=torch.int16)
            tensors[f"{prefix}.suh"] = torch.ones(32, dtype=torch.float16)
            tensors[f"{prefix}.svh"] = torch.ones(32, dtype=torch.float16)
            tensors[f"{prefix}.mul1"] = torch.tensor(EXL3_MUL1_SENTINEL - 2**32, dtype=torch.int32)
    root = tmp_path / "layer0"
    root.mkdir()
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="layers.0"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)
    tensors["model.layers.9.mlp.experts.0.gate_proj.trellis"] = torch.zeros((2, 2, 96), dtype=torch.int16)
    root = tmp_path / "mixed"
    root.mkdir()
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="mixed-bitrate"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)


def test_engram_lookup_table_and_table_extent(tmp_path):
    import json
    from safetensors.torch import save_file

    config = {
        "text_config": {
            "engram_layer_head_vocab_sizes": {
                str(layer + 1): [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]]
                for layer in ENGRAM_WEIGHT_LAYERS
            }
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    table = {"model.layers.1.engram_layer.multi_head_embedding.embedding.trellis":
             torch.zeros((4, ENGRAM_TRELLIS_ROW_WIDTH), dtype=torch.int16)}
    save_file(table, str(tmp_path / "ngram_embedding.safetensors"),
              metadata={"format": "exl3_ngram_trellis", "K": "4", "codebook": "mul1", "row_dim": "96"})
    rows = sum(size for orders in config["text_config"]["engram_layer_head_vocab_sizes"].values()
               for order in orders for size in order)
    assert _engram_table_bytes(tmp_path) == rows * ENGRAM_TRELLIS_ROW_WIDTH * 2
    assert _expert_trellis_bytes(1536, 1536, 512, 4) * 41 == 74_289_512_448


@pytest.mark.skipif(not _HAS_SNAPSHOT, reason="set FLARE_HY41_EXL3_SNAPSHOT")
def test_published_hy41_routed_experts_are_uniform_k4():
    root = Path(SNAPSHOT)
    bits = inspect_exl3_layer_bits(root)
    assert bits is not None and bits[0] is None and set(bits[1:]) == {4}


@pytest.mark.skipif(not _HAS_SNAPSHOT, reason="set FLARE_HY41_EXL3_SNAPSHOT")
def test_published_hy41_dense_trellis_is_k5_and_k6():
    from hyperflare_recipes.recipes.hy41.exl3 import inspect_dense_trellis_bits

    dense = inspect_dense_trellis_bits(Path(SNAPSHOT))
    assert len(dense) == 593
    assert sorted(set(dense.values())) == [5, 6]
