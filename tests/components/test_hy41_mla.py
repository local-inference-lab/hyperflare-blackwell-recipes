# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash MLA and compressed-indexer geometry checks and reference wiring."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.hy41_indexer import (
    HY41IndexerGeometry,
    compress_token_keys,
    indexer_selection,
    score_groups,
)
from hyperflare_recipes.components.hy41_mla import (
    HY41AttentionGeometry,
    apply_linear_gate,
    attention_output,
    checkpoint_weight_shapes,
)


def test_sparse_and_sliding_layer_geometry():
    sparse = HY41AttentionGeometry(hidden_size=3072, heads=32, has_indexer=True)
    sliding = HY41AttentionGeometry(hidden_size=3072, heads=64, has_indexer=False)
    assert sparse.q_b_cols == 32 * 256 and sliding.q_b_cols == 64 * 256
    assert sparse.kv_b_rows == 32 * 448 and sliding.kv_b_rows == 64 * 448
    assert sparse.o_proj_rows == 32 * 256
    shapes = {
        "q_a_proj": (1024, 3072),
        "q_b_proj": (8192, 1024),
        "kv_a_proj_with_mqa": (576, 3072),
        "kv_b_proj": (14336, 512),
        "o_proj": (3072, 8192),
        "linear_gate": (8192, 3072),
    }
    sparse.validate_checkpoint_shapes(shapes)
    shapes_sliding = dict(shapes, q_b_proj=(16384, 1024), kv_b_proj=(28672, 512),
                          o_proj=(3072, 16384), linear_gate=(16384, 3072))
    sliding.validate_checkpoint_shapes(shapes_sliding)
    with pytest.raises(ValueError, match="q_b_proj"):
        sparse.validate_checkpoint_shapes(shapes_sliding)
    with pytest.raises(ValueError, match="32 or 64"):
        HY41AttentionGeometry(hidden_size=3072, heads=16)
    with pytest.raises(ValueError, match="head_dim"):
        HY41AttentionGeometry(hidden_size=3072, heads=32, head_dim=512)


def test_linear_gate_and_output_projection_shape():
    pytest.importorskip(
        "b12x.attention.compressed_sparse_mla.hy41",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    gen = torch.Generator().manual_seed(0)
    attn = torch.randn(2, 32, 256, generator=gen)
    gate = torch.randn(2, 32, 256, generator=gen)
    proj = torch.randn(3072, 32 * 256, generator=gen) / 64
    out = attention_output(attn, gate, proj)
    assert out.shape == (2, 3072)
    expected = (attn * torch.sigmoid(gate)).reshape(2, -1) @ proj.t()
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="o_proj_weight"):
        attention_output(attn, gate, proj[:, :100])
    torch.testing.assert_close(apply_linear_gate(attn, gate), attn * torch.sigmoid(gate), rtol=0, atol=0)


def test_checkpoint_weight_shapes_extracts_attention_entries():
    state = {
        "q_a_proj": torch.zeros(1024, 3072),
        "o_proj": torch.zeros(3072, 8192),
        "input_layernorm": torch.zeros(3072),
    }
    assert checkpoint_weight_shapes(state) == {
        "q_a_proj": (1024, 3072),
        "o_proj": (3072, 8192),
    }


def test_indexer_geometry_and_checkpoint_shapes():
    geometry = HY41IndexerGeometry()
    shapes = {
        "query_projection": (2048, 1024),
        "token_key_projection": (128, 3072),
        "key_value_projection": (128, 128),
        "key_gate_projection": (128, 128),
        "head_weight_projection": (16, 3072),
        "key_norm": (128,),
        "token_key_norm": (128,),
        "intra_group_ape": (4, 128),
    }
    geometry.validate_checkpoint_shapes(shapes)
    assert geometry.kpool == 4 and geometry.topk == 2048 and geometry.heads == 16
    with pytest.raises(ValueError, match="intra_group_ape"):
        geometry.validate_checkpoint_shapes(dict(shapes, intra_group_ape=(2, 128)))
    assert (HY41IndexerGeometry().kpool * HY41IndexerGeometry().group_topk) == 2048


def _selection_case():
    gen = torch.Generator().manual_seed(1)
    tokens = 24  # 6 groups of 4
    token_keys = torch.randn(tokens, 128, generator=gen) / 4
    value_proj = torch.randn(128, 128, generator=gen) / 16
    gate_proj = torch.randn(128, 128, generator=gen) / 16
    position_bias = torch.randn(4, 128, generator=gen) / 4
    key_norm = torch.randn(128, generator=gen) * 0.1 + 1
    groups = compress_token_keys(token_keys, value_proj, gate_proj, position_bias, key_norm)
    assert groups.shape == (6, 128)
    q = torch.randn(2, 16, 128, generator=gen) / 4
    head_w = torch.randn(16, 3072, generator=gen) / 64
    # head weights are per row in the b12x op; project hidden states first.
    hidden = torch.randn(2, 3072, generator=gen) / 16
    row_weights = hidden @ head_w.t()
    scores = score_groups(q, row_weights, groups)
    assert scores.shape == (2, 6)
    selection = indexer_selection(q, torch.tensor([7, 4]), groups, row_weights)
    assert selection.indices.shape == (2, 2048)
    # own group tokens are present and padding is -1 past the context.
    assert 4 in selection.indices[0].tolist() and 7 in selection.indices[0].tolist()
    assert selection.indices[1, -1].item() == -1


def test_indexer_selection_budget_and_pool_shapes():
    pytest.importorskip(
        "b12x.attention.dsa_indexer.hy41_kpool",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--selection-case"],
                            env=env, text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__" and "--selection-case" in sys.argv:
    _selection_case()


def test_geo_literals_match_b12x_kernel_constants_when_importable():
    """The module-local geometry literals must equal the b12x kernel module constants.

    They are literals so the components import without the Hy4.1 kernels; this
    parity check keeps them from drifting if the kernels ever change.
    """
    hy41 = pytest.importorskip(
        "b12x.attention.compressed_sparse_mla.hy41",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    kpool = pytest.importorskip(
        "b12x.attention.dsa_indexer.hy41_kpool",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    ngram = pytest.importorskip(
        "b12x.sequence.engram._ngram",
        reason="requires local-inference-lab/flashinfer@main (b12x Engram kernels)",
        exc_type=ImportError,
    )
    import hyperflare_recipes.components.hy41_mla as mla
    import hyperflare_recipes.components.hy41_indexer as idx
    import hyperflare_recipes.components.ngram_embedding as nge

    for name in ("HEAD_DIM", "KV_LORA_RANK", "QK_NOPE_HEAD_DIM", "QK_ROPE_HEAD_DIM", "V_HEAD_DIM"):
        assert getattr(mla, name) == getattr(hy41, name), name
    for name in ("INDEX_HEADS", "INDEX_HEAD_DIM", "INDEX_KPOOL", "INDEX_TOPK", "INDEX_GROUP_TOPK"):
        assert getattr(idx, name) == getattr(kpool, name), name
    for name in ("NGRAM_HEAD_DIM", "NGRAM_HEADS", "NGRAM_WORDS"):
        assert getattr(nge, name) == getattr(ngram, name), name
