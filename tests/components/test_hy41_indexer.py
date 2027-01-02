# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Component tests for the Hy4.1-flash compressed indexer wiring.

Covers the pure-Python geometry validation plus the kernel-backed entry points
when ``b12x.attention.dsa_indexer.hy41_kpool`` is importable (flashinfer main at
the time of writing does not ship it, so those cases skip with ``ImportError``
rather than failing).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components import hy41_indexer as indexer
from hyperflare_recipes.components.hy41_indexer import (
    INDEX_GROUP_TOPK,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_KPOOL,
    INDEX_TOPK,
    HY41IndexerGeometry,
    IndexerSelection,
)


def _kpool_or_skip():
    try:
        return indexer._b12x_kpool()
    except (RuntimeError, ImportError) as exc:
        pytest.skip(str(exc), allow_module_level=False)


def _checkpoint_shapes(**overrides):
    heads, head_dim, hidden, q_rank, kpool = 16, 128, 3072, 1024, 4
    shapes = {
        "query_projection": (heads * head_dim, q_rank),
        "token_key_projection": (head_dim, hidden),
        "key_value_projection": (head_dim, head_dim),
        "key_gate_projection": (head_dim, head_dim),
        "head_weight_projection": (heads, hidden),
        "key_norm": (head_dim,),
        "token_key_norm": (head_dim,),
        "intra_group_ape": (kpool, head_dim),
    }
    shapes.update(overrides)
    return shapes


def test_geometry_defaults_and_validate_checkpoint_shapes():
    geometry = HY41IndexerGeometry()
    assert (geometry.hidden_size, geometry.q_lora_rank, geometry.heads,
            geometry.head_dim, geometry.kpool, geometry.topk,
            geometry.group_topk) == (3072, 1024, 16, 128, 4, 2048, 512)
    # A matching manifest passes and absent entries are ignored.
    geometry.validate_checkpoint_shapes(_checkpoint_shapes())
    geometry.validate_checkpoint_shapes({})
    with pytest.raises(ValueError, match="query_projection"):
        geometry.validate_checkpoint_shapes(_checkpoint_shapes(query_projection=(1024, 16)))
    with pytest.raises(ValueError, match="intra_group_ape"):
        geometry.validate_checkpoint_shapes(_checkpoint_shapes(intra_group_ape=(8, 128)))


def test_b12x_kernels_report_a_clear_installing_error():
    """When the kernels are missing the raise names the dependency, not an AttributeError."""
    try:
        indexer._b12x_kpool()
    except RuntimeError as exc:
        assert "hy41_kpool" in str(exc)
        assert "flashinfer" in str(exc)
    except ImportError:  # pragma: no cover - depends on the installed build
        pass


def test_compress_token_keys_rejects_a_bad_token_key_shape():
    geometry = HY41IndexerGeometry()
    bad = torch.zeros(4, INDEX_HEAD_DIM + 1)
    with pytest.raises(ValueError, match="token_keys must be"):
        geometry.compress_token_keys(
            bad, torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM),
            torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM),
            torch.zeros(INDEX_KPOOL, INDEX_HEAD_DIM),
            torch.zeros(INDEX_HEAD_DIM),
        )


def _selection_case() -> None:
    """Kernel-backed selection entry points, run under the Triton CPU interpreter."""
    gen = torch.Generator().manual_seed(3)
    rows, groups, heads, head_dim = 2, 6, INDEX_HEADS, INDEX_HEAD_DIM
    query = torch.randn(rows, heads, head_dim, generator=gen)
    k_groups = torch.randn(groups, head_dim, generator=gen)
    head_weight = torch.randn(rows, heads, generator=gen)
    positions = torch.tensor([3, 5], dtype=torch.int64)
    selection = indexer.indexer_selection(query, positions, k_groups, head_weight)
    assert isinstance(selection, IndexerSelection)
    assert selection.scores.shape == (rows, groups)
    assert selection.indices.dtype == torch.int64
    assert selection.indices.shape == (rows, INDEX_TOPK)
    geometry = HY41IndexerGeometry()
    assert torch.equal(selection.scores, indexer.score_groups(query, head_weight, k_groups))
    assert torch.equal(selection.indices, geometry.select(query, positions, k_groups, head_weight))


def test_selection_entry_points_return_ranks_of_the_declared_shape():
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
