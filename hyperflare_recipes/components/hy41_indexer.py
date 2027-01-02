# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash compressed indexer wiring: pooled keys, head weights, top-2048 groups."""

from dataclasses import dataclass

import torch

# Checkpoint indexer geometry (kpool-4, top-2048). Kept as literals so this
# module imports without the b12x Hy4.1 kernels; see _b12x_kpool().
INDEX_HEADS = 16
INDEX_HEAD_DIM = 128
INDEX_KPOOL = 4
INDEX_TOPK = 2048
INDEX_GROUP_TOPK = 512


def _b12x_kpool():
    """Import the b12x Hy4.1 kpool-4 indexer kernels, or fail with the fix."""
    try:
        from b12x.attention.dsa_indexer import hy41_kpool as kernels
    except ImportError as exc:
        raise RuntimeError(
            "Hy4.1 kpool-4 indexer needs b12x.attention.dsa_indexer.hy41_kpool "
            "from local-inference-lab/flashinfer@main"
        ) from exc
    return kernels

__all__ = [
    "INDEX_GROUP_TOPK",
    "INDEX_HEAD_DIM",
    "INDEX_HEADS",
    "INDEX_KPOOL",
    "INDEX_TOPK",
    "HY41IndexerGeometry",
    "compress_token_keys",
    "indexer_selection",
    "score_groups",
]


@dataclass(frozen=True)
class HY41IndexerGeometry:
    """Checkpoint geometry for one sparse layer's compressed indexer."""

    hidden_size: int = 3072
    q_lora_rank: int = 1024
    heads: int = INDEX_HEADS
    head_dim: int = INDEX_HEAD_DIM
    kpool: int = INDEX_KPOOL
    topk: int = INDEX_TOPK
    group_topk: int = INDEX_GROUP_TOPK

    def validate_checkpoint_shapes(self, shapes: dict[str, tuple[int, ...]]) -> None:
        """Check the shapes of whichever expected tensors are present in ``shapes``."""
        expected = {
            "query_projection": (self.heads * self.head_dim, self.q_lora_rank),
            "token_key_projection": (self.head_dim, self.hidden_size),
            "key_value_projection": (self.head_dim, self.head_dim),
            "key_gate_projection": (self.head_dim, self.head_dim),
            "head_weight_projection": (self.heads, self.hidden_size),
            "key_norm": (self.head_dim,),
            "token_key_norm": (self.head_dim,),
            "intra_group_ape": (self.kpool, self.head_dim),
        }
        for name, shape in expected.items():
            actual = shapes.get(name)
            if actual is not None and tuple(actual) != shape:
                raise ValueError(f"Hy4.1 indexer {name} must have shape {shape}, got {tuple(actual)}")

    def compress_token_keys(
        self, token_keys: torch.Tensor, key_value_projection: torch.Tensor,
        key_gate_projection: torch.Tensor, intra_group_ape: torch.Tensor,
        key_norm: torch.Tensor, *, eps: float = 1e-5,
    ) -> torch.Tensor:
        """Pool ``token_key_projection``/``token_key_norm`` outputs into group keys."""
        if tuple(token_keys.shape[1:]) != (self.head_dim,):
            raise ValueError(f"token_keys must be [tokens, {self.head_dim}]")
        return _b12x_kpool().gated_pool_keys(
            token_keys, key_value_projection, key_gate_projection, intra_group_ape, key_norm,
            eps=eps, kpool=self.kpool,
        )

    def head_weights(self, head_weight_projection: torch.Tensor) -> torch.Tensor:
        return _b12x_kpool().scale_head_weights(head_weight_projection)

    def select(self, query: torch.Tensor, query_positions: torch.Tensor, k_groups: torch.Tensor,
               head_weight_projection: torch.Tensor) -> torch.Tensor:
        """Return int64 ``[rows, topk]`` recalled token ranks for each query row."""
        kpool = _b12x_kpool()
        scores = kpool.compressed_indexer_scores(
            query, kpool.scale_head_weights(head_weight_projection), k_groups
        )
        return kpool.select_compressed_indices(
            scores, query_positions, topk=self.topk, group_size=self.kpool
        )


def compress_token_keys(token_keys: torch.Tensor, key_value_projection: torch.Tensor,
                        key_gate_projection: torch.Tensor, intra_group_ape: torch.Tensor,
                        key_norm: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    return HY41IndexerGeometry().compress_token_keys(
        token_keys, key_value_projection, key_gate_projection, intra_group_ape, key_norm, eps=eps
    )


def score_groups(query: torch.Tensor, head_weight_projection: torch.Tensor,
                 k_groups: torch.Tensor) -> torch.Tensor:
    kpool = _b12x_kpool()
    return kpool.compressed_indexer_scores(
        query, kpool.scale_head_weights(head_weight_projection), k_groups
    )


@dataclass(frozen=True)
class IndexerSelection:
    scores: torch.Tensor
    indices: torch.Tensor


def indexer_selection(query: torch.Tensor, query_positions: torch.Tensor, k_groups: torch.Tensor,
                      head_weight_projection: torch.Tensor) -> IndexerSelection:
    geometry = HY41IndexerGeometry()
    kpool = _b12x_kpool()
    scores = kpool.compressed_indexer_scores(
        query, kpool.scale_head_weights(head_weight_projection), k_groups
    )
    indices = kpool.select_compressed_indices(
        scores, query_positions, topk=geometry.topk, group_size=geometry.kpool
    )
    return IndexerSelection(scores, indices)
