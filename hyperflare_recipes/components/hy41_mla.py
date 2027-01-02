# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash sparse MLA: absorption helpers, linear gate, and latent attention wiring.

Each sparse layer's attention uses a 256-dim head (192 noPE + 64 interleaved
RoPE), a 512-dim FP16 latent cache, an elementwise ``linear_gate`` projection
``[heads*256, hidden]`` (``[out, in]`` like every other checkpoint tensor) and a
learned per-head sink. ``HY41AttentionGeometry``
captures the per-layer head count (32 on sparse layers, 64 on sliding layers)
and validates checkpoint weight shapes against it.
"""

from dataclasses import dataclass

import torch

# Checkpoint geometry (Hy4.1-flash compressed-sparse MLA: 256-dim heads =
# 192 noPE + 64 RoPE, 512-dim FP16 latent). Kept as literals so this module
# imports without the b12x Hy4.1 kernels; see _b12x_hy41().
HEAD_DIM = 256
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 256


def _b12x_hy41():
    """Import the b12x Hy4.1 compressed-sparse MLA kernels, or fail with the fix."""
    try:
        from b12x.attention.compressed_sparse_mla import hy41 as kernels
    except ImportError as exc:
        raise RuntimeError(
            "Hy4.1 compressed-sparse MLA needs b12x.attention.compressed_sparse_mla.hy41 "
            "from local-inference-lab/flashinfer@main"
        ) from exc
    return kernels

__all__ = [
    "HEAD_DIM",
    "KV_LORA_RANK",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "V_HEAD_DIM",
    "HY41AttentionGeometry",
    "apply_linear_gate",
    "attention_output",
    "checkpoint_weight_shapes",
]


@dataclass(frozen=True)
class HY41AttentionGeometry:
    """Per-layer attention geometry of one Hy4.1-flash decoder layer."""

    hidden_size: int
    heads: int
    head_dim: int = HEAD_DIM
    qk_nope_head_dim: int = QK_NOPE_HEAD_DIM
    qk_rope_head_dim: int = QK_ROPE_HEAD_DIM
    v_head_dim: int = V_HEAD_DIM
    kv_lora_rank: int = KV_LORA_RANK
    q_lora_rank: int = 1024
    has_indexer: bool = True

    def __post_init__(self):
        if self.heads not in (32, 64):
            raise ValueError(f"Hy4.1 sparse/sliding attention heads must be 32 or 64, got {self.heads}")
        if self.head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError("Hy4.1 head_dim must equal qk_nope_head_dim + qk_rope_head_dim")

    @property
    def q_b_cols(self) -> int:
        return self.heads * self.head_dim

    @property
    def o_proj_rows(self) -> int:
        return self.heads * self.v_head_dim

    @property
    def kv_b_rows(self) -> int:
        return self.heads * (self.qk_nope_head_dim + self.v_head_dim)

    def validate_checkpoint_shapes(self, shapes: dict[str, tuple[int, ...]]) -> None:
        """Check the shapes of whichever expected tensors are present in ``shapes``."""
        """Fail closed when checkpoint tensor shapes do not match this layer geometry."""
        expected = {
            "q_a_proj": (self.q_lora_rank, self.hidden_size),
            "q_b_proj": (self.q_b_cols, self.q_lora_rank),
            "kv_a_proj_with_mqa": (self.kv_lora_rank + self.qk_rope_head_dim, self.hidden_size),
            "kv_b_proj": (self.kv_b_rows, self.kv_lora_rank),
            "o_proj": (self.hidden_size, self.o_proj_rows),
            "linear_gate": (self.heads * self.v_head_dim, self.hidden_size),
            "learnable_sink_param": (self.heads,),
        }
        for name, shape in expected.items():
            actual = shapes.get(name)
            if actual is not None and tuple(actual) != shape:
                raise ValueError(f"Hy4.1 {name} must have shape {shape}, got {tuple(actual)}")

    def absorb_query(self, q_nope: torch.Tensor, kv_b_proj: torch.Tensor) -> torch.Tensor:
        if tuple(q_nope.shape[1:]) != (self.heads, self.qk_nope_head_dim):
            raise ValueError(f"q_nope must be [rows, {self.heads}, {self.qk_nope_head_dim}]")
        return _b12x_hy41().absorb_query(q_nope, kv_b_proj)

    def expand_value(self, latent_out: torch.Tensor, kv_b_proj: torch.Tensor) -> torch.Tensor:
        return _b12x_hy41().expand_value(latent_out, kv_b_proj)


def apply_linear_gate(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Elementwise ``attn * sigmoid(gate)`` per (head, dim)."""
    return _b12x_hy41().apply_linear_gate(attn_output, gate)


def attention_output(attn_output: torch.Tensor, linear_gate: torch.Tensor, o_proj_weight: torch.Tensor) -> torch.Tensor:
    """Apply the Hy4.1 elementwise gate then the output projection.

    ``attn_output`` and ``linear_gate`` are ``[rows, heads, v_head_dim]``;
    ``o_proj_weight`` is ``[hidden_size, heads*v_head_dim]``. Returns FP32
    ``[rows, hidden_size]``.
    """
    gated = apply_linear_gate(attn_output, linear_gate)
    rows = int(gated.shape[0])
    flat = gated.reshape(rows, -1)
    if o_proj_weight.ndim != 2 or int(o_proj_weight.shape[1]) != int(flat.shape[1]):
        raise ValueError(
            f"o_proj_weight must be [hidden, {flat.shape[1]}], got {tuple(o_proj_weight.shape)}"
        )
    return flat @ o_proj_weight.float().t()


def checkpoint_weight_shapes(layer_state: dict[str, torch.Tensor]) -> dict[str, tuple[int, ...]]:
    """Extract the attention shapes checked by :meth:`validate_checkpoint_shapes`.

    ``learnable_sink_param`` is validated by :meth:`validate_checkpoint_shapes` when
    present, but is not part of the checkpoint weight-shape table.
    """
    names = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "linear_gate")
    return {name: tuple(layer_state[name].shape) for name in names if name in layer_state}
