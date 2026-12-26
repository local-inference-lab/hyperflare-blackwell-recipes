# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved rotary embeddings for Ling-3.3-flash Sparse MLA and CSA indexing."""

from __future__ import annotations

import torch
from ignition.preparation.persistent import persistent_copy


def apply_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply interleaved rotary embedding (even/odd pairs) matching ``apply_rotary_pos_emb(interleave=True)``."""
    orig_dtype = x.dtype
    xf = x.float()
    if cos.ndim == 2 and x.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    cos_f = cos.float()
    sin_f = sin.float()
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * cos_f[..., 0::2] - x_odd * sin_f[..., 0::2]
    out_odd = x_odd * cos_f[..., 1::2] + x_even * sin_f[..., 1::2]
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


def rotate_leading_interleaved(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    """Apply interleaved RoPE to the leading ``rotary_dim`` channels and keep trailing channels unchanged."""
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    return torch.cat((apply_interleaved_rope(x_rot, cos, sin), x_pass), dim=-1)


class BailingRotary:
    """Precomputed inverse frequencies for Ling-3.3-flash interleaved text RoPE."""

    def __init__(
        self,
        rotary_dim: int,
        rope_theta: float,
        device: torch.device | str,
    ):
        self.rotary_dim = int(rotary_dim)
        self.rope_theta = float(rope_theta)
        inv = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.int64, device=device
                ).float()
                / self.rotary_dim
            )
        )
        self.inv_freq = persistent_copy(inv)

    def cos_sin(
        self,
        positions: torch.Tensor,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` for 1D text positions ``[T]``."""
        pos = positions.clamp_min(0).float()
        freqs = pos.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        emb = freqs.repeat_interleave(2, dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


__all__ = [
    "BailingRotary",
    "apply_interleaved_rope",
    "rotate_leading_interleaved",
]
