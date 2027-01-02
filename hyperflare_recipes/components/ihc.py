# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent (pre-only, no-combine) four-stream hyper-connections for Hy4.1-flash.

The checkpoint stores a pre-mix projection ``[2*hc_mult, hc_mult*hidden]`` (pre
columns 0..3, post columns 4..7), two FP32 scales, and an eight-entry base for
each attention and FFN block; attention and FFN outputs scatter back as
``post[:, None] * branch[:, None, :] + residual`` in FP32. The final ``hc_head``
is a four-column collapse with one scale. There is no Sinkhorn combine matrix.
"""

from dataclasses import dataclass

import torch

__all__ = ["PreparedIHC", "PreparedIHCHead", "validate_ihc_weights", "scatter_branch"]


def _b12x_ihc():
    """Import the b12x iHC kernels (``ihc_mix``/``ihc_apply``/``ihc_head_collapse``)."""
    try:
        from b12x.norm import mhc
    except ImportError as exc:
        raise RuntimeError(
            "Hy4.1 iHC needs b12x.norm.mhc iHC kernels from local-inference-lab/flashinfer@main"
        ) from exc
    for name in ("ihc_mix", "ihc_apply", "ihc_head_collapse"):
        if not callable(getattr(mhc, name, None)):
            raise RuntimeError(
                f"Hy4.1 iHC needs b12x.norm.mhc.{name} from local-inference-lab/flashinfer@main"
            )
    return mhc


def validate_ihc_weights(residual: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor,
                         base: torch.Tensor, *, head: bool = False) -> None:
    """Validate complementary iHC or hc_head weights against ``residual`` [T, 4, H]."""
    hidden = int(residual.shape[-1])
    mixes = 4 if head else 8
    width = 4 * hidden
    if tuple(fn.shape) != (mixes, width):
        raise ValueError(f"iHC fn must be [{mixes}, {width}], got {tuple(fn.shape)}")
    if tuple(scale.shape) != ((1,) if head else (2,)):
        raise ValueError(f"iHC scale must have {1 if head else 2} entries, got {tuple(scale.shape)}")
    if tuple(base.shape) != (mixes,):
        raise ValueError(f"iHC base must have {mixes} entries, got {tuple(base.shape)}")
    if fn.dtype != torch.float32 or scale.dtype != torch.float32 or base.dtype != torch.float32:
        raise TypeError("iHC fn, scale, and base must be FP32")


@dataclass(frozen=True)
class PreparedIHC:
    """One block's pre-only hyper-connection (weights are the checkpoint FP32 tensors)."""

    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    rms_eps: float = 1e-5
    hc_eps: float = 1e-6
    magnitude: float = 2.0

    def gates(self, residual: torch.Tensor) -> torch.Tensor:
        """Return ``[T, 8]`` gates: pre (0..3) then post (4..7)."""
        validate_ihc_weights(residual, self.fn, self.scale, self.base)
        return _b12x_ihc().ihc_mix(residual, self.fn, self.scale, self.base, rms_eps=self.rms_eps,
                                   hc_eps=self.hc_eps, magnitude=self.magnitude)

    def apply(self, residual: torch.Tensor, gates: torch.Tensor, out: torch.Tensor | None = None):
        return _b12x_ihc().ihc_apply(residual, gates, out)


@dataclass(frozen=True)
class PreparedIHCHead:
    """Final four-stream collapse before the shared RMSNorm."""

    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    rms_eps: float = 1e-5
    hc_eps: float = 1e-6

    def gates(self, residual: torch.Tensor) -> torch.Tensor:
        validate_ihc_weights(residual, self.fn, self.scale, self.base, head=True)
        return _b12x_ihc().ihc_head_collapse(residual, self.fn, self.scale, self.base,
                                            hc_eps=self.hc_eps)

    def apply(self, residual: torch.Tensor, gates: torch.Tensor, out: torch.Tensor | None = None):
        return _b12x_ihc().ihc_apply(residual, gates, out)


def scatter_branch(residual: torch.Tensor, post: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """FP32 residual update ``post[:, :, None] * branch[:, None, :] + residual`` cast to BF16."""
    return (post.float()[:, :, None] * branch.float()[:, None, :] + residual.float()).to(residual.dtype)
