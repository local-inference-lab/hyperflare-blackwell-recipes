# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical Muse-Glimmer normalization and 4-norm centered sandwich decoder layer."""

from __future__ import annotations

import torch


def canonical_types():
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm,
        MuseGlimmerTextCenteredRMSNorm,
        MuseGlimmerTextDecoderLayer,
    )

    return MuseGlimmerRMSNorm, MuseGlimmerTextCenteredRMSNorm, MuseGlimmerTextDecoderLayer


def norm(kind: str, weight: torch.Tensor | None = None, *, dimension: int | None = None,
         eps: float, with_scale: bool = True) -> torch.nn.Module:
    """Construct a canonical Muse-Glimmer RMSNorm or centered (1 + weight) RMSNorm."""
    rms, centered, _ = canonical_types()
    if kind == "rms":
        with torch.device("meta"):
            module = rms(dimension if dimension is not None else weight.numel(), eps=eps, with_scale=with_scale)
    elif kind == "centered":
        if weight is None:
            raise ValueError("centered Muse-Glimmer RMSNorm requires a weight tensor")
        with torch.device("meta"):
            module = centered(weight.numel(), eps=eps)
    else:
        raise ValueError(f"unsupported Muse-Glimmer norm kind {kind!r}")
    if weight is not None:
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return module.eval()


def decoder_layer(config, weights, attention, mlp) -> torch.nn.Module:
    """Assemble one canonical Muse-Glimmer 4-norm centered sandwich decoder layer (no residual gates)."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

    _, _, layer_type = canonical_types()
    c = MuseGlimmerTextConfig.from_dict(config.text)
    layer = layer_type.__new__(layer_type)
    torch.nn.Module.__init__(layer)
    layer.hidden_size = c.hidden_size
    layer.config = c
    layer.self_attn = attention
    layer.mlp = mlp
    layer.input_layernorm = norm("centered", weights.input_norm, eps=c.rms_norm_eps)
    layer.post_attention_layernorm = norm("centered", weights.post_attention_norm, eps=c.post_norm_eps)
    layer.pre_feedforward_layernorm = norm("centered", weights.pre_feedforward_norm, eps=c.rms_norm_eps)
    layer.post_feedforward_layernorm = norm("centered", weights.post_feedforward_norm, eps=c.post_norm_eps)
    return layer.eval()
