# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Consume packed Q/KV down weights without changing the normalization or cache format."""

import torch

from .packed_dense import unpack_mxfp8


def expanded_parts(weight):
    """Give b12x the physical scale view used by the ordinary projection."""
    values, scales = unpack_mxfp8(weight)
    n, k = values.shape
    return values, scales.view(1, n // 128, k // 128, 32, 4, 4)


def can_project(gemm, normalization):
    from b12x.quantization import mla_norm_mxfp8

    # prepare_reduce_norm already checks unit gain, non-atomic reduction,
    # normalization parameters, output widths and the activation recipe.
    return (hasattr(mla_norm_mxfp8, "reduce_norm_partials")
            and gemm.core.lowering.policy.split_k_slices == 5
            and 1 <= normalization.query.rows <= 64)


@torch.library.custom_op(
    "flare::packed_qkv_normalize",
    mutates_args=("projected", "query", "kv", "values", "scale_rows", "scale_mma", "cache"),
)
def normalize(
    partials: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, projected: torch.Tensor,
    query: torch.Tensor, kv: torch.Tensor, values: torch.Tensor, scale_rows: torch.Tensor,
    scale_mma: torch.Tensor, angles: torch.Tensor | None, cache: torch.Tensor | None,
    slots: torch.Tensor | None, page_size: int, write_projected: bool, write_qbf: bool,
    write_scale_rows: bool, write_kv: bool, skip_q8: bool,
) -> None:
    from b12x.quantization import mla_norm_mxfp8

    # Ordinary stream order protects the entire FP32 tile and all norm outputs.
    mla_norm_mxfp8.reduce_norm_partials(
        partials, qw, kw, projected, query, kv, values, scale_rows, scale_mma,
        angles=angles, write_projected=write_projected, write_qbf=write_qbf,
        write_scale_rows=write_scale_rows, swa_cache=cache, swa_slots=slots,
        swa_page_size=page_size, write_kv=write_kv, skip_q8=skip_q8,
        pdl=False, release_dependents=False,
    )


@normalize.register_fake
def _normalize_fake(*args, **kwargs):
    return None
