# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Finite mixed-format latent records for compressed-attention tuning."""

import torch
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall
from b12x.attention._shared.mla.compressed_reference import (
    pack_compressed_sparse_mla_kv_cache_reference, pack_deepseek_v41_cache_reference,
)

from ignition.preparation.scratch import planned_scratch


class Inputs:
    def __init__(self, query, window, indexed, binding, cache_format, window_page_size, indexed_page_size,
                 *, fused_mxfp8_wo=False, mxfp8_heads_per_group=None, positions_dtype=torch.int64,
                 cos_sin_dtype=torch.float32, cos_sin_stride=64):
        device = query.device
        generator = torch.Generator(device=device).manual_seed(410528)
        self.binding = {name: None if value is None else torch.empty_like(value) for name, value in binding.items()}
        q = self.binding["q"]
        q.normal_(std=.2, generator=generator)
        self.query_seed = q.clone()
        self.fused_mxfp8_wo = bool(fused_mxfp8_wo)
        self.mxfp8_wo_bases = None
        self.mxfp8_wo_out = None
        self.positions = None
        self.cos_sin_cache = None
        self.mxfp8_heads_per_group = None
        if self.fused_mxfp8_wo:
            if mxfp8_heads_per_group is None:
                raise ValueError("fused MXFP8 WO fixture inputs require mxfp8_heads_per_group")
            rows, heads = int(q.shape[0]), int(q.shape[1])
            hpg = int(mxfp8_heads_per_group)
            if hpg <= 0 or heads % hpg != 0:
                raise ValueError(f"mxfp8_heads_per_group ({hpg}) must be positive and divide query heads ({heads})")
            if positions_dtype not in (torch.int32, torch.int64):
                raise ValueError(f"fused MXFP8 WO positions_dtype must be int32 or int64, got {positions_dtype}")
            if cos_sin_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"fused MXFP8 WO cos_sin_dtype must be float32 or bfloat16, got {cos_sin_dtype}")
            stride = int(cos_sin_stride)
            if stride < 64:
                raise ValueError(f"fused MXFP8 WO cos_sin_stride must be >= 64, got {stride}")
            groups = heads // hpg
            group_width = hpg * int(q.shape[2])
            val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(rows, groups, group_width)
            self.mxfp8_wo_bases = (
                torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(sr_shape, dtype=torch.uint8, device=device),
                torch.empty(sm_shape, dtype=torch.uint8, device=device),
            )
            self.mxfp8_wo_out = wo_projection.input_rows_from_bases(*self.mxfp8_wo_bases, groups=groups)
            self.positions = torch.arange(rows, dtype=positions_dtype, device=device)
            self.cos_sin_cache = torch.zeros((rows, stride), dtype=cos_sin_dtype, device=device)
            self.cos_sin_cache[:, :32].fill_(1.0)
            self.mxfp8_heads_per_group = hpg
            self.out = None
        else:
            self.out = torch.empty_like(q)
        self.sink = torch.zeros(q.shape[1], device=device)
        def pack(values, page_size, kind):
            if cache_format == "deepseek_v4":
                return pack_compressed_sparse_mla_kv_cache_reference(
                    values[:, :448], values[:, 448:], page_size=page_size)
            return pack_deepseek_v41_cache_reference(values, page_size=page_size, cache_kind=kind)

        page_size = window_page_size
        self.window = torch.empty_strided((1, window.shape[1]), window.stride(), dtype=torch.uint8, device=device)
        values = torch.randn((page_size, 512), dtype=torch.bfloat16, device=device, generator=generator) * .2
        self.window.copy_(pack(values, page_size, "swa"))
        width = binding["swa_indices"].shape[1]
        self.binding["swa_indices"].copy_(torch.arange(width, dtype=torch.int32, device=device)[None] % page_size)
        self.binding["swa_lengths"].fill_(width)
        self.indexed = None
        if indexed is not None:
            page_size = indexed_page_size
            width = binding["indexed_indices"].shape[1]
            pages = max(1, (width + page_size - 1) // page_size)
            values = torch.randn((pages * page_size, 512), dtype=torch.bfloat16, device=device, generator=generator) * .2
            packed = pack(values, page_size, "indexed")
            self.indexed = torch.empty_strided(
                (pages, indexed.shape[1]), indexed.stride(), dtype=torch.uint8, device=device
            )
            self.indexed.copy_(packed)
            self.binding["indexed_indices"].copy_(torch.arange(width, dtype=torch.int32, device=device)[None])
            self.binding["indexed_lengths"].fill_(width)
            table = self.binding["indexed_page_table"]
            if table is not None:
                # Repeated physical pages also cover small prepared logical contexts.
                table.copy_(torch.arange(table.shape[1], dtype=torch.int32, device=device)[None] % pages)
                self.binding["indexed_indices"].remainder_(table.shape[1] * page_size)

    @property
    def nbytes(self):
        extras = () if self.mxfp8_wo_bases is None else (*self.mxfp8_wo_bases, self.positions, self.cos_sin_cache)
        owned = (*self.binding.values(), self.window, self.indexed, self.out, self.sink, self.query_seed, *extras)
        return sum(max(value.nbytes, value.untyped_storage().nbytes()) for value in owned if value is not None)

    def produce(self):
        self.binding["q"].copy_(self.query_seed)


def benchmark_call(state, *, inputs, workspace):
    inputs = inputs()
    scratch = planned_scratch(state.scratch_specs(), workspace)
    binding = state.bind_for_preparation(scratch=scratch, **inputs.binding)
    if inputs.fused_mxfp8_wo:
        return PreparedCall(
            run=lambda: state.run(
                binding, swa_k_cache=inputs.window, indexed_k_cache=inputs.indexed,
                attn_sink=inputs.sink, sm_scale=512 ** -.5,
                mxfp8_wo_out=inputs.mxfp8_wo_out, positions=inputs.positions,
                cos_sin_cache=inputs.cos_sin_cache,
                mxfp8_heads_per_group=inputs.mxfp8_heads_per_group),
            produce=inputs.produce, output=inputs.mxfp8_wo_bases[0], owners=(inputs, scratch, binding))
    return PreparedCall(run=lambda: state.run(binding, swa_k_cache=inputs.window,
        indexed_k_cache=inputs.indexed, attn_sink=inputs.sink, sm_scale=512 ** -.5, out=inputs.out),
        produce=inputs.produce, output=inputs.out, owners=(inputs, scratch, binding))
