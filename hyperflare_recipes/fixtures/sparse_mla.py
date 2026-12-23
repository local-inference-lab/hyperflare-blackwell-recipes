# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Private finite representative inputs for sparse-MLA decode autotuning."""

from contextlib import nullcontext

import torch
from b12x.attention._shared.mla.traits import ModelType, ScaleFormat
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from .resources import candidate_inputs


def _pack_kv_cache(caps, *, num_pages: int, device: torch.device, generator: torch.Generator) -> torch.Tensor:
    page_size = int(caps.page_size)
    record_bytes = int(caps.cache_record_bytes)
    cache_tokens = num_pages * page_size
    if caps.kv_dtype != torch.uint8:
        return (
            (torch.randn((num_pages, page_size, record_bytes), dtype=torch.float32,
                         device=device, generator=generator) * 0.25)
            .to(caps.kv_dtype)
            .contiguous()
        )

    model_type = int(caps.model_type)
    scale_format = int(caps.scale_format)
    if model_type == int(ModelType.DSV4):
        from b12x.attention._shared.mla.compressed_reference import (
            pack_compressed_sparse_mla_kv_cache_reference,
        )

        k_nope = torch.randn((cache_tokens, 448), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
        k_rope = torch.randn((cache_tokens, 64), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
        flat = pack_compressed_sparse_mla_kv_cache_reference(
            k_nope, k_rope, page_size=page_size, num_pages=num_pages
        )
        return flat[:, :page_size * record_bytes].reshape(num_pages, page_size, record_bytes).contiguous()

    if model_type == int(ModelType.DSV41):
        from b12x.attention._shared.mla.compressed_reference import (
            pack_deepseek_v41_cache_reference,
        )

        values = torch.randn((cache_tokens, 512), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
        flat = pack_deepseek_v41_cache_reference(values, page_size=page_size, cache_kind="swa")
        return flat.reshape(num_pages, page_size, record_bytes).contiguous()

    if scale_format == int(ScaleFormat.ARBITRARY_FP32):
        from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference

        k_nope = torch.randn((cache_tokens, 512), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
        k_rope = (
            torch.randn((cache_tokens, 64), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
            if model_type == int(ModelType.GLM_NSA)
            else None
        )
        packed = pack_mla_kv_cache_reference(k_nope, k_rope)
        return packed.reshape(num_pages, page_size, record_bytes).contiguous()

    if scale_format == int(ScaleFormat.NVFP4_E4M3):
        records = torch.zeros((cache_tokens, record_bytes), dtype=torch.uint8, device=device)
        records[:, :256] = torch.randint(
            0, 256, (cache_tokens, 256), dtype=torch.uint8, device=device, generator=generator
        )
        group_scales = (
            torch.rand((cache_tokens, 32), dtype=torch.float32, device=device, generator=generator) * 0.5 + 0.25
        ).to(torch.float8_e4m3fn)
        records[:, 256:288] = group_scales.view(torch.uint8)
        if caps.latent_scale_per_token:
            records[:, 292:296] = torch.full((cache_tokens, 1), 0.05, dtype=torch.float32, device=device).view(torch.uint8)
        if model_type == int(ModelType.GLM_NSA):
            if caps.fp8_rope:
                rope_scale = 0.05
                records[:, 288:292] = torch.full((cache_tokens, 1), rope_scale, dtype=torch.float32, device=device).view(torch.uint8)
                rope_q = (
                    torch.randn((cache_tokens, 64), dtype=torch.float32, device=device, generator=generator)
                    * (0.25 / rope_scale)
                ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                records[:, 304:368] = rope_q.view(torch.uint8)
            else:
                rope_bf16 = torch.randn((cache_tokens, 64), dtype=torch.bfloat16, device=device, generator=generator) * 0.25
                records[:, 304:432] = rope_bf16.view(torch.uint8)
        return records.reshape(num_pages, page_size, record_bytes).contiguous()

    raise ValueError(
        "unsupported sparse MLA cache format for autotuning fixture: "
        f"model_type={model_type}, scale_format={scale_format}"
    )


class SparseMLABenchmarkInputs:
    """Private full-width query, KV cache, and selection operands for sparse-MLA races."""

    def __init__(self, query, selected, cache_lengths, selected_lengths, *, caps, attention_sink=None):
        device = query.device
        rows, width = int(selected.shape[0]), int(selected.shape[1])
        page_size = int(caps.page_size)
        num_pages = max(1, (width + page_size - 1) // page_size)
        cache_tokens = num_pages * page_size
        generator = torch.Generator(device=device).manual_seed(530528)

        self.q = torch.empty_like(query)
        self.q.normal_(std=0.25, generator=generator)
        self.query_seed = self.q.clone()
        self.kv_cache = _pack_kv_cache(caps, num_pages=num_pages, device=device, generator=generator)
        self.selected_indices = (
            torch.arange(width, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, width)
            .contiguous()
        )
        self.cache_lengths = torch.full(cache_lengths.shape, cache_tokens, dtype=torch.int32, device=device)
        self.selected_lengths = torch.full(selected_lengths.shape, width, dtype=torch.int32, device=device)
        self.attention_sink = None if attention_sink is None else torch.zeros_like(attention_sink)

    @property
    def nbytes(self) -> int:
        tensors = (
            self.q,
            self.query_seed,
            self.kv_cache,
            self.selected_indices,
            self.cache_lengths,
            self.selected_lengths,
            self.attention_sink,
        )
        storage = {
            tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
            for tensor in tensors
            if tensor is not None
        }
        return sum(storage.values())

    def produce(self) -> None:
        self.q.copy_(self.query_seed)


def input_factory(query, selected, cache_lengths, selected_lengths, *, caps, attention_sink=None, session=None):
    storage = getattr(session, "benchmark_storage", None)

    def allocate():
        with (nullcontext() if storage is None else storage.transient(allow_pinned=True)):
            return SparseMLABenchmarkInputs(
                query,
                selected,
                cache_lengths,
                selected_lengths,
                caps=caps,
                attention_sink=attention_sink,
            )

    return candidate_inputs(allocate, session=session)


def benchmark_call(state, *, inputs, workspace):
    operands = inputs()
    storage = planned_scratch(state.scratch_specs(), workspace)
    runtime = state.bind(
        scratch=storage,
        q=operands.q,
        kv_cache=operands.kv_cache,
        selected_indices=operands.selected_indices,
        cache_seqlens_int32=operands.cache_lengths,
        nsa_cache_seqlens_int32=operands.selected_lengths,
    )
    return PreparedCall(
        run=lambda: state.run(runtime, kv_cache=operands.kv_cache, attention_sink=operands.attention_sink),
        produce=operands.produce,
        owners=(operands, storage, runtime),
    )
