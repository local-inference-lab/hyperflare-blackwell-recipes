# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite private paged-index operands for b12x sparse-selection tuning."""

from functools import partial

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import benchmark_resource

DEFAULT_BENCHMARK_CACHE_BYTES = 96 * 1024 * 1024
_KEYS_CHUNK_PAGES = 512


def bind(state, arguments, storage):
    caps = state.layout.caps
    request_ids = arguments.get("request_ids")
    extra = {} if request_ids is None else {"request_ids": request_ids}
    return state.bind(scratch=storage, real_page_table=arguments["page_table"],
        cache_seqlens_int32=arguments["cache_lengths"], active_width=arguments["active_width"],
        expected_num_q_heads=caps.num_q_heads, shared_page_table=caps.shared_page_table,
        output_physical_slots=caps.output_physical_slots, **extra)


def run(state, runtime, arguments):
    return state.run(runtime, **{name: arguments[name] for name in
        ("q_fp8", "query_weights", "index_k_cache", "output_indices", "output_scores")})


class IndexerBenchmarkInputs:
    def __init__(self, original, *, max_cache_bytes: int = DEFAULT_BENCHMARK_CACHE_BYTES):
        if type(max_cache_bytes) is not int or max_cache_bytes <= 0:
            raise ValueError(f"indexer benchmark cache cap must be a positive integer, got {max_cache_bytes!r}")
        self.arguments = {}
        pages = int(original["page_table"].shape[1])
        num_requests = int(original["page_table"].shape[0])
        distinct_request_pages = original.get("request_ids") is not None and num_requests > 1
        if distinct_request_pages:
            orig_cache = original["index_k_cache"]
            page_bytes = max(1, int(orig_cache.stride(0)) * int(orig_cache.element_size()))
            max_pool_pages = max(pages, num_requests, max_cache_bytes // page_bytes)
            pool_pages = min(num_requests * pages, max_pool_pages)
        else:
            pool_pages = pages
        for name, value in original.items():
            if value is None:
                self.arguments[name] = None
                continue
            shape = (pool_pages, *value.shape[1:]) if name == "index_k_cache" else value.shape
            self.arguments[name] = torch.empty_strided(shape, value.stride(),
                                                       dtype=value.dtype, device=value.device)
        a = self.arguments
        device = a["q_fp8"].device
        generator = torch.Generator(device=device).manual_seed(530128)
        a["q_fp8"].copy_(torch.randn(a["q_fp8"].shape, device=device, generator=generator).to(a["q_fp8"].dtype))
        a["query_weights"].normal_(std=1 / 64, generator=generator)
        for start in range(0, pool_pages, _KEYS_CHUNK_PAGES):
            end = min(pool_pages, start + _KEYS_CHUNK_PAGES)
            values = torch.randn((end - start, 64 * 128), device=device, generator=generator).to(torch.float8_e4m3fn)
            a["index_k_cache"][start:end, :64 * 128].copy_(values.view(torch.uint8))
        a["index_k_cache"][:, 64 * 128:].view(torch.float32).fill_(.125)
        if distinct_request_pages:
            step = pool_pages // num_requests
            req_bases = torch.arange(num_requests, dtype=torch.int32, device=device) * step
            a["page_table"].copy_(
                (req_bases[:, None] + torch.arange(pages, dtype=torch.int32, device=device)[None]) % pool_pages
            )
            rows = int(a["request_ids"].shape[0])
            a["request_ids"].copy_(
                (torch.arange(rows, dtype=torch.int32, device=device) * num_requests) // max(rows, 1)
            )
        else:
            table = torch.arange(pages, dtype=torch.int32, device=device)
            if a["page_table"].stride(0) == 0:
                a["page_table"][0].copy_(table)
            else:
                a["page_table"].copy_(table.expand_as(a["page_table"]))
            if a.get("request_ids") is not None:
                a["request_ids"].zero_()
        counts = sorted({min(pages * 64, 512), pages * 64})
        active_width = a["active_width"]

        def _set_length(count: int) -> None:
            a["cache_lengths"].fill_(count)
            if active_width is not None:
                active_width.fill_(count)

        self.producers = tuple(partial(_set_length, count) for count in counts)
        self.producers[-1]()

    @property
    def nbytes(self):
        return sum(value.untyped_storage().nbytes() for value in self.arguments.values() if value is not None)


def benchmark_call(state, *, arguments, session, workspace):
    identity = tuple((name, None if value is None else
        (value.shape if name != "index_k_cache" else (1, *value.shape[1:]),
         value.stride(), value.dtype, value.device)) for name, value in arguments.items())
    inputs = benchmark_resource(session, ("sparse_indexer", identity),
                                lambda: IndexerBenchmarkInputs(arguments))
    storage = planned_scratch(state.layout.scratch_specs(), workspace)
    runtime = bind(state, inputs.arguments, storage)
    return PreparedCall(run=lambda: run(state, runtime, inputs.arguments),
        produce=inputs.producers[0], benchmark_producers=inputs.producers,
        owners=(inputs, storage, runtime))
