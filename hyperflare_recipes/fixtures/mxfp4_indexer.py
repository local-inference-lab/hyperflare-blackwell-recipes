# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Populated short/full-context MXFP4 indexer workloads for kernel selection."""

from functools import partial

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import benchmark_resource


_MAX_BENCHMARK_CACHE_BYTES = 96 * 1024 * 1024
_KEYS_CHUNK_BYTES = 16 * 1024 * 1024


class Inputs:
    def __init__(self, state, original):
        caps = state.caps
        pages, page_size = caps.max_page_table_width, caps.page_size
        self.arguments = {name: None if value is None else torch.empty_like(value)
                          for name, value in original.items() if name != "index_k_cache"}
        a = self.arguments
        device = a["q_mxfp4"].device
        generator = torch.Generator(device=device).manual_seed(410512)
        self.query = torch.randn((*a["q_mxfp4"].shape[:-1], 128), dtype=torch.bfloat16,
                                 device=device, generator=generator) * .2
        state.quantize_query(self.query, q_mxfp4=a["q_mxfp4"], q_scales=a["q_scales"])
        a["query_weights"].normal_(std=1 / 64, generator=generator)
        page_bytes = page_size * 68
        num_requests = int(a["page_table"].shape[0])
        has_request_map = a.get("request_ids") is not None or a.get("query_start_loc") is not None
        distinct_request_pages = has_request_map and num_requests > 1
        budget_pages = max(1, _MAX_BENCHMARK_CACHE_BYTES // page_bytes)
        if distinct_request_pages:
            pool_pages = min(num_requests * pages, budget_pages)
        else:
            pool_pages = min(pages, budget_pages)
        a["index_k_cache"] = torch.empty((pool_pages, page_bytes), dtype=torch.uint8, device=device)
        chunk_pages = max(1, min(pool_pages, _KEYS_CHUNK_BYTES // (page_size * 128 * 2)))
        for start_page in range(0, pool_pages, chunk_pages):
            end_page = min(pool_pages, start_page + chunk_pages)
            count = (end_page - start_page) * page_size
            keys = torch.randn((count, 128), dtype=torch.bfloat16, device=device, generator=generator) * .2
            slots = torch.arange(start_page * page_size, end_page * page_size, device=device)
            state.write_index_keys(keys, index_k_cache=a["index_k_cache"], slot_mapping=slots)
        self.expanded_page_table = None
        rows = int(a["q_mxfp4"].shape[0])
        if distinct_request_pages:
            step = max(1, pool_pages // num_requests)
            req_bases = torch.arange(num_requests, dtype=torch.int32, device=device) * step
            a["page_table"].copy_(
                (req_bases[:, None] + torch.arange(pages, dtype=torch.int32, device=device)[None]) % pool_pages
            )
            row_reqs = (torch.arange(rows, dtype=torch.int32, device=device) * num_requests) // max(rows, 1)
            if a.get("request_ids") is not None:
                a["request_ids"].copy_(row_reqs)
            if a.get("query_start_loc") is not None:
                starts = (
                    torch.arange(num_requests + 1, dtype=torch.int32, device=device) * rows + num_requests - 1
                ) // num_requests
                a["query_start_loc"].copy_(starts)
            if num_requests != rows:
                self.expanded_page_table = a["page_table"][row_reqs.long()].contiguous()
        else:
            a["page_table"].copy_(torch.arange(pages, dtype=torch.int32, device=device)[None] % pool_pages)
            if a.get("request_ids") is not None:
                a["request_ids"].zero_()
            if a.get("query_start_loc") is not None:
                starts = torch.zeros(num_requests + 1, dtype=torch.int32, device=device)
                starts[1:] = rows
                a["query_start_loc"].copy_(starts)
        a["active_width"].fill_(pages * page_size)
        if a["candidate_indices"] is not None:
            width = a["candidate_indices"].shape[1]
            candidates = torch.arange(width, dtype=torch.int32, device=device)
            a["candidate_indices"].copy_(torch.where(candidates < pages * page_size, candidates, -1)[None])
            a["candidate_lengths"].fill_(min(width, pages * page_size))
        self.producers = tuple(partial(a["cache_lengths"].fill_, length)
                               for length in sorted({min(512, pages * page_size), pages * page_size}))
        self.producers[-1]()

    def bind_arguments(self, state):
        if self.arguments.get("request_ids") is None and self.arguments.get("query_start_loc") is None:
            return self.arguments
        uses_multiquery = (
            getattr(state, "multiquery_dense", None) is not None
            or getattr(state, "multiquery_hierarchical", None) is not None
        )
        if uses_multiquery:
            return self.arguments
        adapted = {
            key: value
            for key, value in self.arguments.items()
            if key not in ("request_ids", "query_start_loc")
        }
        if self.expanded_page_table is not None:
            adapted["page_table"] = self.expanded_page_table
        return adapted

    @property
    def nbytes(self):
        extra = 0 if self.expanded_page_table is None else self.expanded_page_table.nbytes
        return self.query.nbytes + extra + sum(t.nbytes for t in self.arguments.values() if t is not None)


def acquire_inputs(state, arguments, session):
    key = tuple((name, None if value is None else
        (value.shape if name != "index_k_cache" else value.shape[1:], value.dtype, value.device))
        for name, value in arguments.items())
    return benchmark_resource(session, ("mxfp4_indexer", key), lambda: Inputs(state, arguments))


def benchmark_call(state, *, arguments, session, workspace):
    inputs = acquire_inputs(state, arguments, session)
    scratch = planned_scratch(state.layout.scratch_specs(), workspace)
    binding = state.bind(scratch=scratch, **inputs.bind_arguments(state))
    return PreparedCall(run=lambda: state.run(binding), produce=inputs.producers[0],
        benchmark_producers=inputs.producers, owners=(inputs, scratch, binding))
