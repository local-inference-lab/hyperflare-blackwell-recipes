# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Populated short/full-context MXFP4 indexer workloads for kernel selection."""

from functools import partial
import weakref

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import benchmark_resource


DEFAULT_BENCHMARK_CACHE_BYTES = 96 * 1024 * 1024
_KEYS_CHUNK_BYTES = 16 * 1024 * 1024
_SESSION_BENCHMARK_CACHE_BYTES: weakref.WeakKeyDictionary[object, int] = weakref.WeakKeyDictionary()


def set_benchmark_cache_bytes(session, cap_bytes: int | None) -> None:
    """Configure the MXFP4 indexer benchmark cache cap in bytes, scoped to ``session``."""
    if session is None:
        return
    if cap_bytes is None:
        _SESSION_BENCHMARK_CACHE_BYTES.pop(session, None)
        return
    if type(cap_bytes) is not int or cap_bytes <= 0:
        raise ValueError(f"indexer benchmark cache cap must be a positive integer, got {cap_bytes!r}")
    _SESSION_BENCHMARK_CACHE_BYTES[session] = cap_bytes


def resolve_benchmark_cache_bytes(session=None) -> int:
    """Return the MXFP4 indexer benchmark cache cap in bytes, scoped to ``session``."""
    cap = None
    if session is not None:
        try:
            cap = _SESSION_BENCHMARK_CACHE_BYTES.get(session)
        except TypeError:
            cap = None
        if cap is None:
            cap = getattr(session, "indexer_bench_cap_bytes", None)
    if cap is None:
        return DEFAULT_BENCHMARK_CACHE_BYTES
    if type(cap) is not int or cap <= 0:
        raise ValueError(f"session.indexer_bench_cap_bytes must be a positive integer, got {cap!r}")
    return cap


class Inputs:
    def __init__(self, state, original, *, max_cache_bytes: int = DEFAULT_BENCHMARK_CACHE_BYTES):
        if type(max_cache_bytes) is not int or max_cache_bytes <= 0:
            raise ValueError(f"indexer benchmark cache cap must be a positive integer, got {max_cache_bytes!r}")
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
        distinct_request_pages = a.get("request_ids") is not None and num_requests > 1
        if distinct_request_pages:
            max_pool_pages = max(num_requests, max_cache_bytes // page_bytes)
            pool_pages = min(num_requests * pages, max_pool_pages)
        else:
            pool_pages = min(pages, max(1, max_cache_bytes // page_bytes))
        a["index_k_cache"] = torch.empty((pool_pages, page_bytes), dtype=torch.uint8, device=device)
        chunk_pages = max(1, min(pool_pages, _KEYS_CHUNK_BYTES // (page_size * 128 * 2)))
        for start_page in range(0, pool_pages, chunk_pages):
            end_page = min(pool_pages, start_page + chunk_pages)
            count = (end_page - start_page) * page_size
            keys = torch.randn((count, 128), dtype=torch.bfloat16, device=device, generator=generator) * .2
            slots = torch.arange(start_page * page_size, end_page * page_size, device=device)
            state.write_index_keys(keys, index_k_cache=a["index_k_cache"], slot_mapping=slots)
        self.expanded_page_table = None
        if distinct_request_pages:
            step = pool_pages // num_requests
            req_bases = torch.arange(num_requests, dtype=torch.int32, device=device) * step
            a["page_table"].copy_(
                (req_bases[:, None] + torch.arange(pages, dtype=torch.int32, device=device)[None]) % pool_pages
            )
            rows = a["request_ids"].shape[0]
            a["request_ids"].copy_(
                (torch.arange(rows, dtype=torch.int32, device=device) * num_requests) // max(rows, 1)
            )
            if num_requests != rows:
                self.expanded_page_table = a["page_table"][a["request_ids"].long()].contiguous()
        else:
            a["page_table"].copy_(torch.arange(pages, dtype=torch.int32, device=device)[None] % pool_pages)
            if a.get("request_ids") is not None:
                a["request_ids"].zero_()
        a["active_width"].fill_(pages * page_size)
        if a.get("force_newest_rows") is not None:
            # Mark every tuning row as owner so newest-block promotion executes during benchmarking.
            a["force_newest_rows"].fill_(1)
        if a["candidate_indices"] is not None:
            width = a["candidate_indices"].shape[1]
            candidates = torch.arange(width, dtype=torch.int32, device=device)
            a["candidate_indices"].copy_(torch.where(candidates < pages * page_size, candidates, -1)[None])
            a["candidate_lengths"].fill_(min(width, pages * page_size))
        self.producers = tuple(partial(a["cache_lengths"].fill_, length)
                               for length in sorted({min(512, pages * page_size), pages * page_size}))
        self.producers[-1]()

    def bind_arguments(self, state):
        if self.arguments.get("request_ids") is None:
            return self.arguments
        uses_multiquery = (
            getattr(state, "multiquery_dense", None) is not None
            or getattr(state, "multiquery_hierarchical", None) is not None
        )
        if uses_multiquery:
            return self.arguments
        adapted = {key: value for key, value in self.arguments.items() if key != "request_ids"}
        if self.expanded_page_table is not None:
            adapted["page_table"] = self.expanded_page_table
        return adapted

    @property
    def nbytes(self):
        extra = 0 if self.expanded_page_table is None else self.expanded_page_table.nbytes
        return self.query.nbytes + extra + sum(t.nbytes for t in self.arguments.values() if t is not None)


def acquire_inputs(state, arguments, session):
    cap_bytes = resolve_benchmark_cache_bytes(session)
    key = tuple((name, None if value is None else
        (value.shape if name != "index_k_cache" else value.shape[1:], value.dtype, value.device))
        for name, value in arguments.items())
    return benchmark_resource(
        session,
        ("mxfp4_indexer", key, cap_bytes),
        lambda: Inputs(state, arguments, max_cache_bytes=cap_bytes),
    )


def benchmark_call(state, *, arguments, session, workspace):
    inputs = acquire_inputs(state, arguments, session)
    operands = getattr(getattr(state, "query", None), "operands", None)
    needs_pms = bool(
        (isinstance(operands, dict) or hasattr(operands, "get"))
        and operands.get("persistent_merge_state") is not None
    )
    from hyperflare_recipes.components.mxfp4_indexer import (
        _indexer_scratch_specs,
        _layout_merge_state_elements,
    )

    merge_state = None
    if needs_pms:
        need_elems = _layout_merge_state_elements(getattr(state, "layout", None), state=state)
        if need_elems > 0:
            merge_state = torch.zeros(
                (need_elems,), dtype=torch.int32, device=inputs.query.device
            )
    scratch = planned_scratch(
        _indexer_scratch_specs(state.layout, persistent_merge_state=merge_state is not None),
        workspace,
    )
    bind_kwargs = dict(inputs.bind_arguments(state))
    if merge_state is not None:
        bind_kwargs["persistent_merge_state"] = merge_state
    binding = state.bind(scratch=scratch, **bind_kwargs)
    owners = (
        (inputs, scratch, binding)
        if merge_state is None
        else (inputs, scratch, binding, merge_state)
    )
    return PreparedCall(run=lambda: state.run(binding), produce=inputs.producers[0],
        benchmark_producers=inputs.producers, owners=owners)
