# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared FP8 sparse selection with shared scratch and caller-owned metadata."""

import dataclasses
from functools import partial
import inspect

import torch

from b12x.attention import dsa_indexer
from b12x.preparation import PreparedCall, plan_from_handle

from hyperflare_recipes.fixtures import indexer as fixtures
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer


def _dsa_caps_supports_field(name: str) -> bool:
    if dataclasses.is_dataclass(dsa_indexer.Caps):
        return any(field.name == name for field in dataclasses.fields(dsa_indexer.Caps))
    try:
        sig = inspect.signature(dsa_indexer.Caps)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def supports_fp8_prefill_fused_route(
    *,
    num_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    shared_page_table: bool = True,
) -> bool:
    """Return True when the installed b12x supports ``route="prefill_fused"`` for the given shape."""
    if not _dsa_caps_supports_field("route"):
        return False
    try:
        from b12x.attention.dsa_indexer.fp8_prefill_fused import supports_fp8_prefill_fused
    except ImportError:
        return False
    return bool(
        supports_fp8_prefill_fused(
            num_heads=num_heads,
            head_dim=head_dim,
            page_size=page_size,
            topk=topk,
            shared_page_table=shared_page_table,
        )
    )


def _tensor_alignment(tensor: torch.Tensor) -> int:
    if hasattr(tensor, "fake_mode") or tensor.is_meta:
        pointer = int(tensor.storage_offset()) * int(tensor.element_size())
    else:
        pointer = int(tensor.data_ptr())
    return min(16, pointer & -pointer) if pointer else 16


def _b12x_fp8_grouped_decode_predicate():
    try:
        from b12x.attention.dsa_indexer.fp8_grouped_decode import supports_fp8_grouped_decode
    except ImportError:
        return None
    return supports_fp8_grouped_decode


def supports_fp8_request_ids(
    caps: dsa_indexer.Caps,
    *,
    query: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
    shared_page_table: bool = False,
) -> bool:
    """Return True when installed b12x supports grouped planar-FP8 decode with request_ids."""
    predicate = _b12x_fp8_grouped_decode_predicate()
    if predicate is None:
        return False
    route = getattr(caps, "route", "auto")
    output_index_space = getattr(caps, "output_index_space", "logical")
    score_mode = getattr(caps, "score_mode", "dsa")
    if (
        getattr(caps, "cache_format", "fp8") != "fp8"
        or getattr(caps, "mode", "decode") != "decode"
        or shared_page_table
        or route not in ("auto", "paged_grouped")
        or output_index_space != "logical"
    ):
        return False
    k_stride = None if cache is None else int(cache.stride(0))
    k_align = None if cache is None else _tensor_alignment(cache)
    q_align = None if query is None else _tensor_alignment(query)
    return bool(
        predicate(
            num_heads=int(caps.num_q_heads),
            head_dim=int(dsa_indexer.INDEX_HEAD_DIM),
            page_size=int(caps.page_size),
            topk=int(caps.topk),
            has_request_ids=True,
            score_mode=str(score_mode),
            output_physical_slots=False,
            k_cache_row_stride=k_stride,
            k_cache_alignment=k_align,
            q_fp8_alignment=q_align,
        )
    )


@torch.library.custom_op("flare::sparse_indexer", mutates_args=("output", "scores", "scratch"))
def _select(query: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, pages: torch.Tensor,
            lengths: torch.Tensor, active: torch.Tensor | None, output: torch.Tensor, scores: torch.Tensor | None,
            scratch: torch.Tensor, handle: int, request_ids: torch.Tensor | None = None) -> None:
    extra = {} if request_ids is None else {"request_ids": request_ids}
    binding = dsa_indexer.bind(plan_from_handle(handle), scratch=scratch, q_fp8=query,
        query_weights=weights, index_k_cache=cache, page_table=pages, cache_lengths=lengths,
        active_width=active, output_indices=output, output_scores=scores, **extra)
    dsa_indexer.run(binding)


@_select.register_fake
def _fake_select(query, weights, cache, pages, lengths, active, output, scores, scratch, handle, request_ids=None):
    pass


class PreparedSparseIndexer:
    """Select sparse cache records using the recipe's fixed geometry and index space.

    Prefill plans require one shared page table; decode plans accept either a
    per-query page table (``request_ids=None``) or a request-indexed page table
    paired with contiguous 1-D ``int32`` ``request_ids`` mapping each query row
    to its request slot for grouped planar-FP8 decode. Device lengths determine
    each row's visible candidate prefix. Inputs and output remain in caller-owned
    storage. Tuning uses private finite operands, then finalization binds the
    selected plan to the shared arena.
    """

    def __init__(self, query, weights, cache, page_table, lengths, active_width, output, *,
                 caps, session, name, workspace, scores=None, request_ids=None):
        if request_ids is not None:
            is_fp8 = getattr(caps, "cache_format", "fp8") == "fp8"
            if is_fp8 and _b12x_fp8_grouped_decode_predicate() is None:
                raise RuntimeError(
                    "PreparedSparseIndexer with request_ids requires b12x grouped planar-FP8 decode support"
                )
            if page_table.ndim != 2 or page_table.shape[0] < 1:
                raise ValueError("request_ids requires a non-empty 2D page_table")
            if (
                request_ids.ndim != 1
                or request_ids.shape[0] != query.shape[0]
                or request_ids.dtype != torch.int32
                or request_ids.device != query.device
                or not request_ids.is_contiguous()
            ):
                raise ValueError("request_ids must be contiguous int32 [rows] on the query device")
            if is_fp8 and not supports_fp8_request_ids(
                caps,
                query=query,
                cache=cache,
                shared_page_table=page_table.stride(0) == 0,
            ):
                raise ValueError(
                    "PreparedSparseIndexer with request_ids requires an eligible FP8 grouped decode plan"
                )
        self.inputs = {"q_fp8": query, "query_weights": weights, "index_k_cache": cache,
            "page_table": page_table, "cache_lengths": lengths, "active_width": active_width,
            "output_indices": output, "output_scores": scores}
        if request_ids is not None:
            self.inputs["request_ids"] = request_ids
        self._uses_request_ids = request_ids is not None
        self.output, self.scores = output, scores
        self.plan = dsa_indexer.plan(caps,
            invocation=dsa_indexer.invocation_from_tensors(caps, **self.inputs))

        declaration = self.inputs

        def prepare(state):
            storage = planned_scratch(state.layout.scratch_specs(), workspace)
            runtime = fixtures.bind(state, declaration, storage)
            return PreparedCall(run=lambda: fixtures.run(state, runtime, declaration),
                                owners=prime_owners(workspace, storage, runtime))

        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            benchmark_call=partial(fixtures.benchmark_call, arguments=declaration,
                                   session=session, workspace=workspace)),))

        def finalize():
            if self.output is None:
                return
            self.binding = dsa_indexer.bind(self.plan,
                scratch=planned_scratch(self.plan.scratch_specs(), workspace), **declaration)

        self._finalize = finalize
        register_finalizer(session, finalize, workspace=workspace)

    def rebind_cache(self, cache):
        """Bind a replacement index cache before capture; its page count is a runtime bound."""
        self.inputs["index_k_cache"] = cache
        if self._finalize is not None:
            self._finalize()

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.score_layout = None if self.scores is None else (tuple(self.scores.shape), tuple(self.scores.stride()), self.scores.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.inputs = {"index_k_cache": self.inputs["index_k_cache"]}
        self.output = self.scores = self.binding = self._finalize = None

    def __call__(self, query=None, weights=None, page_table=None, lengths=None, active_width=None, *,
                 cache=None, request_ids=None):
        if self.output is not None:
            return dsa_indexer.run(self.binding)
        if (request_ids is not None) != self._uses_request_ids:
            raise ValueError("request_ids presence must match the prepared PreparedSparseIndexer declaration")
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        scores = None if self.score_layout is None else torch.empty_strided(self.score_layout[0], self.score_layout[1],
            dtype=self.score_layout[2], device=query.device)
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        _select(query, weights, self.inputs["index_k_cache"] if cache is None else cache, page_table,
                lengths, active_width, output, scores, scratch, self.plan.handle, request_ids)
        return output if scores is None else (output, scores)
