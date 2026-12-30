# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unpooled GLM-5.4 IndexShare DSA key writes, query preparation, and sparse physical selection."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x.attention import dsa_indexer
from b12x.attention._shared.mrope import compute_inv_freq
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.indexer import (
    PreparedSparseIndexer,
    supports_fp8_prefill_fused_route,
)
from hyperflare_recipes.components.indexer_sm103 import Sm103SparseIndexer
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .contract import INDEX_RECORD_BYTES, PAGE_RECORDS
from .model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA

INDEX_HIDDEN_SIZE = 6144
INDEX_Q_LORA_RANK = 2048
INDEX_NUM_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_ROPE_DIM = 64
INDEX_TOPK = 2048
INDEX_K_NORM_EPS = 1e-6
_SELECT_ROWS = 512


def _supports_32h_prefill_fused() -> bool:
    return supports_fp8_prefill_fused_route(
        num_heads=INDEX_NUM_HEADS,
        head_dim=INDEX_HEAD_DIM,
        page_size=PAGE_RECORDS,
        topk=INDEX_TOPK,
        shared_page_table=True,
    )


def compute_active_width(positions: torch.Tensor) -> torch.Tensor:
    """Return the invocation's int32[1] active cache width from positions (0 for all-padded rows)."""
    return (positions.amax() + 1).clamp_min(0).reshape(1).to(torch.int32)


def _validate_active_width(
    active_width: torch.Tensor,
    device: torch.device,
    *,
    label: str,
) -> torch.Tensor:
    if (
        not isinstance(active_width, torch.Tensor)
        or active_width.shape != (1,)
        or active_width.dtype != torch.int32
        or active_width.device != device
        or not active_width.is_contiguous()
    ):
        raise ValueError(
            f"GLM-5.4 indexer {label} active_width must be contiguous int32 [1] on {device}"
        )
    return active_width


def _validate_blocks_per_page(page_tokens: int) -> int:
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % PAGE_RECORDS != 0:
        raise ValueError(f"GLM-5.4 page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}")
    return page_tokens // PAGE_RECORDS


def _logical_to_physical_slots(
    logical_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    page_size: int = PAGE_RECORDS,
) -> torch.Tensor:
    """Translate logical token indices to physical 64-record block slots, preserving -1 entries."""
    valid = logical_indices >= 0
    safe_idx = logical_indices.clamp_min(0).to(torch.int64)
    page_idx = safe_idx // page_size
    page_off = safe_idx - page_idx * page_size
    max_pages = page_table.shape[1]
    in_bounds = valid & (page_idx < max_pages)
    safe_page_idx = page_idx.clamp_max(max_pages - 1)
    physical_page = page_table.gather(1, safe_page_idx).to(torch.int64)
    physical_slot = (physical_page * page_size + page_off).to(torch.int32)
    return torch.where(in_bounds & (physical_page >= 0), physical_slot, -1)


@dataclass(frozen=True)
class IndexState:
    """Paged unpooled FP8 indexer key cache for one full-indexer or MTP layer."""

    cache: torch.Tensor

    @classmethod
    def allocate(
        cls,
        pages: int,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        dcp_size: int = 1,
    ) -> IndexState:
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 index state requires positive page capacity, got {pages!r}")
        from .state import resolve_page_geometry

        blocks_per_page = resolve_page_geometry(page_tokens, dcp_size=dcp_size)[0]
        return cls(
            torch.zeros(
                (pages * blocks_per_page, PAGE_RECORDS, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            )
        )


@dataclass(frozen=True)
class IndexMetadata:
    """Invocation-local positions, cache slots, and page tables for GLM-5.4 attention and indexing."""

    positions: torch.Tensor
    mrope_positions: torch.Tensor
    token_slots: torch.Tensor
    swa_token_slots: torch.Tensor
    requests: torch.Tensor
    state_slots: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor
    swa_block_table: torch.Tensor
    num_tokens: torch.Tensor
    num_seqs: torch.Tensor
    active_width: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        blocks: int,
        device,
        *,
        swa_blocks: int = 1,
    ) -> IndexMetadata:
        if any(type(v) is not int or v <= 0 for v in (tokens, sequences, blocks, swa_blocks)):
            raise ValueError("GLM-5.4 index metadata requires positive integer capacities")
        return cls(
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            mrope_positions=torch.full((3, tokens), -1, dtype=torch.int64, device=device),
            token_slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            swa_token_slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            requests=torch.zeros(tokens, dtype=torch.int32, device=device),
            state_slots=torch.full((sequences,), -1, dtype=torch.int64, device=device),
            query_start_loc=torch.zeros(sequences + 1, dtype=torch.int32, device=device),
            block_table=torch.full((sequences, blocks), -1, dtype=torch.int32, device=device),
            swa_block_table=torch.full((sequences, swa_blocks), -1, dtype=torch.int32, device=device),
            num_tokens=torch.zeros(1, dtype=torch.int32, device=device),
            num_seqs=torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class IndexScratch:
    """Caller-owned intermediate and output buffers for one unpooled GLM-5.4 indexer pass."""

    key: torch.Tensor
    query: torch.Tensor
    query_fp8: torch.Tensor
    query_scales: torch.Tensor
    raw_weights: torch.Tensor
    weights: torch.Tensor
    cache_lengths: torch.Tensor
    topk_indices: torch.Tensor
    selected_lengths: torch.Tensor
    page_table: torch.Tensor
    scores: torch.Tensor | None = None
    active_width: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        dcp_size: int = 1,
        empty: bool = False,
        buffers=None,
    ) -> IndexScratch:
        if type(tokens) is not int or tokens <= 0 or type(blocks) is not int or blocks <= 0:
            raise ValueError("GLM-5.4 index scratch requires positive token and block capacities")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 index scratch requires mode 'decode' or 'prefill', got {mode!r}")
        if buffers is not None and empty:
            raise ValueError("GLM-5.4 index scratch cannot combine GraphBuffers with empty=True")
        if dcp_size > 1 and mode == "decode":
            unit = PAGE_RECORDS * dcp_size
            if page_tokens % unit != 0:
                raise ValueError(f"GLM-5.4 DCP={dcp_size} requires page_tokens multiple of {unit}, got {page_tokens!r}")
            blocks_per_page = page_tokens // unit
        else:
            blocks_per_page = _validate_blocks_per_page(page_tokens)
        index_blocks = blocks * blocks_per_page
        raw_alloc = torch.empty if empty else torch.zeros

        def alloc(shape: tuple[int, ...], *, dtype: torch.dtype) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return raw_alloc(shape, dtype=dtype, device=device)

        table_rows = 1 if mode == "prefill" else tokens
        scores = (
            alloc((tokens, INDEX_TOPK), dtype=torch.float32)
            if (dcp_size > 1 and mode == "decode")
            else None
        )
        return cls(
            key=alloc((tokens, INDEX_HEAD_DIM), dtype=torch.bfloat16),
            query=alloc((tokens, INDEX_NUM_HEADS * INDEX_HEAD_DIM), dtype=torch.bfloat16),
            query_fp8=alloc((tokens, INDEX_NUM_HEADS, INDEX_HEAD_DIM), dtype=torch.float8_e4m3fn),
            query_scales=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32),
            raw_weights=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32),
            weights=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32),
            cache_lengths=alloc((tokens,), dtype=torch.int32),
            topk_indices=alloc((tokens, INDEX_TOPK), dtype=torch.int32),
            selected_lengths=alloc((tokens,), dtype=torch.int32),
            page_table=alloc((table_rows, index_blocks), dtype=torch.int32),
            scores=scores,
            active_width=alloc((1,), dtype=torch.int32) if mode == "prefill" else None,
        )

    def rows(self, tokens: int, mode: str) -> IndexScratch:
        if type(tokens) is not int or not 0 < tokens <= self.key.shape[0]:
            raise ValueError("GLM-5.4 index rows exceed scratch capacity")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 index rows require mode 'decode' or 'prefill', got {mode!r}")
        table_rows = 1 if mode == "prefill" else tokens
        if table_rows > self.page_table.shape[0]:
            raise ValueError("GLM-5.4 index request rows exceed page-table scratch capacity")
        return IndexScratch(
            key=self.key[:tokens],
            query=self.query[:tokens],
            query_fp8=self.query_fp8[:tokens],
            query_scales=self.query_scales[:tokens],
            raw_weights=self.raw_weights[:tokens],
            weights=self.weights[:tokens],
            cache_lengths=self.cache_lengths[:tokens],
            topk_indices=self.topk_indices[:tokens],
            selected_lengths=self.selected_lengths[:tokens],
            page_table=self.page_table[:table_rows],
            scores=None if self.scores is None else self.scores[:tokens],
            active_width=self.active_width if mode == "prefill" else None,
        )


class PreparedGlm54Indexer:
    """Replicated unpooled IndexShare DSA indexer for GLM-5.4 full-indexer and MTP layers.

    Only physical full-indexer layers (and MTP layer 78) instantiate this
    operator; shared layers reuse the preceding full-indexer layer's physical
    top-k indices without owning an index cache or projections.

    Key writes apply FP32 LayerNorm (``eps=1e-6``), interleaved MRoPE over the
    leading 64 channels, normalized 128-channel Hadamard rotation, and FP8 E4M3
    quantization into 64-record uint8 pages. Inactive rows marked by negative
    ``token_slots`` perform zero cache writes. Query preparation applies the
    matching interleaved MRoPE, Hadamard rotation, and FP8 E4M3 quantization,
    folding query row scales and ``(32 * 128) ** -0.5`` into the FP32 head
    weights computed by ``weights_proj``. Returned ``topk_indices`` are int32
    physical 64-record cache slots with ``selected_lengths`` bounded by 2048.
    """

    def __init__(
        self,
        module,
        weights: dict[str, object],
        source: torch.Tensor,
        query_residual: torch.Tensor,
        scratch: IndexScratch,
        state: IndexState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        position_axes: int = 3,
        mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
        rope_theta: float = DEFAULT_TEXT_ROPE_THETA,
        inv_freq: torch.Tensor | None = None,
        hadamard: bool = True,
        apply_mrope: bool = True,
        power_of_two_scale: bool = True,
        select_chunk_rows: int = _SELECT_ROWS,
        dcp=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 indexer mode must be 'decode' or 'prefill', got {mode!r}")
        if mode == "prefill" and metadata.state_slots.numel() != 1:
            raise ValueError("GLM-5.4 indexer prefill requires a single sequence in metadata")
        if position_axes not in (1, 3):
            raise ValueError(f"GLM-5.4 indexer position_axes must be 1 or 3, got {position_axes!r}")
        if type(select_chunk_rows) is not int or select_chunk_rows <= 0:
            raise ValueError(f"select_chunk_rows must be a positive integer, got {select_chunk_rows!r}")

        rows = int(source.shape[0])
        device = source.device
        if (
            source.ndim != 2
            or rows <= 0
            or source.shape != (rows, INDEX_HIDDEN_SIZE)
            or query_residual.shape != (rows, INDEX_Q_LORA_RANK)
            or source.dtype != torch.bfloat16
            or query_residual.dtype != torch.bfloat16
            or query_residual.device != device
        ):
            raise ValueError(
                f"GLM-5.4 indexer requires BF16 source [{rows}, {INDEX_HIDDEN_SIZE}] "
                f"and query_residual [{rows}, {INDEX_Q_LORA_RANK}] on one device"
            )
        if (
            module.hidden_size != INDEX_HIDDEN_SIZE
            or module.n_heads != INDEX_NUM_HEADS
            or module.head_dim != INDEX_HEAD_DIM
            or module.qk_rope_head_dim != INDEX_ROPE_DIM
            or module.index_topk != INDEX_TOPK
        ):
            raise ValueError(
                "GLM-5.4 indexer requires hidden_size=6144, 32 heads, head_dim=128, "
                "qk_rope_head_dim=64, and index_topk=2048"
            )

        dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        dcp_decode = dcp is not None and mode == "decode"
        if dcp_decode:
            unit = PAGE_RECORDS * dcp_size
            if page_tokens % unit != 0:
                raise ValueError(f"GLM-5.4 DCP={dcp_size} requires page_tokens multiple of {unit}, got {page_tokens!r}")
            blocks_per_page = page_tokens // unit
        else:
            blocks_per_page = _validate_blocks_per_page(page_tokens)
        logical_blocks = int(metadata.block_table.shape[1])
        index_blocks = logical_blocks * blocks_per_page
        expected_table_rows = 1 if mode == "prefill" else rows
        if (
            scratch.key.shape != (rows, INDEX_HEAD_DIM)
            or scratch.query.shape != (rows, INDEX_NUM_HEADS * INDEX_HEAD_DIM)
            or scratch.query_fp8.shape != (rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM)
            or scratch.query_scales.shape != (rows, INDEX_NUM_HEADS)
            or scratch.raw_weights.shape != (rows, INDEX_NUM_HEADS)
            or scratch.weights.shape != (rows, INDEX_NUM_HEADS)
            or scratch.cache_lengths.shape != (rows,)
            or scratch.topk_indices.shape != (rows, INDEX_TOPK)
            or scratch.selected_lengths.shape != (rows,)
            or scratch.page_table.shape != (expected_table_rows, index_blocks)
            or metadata.positions.shape != (rows,)
            or metadata.mrope_positions.shape != (3, rows)
            or metadata.token_slots.shape != (rows,)
            or metadata.requests.shape != (rows,)
        ):
            raise ValueError("GLM-5.4 indexer scratch and metadata capacities do not match")
        if (
            state.cache.dtype != torch.uint8
            or state.cache.ndim != 3
            or tuple(state.cache.shape[1:]) != (PAGE_RECORDS, INDEX_RECORD_BYTES)
            or state.cache.device != device
        ):
            raise ValueError(
                f"GLM-5.4 index state cache must be uint8 [blocks, {PAGE_RECORDS}, {INDEX_RECORD_BYTES}] on {device}"
            )

        self.module = module
        self.scratch: IndexScratch | None = scratch
        self.state = state
        self.cache = state.cache
        self.metadata: IndexMetadata | None = metadata
        self.mode = mode
        self.rows = rows
        self.logical_blocks = logical_blocks
        self.blocks_per_page = blocks_per_page
        self.index_blocks = index_blocks
        self.index_topk = INDEX_TOPK
        self.position_axes = position_axes
        self.apply_mrope = bool(apply_mrope)
        self.k_norm_eps = float(getattr(module.k_norm, "eps", INDEX_K_NORM_EPS))
        self.dcp = dcp
        self.dcp_size = dcp_size
        self._functional = False
        self.source: torch.Tensor | None = source
        self.query_residual: torch.Tensor | None = query_residual

        k_norm_weight = weights["indexer.k_norm.weight"]
        k_norm_bias = weights["indexer.k_norm.bias"]
        if not isinstance(k_norm_weight, torch.Tensor) or not isinstance(k_norm_bias, torch.Tensor):
            raise TypeError("indexer.k_norm.weight and indexer.k_norm.bias must be tensors")
        record_numeric_tensor(k_norm_weight)
        record_numeric_tensor(k_norm_bias)
        module.k_norm.weight = torch.nn.Parameter(k_norm_weight, requires_grad=False)
        module.k_norm.bias = torch.nn.Parameter(k_norm_bias, requires_grad=False)
        self.k_norm_weight = k_norm_weight
        self.k_norm_bias = k_norm_bias

        if inv_freq is None:
            self.inv_freq = persistent_copy(
                compute_inv_freq(INDEX_ROPE_DIM, rope_theta, device=device)
            )
        else:
            if (
                inv_freq.shape != (INDEX_ROPE_DIM // 2,)
                or inv_freq.dtype != torch.float32
                or inv_freq.device != device
                or not inv_freq.is_contiguous()
            ):
                raise ValueError(
                    f"inv_freq must be contiguous float32 ({INDEX_ROPE_DIM // 2},) on {device}"
                )
            self.inv_freq = inv_freq

        self._subblock_offsets = (
            persistent_copy(torch.arange(blocks_per_page, dtype=torch.int32, device=device))
            if blocks_per_page > 1
            else None
        )

        # Projections: wk (6144 -> 128 BF16), wq_b (2048 -> 4096 BF16),
        # weights_proj (6144 -> 32 FP32 accumulation matching GlmLoopIndexerWeightsProjection).
        self.key_projection = prepare_projection(
            source,
            weights["indexer.wk"],
            scratch.key,
            session=session,
            name=f"{name}.wk",
            workspace=workspace,
            activation_mode="auto",
        )
        self.query_projection = prepare_projection(
            query_residual,
            weights["indexer.wq_b"],
            scratch.query,
            session=session,
            name=f"{name}.wq_b",
            workspace=workspace,
            activation_mode="auto",
        )
        self.weight_projection = UnquantizedProjection(
            source,
            weights["indexer.weights_proj"],
            scratch.raw_weights,
            session=session,
            name=f"{name}.weights_proj",
        )

        section_arg = tuple(mrope_section) if (self.apply_mrope and position_axes == 3) else None
        self.key_plan = glm_unpooled.plan_write_keys(
            device,
            head_dim=INDEX_HEAD_DIM,
            rope_dim=INDEX_ROPE_DIM,
            page_size=PAGE_RECORDS,
            hadamard=bool(hadamard),
            apply_mrope=self.apply_mrope,
            position_axes=position_axes,
            mrope_section=section_arg,
            power_of_two_scale=bool(power_of_two_scale),
            norm_dtype=k_norm_weight.dtype,
        )
        self.query_plan = glm_unpooled.plan_prepare_queries(
            device,
            head_dim=INDEX_HEAD_DIM,
            rope_dim=INDEX_ROPE_DIM,
            hadamard=bool(hadamard),
            apply_mrope=self.apply_mrope,
            position_axes=position_axes,
            mrope_section=section_arg,
            power_of_two_scale=bool(power_of_two_scale),
        )

        example_pos = (
            None
            if not self.apply_mrope
            else (metadata.mrope_positions if position_axes == 3 else metadata.positions)
        )
        example_freq = self.inv_freq if self.apply_mrope else None
        key_args = (scratch.key, k_norm_weight, k_norm_bias, state.cache, metadata.token_slots)
        query_args = (
            scratch.query.view(rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM),
            scratch.raw_weights,
            scratch.query_fp8,
            scratch.query_scales,
            scratch.weights,
        )
        k_norm_eps = self.k_norm_eps
        declare(
            session,
            (
                self.key_plan.request(
                    name=f"{name}.write_keys",
                    prepare_call=lambda plan_state: PreparedCall(
                        run=lambda: plan_state.write_keys(
                            *key_args,
                            position_ids=example_pos,
                            inv_freq=example_freq,
                            eps=k_norm_eps,
                        )
                    ),
                ),
                self.query_plan.request(
                    name=f"{name}.prepare_queries",
                    prepare_call=lambda plan_state: PreparedCall(
                        run=lambda: plan_state.prepare_queries(
                            *query_args,
                            position_ids=example_pos,
                            inv_freq=example_freq,
                        )
                    ),
                ),
            ),
        )

        page_table = scratch.page_table.expand(rows, -1) if mode == "prefill" else scratch.page_table
        flat_cache = state.cache.view(state.cache.shape[0], -1)
        self._sm103 = sm103.is_sm103(device)
        selector_cls = Sm103SparseIndexer if self._sm103 else PreparedSparseIndexer
        self._use_active_width = bool(mode == "prefill" and not self._sm103)
        self._use_prefill_fused = bool(
            mode == "prefill" and not self._sm103 and _supports_32h_prefill_fused()
        )
        self.select_step = (
            rows
            if (mode != "prefill" or self._use_prefill_fused)
            else min(select_chunk_rows, rows)
        )
        if self._use_active_width:
            bound_active_width = (
                metadata.active_width
                if metadata.active_width is not None
                else scratch.active_width
            )
            if bound_active_width is not None:
                self._active_width = _validate_active_width(
                    bound_active_width,
                    device,
                    label="metadata" if metadata.active_width is not None else "scratch",
                )
            else:
                self._active_width = torch.full(
                    (1,), index_blocks * PAGE_RECORDS, dtype=torch.int32, device=device
                )
        else:
            self._active_width = None
        self._slices = tuple(
            (start, min(start + self.select_step, rows))
            for start in range(0, rows, self.select_step)
        )
        self.selectors = tuple(
            selector_cls(
                scratch.query_fp8[start:end],
                scratch.weights[start:end],
                flat_cache,
                page_table[start:end],
                scratch.cache_lengths[start:end],
                self._active_width,
                scratch.topk_indices[start:end],
                caps=None
                if selector_cls is Sm103SparseIndexer
                else dsa_indexer.Caps(
                    device=device,
                    num_q_heads=INDEX_NUM_HEADS,
                    max_q_rows=end - start,
                    max_page_table_width=index_blocks,
                    topk=INDEX_TOPK,
                    page_size=PAGE_RECORDS,
                    output_index_space="logical" if dcp_decode else "physical",
                    mode=mode,
                    **({"route": "prefill_fused"} if self._use_prefill_fused else {}),
                ),
                session=session,
                name=f"{name}.select" if len(self._slices) == 1 else f"{name}.select{start}",
                workspace=workspace,
                scores=(
                    scratch.scores[start:end]
                    if (dcp_decode and scratch.scores is not None)
                    else None
                ),
            )
            for start, end in self._slices
        )
        self.dcp_owner_topk = None
        if dcp_decode:
            from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK
            from ignition.preparation.examples import declaration_tensor

            class _DeclBuf:
                def __init__(self, ex_map, dev, pref):
                    self._ex, self._dev, self._pref, self._i = ex_map, dev, pref, 0

                def zeros(self, shape, dtype):
                    self._i += 1
                    return declaration_tensor(
                        self._ex,
                        f"{self._pref}{self._i}",
                        tuple(shape),
                        dtype,
                        self._dev,
                    )

            bufs = _DeclBuf(self.dcp.examples, device, f"glm54_idx_topk_r{rows}.")
            local_ids_ex = bufs.zeros((rows, INDEX_TOPK), torch.int32)
            local_scores_ex = bufs.zeros((rows, INDEX_TOPK), torch.float32)
            active_ex = bufs.zeros((rows,), torch.bool)
            out_global_ex = bufs.zeros((rows, INDEX_TOPK), torch.int32)
            self.dcp_owner_topk = PreparedOwnerTopK(
                local_ids_ex,
                local_scores_ex,
                active_ex,
                self.dcp.rank_tensor,
                out_global_ex,
                owner_runtime=self.dcp.topk_owner,
                allgather_runtime=self.dcp.topk_allgather,
                fused=True,
                group_records=1,
                cutoff_last=True,
                session=session,
                coordinator=self.dcp.coordinator,
                name=f"{name}.dcp_topk",
                buffers=bufs,
            )
        self.scratch_plans = (
            self.key_projection.plan,
            self.query_projection.plan,
            *(s.plan for s in self.selectors if isinstance(s, PreparedSparseIndexer)),
        )

    def _position_ids(self, metadata: IndexMetadata) -> torch.Tensor | None:
        if not self.apply_mrope:
            return None
        return metadata.mrope_positions if self.position_axes == 3 else metadata.positions

    def _expand_block_table(self, table: torch.Tensor) -> torch.Tensor:
        if self.blocks_per_page == 1:
            return table
        expanded = torch.where(
            table.unsqueeze(-1) >= 0,
            table.unsqueeze(-1) * self.blocks_per_page + self._subblock_offsets,
            -1,
        )
        return expanded.reshape(table.shape[0], self.index_blocks)

    def _build_page_table(self, metadata: IndexMetadata, rows: int) -> torch.Tensor:
        if self.mode == "prefill":
            base = self._expand_block_table(metadata.block_table[:1])
            return base.expand(rows, -1)
        gathered = metadata.block_table[metadata.requests.long()]
        return self._expand_block_table(gathered)

    def rebind_cache(self, cache: torch.Tensor | IndexState | None = None) -> None:
        """Bind a replacement paged index cache before CUDA graph capture."""
        if cache is None:
            resolved = self.state.cache
        elif isinstance(cache, IndexState):
            self.state = cache
            resolved = cache.cache
        else:
            resolved = cache
        if (
            not isinstance(resolved, torch.Tensor)
            or resolved.dtype != torch.uint8
            or resolved.ndim != 3
            or tuple(resolved.shape[1:]) != (PAGE_RECORDS, INDEX_RECORD_BYTES)
        ):
            raise ValueError(
                f"replacement index cache must be uint8 [blocks, {PAGE_RECORDS}, {INDEX_RECORD_BYTES}]"
            )
        self.cache = resolved
        flat_cache = resolved.view(resolved.shape[0], -1)
        for selector in self.selectors:
            selector.rebind_cache(flat_cache)

    def rebind_pages(self) -> None:
        """Rebind selectors to ``self.state.cache`` after a KV pool resize."""
        self.rebind_cache(self.state.cache)

    def functional(self, *, session) -> PreparedGlm54Indexer:
        """Release declaration scratch so forward invocations allocate intermediates locally."""
        if not self._functional:
            self.key_projection.functional(session=session)
            self.query_projection.functional(session=session)
            self.weight_projection.functional(session=session)
            for selector in self.selectors:
                selector.functional(session=session)
            if self.dcp_owner_topk is not None:
                self.dcp_owner_topk.functional(session=session)
            self.scratch = None
            self.metadata = None
            self.source = None
            self.query_residual = None
            self._active_width = None
            self._functional = True
        return self

    def write_keys(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        cache: torch.Tensor | None = None,
    ) -> None:
        """Project, normalize, rotate, quantize, and store index keys without running top-k selection."""
        target_cache = self.cache if cache is None else cache
        k_proj = self.key_projection(source)
        glm_unpooled.write_unpooled_keys(
            k_proj,
            self.k_norm_weight,
            self.k_norm_bias,
            target_cache,
            metadata.token_slots,
            position_ids=self._position_ids(metadata),
            inv_freq=self.inv_freq if self.apply_mrope else None,
            eps=self.k_norm_eps,
            plan=self.key_plan,
        )

    def __call__(
        self,
        source: torch.Tensor,
        query_residual: torch.Tensor,
        metadata: IndexMetadata,
        scratch: IndexScratch | None = None,
        *,
        linear_index_cache: torch.Tensor | None = None,
        linear_page_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result, _ = self.forward(
            source,
            query_residual,
            metadata,
            scratch,
            linear_index_cache=linear_index_cache,
            linear_page_table=linear_page_table,
        )
        return result

    def score_local_dcp(
        self,
        source: torch.Tensor,
        query_residual: torch.Tensor,
        metadata: IndexMetadata,
        *,
        dcp_visible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-local DCP decode index key write + local top-2048 scoring (0 PCIe)."""
        from .dcp import compute_dcp_local_visible

        if not self._functional or self.dcp is None or self.mode != "decode":
            raise RuntimeError("score_local_dcp() requires functional() DCP decode PreparedGlm54Indexer")
        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)
        inv_freq = self.inv_freq if self.apply_mrope else None
        k_proj = self.key_projection(source)
        glm_unpooled.write_unpooled_keys(
            k_proj,
            self.k_norm_weight,
            self.k_norm_bias,
            self.cache,
            metadata.token_slots,
            position_ids=pos_ids,
            inv_freq=inv_freq,
            eps=self.k_norm_eps,
            plan=self.key_plan,
        )
        q_proj = self.query_projection(query_residual).view(rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM)
        raw_weights = self.weight_projection(source)
        q_fp8 = torch.empty((rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
        q_scales = torch.empty((rows, INDEX_NUM_HEADS), dtype=torch.float32, device=device)
        scaled_weights = torch.empty((rows, INDEX_NUM_HEADS), dtype=torch.float32, device=device)
        glm_unpooled.prepare_unpooled_queries(
            q_proj,
            raw_weights,
            q_fp8,
            q_scales,
            scaled_weights,
            position_ids=pos_ids,
            inv_freq=inv_freq,
            plan=self.query_plan,
        )
        local_cache_lengths = (
            dcp_visible
            if dcp_visible is not None
            else compute_dcp_local_visible(
                metadata.positions,
                dcp_rank=self.dcp.rank_tensor,
                dcp_size=self.dcp_size,
            )
        )
        page_table = self._build_page_table(metadata, rows)
        flat_cache = self.cache.view(self.cache.shape[0], -1)
        id_chunks = []
        score_chunks = []
        for selector, (start, end) in zip(self.selectors, self._slices, strict=True):
            sel_ids, sel_scores = selector(
                q_fp8[start:end],
                scaled_weights[start:end],
                page_table[start:end],
                local_cache_lengths[start:end],
                None,
                cache=flat_cache,
            )
            id_chunks.append(sel_ids)
            score_chunks.append(sel_scores)
        local_ids = id_chunks[0] if len(id_chunks) == 1 else torch.cat(id_chunks, dim=0)
        local_scores = score_chunks[0] if len(score_chunks) == 1 else torch.cat(score_chunks, dim=0)
        return local_ids, local_scores

    def merge_dcp(
        self,
        local_ids: torch.Tensor,
        local_scores: torch.Tensor,
        metadata: IndexMetadata,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        return_global: bool = False,
    ):
        """Merge rank-local top-2048 candidates across DCP ranks and filter to local physical slots."""
        from .dcp import dcp_filter_global_topk_op

        if self.dcp is None or self.dcp_owner_topk is None:
            raise RuntimeError("merge_dcp() requires DCP decode PreparedGlm54Indexer with dcp_owner_topk")
        rows = int(local_ids.shape[0])
        device = local_ids.device
        active = metadata.positions >= 0
        global_topk = self.dcp_owner_topk(
            local_ids,
            local_scores,
            active,
            dependencies=dependencies,
        )
        out_phys = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=device)
        out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
        dcp_filter_global_topk_op(
            global_topk,
            metadata.positions,
            metadata.requests,
            metadata.block_table,
            self.dcp.rank_tensor,
            out_phys,
            out_lengths,
            self.dcp_size,
        )
        if return_global:
            # For underfull rows (visible <= INDEX_TOPK), canonicalize rank-major owner
            # output into ascending logical order with -1 padding at the tail, matching
            # the replicated selector fast path column-for-column. For saturated rows
            # (visible > INDEX_TOPK), preserve owner_topk's cutoff_last ordering so
            # speculative _append_draft_slot() evicts the minimum-scoring cutoff key at
            # column INDEX_TOPK - 1 rather than the highest logical position.
            sentinel = (1 << 31) - 1
            sortable = torch.where(global_topk >= 0, global_topk, sentinel)
            sorted_ids = torch.sort(sortable, dim=-1).values
            underfull_global = torch.where(sorted_ids < sentinel, sorted_ids, -1)
            is_underfull = (metadata.positions + 1) <= INDEX_TOPK
            canonical_global = torch.where(is_underfull[:, None], underfull_global, global_topk)
            global_lengths = (metadata.positions + 1).clamp_min(0).clamp_max(INDEX_TOPK).to(torch.int32)
            return out_phys, out_lengths, canonical_global, global_lengths
        return out_phys, out_lengths

    def forward(
        self,
        source: torch.Tensor,
        query_residual: torch.Tensor,
        metadata: IndexMetadata,
        scratch: IndexScratch | None = None,
        *,
        linear_index_cache: torch.Tensor | None = None,
        linear_page_table: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], IndexScratch | None]:
        if self.dcp is not None and self.mode == "decode":
            raise RuntimeError(
                "DCP decode PreparedGlm54Indexer requires score_local_dcp() + merge_dcp(), not forward()"
            )
        if self.dcp is not None and self.mode == "prefill":
            if not self._functional:
                raise ValueError(
                    "DCP prefill PreparedGlm54Indexer requires functional() mode with "
                    "reconstructed linear_index_cache and linear_page_table"
                )
            if linear_index_cache is None or linear_page_table is None:
                raise ValueError(
                    "DCP prefill PreparedGlm54Indexer requires both linear_index_cache "
                    "and linear_page_table before writing keys"
                )
        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)
        inv_freq = self.inv_freq if self.apply_mrope else None
        cache_lengths = (metadata.positions + 1).clamp_min(0).to(torch.int32)
        selected_lengths = cache_lengths.clamp_max(self.index_topk)

        if self._functional:
            k_proj = self.key_projection(source)
            glm_unpooled.write_unpooled_keys(
                k_proj,
                self.k_norm_weight,
                self.k_norm_bias,
                self.cache,
                metadata.token_slots,
                position_ids=pos_ids,
                inv_freq=inv_freq,
                eps=self.k_norm_eps,
                plan=self.key_plan,
            )
            if linear_index_cache is not None:
                linear_slots = torch.where(metadata.positions >= 0, metadata.positions, -1)
                glm_unpooled.write_unpooled_keys(
                    k_proj,
                    self.k_norm_weight,
                    self.k_norm_bias,
                    linear_index_cache,
                    linear_slots,
                    position_ids=pos_ids,
                    inv_freq=inv_freq,
                    eps=self.k_norm_eps,
                    plan=self.key_plan,
                )
            q_proj = self.query_projection(query_residual).view(rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM)
            raw_weights = self.weight_projection(source)
            q_fp8 = torch.empty((rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
            q_scales = torch.empty((rows, INDEX_NUM_HEADS), dtype=torch.float32, device=device)
            scaled_weights = torch.empty((rows, INDEX_NUM_HEADS), dtype=torch.float32, device=device)
            glm_unpooled.prepare_unpooled_queries(
                q_proj,
                raw_weights,
                q_fp8,
                q_scales,
                scaled_weights,
                position_ids=pos_ids,
                inv_freq=inv_freq,
                plan=self.query_plan,
            )
            if linear_index_cache is not None:
                assert linear_page_table is not None
                page_table = linear_page_table[:1, : self.index_blocks].contiguous().expand(rows, -1)
                flat_cache = linear_index_cache.view(linear_index_cache.shape[0], -1)
            else:
                page_table = self._build_page_table(metadata, rows)
                flat_cache = self.cache.view(self.cache.shape[0], -1)
            active_width = None
            if self._use_active_width:
                active_width = (
                    _validate_active_width(metadata.active_width, device, label="metadata")
                    if metadata.active_width is not None
                    else cache_lengths.amax().reshape(1)
                )
            chunks = []
            for selector, (start, end) in zip(self.selectors, self._slices, strict=True):
                selected = selector(
                    q_fp8[start:end],
                    scaled_weights[start:end],
                    page_table[start:end],
                    cache_lengths[start:end],
                    active_width,
                    cache=flat_cache,
                )
                if self._sm103:
                    selected = _logical_to_physical_slots(selected, page_table[start:end])
                chunks.append(selected)
            topk_indices = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            return (topk_indices, selected_lengths), None

        s = self.scratch if scratch is None else scratch
        if s is None:
            raise ValueError("bound PreparedGlm54Indexer requires an IndexScratch instance")
        k_proj = self.key_projection(source)
        glm_unpooled.write_unpooled_keys(
            k_proj,
            self.k_norm_weight,
            self.k_norm_bias,
            self.cache,
            metadata.token_slots,
            position_ids=pos_ids,
            inv_freq=inv_freq,
            eps=self.k_norm_eps,
            plan=self.key_plan,
        )
        q_proj = self.query_projection(query_residual)
        raw_weights = self.weight_projection(source)
        s = replace(s, key=k_proj, query=q_proj, raw_weights=raw_weights)
        glm_unpooled.prepare_unpooled_queries(
            q_proj.view(rows, INDEX_NUM_HEADS, INDEX_HEAD_DIM),
            raw_weights,
            s.query_fp8,
            s.query_scales,
            s.weights,
            position_ids=pos_ids,
            inv_freq=inv_freq,
            plan=self.query_plan,
        )
        s.cache_lengths.copy_(cache_lengths)
        s.selected_lengths.copy_(selected_lengths)
        if self._active_width is not None:
            if metadata.active_width is None:
                self._active_width.copy_(cache_lengths.amax().reshape(1))
            elif metadata.active_width is not self._active_width:
                self._active_width.copy_(
                    _validate_active_width(metadata.active_width, device, label="metadata")
                )
        if self.mode == "prefill":
            s.page_table.copy_(self._expand_block_table(metadata.block_table[:1]))
            page_table = s.page_table.expand(rows, -1)
        else:
            s.page_table.copy_(self._expand_block_table(metadata.block_table[metadata.requests.long()]))
            page_table = s.page_table
        for selector, (start, end) in zip(self.selectors, self._slices, strict=True):
            selected = selector()
            if self._sm103:
                s.topk_indices[start:end].copy_(_logical_to_physical_slots(selected, page_table[start:end]))
        return (s.topk_indices, s.selected_lengths), s


__all__ = [
    "INDEX_HEAD_DIM",
    "INDEX_HIDDEN_SIZE",
    "INDEX_K_NORM_EPS",
    "INDEX_NUM_HEADS",
    "INDEX_Q_LORA_RANK",
    "INDEX_ROPE_DIM",
    "INDEX_TOPK",
    "IndexMetadata",
    "IndexScratch",
    "IndexState",
    "PreparedGlm54Indexer",
    "compute_active_width",
]
