# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unpooled GLM-5.4 IndexShare DSA key writes, query preparation, and sparse selection."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x.attention import dsa_indexer
from b12x.attention._shared.mrope import compute_inv_freq
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.indexer_sm103 import Sm103SparseIndexer
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .contract import INDEX_RECORD_BYTES, INDEX_TOPK, PAGE_RECORDS
from .dcp import ContextParallel, merge_candidates, pack_candidates
from .model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA

INDEX_HIDDEN_SIZE = 6144
INDEX_Q_LORA_RANK = 2048
INDEX_NUM_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_ROPE_DIM = 64
INDEX_K_NORM_EPS = 1e-6
_SELECT_ROWS = 512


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
    ) -> IndexState:
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 index state requires positive page capacity, got {pages!r}")
        blocks_per_page = _validate_blocks_per_page(page_tokens)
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

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        empty: bool = False,
    ) -> IndexScratch:
        if type(tokens) is not int or tokens <= 0 or type(blocks) is not int or blocks <= 0:
            raise ValueError("GLM-5.4 index scratch requires positive token and block capacities")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 index scratch requires mode 'decode' or 'prefill', got {mode!r}")
        blocks_per_page = _validate_blocks_per_page(page_tokens)
        index_blocks = blocks * blocks_per_page
        alloc = torch.empty if empty else torch.zeros
        table_rows = 1 if mode == "prefill" else tokens
        return cls(
            key=alloc((tokens, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
            query=alloc((tokens, INDEX_NUM_HEADS * INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
            query_fp8=alloc((tokens, INDEX_NUM_HEADS, INDEX_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
            query_scales=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32, device=device),
            raw_weights=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32, device=device),
            weights=alloc((tokens, INDEX_NUM_HEADS), dtype=torch.float32, device=device),
            cache_lengths=alloc((tokens,), dtype=torch.int32, device=device),
            topk_indices=alloc((tokens, INDEX_TOPK), dtype=torch.int32, device=device),
            selected_lengths=alloc((tokens,), dtype=torch.int32, device=device),
            page_table=alloc((table_rows, index_blocks), dtype=torch.int32, device=device),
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
        )


class PreparedGlm54Indexer:
    """Unpooled IndexShare DSA indexer for GLM-5.4 full-indexer and MTP layers.

    Only physical full-indexer layers (and MTP layer 78) instantiate this
    operator; shared layers reuse the preceding full-indexer layer's top-k
    indices without owning an index cache or projections.

    Key writes apply FP32 LayerNorm (``eps=1e-6``), interleaved MRoPE over the
    leading 64 channels, normalized 128-channel Hadamard rotation, and FP8 E4M3
    quantization into 64-record uint8 pages. Inactive rows marked by negative
    ``token_slots`` perform zero cache writes. Query preparation applies the
    matching interleaved MRoPE, Hadamard rotation, and FP8 E4M3 quantization,
    folding query row scales and ``(32 * 128) ** -0.5`` into the FP32 head
    weights computed by ``weights_proj``. Returned ``topk_indices`` are int32
    physical slots for replicated caches or global logical positions for
    context-parallel caches, with ``selected_lengths`` bounded by 2048.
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
        context: ContextParallel | None = None,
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

        blocks_per_page = _validate_blocks_per_page(page_tokens)
        self._sm103 = sm103.is_sm103(device)
        if context is not None and (blocks_per_page != 1 or self._sm103):
            raise ValueError("GLM-5.4 context-parallel indexing requires 64 local records per page on SM120/SM121")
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
        self.select_step = min(select_chunk_rows, rows) if mode == "prefill" else rows
        self.context = context
        if context is not None:
            self.select_step = min(self.select_step, _SELECT_ROWS)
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
        selector_cls = Sm103SparseIndexer if self._sm103 else PreparedSparseIndexer
        self._slices = tuple(
            (start, min(start + self.select_step, rows))
            for start in range(0, rows, self.select_step)
        )
        # Each slice consumes its local scores and gathered pairs before the next selection.
        scores = None
        self.gathers = ()
        if context is not None:
            scores = declaration_tensor(
                context.examples,
                "glm54.index_scores",
                (self.select_step, INDEX_TOPK),
                torch.float32,
                device,
            )
            columns = INDEX_TOPK * 2
            packed = declaration_tensor(
                context.examples,
                "glm54.index_pairs",
                (self.select_step, columns),
                torch.float32,
                device,
            )
            gathered = declaration_tensor(
                context.examples,
                "glm54.gathered_pairs",
                (self.select_step, columns * context.shards.world),
                torch.float32,
                device,
            )
            self.gathers = tuple(
                PreparedAllGather(
                    packed[: end - start],
                    gathered[: end - start],
                    runtime=context.candidates,
                    session=session,
                    coordinator=context.coordinator,
                    name=f"{name}.candidates{start}",
                )
                for start, end in self._slices
            )
        self.selectors = tuple(
            selector_cls(
                scratch.query_fp8[start:end],
                scratch.weights[start:end],
                flat_cache,
                page_table[start:end],
                scratch.cache_lengths[start:end],
                None,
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
                    output_index_space="physical" if context is None else "logical",
                    mode=mode,
                ),
                session=session,
                name=f"{name}.select" if len(self._slices) == 1 else f"{name}.select{start}",
                workspace=workspace,
                scores=None if scores is None else scores[: end - start],
            )
            for start, end in self._slices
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
            for gather in self.gathers:
                gather.functional(session=session)
            self.scratch = None
            self.metadata = None
            self.source = None
            self.query_residual = None
            self._functional = True
        return self

    def _select_global(self, query, weights, page_table, lengths, scratch=None):
        shards = self.context.shards
        flat_cache = self.cache.view(self.cache.shape[0], -1)
        chunks, counts = [], []
        for selector, gather, (start, end) in zip(
            self.selectors, self.gathers, self._slices, strict=True
        ):
            local_lengths = lengths[start:end]
            if self._functional:
                indices, scores = selector(
                    query[start:end],
                    weights[start:end],
                    page_table[start:end],
                    local_lengths,
                    cache=flat_cache,
                )
            else:
                # Bound b12x calls return only indices and write scores into the declared destination.
                indices, scores = selector(), selector.scores
            packed = pack_candidates(
                indices, scores, local_lengths, shards.index, shards.world
            )
            gathered = gather(packed.view(end - start, -1))
            selected, count = merge_candidates(gathered.view(end - start, -1, 2))
            if scratch is not None:
                scratch.topk_indices[start:end].copy_(selected)
                scratch.selected_lengths[start:end].copy_(count)
            elif len(self._slices) == 1:
                return selected, count
            else:
                chunks.append(selected)
                counts.append(count)
        if scratch is not None:
            return scratch.topk_indices, scratch.selected_lengths
        return torch.cat(chunks), torch.cat(counts)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result, _ = self.forward(source, query_residual, metadata, scratch)
        return result

    def forward(
        self,
        source: torch.Tensor,
        query_residual: torch.Tensor,
        metadata: IndexMetadata,
        scratch: IndexScratch | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], IndexScratch | None]:
        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)
        inv_freq = self.inv_freq if self.apply_mrope else None
        cache_lengths = (metadata.positions + 1).clamp_min(0).to(torch.int32)
        if self.context is not None:
            cache_lengths = self.context.shards.local_tokens(cache_lengths)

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
            page_table = self._build_page_table(metadata, rows)
            if self.context is not None:
                return self._select_global(q_fp8, scaled_weights, page_table, cache_lengths), None
            flat_cache = self.cache.view(self.cache.shape[0], -1)
            chunks = []
            for selector, (start, end) in zip(self.selectors, self._slices, strict=True):
                selected = selector(
                    q_fp8[start:end],
                    scaled_weights[start:end],
                    page_table[start:end],
                    cache_lengths[start:end],
                    None,
                    cache=flat_cache,
                )
                if self._sm103:
                    selected = _logical_to_physical_slots(selected, page_table[start:end])
                chunks.append(selected)
            topk_indices = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            return (topk_indices, cache_lengths.clamp_max(self.index_topk)), None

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
        if self.mode == "prefill":
            s.page_table.copy_(self._expand_block_table(metadata.block_table[:1]))
            page_table = s.page_table.expand(rows, -1)
        else:
            s.page_table.copy_(self._expand_block_table(metadata.block_table[metadata.requests.long()]))
            page_table = s.page_table
        if self.context is not None:
            return self._select_global(s.query_fp8, s.weights, page_table, s.cache_lengths, s), s
        s.selected_lengths.copy_(cache_lengths.clamp_max(self.index_topk))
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
]
