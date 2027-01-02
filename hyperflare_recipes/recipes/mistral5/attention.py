# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Sparse MQA + FP8 block-128 KV + DSA lightning indexer layers for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import triton
import triton.language as tl
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.fp8_prefill_fused import supports_fp8_prefill_fused
from b12x.attention.qsa import write_fp8_block128_kv
from b12x.preparation import (
    CompileJob,
    MemoryRequirements,
    PreparationSession,
    PreparedCall,
    compile_only_launches,
    custom_plan,
    make_fixed_contract,
    program_cache,
)

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter, pack_width
from hyperflare_recipes.components.indexer import PreparedSparseIndexer, supports_fp8_request_ids
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.selected_attention import (
    PreparedSelectedAttention,
    metadata_tensor,
    tensor_facts,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from .config import DSAConfig, Mistral5Config
from .dcp import (
    SLICE_ROWS,
    ContextParallel,
    PreparedMistral5DCPRecon,
    compute_merge_gate,
    merge_owned_topk,
    pack_scores,
    prepare_compute_merge_gate,
    prepare_merge_owned_topk,
    prepare_pack_scores,
    supports_dcp_prefill_recon,
)
from .pool import PAGE_TOKENS, SparseMQACacheView
from .weights import DSAIndexerWeights, SparseMQAWeights
from .wide_residual import (
    MXFP8Activation,
    _quantize_store_mxfp8_row,
    _store_padded_mxfp8_row,
    allocate_mxfp8_activation,
    weight_supports_fused_mxfp8,
)

DCP_COMM_STREAM_PURPOSE = "mistral5-dcp-comm"
MQA_KV_STREAM_PURPOSE = "mistral5-mqa-kv"
_DSA_AMAX_FLOOR = 1e-10
_MIN_GROUPED_DECODE_REQUESTS = 16
_MIN_GROUPED_DECODE_CONTEXT = 32768


@dataclass(frozen=True)
class _FP8KVWriteQuery:
    """Normalized operand facts retaining b12x's public FP8 block-128 KV writer."""

    operands: tuple


_FP8_KV_WRITE_CONTRACT = make_fixed_contract(
    component_id="mistral5.fp8_block128_kv_write",
    query_type=_FP8KVWriteQuery,
    backend="triton",
)


class _FP8KVWriteState:
    def __init__(self, programs) -> None:
        self.__b12x_programs__ = tuple(sorted(programs, key=lambda p: (p.dialect, p.key)))


def _unit_leading_facts(tensor: torch.Tensor):
    shape, stride, dtype = tensor_facts(tensor)
    return (1, *shape[1:]), stride, dtype


@program_cache(scope="preparation")
def compile_fp8_block128_kv_write(operands: tuple, ordinal: int) -> _FP8KVWriteState:
    """Compile b12x's public FP8 block-128 KV writer from metadata tensors."""
    tensors = tuple(metadata_tensor(facts) for facts in operands)
    with torch.cuda.device(ordinal), compile_only_launches() as programs:
        write_fp8_block128_kv(*tensors)
    return _FP8KVWriteState(programs)


class _FP8KVCacheView(Protocol):
    """Structural read-only cache view exposing paged FP8 K/V tensors and per-128 FP32 scales."""

    @property
    def key_cache(self) -> torch.Tensor: ...
    @property
    def value_cache(self) -> torch.Tensor: ...
    @property
    def key_scales(self) -> torch.Tensor | None: ...
    @property
    def value_scales(self) -> torch.Tensor | None: ...


def _fp8_kv_write_plan(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    cache: _FP8KVCacheView,
    slots: torch.Tensor,
    *,
    device: torch.device,
):
    """Build the session-managed plan retaining b12x's public FP8 block-128 KV writer."""
    assert cache.key_scales is not None and cache.value_scales is not None
    # Normalize leading token and page counts to 1 so all capacities share one compile job;
    # token count only sizes the launch grid and total_slots is unspecialized in b12x.
    fp8_query = _FP8KVWriteQuery(
        operands=tuple(
            _unit_leading_facts(t)
            for t in (
                k_view,
                v_view,
                cache.key_cache,
                cache.value_cache,
                cache.key_scales,
                cache.value_scales,
                slots,
            )
        )
    )

    def _materialize_fp8_kv(_sel, dev) -> _FP8KVWriteState:
        state = compile_fp8_block128_kv_write(fp8_query.operands, dev.ordinal)
        # write_fp8_block128_kv returns None rather than the CompiledKernel carrier, so
        # load_programs cannot load it directly. A 1-row inactive-slot (-1) call loads the
        # precompiled Triton module handle into b12x residency before session.freeze()
        # without compiling or mutating the cache.
        inactive_slots = torch.full((1,), -1, dtype=slots.dtype, device=device)
        write_fp8_block128_kv(
            k_view[:1],
            v_view[:1],
            cache.key_cache,
            cache.value_cache,
            cache.key_scales,
            cache.value_scales,
            inactive_slots,
        )
        return state

    return custom_plan(
        contract=_FP8_KV_WRITE_CONTRACT,
        query=fp8_query,
        compile_jobs=lambda _config, dev: (
            CompileJob.create(
                "hyperflare_recipes.recipes.mistral5.attention:compile_fp8_block128_kv_write",
                fp8_query.operands,
                dev.ordinal,
            ),
        ),
        memory_requirements=lambda _t, _d: MemoryRequirements(),
        materialize=_materialize_fp8_kv,
        device=device,
    )


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    x_row_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / DIM
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (centered * inv_std * w + b).to(tl.bfloat16)
    tl.store(out_ptr + row * out_row_stride + cols, y, mask=mask)


def ln_mxfp8_num_warps(block_size: int) -> int:
    return min(max(block_size // 256, 4), 16)


wq_b_weight_supports_fused_mxfp8 = weight_supports_fused_mxfp8


@triton.jit(do_not_specialize=["num_tokens"])
def layer_norm_mxfp8_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    q_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    num_tokens,
    x_row_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Fused FP32 LayerNorm + block-32 MXFP8 quantization in b12x dense MMA layout."""
    row = tl.program_id(0).to(tl.int64)
    num_groups: tl.constexpr = BLOCK // 32
    if row >= num_tokens:
        _store_padded_mxfp8_row(scale_mma_ptr, row, K_TILES, num_groups)
        return
    groups = tl.arange(0, num_groups)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = offs < DIM
    x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(tl.sum(x, axis=1), axis=0) / DIM
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(tl.sum(centered * centered, axis=1), axis=0) / DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Round after LayerNorm to BF16 before MXFP8 quantization to match reference precision.
    y = (centered * inv_std * w + b).to(tl.bfloat16).to(tl.float32)
    _quantize_store_mxfp8_row(
        y,
        q_ptr,
        scale_rows_ptr,
        scale_mma_ptr,
        row,
        groups,
        offs,
        DIM,
        K_TILES,
    )


def _layer_norm_mxfp8_args(
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_mx: MXFP8Activation,
    tokens: int,
) -> tuple:
    return (
        source,
        weight,
        bias,
        q_mx.values,
        q_mx.scale_rows,
        q_mx.scale_mma,
        tokens,
        int(source.stride(0)),
    )


def prepare_layer_norm_mxfp8(
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_mx: MXFP8Activation,
    tokens: int,
    *,
    eps: float,
    dim_block: int | None = None,
) -> tuple[object, tuple[int, int, int], dict[str, object]]:
    """Compile ``layer_norm_mxfp8_kernel`` and return ``(compiled, grid, options)``."""
    hidden = int(source.shape[1])
    block = triton.next_power_of_2(hidden) if dim_block is None else dim_block
    padded_rows = ((tokens + 127) // 128) * 128
    grid = (padded_rows, 1, 1)
    options: dict[str, object] = dict(
        DIM=hidden,
        EPS=eps,
        BLOCK=block,
        K_TILES=hidden // 128,
        num_warps=ln_mxfp8_num_warps(block),
    )
    compiled = prepare_triton(
        layer_norm_mxfp8_kernel,
        _layer_norm_mxfp8_args(source, weight, bias, q_mx, tokens),
        grid,
        **options,
    ).compiled
    return compiled, grid, options


def launch_layer_norm_mxfp8(
    compiled,
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_mx: MXFP8Activation,
    tokens: int,
    grid: tuple[int, int, int],
    options: dict[str, object],
) -> None:
    """Launch a prepared ``layer_norm_mxfp8_kernel`` onto ``q_mx``."""
    launch_triton(
        layer_norm_mxfp8_kernel,
        compiled,
        _layer_norm_mxfp8_args(source, weight, bias, q_mx, tokens),
        grid,
        **options,
    )


@triton.jit
def _quantize_dsa_queries_and_weights_kernel(
    q_ptr,
    raw_w_ptr,
    q_fp8_u8_ptr,
    w_out_ptr,
    q_row_stride: tl.constexpr,
    raw_w_row_stride: tl.constexpr,
    WEIGHTS_SCALE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    q_off = row * q_row_stride + head * HEAD_DIM + cols
    x = tl.load(q_ptr + q_off).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    q_fp8 = tl.clamp(x * inv, -448.0, 448.0).to(tl.float8e4nv)
    dst_off = (row * HEADS + head) * HEAD_DIM + cols
    tl.store(q_fp8_u8_ptr + dst_off, q_fp8.to(tl.uint8, bitcast=True))

    raw_w = tl.load(raw_w_ptr + row * raw_w_row_stride + head).to(tl.float32)
    tl.store(w_out_ptr + row * HEADS + head, raw_w * (scale * WEIGHTS_SCALE))


@triton.jit(do_not_specialize=["total_slots"])
def _norm_and_write_dsa_index_keys_kernel(
    k_raw_ptr,
    weight_ptr,
    bias_ptr,
    slots_ptr,
    cache_u8_ptr,
    total_slots,
    k_row_stride: tl.constexpr,
    cache_page_stride: tl.constexpr,
    EPS: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    cols = tl.arange(0, HEAD_DIM)
    x = tl.load(k_raw_ptr + row * k_row_stride + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / HEAD_DIM
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / HEAD_DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + cols).to(tl.float32)
    b = tl.load(bias_ptr + cols).to(tl.float32)
    # Round after LayerNorm to BF16 to match reference layer_norm_ref precision.
    normed = (centered * inv_std * w + b).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(normed), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    k_fp8 = tl.clamp(normed * inv, -448.0, 448.0).to(tl.float8e4nv)

    page = slot // PAGE_SIZE
    off = slot - page * PAGE_SIZE
    page_base = cache_u8_ptr + page * cache_page_stride
    tl.store(page_base + off * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
    scale_ptr = (page_base + PAGE_SIZE * HEAD_DIM + off * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


@triton.jit(do_not_specialize=["total_slots"])
def _write_bf16_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    total_slots,
    key_tok_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    value_tok_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    kc_page_stride: tl.constexpr,
    kc_tok_stride: tl.constexpr,
    kc_head_stride: tl.constexpr,
    vc_page_stride: tl.constexpr,
    vc_tok_stride: tl.constexpr,
    vc_head_stride: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    page = slot // PAGE_SIZE
    off = slot - page * PAGE_SIZE
    cols = tl.arange(0, HEAD_DIM)
    k_val = tl.load(key_ptr + row * key_tok_stride + kv_head * key_head_stride + cols)
    v_val = tl.load(value_ptr + row * value_tok_stride + kv_head * value_head_stride + cols)
    tl.store(
        key_cache_ptr + page * kc_page_stride + off * kc_tok_stride + kv_head * kc_head_stride + cols,
        k_val,
    )
    tl.store(
        value_cache_ptr + page * vc_page_stride + off * vc_tok_stride + kv_head * vc_head_stride + cols,
        v_val,
    )


@dataclass(frozen=True)
class SparseMQAMetadata:
    """Fixed-address paged metadata for Sparse MQA KV updates, DSA indexing, and attention."""

    page_table: torch.Tensor
    token_page_table: torch.Tensor
    request_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    cache_lengths: torch.Tensor
    active_width: torch.Tensor | None = None
    local_positions: torch.Tensor | None = None
    recon_start_sp: torch.Tensor | None = None
    recon_end_sp: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        max_seqs: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        *,
        shared_page_table: bool = False,
        token_page_table: torch.Tensor | None = None,
        use_active_width: bool = False,
        use_local_positions: bool = False,
        use_recon_bounds: bool = False,
    ) -> SparseMQAMetadata:
        """Allocate fixed-address metadata buffers for ``tokens`` query rows."""
        if any(type(v) is not int or v <= 0 for v in (tokens, max_seqs, max_pages_per_seq)):
            raise ValueError("SparseMQAMetadata capacities must be positive integers")
        page_table = torch.zeros((max_seqs, max_pages_per_seq), dtype=torch.int32, device=device)
        if shared_page_table:
            if max_seqs != 1:
                raise ValueError("shared_page_table=True requires max_seqs=1")
            if token_page_table is not None:
                raise ValueError("shared_page_table=True cannot be combined with explicit token_page_table")
            resolved_token_page_table = page_table[:1].expand(tokens, max_pages_per_seq)
        elif token_page_table is not None:
            if (
                tuple(token_page_table.shape) != (tokens, max_pages_per_seq)
                or token_page_table.dtype != torch.int32
                or token_page_table.device != page_table.device
                or not token_page_table.is_contiguous()
            ):
                raise ValueError(
                    "token_page_table must be a contiguous int32 tensor of shape "
                    f"{(tokens, max_pages_per_seq)} on {page_table.device}"
                )
            resolved_token_page_table = token_page_table
        else:
            resolved_token_page_table = torch.zeros((tokens, max_pages_per_seq), dtype=torch.int32, device=device)
        return cls(
            page_table=page_table,
            token_page_table=resolved_token_page_table,
            request_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            cache_lengths=torch.zeros((tokens,), dtype=torch.int32, device=device),
            active_width=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_active_width else None
            ),
            local_positions=(
                torch.full((tokens,), -1, dtype=torch.int64, device=device) if use_local_positions else None
            ),
            recon_start_sp=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_recon_bounds else None
            ),
            recon_end_sp=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_recon_bounds else None
            ),
        )

    @property
    def shared_page_table(self) -> bool:
        return self.token_page_table.stride(0) == 0

    def clear(self) -> None:
        """Reset per-token descriptors to inactive padded values."""
        self.page_table.zero_()
        if not self.shared_page_table:
            self.token_page_table.zero_()
        self.request_ids.zero_()
        self.positions.fill_(-1)
        self.slots.fill_(-1)
        self.cache_lengths.zero_()
        if self.active_width is not None:
            self.active_width.zero_()
        if self.local_positions is not None:
            self.local_positions.fill_(-1)
        if self.recon_start_sp is not None:
            self.recon_start_sp.zero_()
        if self.recon_end_sp is not None:
            self.recon_end_sp.zero_()


@dataclass(frozen=True)
class DSAIndexerScratch:
    """Caller-owned scratch buffers for one ``PreparedDSAIndexer`` invocation."""

    q_normed: torch.Tensor | None
    q_raw: torch.Tensor
    kw_raw: torch.Tensor
    q_fp8: torch.Tensor
    query_weights: torch.Tensor
    selected_positions: torch.Tensor
    selected_scores: torch.Tensor | None = None
    packed_scores: torch.Tensor | None = None
    gathered_scores: torch.Tensor | None = None
    merge_gate: torch.Tensor | None = None
    q_mx: MXFP8Activation | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        dsa: DSAConfig,
        device: torch.device | str,
        *,
        buffers=None,
        context_world: int = 1,
        dedicated_selected_positions: bool = False,
        include_mxfp8_q: bool = False,
        include_bf16_q: bool = True,
        q_mx: MXFP8Activation | None = None,
    ) -> DSAIndexerScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DSAIndexerScratch tokens must be a positive integer")
        if not include_bf16_q and not include_mxfp8_q:
            raise ValueError("DSAIndexerScratch requires at least one of include_bf16_q or include_mxfp8_q")

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        # When GlobalKVTap reads donor top-K indices after the full decoder
        # completes, trailing GDP / dense-FFN blocks after the final Sparse MQA
        # block overwrite DecoderScratch.overlay_slab, so selected_positions
        # must live in a dedicated buffer outside overlay_slab.
        make_selected_positions = (
            make
            if (buffers is None or not dedicated_selected_positions)
            else getattr(buffers, "dedicated_zeros", make)
        )

        if context_world > 1:
            slice_rows = min(tokens, SLICE_ROWS)
            n_buf = 2 if tokens > SLICE_ROWS else 1
            selected_scores = make((tokens, dsa.topk), torch.float32)
            packed_scores = make((n_buf, slice_rows, dsa.topk), torch.float32)
            gathered_scores = make((n_buf, slice_rows, context_world * dsa.topk), torch.float32)
            merge_gate = make((1,), torch.int32)
        else:
            selected_scores = packed_scores = gathered_scores = merge_gate = None

        if include_mxfp8_q and hidden % 128 == 0:
            resolved_q_mx = (
                q_mx
                if q_mx is not None and q_mx.values.shape == (tokens, hidden)
                else allocate_mxfp8_activation(tokens, hidden, device, allocator=make)
            )
        else:
            resolved_q_mx = None
        need_bf16 = include_bf16_q or resolved_q_mx is None
        return cls(
            q_normed=make((tokens, hidden), torch.bfloat16) if need_bf16 else None,
            q_raw=make((tokens, dsa.n_heads * dsa.head_dim), torch.bfloat16),
            kw_raw=make((tokens, dsa.head_dim + dsa.n_heads), torch.bfloat16),
            q_fp8=make((tokens, dsa.n_heads, dsa.head_dim), torch.float8_e4m3fn),
            query_weights=make((tokens, dsa.n_heads), torch.float32),
            selected_positions=make_selected_positions((tokens, dsa.topk), torch.int32),
            selected_scores=selected_scores,
            packed_scores=packed_scores,
            gathered_scores=gathered_scores,
            merge_gate=merge_gate,
            q_mx=resolved_q_mx,
        )

    def rows(self, tokens: int) -> DSAIndexerScratch:
        if type(tokens) is not int or not 0 < tokens <= self.q_raw.shape[0]:
            raise ValueError("DSAIndexerScratch rows exceed allocated capacity")
        return DSAIndexerScratch(
            q_normed=None if self.q_normed is None else self.q_normed[:tokens],
            q_raw=self.q_raw[:tokens],
            kw_raw=self.kw_raw[:tokens],
            q_fp8=self.q_fp8[:tokens],
            query_weights=self.query_weights[:tokens],
            selected_positions=self.selected_positions[:tokens],
            selected_scores=None if self.selected_scores is None else self.selected_scores[:tokens],
            packed_scores=(
                None
                if self.packed_scores is None
                else self.packed_scores[:, : min(tokens, int(self.packed_scores.shape[1]))]
            ),
            gathered_scores=(
                None
                if self.gathered_scores is None
                else self.gathered_scores[:, : min(tokens, int(self.gathered_scores.shape[1]))]
            ),
            merge_gate=self.merge_gate,
            q_mx=None if self.q_mx is None else self.q_mx.rows(tokens),
        )


class PreparedDSAIndexer:
    """Prepared Mistral 5 NoPE FP8 DSA lightning indexer (``head_dim=128, topk=2048``)."""

    def __init__(
        self,
        weights: DSAIndexerWeights,
        dsa: DSAConfig,
        source: torch.Tensor,
        scratch: DSAIndexerScratch,
        index_k_cache: torch.Tensor,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        activation_mode: str = "auto",
        context: ContextParallel | None = None,
        supertile_k: int = 0,
        write_index_k_cache: torch.Tensor | None = None,
        select_page_table: torch.Tensor | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedDSAIndexer mode must be 'prefill' or 'decode', got {mode!r}")
        if not dsa.fp8_indexer:
            raise ValueError("PreparedDSAIndexer requires dsa.fp8_indexer=True")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedDSAIndexer source must be contiguous BF16 [tokens, dim]")
        if index_k_cache.ndim != 2 or index_k_cache.dtype != torch.uint8:
            raise ValueError("index_k_cache must be uint8 [pages, page_tokens * (head_dim + 4)]")

        self.weights = weights
        self.dsa = dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.n_heads = dsa.n_heads
        self.head_dim = dsa.head_dim
        self.weights_scale = float(dsa.weights_scale)
        self.norm_eps = float(dsa.norm_eps)
        self.index_k_cache = index_k_cache
        self.write_index_k_cache = index_k_cache if write_index_k_cache is None else write_index_k_cache
        self._has_custom_select_page_table = select_page_table is not None
        self.select_page_table = (
            metadata.token_page_table if select_page_table is None else select_page_table
        )
        self.metadata = metadata
        self.scratch = scratch
        self.context = context

        for tensor in (
            weights.q_input_norm_weight,
            weights.q_input_norm_bias,
            weights.k_norm_weight,
            weights.k_norm_bias,
        ):
            record_numeric_tensor(tensor)

        self._fuse_q_mxfp8 = (
            workspace is not None
            and self.tokens > 0
            and weight_supports_fused_mxfp8(weights.wq_b, self.device, self.hidden)
            and uses_quantized_dense_activation(
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        )
        self._q_mx: MXFP8Activation | None = None
        self._ln_block = triton.next_power_of_2(self.hidden)
        if self._fuse_q_mxfp8:
            if (
                scratch.q_mx is not None
                and scratch.q_mx.values.shape == (self.tokens, self.hidden)
                and scratch.q_mx.values.device == self.device
            ):
                self._q_mx = scratch.q_mx
            else:
                self._q_mx = allocate_mxfp8_activation(self.tokens, self.hidden, self.device)
            self.proj_q: UnquantizedProjection | QuantizedProjection = QuantizedProjection(
                source,
                weights.wq_b,
                scratch.q_raw,
                session=session,
                name=f"{name}.wq_b",
                workspace=workspace,
                activation_mode="quantized",
                encoded=self._q_mx.as_mxfp8_rows(),
            )
            self._ln_compiled, self._ln_grid, self._ln_options = prepare_layer_norm_mxfp8(
                source,
                weights.q_input_norm_weight,
                weights.q_input_norm_bias,
                self._q_mx,
                self.tokens,
                eps=self.norm_eps,
                dim_block=self._ln_block,
            )
        else:
            if scratch.q_normed is None:
                raise ValueError(
                    "PreparedDSAIndexer requires BF16 scratch.q_normed when fused MXFP8 LayerNorm is inactive"
                )
            if isinstance(weights.wq_b, torch.Tensor):
                self.proj_q = UnquantizedProjection(
                    scratch.q_normed,
                    weights.wq_b,
                    scratch.q_raw,
                    session=session,
                    name=f"{name}.wq_b",
                )
            else:
                self.proj_q = QuantizedProjection(
                    scratch.q_normed,
                    weights.wq_b,
                    scratch.q_raw,
                    session=session,
                    name=f"{name}.wq_b",
                    workspace=workspace,
                    activation_mode=activation_mode,
                )
            self._ln_grid = (self.tokens, 1, 1)
            self._ln_options = dict(
                x_row_stride=int(source.stride(0)),
                out_row_stride=int(scratch.q_normed.stride(0)),
                DIM=self.hidden,
                EPS=self.norm_eps,
                BLOCK=self._ln_block,
                num_warps=4 if self._ln_block <= 4096 else 8,
            )
            self._ln_compiled = prepare_triton(
                _layer_norm_kernel,
                (
                    source,
                    weights.q_input_norm_weight,
                    weights.q_input_norm_bias,
                    scratch.q_normed,
                ),
                self._ln_grid,
                **self._ln_options,
            ).compiled

        self.proj_kw = UnquantizedProjection(
            source,
            weights.wk_weights_proj,
            scratch.kw_raw,
            session=session,
            name=f"{name}.wk_weights_proj",
        )

        self._qw_grid = (self.tokens, self.n_heads, 1)
        self._qw_options = dict(
            q_row_stride=int(scratch.q_raw.stride(0)),
            raw_w_row_stride=int(scratch.kw_raw.stride(0)),
            WEIGHTS_SCALE=self.weights_scale,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEADS=self.n_heads,
            HEAD_DIM=self.head_dim,
            num_warps=2,
        )
        self._qw_compiled = prepare_triton(
            _quantize_dsa_queries_and_weights_kernel,
            (
                scratch.q_raw,
                scratch.kw_raw[:, self.head_dim :],
                scratch.q_fp8.view(torch.uint8),
                scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        ).compiled

        self._kw_grid = (self.tokens, 1, 1)
        self._kw_options = dict(
            k_row_stride=int(scratch.kw_raw.stride(0)),
            cache_page_stride=int(self.write_index_k_cache.stride(0)),
            EPS=self.norm_eps,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEAD_DIM=self.head_dim,
            PAGE_SIZE=PAGE_TOKENS,
            num_warps=2,
        )
        self._kw_compiled = prepare_triton(
            _norm_and_write_dsa_index_keys_kernel,
            (
                scratch.kw_raw,
                weights.k_norm_weight,
                weights.k_norm_bias,
                metadata.slots,
                self.write_index_k_cache,
                int(self.write_index_k_cache.shape[0] * PAGE_TOKENS),
            ),
            self._kw_grid,
            **self._kw_options,
        ).compiled

        indexer_mode = "prefill" if (mode == "prefill" and metadata.shared_page_table) else "decode"
        max_kv_tokens = int(self.select_page_table.shape[1]) * PAGE_TOKENS
        effective_supertile_k = (
            min(int(supertile_k), max_kv_tokens) if (indexer_mode == "prefill" and int(supertile_k) > 0) else 0
        )
        dsa_route = "auto"
        if (
            indexer_mode == "prefill"
            and context is None
            and self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device) in ((12, 0), (12, 1))
            and self.tokens >= 2048
            and max_kv_tokens >= 8192
            and supports_fp8_prefill_fused(
                num_heads=self.n_heads,
                head_dim=self.head_dim,
                page_size=PAGE_TOKENS,
                topk=dsa.topk,
                shared_page_table=True,
                k_cache_row_stride=int(index_k_cache.stride(0)),
            )
        ):
            dsa_route = "prefill_fused"
        caps = dsa_indexer.Caps(
            device=self.device,
            num_q_heads=self.n_heads,
            max_q_rows=self.tokens,
            max_page_table_width=int(self.select_page_table.shape[1]),
            topk=dsa.topk,
            mode=indexer_mode,
            route=dsa_route,
            page_size=PAGE_TOKENS,
            supertile_k=effective_supertile_k,
            cache_format="fp8",
        )
        if context is not None and (
            scratch.selected_scores is None
            or scratch.packed_scores is None
            or scratch.gathered_scores is None
            or scratch.merge_gate is None
        ):
            raise ValueError(f"{name}: DCP indexer requires DSAIndexerScratch allocated with context_world > 1")

        # Use request-indexed page tables with request_ids on large-batch,
        # long-context multi-query decode plans (mode == "decode",
        # max_seqs >= _MIN_GROUPED_DECODE_REQUESTS, tokens > max_seqs, and
        # max_kv_tokens >= _MIN_GROUPED_DECODE_CONTEXT) so b12x selects the
        # grouped planar-FP8 decode route under route="auto". Because b12x pins
        # paged_grouped whenever request_ids is supplied rather than racing it
        # against paged_tiled or paged_fused, smaller batches (B <= 8),
        # single-query decode (tokens <= max_seqs), short-context plans
        # (max_kv_tokens < 32768), and non-shared prefill plans
        # (--packed-prefill and --mixed-prefill) stay on token_page_table.
        request_slots = int(metadata.page_table.shape[0])
        self._use_grouped_request_ids = (
            mode == "decode"
            and not self._has_custom_select_page_table
            and not metadata.shared_page_table
            and request_slots >= _MIN_GROUPED_DECODE_REQUESTS
            and request_slots < self.tokens
            and max_kv_tokens >= _MIN_GROUPED_DECODE_CONTEXT
            and int(metadata.page_table.shape[1]) == int(metadata.token_page_table.shape[1])
            and supports_fp8_request_ids(
                caps,
                query=scratch.q_fp8,
                cache=index_k_cache,
                shared_page_table=metadata.shared_page_table,
            )
        )
        self.selection = PreparedSparseIndexer(
            scratch.q_fp8,
            scratch.query_weights,
            index_k_cache,
            self.select_page_table
            if self._has_custom_select_page_table
            else (metadata.page_table if self._use_grouped_request_ids else metadata.token_page_table),
            metadata.cache_lengths,
            metadata.active_width,
            scratch.selected_positions,
            caps=caps,
            session=session,
            name=f"{name}.select",
            workspace=workspace,
            scores=None if context is None else scratch.selected_scores,
            request_ids=metadata.request_ids if self._use_grouped_request_ids else None,
        )

        self.dcp_gathers: tuple[tuple[int, int, int, PreparedAllGather], ...] = ()
        self._dcp_use_gate = False
        self._gate_compiled = None
        self._gate_options = None
        self._pack_compiled = None
        self._pack_options = None
        self._merge_compiled = None
        self._merge_options = None
        self._rank_major_candidates = False
        if context is not None:
            assert scratch.selected_scores is not None
            assert scratch.packed_scores is not None
            assert scratch.gathered_scores is not None
            assert scratch.merge_gate is not None
            world = context.shards.world
            topk = dsa.topk
            self._rank_major_candidates = bool(getattr(context, "candidates_rank_major", False))
            gathers = []
            for idx_slice, (start, end) in enumerate(context.slices(self.tokens)):
                slot = idx_slice & 1
                count = end - start
                if self._rank_major_candidates:
                    packed_in = scratch.packed_scores[slot, :count]
                    gathered_out = scratch.gathered_scores[slot, :count].reshape(world, count, topk)
                else:
                    packed_in = scratch.packed_scores[slot, :count].view(torch.bfloat16).view(count, 2 * topk)
                    gathered_out = scratch.gathered_scores[slot, :count].view(torch.bfloat16).view(count, 2 * topk * world)
                gather = PreparedAllGather(
                    packed_in,
                    gathered_out,
                    runtime=context.candidates,
                    session=session,
                    coordinator=context.coordinator,
                    name=f"{name}.dcp_candidates{start}",
                    has_gate=True,
                )
                gathers.append((start, end, slot, gather))
            self.dcp_gathers = tuple(gathers)
            self._dcp_use_gate = bool(gathers and gathers[0][3].gated)
            gate_tensor = scratch.merge_gate if self._dcp_use_gate else None
            if self._dcp_use_gate:
                self._gate_compiled, self._gate_options = prepare_compute_merge_gate(
                    metadata.positions,
                    scratch.merge_gate,
                    topk=topk,
                )
            first_end = min(self.tokens, int(scratch.packed_scores.shape[1]))
            self._pack_compiled, self._pack_options = prepare_pack_scores(
                scratch.selected_positions[:first_end],
                scratch.selected_scores[:first_end],
                metadata.cache_lengths[:first_end],
                scratch.packed_scores[0, :first_end],
                gate=gate_tensor,
            )
            first_gathered = (
                scratch.gathered_scores[0, :first_end].reshape(world, first_end, topk)
                if self._rank_major_candidates
                else scratch.gathered_scores[0, :first_end]
            )
            self._merge_compiled, self._merge_options = prepare_merge_owned_topk(
                first_gathered,
                scratch.selected_positions[:first_end],
                metadata.cache_lengths[:first_end],
                scratch.selected_positions[:first_end],
                context.shards,
                gate=gate_tensor,
            )

        self._functional_mode = False

    def functional(self, *, session: PreparationSession) -> PreparedDSAIndexer:
        if not self._functional_mode:
            self._functional_mode = True
            self.proj_q.functional(session=session)
            self.proj_kw.functional(session=session)
            self.selection.functional(session=session)
            for _, _, _, gather in self.dcp_gathers:
                gather.functional(session=session)
            self.scratch = None
            self._q_mx = None
        return self

    def _launch_fused_q_ln(self, source: torch.Tensor, q_mx: MXFP8Activation) -> None:
        launch_layer_norm_mxfp8(
            self._ln_compiled,
            source,
            self.weights.q_input_norm_weight,
            self.weights.q_input_norm_bias,
            q_mx,
            self.tokens,
            self._ln_grid,
            self._ln_options,
        )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        metadata: SparseMQAMetadata | None = None,
        pre_select_fn=None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        if int(meta.positions.shape[0]) != self.tokens:
            raise ValueError(
                f"PreparedDSAIndexer metadata.positions has {int(meta.positions.shape[0])} rows, "
                f"expected {self.tokens}"
            )
        if self._use_grouped_request_ids and (
            meta.shared_page_table
            or tuple(meta.page_table.shape) != tuple(self.metadata.page_table.shape)
            or tuple(meta.request_ids.shape) != (self.tokens,)
        ):
            raise ValueError(
                "Grouped PreparedDSAIndexer metadata override requires an unshared page_table "
                f"of shape {tuple(self.metadata.page_table.shape)} and request_ids of shape "
                f"{(self.tokens,)}, got shared_page_table={meta.shared_page_table}, "
                f"page_table={tuple(meta.page_table.shape)}, and "
                f"request_ids={tuple(meta.request_ids.shape)}"
            )
        if self._functional_mode:
            if self._fuse_q_mxfp8:
                q_mx = allocate_mxfp8_activation(self.tokens, self.hidden, source.device)
                self._launch_fused_q_ln(source, q_mx)
                q_raw = self.proj_q(source, encoded_bases=q_mx.bases, prequantized=True)
            else:
                q_normed = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=source.device)
                launch_triton(
                    _layer_norm_kernel,
                    self._ln_compiled,
                    (source, self.weights.q_input_norm_weight, self.weights.q_input_norm_bias, q_normed),
                    self._ln_grid,
                    **self._ln_options,
                )
                q_raw = self.proj_q(q_normed)
            kw_raw = self.proj_kw(source)
            total_slots = int(self.write_index_k_cache.shape[0] * PAGE_TOKENS)
            launch_triton(
                _norm_and_write_dsa_index_keys_kernel,
                self._kw_compiled,
                (
                    kw_raw,
                    self.weights.k_norm_weight,
                    self.weights.k_norm_bias,
                    meta.slots,
                    self.write_index_k_cache,
                    total_slots,
                ),
                self._kw_grid,
                **self._kw_options,
            )
            q_fp8 = torch.empty(
                (self.tokens, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device=source.device
            )
            query_weights = torch.empty((self.tokens, self.n_heads), dtype=torch.float32, device=source.device)
            launch_triton(
                _quantize_dsa_queries_and_weights_kernel,
                self._qw_compiled,
                (q_raw, kw_raw[:, self.head_dim :], q_fp8.view(torch.uint8), query_weights),
                self._qw_grid,
                **self._qw_options,
            )
            if pre_select_fn is not None:
                pre_select_fn()
            sel_pt = (
                self.select_page_table
                if self._has_custom_select_page_table
                else (meta.page_table if self._use_grouped_request_ids else meta.token_page_table)
            )
            selected_res = self.selection(
                q_fp8,
                query_weights,
                sel_pt,
                meta.cache_lengths,
                meta.active_width,
                request_ids=meta.request_ids if self._use_grouped_request_ids else None,
            )
            if self.context is None:
                return selected_res
            local_selected, local_scores = selected_res
            world = self.context.shards.world
            topk = self.dsa.topk
            gate = None
            if self._dcp_use_gate:
                gate = torch.empty((1,), dtype=torch.int32, device=source.device)
                compute_merge_gate(
                    meta.positions, gate, topk=topk, compiled=self._gate_compiled, options=self._gate_options
                )
            merged = local_selected.clone()
            for start, end, _slot, gather in self.dcp_gathers:
                count = end - start
                packed = torch.empty((count, topk), dtype=torch.float32, device=source.device)
                pack_scores(
                    local_selected[start:end],
                    local_scores[start:end],
                    meta.cache_lengths[start:end],
                    packed,
                    gate=gate,
                    compiled=self._pack_compiled,
                    options=self._pack_options,
                )
                if self._rank_major_candidates:
                    gathered_f32 = gather(packed, gate=gate)
                else:
                    gathered_bf16 = gather(packed.view(torch.bfloat16).view(count, 2 * topk), gate=gate)
                    gathered_f32 = gathered_bf16.view(torch.float32).view(count, world * topk)
                merge_owned_topk(
                    gathered_f32,
                    merged[start:end],
                    meta.cache_lengths[start:end],
                    merged[start:end],
                    self.context.shards,
                    gate=gate,
                    compiled=self._merge_compiled,
                    options=self._merge_options,
                )
            return merged

        self.run_local_scores(source, metadata=meta, pre_select_fn=pre_select_fn)
        assert self.scratch is not None
        if self.context is None:
            return self.scratch.selected_positions
        assert self.scratch.selected_scores is not None
        assert self.scratch.packed_scores is not None
        assert self.scratch.gathered_scores is not None
        world = self.context.shards.world
        topk = self.dsa.topk
        gate = self.scratch.merge_gate if self._dcp_use_gate else None
        if gate is not None:
            compute_merge_gate(
                meta.positions, gate, topk=topk, compiled=self._gate_compiled, options=self._gate_options
            )
        for start, end, slot, gather in self.dcp_gathers:
            count = end - start
            packed = self.scratch.packed_scores[slot, :count]
            pack_scores(
                self.scratch.selected_positions[start:end],
                self.scratch.selected_scores[start:end],
                meta.cache_lengths[start:end],
                packed,
                gate=gate,
                compiled=self._pack_compiled,
                options=self._pack_options,
            )
            if self._rank_major_candidates:
                gather(packed, gate=gate)
                gathered_in = self.scratch.gathered_scores[slot, :count].reshape(world, count, topk)
            else:
                gather(packed.view(torch.bfloat16).view(count, 2 * topk), gate=gate)
                gathered_in = self.scratch.gathered_scores[slot, :count]
            merge_owned_topk(
                gathered_in,
                self.scratch.selected_positions[start:end],
                meta.cache_lengths[start:end],
                self.scratch.selected_positions[start:end],
                self.context.shards,
                gate=gate,
                compiled=self._merge_compiled,
                options=self._merge_options,
            )
        return self.scratch.selected_positions

    def run_local_scores(
        self,
        source: torch.Tensor,
        *,
        metadata: SparseMQAMetadata | None = None,
        pre_select_fn=None,
    ) -> None:
        """Run bound local DSA indexer scoring and top-k without cross-rank DCP exchange."""
        meta = self.metadata if metadata is None else metadata
        if int(meta.positions.shape[0]) != self.tokens:
            raise ValueError(
                f"PreparedDSAIndexer metadata.positions has {int(meta.positions.shape[0])} rows, "
                f"expected {self.tokens}"
            )
        assert self.scratch is not None
        if self._fuse_q_mxfp8:
            assert self._q_mx is not None
            self._launch_fused_q_ln(source, self._q_mx)
            self.proj_q(source, encoded_bases=self._q_mx.bases, prequantized=True)
        else:
            assert self.scratch.q_normed is not None
            launch_triton(
                _layer_norm_kernel,
                self._ln_compiled,
                (
                    source,
                    self.weights.q_input_norm_weight,
                    self.weights.q_input_norm_bias,
                    self.scratch.q_normed,
                ),
                self._ln_grid,
                **self._ln_options,
            )
            self.proj_q(self.scratch.q_normed)
        self.proj_kw(source)
        total_slots = int(self.write_index_k_cache.shape[0] * PAGE_TOKENS)
        launch_triton(
            _norm_and_write_dsa_index_keys_kernel,
            self._kw_compiled,
            (
                self.scratch.kw_raw,
                self.weights.k_norm_weight,
                self.weights.k_norm_bias,
                meta.slots,
                self.write_index_k_cache,
                total_slots,
            ),
            self._kw_grid,
            **self._kw_options,
        )
        launch_triton(
            _quantize_dsa_queries_and_weights_kernel,
            self._qw_compiled,
            (
                self.scratch.q_raw,
                self.scratch.kw_raw[:, self.head_dim :],
                self.scratch.q_fp8.view(torch.uint8),
                self.scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        )
        if pre_select_fn is not None:
            pre_select_fn()
        self.selection()


@dataclass(frozen=True)
class SparseMQAScratch:
    """Caller-owned graph scratch reusable across serialized Sparse MQA layers."""

    qkv: torch.Tensor
    query: torch.Tensor
    attn_out: torch.Tensor
    output: torch.Tensor
    reduced_output: torch.Tensor
    indexer: DSAIndexerScratch | None
    query_slice: torch.Tensor | None = None
    gathered_query: torch.Tensor | None = None
    partial_attn_out: torch.Tensor | None = None
    partial_lse: torch.Tensor | None = None
    exchange_send: torch.Tensor | None = None
    exchange_received: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        dsa: DSAConfig | None = None,
        world_size: int = 1,
        has_indexer: bool = True,
        buffers=None,
        output: torch.Tensor | None = None,
        context_parallel: bool = False,
        dcp_world: int | None = None,
        remote: bool = False,
        dedicated_selected_positions: bool = False,
        include_mxfp8_indexer_q: bool = False,
        include_bf16_indexer_q: bool = True,
        indexer_q_mx: MXFP8Activation | None = None,
    ) -> SparseMQAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("SparseMQAScratch token capacity must be a positive integer")
        if world_size <= 0 or config.n_heads % world_size:
            raise ValueError(f"n_heads={config.n_heads} must be divisible by world_size={world_size}")
        dsa_cfg = config.dsa if dsa is None else dsa
        local_q_heads = config.n_heads // world_size
        q_size = local_q_heads * config.head_dim
        kv_size = config.n_kv_heads * config.head_dim
        eff_dcp_world = (
            int(dcp_world)
            if dcp_world is not None
            else (world_size if (context_parallel and world_size > 1) else 1)
        )
        dcp_q_heads = local_q_heads * eff_dcp_world

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        local_out = make((tokens, config.dim), torch.bfloat16) if output is None else output
        reduced_out = local_out if world_size == 1 else make((tokens, config.dim), torch.bfloat16)
        idx_scratch = (
            DSAIndexerScratch.allocate(
                tokens,
                config.dim,
                dsa_cfg,
                device,
                buffers=buffers,
                context_world=eff_dcp_world,
                dedicated_selected_positions=dedicated_selected_positions,
                include_mxfp8_q=include_mxfp8_indexer_q,
                include_bf16_q=include_bf16_indexer_q,
                q_mx=indexer_q_mx,
            )
            if has_indexer
            else None
        )
        if eff_dcp_world > 1:
            slice_rows = min(tokens, SLICE_ROWS)
            n_buf = 2 if tokens > SLICE_ROWS else 1
            query_slice = make((n_buf, slice_rows, local_q_heads, config.head_dim), torch.bfloat16)
            gathered_query = make((n_buf, slice_rows, dcp_q_heads, config.head_dim), torch.bfloat16)
            partial_attn_out = make((n_buf, slice_rows, dcp_q_heads, config.head_dim), torch.bfloat16)
            partial_lse = make((n_buf, slice_rows, dcp_q_heads), torch.float32)
            if remote:
                width = pack_width(eff_dcp_world, dcp_q_heads, config.head_dim)
                exchange_send = make((slice_rows, width), torch.bfloat16)
                exchange_received = make((slice_rows, eff_dcp_world * width), torch.bfloat16)
            else:
                exchange_send = exchange_received = None
        else:
            query_slice = gathered_query = partial_attn_out = partial_lse = exchange_send = exchange_received = None

        return cls(
            qkv=make((tokens, q_size + 2 * kv_size), torch.bfloat16),
            query=make((tokens, local_q_heads, config.head_dim), torch.bfloat16),
            attn_out=make((tokens, local_q_heads, config.head_dim), torch.bfloat16),
            output=local_out,
            reduced_output=reduced_out,
            indexer=idx_scratch,
            query_slice=query_slice,
            gathered_query=gathered_query,
            partial_attn_out=partial_attn_out,
            partial_lse=partial_lse,
            exchange_send=exchange_send,
            exchange_received=exchange_received,
        )

    def rows(self, tokens: int) -> SparseMQAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.qkv.shape[0]:
            raise ValueError("SparseMQAScratch rows exceed allocated capacity")
        return SparseMQAScratch(
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            attn_out=self.attn_out[:tokens],
            output=self.output[:tokens],
            reduced_output=self.reduced_output[:tokens],
            indexer=None if self.indexer is None else self.indexer.rows(tokens),
            query_slice=(
                None
                if self.query_slice is None
                else self.query_slice[:, : min(tokens, int(self.query_slice.shape[1]))]
            ),
            gathered_query=(
                None
                if self.gathered_query is None
                else self.gathered_query[:, : min(tokens, int(self.gathered_query.shape[1]))]
            ),
            partial_attn_out=(
                None
                if self.partial_attn_out is None
                else self.partial_attn_out[:, : min(tokens, int(self.partial_attn_out.shape[1]))]
            ),
            partial_lse=(
                None
                if self.partial_lse is None
                else self.partial_lse[:, : min(tokens, int(self.partial_lse.shape[1]))]
            ),
            exchange_send=(
                None
                if self.exchange_send is None
                else self.exchange_send[: min(tokens, int(self.exchange_send.shape[0]))]
            ),
            exchange_received=(
                None
                if self.exchange_received is None
                else self.exchange_received[: min(tokens, int(self.exchange_received.shape[0]))]
            ),
        )


class PreparedSparseMQA:
    """Prepared Mistral 5 Sparse MQA mixer with FP8 block-128 or BF16 KV cache and DSA indexer."""

    def __init__(
        self,
        weights: SparseMQAWeights,
        config: Mistral5Config,
        source: torch.Tensor,
        scratch: SparseMQAScratch,
        cache: SparseMQACacheView,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        dsa: DSAConfig | None = None,
        encoded=None,
        activation_mode: str = "auto",
        selected_positions: torch.Tensor | None = None,
        indexer_supertile_k: int = 0,
        runtime=None,
        coordinator=None,
        context: ContextParallel | None = None,
        stream_overlap: bool = True,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedSparseMQA mode must be 'prefill' or 'decode', got {mode!r}")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedSparseMQA source must be contiguous BF16 [tokens, dim]")

        self.weights = weights
        self.config = config
        self.dsa = config.dsa if dsa is None else dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.local_q_heads = weights.local_q_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_size = weights.q_size
        self.kv_size = weights.kv_size
        self.cache = cache
        self.metadata = metadata
        self.scratch = scratch
        self.use_dcp_recon = supports_dcp_prefill_recon(
            context,
            fp8_kv_cache=bool(cache.fp8_kv_cache),
            mode=mode,
            shared_page_table=bool(metadata.shared_page_table),
            has_indexer=weights.indexer is not None,
        )
        self.context = None if self.use_dcp_recon else context
        self._dcp_recon_context = context if self.use_dcp_recon else None
        self.dcp_recon: PreparedMistral5DCPRecon | None = None
        self._recon_identity_pt: torch.Tensor | None = None
        self.last_selected_positions: torch.Tensor | None = None

        if self.use_dcp_recon:
            assert context is not None and context.recon_buffer is not None and context.identity_page_table is not None
            assert cache.key_scales is not None and cache.value_scales is not None and cache.index_k_cache is not None
            self.dcp_recon = PreparedMistral5DCPRecon(
                c_key=cache.key_cache,
                c_val=cache.value_cache,
                c_ks=cache.key_scales,
                c_vs=cache.value_scales,
                c_idx=cache.index_k_cache,
                page_table=metadata.page_table,
                recon_buffer=context.recon_buffer,
                runtime=context.recon,
                session=session,
                coordinator=context.coordinator,
                name=f"{name}.dcp_recon",
            )
            self._recon_identity_pt = context.identity_page_table

        if isinstance(weights.qkv_proj, torch.Tensor):
            if encoded is not None:
                raise ValueError(f"{name}.qkv_proj: unquantized projection does not accept pre-encoded MXFP8 input")
            self.proj_qkv = UnquantizedProjection(
                source,
                weights.qkv_proj,
                scratch.qkv,
                session=session,
                name=f"{name}.qkv_proj",
            )
        else:
            self.proj_qkv = QuantizedProjection(
                source,
                weights.qkv_proj,
                scratch.qkv,
                session=session,
                name=f"{name}.qkv_proj",
                workspace=workspace,
                activation_mode=activation_mode,
                encoded=encoded,
            )

        if weights.indexer is not None:
            if cache.index_k_cache is None or scratch.indexer is None:
                raise ValueError(f"{name}: DSA indexer requires index_k_cache and DSAIndexerScratch")
            if self.use_dcp_recon:
                assert context is not None and context.recon_buffer is not None and self._recon_identity_pt is not None
                idx_read_cache = context.recon_buffer.index_k_cache
                idx_write_cache = cache.index_k_cache
                idx_select_pt = self._recon_identity_pt[:1].expand(self.tokens, -1)
            else:
                idx_read_cache = cache.index_k_cache
                idx_write_cache = None
                idx_select_pt = None
            self.indexer: PreparedDSAIndexer | None = PreparedDSAIndexer(
                weights.indexer,
                self.dsa,
                source,
                scratch.indexer,
                idx_read_cache,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                activation_mode=activation_mode,
                context=self.context,
                supertile_k=indexer_supertile_k,
                write_index_k_cache=idx_write_cache,
                select_page_table=idx_select_pt,
            )
            decl_selected = scratch.indexer.selected_positions
        else:
            self.indexer = None
            if selected_positions is None:
                raise ValueError(f"{name}: Sparse MQA without indexer requires selected_positions declaration")
            decl_selected = selected_positions
        self._decl_selected = decl_selected

        self._bf16_kv_compiled = None
        k_view = scratch.qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = scratch.qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if cache.fp8_kv_cache:
            # Retain b12x's public FP8 block-128 KV Triton kernel across session.tune() and session.freeze().
            fp8_kv_plan = _fp8_kv_write_plan(k_view, v_view, cache, metadata.slots, device=self.device)
            declare(
                session,
                (
                    fp8_kv_plan.request(
                        name=f"{name}.fp8_kv_write",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None, output=cache.key_cache),
                    ),
                ),
            )
        else:
            self._bf16_kv_grid = (self.tokens, self.n_kv_heads, 1)
            self._bf16_kv_options = dict(
                key_tok_stride=int(k_view.stride(0)),
                key_head_stride=int(k_view.stride(1)),
                value_tok_stride=int(v_view.stride(0)),
                value_head_stride=int(v_view.stride(1)),
                kc_page_stride=int(cache.key_cache.stride(0)),
                kc_tok_stride=int(cache.key_cache.stride(1)),
                kc_head_stride=int(cache.key_cache.stride(2)),
                vc_page_stride=int(cache.value_cache.stride(0)),
                vc_tok_stride=int(cache.value_cache.stride(1)),
                vc_head_stride=int(cache.value_cache.stride(2)),
                PAGE_SIZE=PAGE_TOKENS,
                HEAD_DIM=self.head_dim,
                num_warps=4,
            )
            self._bf16_kv_compiled = prepare_triton(
                _write_bf16_kv_kernel,
                (
                    k_view,
                    v_view,
                    cache.key_cache,
                    cache.value_cache,
                    metadata.slots,
                    int(cache.key_cache.shape[0] * PAGE_TOKENS),
                ),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            ).compiled

        self.attention: PreparedSelectedAttention | None = None
        self.dcp_slices: tuple[tuple[int, int, int, PreparedAllGather, PreparedSelectedAttention, PreparedLseReduceScatter], ...] = ()
        self._dcp_pipeline_tasks: tuple[tuple[side_streams.Task, side_streams.Task], ...] = ()
        self._dcp_pipelined = False
        if self.context is None:
            if self.use_dcp_recon:
                assert self._dcp_recon_context is not None and self._dcp_recon_context.recon_buffer is not None
                assert self._recon_identity_pt is not None
                rbuf = self._dcp_recon_context.recon_buffer
                attn_k, attn_v = rbuf.key_cache, rbuf.value_cache
                attn_ks, attn_vs = rbuf.key_scales, rbuf.value_scales
                attn_pt = self._recon_identity_pt
            else:
                attn_k, attn_v = cache.key_cache, cache.value_cache
                attn_ks, attn_vs = cache.key_scales, cache.value_scales
                attn_pt = metadata.page_table
            self.attention = PreparedSelectedAttention(
                scratch.query,
                attn_k,
                attn_v,
                attn_pt,
                metadata.request_ids,
                metadata.positions,
                decl_selected,
                scratch.attn_out,
                key_scales=attn_ks,
                value_scales=attn_vs,
                session=session,
                workspace=workspace,
                name=f"{name}.selected_gqa",
            )
        else:
            assert self.context is not None
            context = self.context
            if (
                scratch.query_slice is None
                or scratch.gathered_query is None
                or scratch.partial_attn_out is None
                or scratch.partial_lse is None
                or metadata.local_positions is None
            ):
                raise ValueError(f"{name}: DCP SparseMQA requires DCP scratch and metadata.local_positions")
            dcp_slices = []
            for idx_slice, (start, end) in enumerate(context.slices(self.tokens)):
                slot = idx_slice & 1
                count = end - start
                q_local = scratch.query_slice[slot, :count]
                q_gathered = scratch.gathered_query[slot, :count]
                partial_out = scratch.partial_attn_out[slot, :count]
                partial_lse = scratch.partial_lse[slot, :count]
                out_local = scratch.attn_out[start:end]
                gather_q = PreparedAllGather(
                    q_local.view(count, -1),
                    q_gathered.view(count, -1),
                    runtime=context.heads,
                    session=session,
                    coordinator=context.coordinator,
                    name=f"{name}.dcp_gather_q{start}",
                )
                attn = PreparedSelectedAttention(
                    q_gathered,
                    cache.key_cache,
                    cache.value_cache,
                    metadata.page_table,
                    metadata.request_ids[start:end],
                    metadata.local_positions[start:end],
                    decl_selected[start:end],
                    partial_out,
                    output_lse=partial_lse,
                    key_scales=cache.key_scales,
                    value_scales=cache.value_scales,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.selected_gqa{start}",
                )
                remote_kwargs = (
                    {}
                    if not context.remote
                    else {
                        "rank": context.shards.index,
                        "staging": (scratch.exchange_send[:count], scratch.exchange_received[:count]),
                    }
                )
                combine = PreparedLseReduceScatter(
                    partial_out,
                    partial_lse,
                    out_local,
                    runtime=context.heads,
                    session=session,
                    coordinator=context.coordinator,
                    name=f"{name}.dcp_combine{start}",
                    **remote_kwargs,
                )
                dcp_slices.append((start, end, slot, gather_q, attn, combine))
            self.dcp_slices = tuple(dcp_slices)
            if (
                stream_overlap
                and not context.remote
                and self.device.type == "cuda"
                and len(self.dcp_slices) >= 2
                and self.indexer is not None
                and len(self.indexer.dcp_gathers) == len(self.dcp_slices)
            ):
                tasks = []
                use_gate = self.indexer._dcp_use_gate
                rank_major = self.indexer._rank_major_candidates
                topk = self.config.dsa.topk
                for idx_slice, (start, end, slot, gather_q, _attn, combine) in enumerate(self.dcp_slices):
                    count = end - start
                    _, _, _, gather_cand = self.indexer.dcp_gathers[idx_slice]

                    def _make_comm_in(gc=gather_cand, gq=gather_q, cnt=count, tk=topk, gated=use_gate, rm=rank_major):
                        def _run(inputs, _outputs):
                            packed_scores_s, q_local_s = inputs[0], inputs[1]
                            gate_s = inputs[2] if gated else None
                            if rm:
                                gc(packed_scores_s, gate=gate_s)
                            else:
                                gc(packed_scores_s.view(torch.bfloat16).view(cnt, 2 * tk), gate=gate_s)
                            gq(q_local_s.view(cnt, -1))
                        return _run

                    def _make_comm_out(cb=combine):
                        def _run(inputs, _outputs):
                            cb(inputs[0], inputs[1])
                        return _run

                    t_in = side_streams.register(
                        _make_comm_in(),
                        DCP_COMM_STREAM_PURPOSE,
                        self.device,
                        high_priority=True,
                    )
                    t_out = side_streams.register(
                        _make_comm_out(),
                        DCP_COMM_STREAM_PURPOSE,
                        self.device,
                        high_priority=True,
                    )
                    tasks.append((t_in, t_out))
                self._dcp_pipeline_tasks = tuple(tasks)
                self._dcp_pipelined = True

        attn_flat = scratch.attn_out.view(self.tokens, self.q_size)
        if isinstance(weights.wo, torch.Tensor):
            self.proj_out = UnquantizedProjection(
                attn_flat,
                weights.wo,
                scratch.output,
                session=session,
                name=f"{name}.wo",
            )
        else:
            self.proj_out = QuantizedProjection(
                attn_flat,
                weights.wo,
                scratch.output,
                session=session,
                name=f"{name}.wo",
                workspace=workspace,
                activation_mode=activation_mode,
            )

        self.all_reduce = (
            PreparedAllReduce(
                scratch.output,
                scratch.reduced_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.all_reduce",
            )
            if runtime is not None and getattr(runtime, "world_size", 1) > 1
            else None
        )
        self._functional_mode = False
        self._kv_task: side_streams.Task | None = None
        if (
            mode == "prefill"
            and self.indexer is not None
            and self.context is None
            and not self.use_dcp_recon
            and self.tokens >= 256
            and self.device.type == "cuda"
        ):
            def _run_kv_and_query(inputs, outputs) -> None:
                qkv_in, slots_in = inputs
                _, query_out = outputs
                self._write_kv(qkv_in, slots_in)
                query_out.copy_(qkv_in[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim))

            self._kv_task = side_streams.register(_run_kv_and_query, MQA_KV_STREAM_PURPOSE, self.device)

    def close(self) -> None:
        """Deregister Sparse MQA prefill KV-write and DCP communication side-stream tasks."""
        kv_task = getattr(self, "_kv_task", None)
        if kv_task is not None:
            kv_task.close()
            self._kv_task = None
        for t_in, t_out in getattr(self, "_dcp_pipeline_tasks", ()):
            t_in.close()
            t_out.close()
        self._dcp_pipeline_tasks = ()
        self._dcp_pipelined = False

    def collective_plans(self):
        """Yield ``(plan, runtime)`` for every collective launched by this mixer."""
        if self.all_reduce is not None and not self.all_reduce.single:
            yield (self.all_reduce.plan, self.all_reduce.runtime)
        if self.dcp_recon is not None and self.dcp_recon.plan is not None:
            yield (self.dcp_recon.plan, self.dcp_recon.runtime)
        if self.indexer is not None:
            for _, _, _, gather in self.indexer.dcp_gathers:
                if not gather.single:
                    yield (gather.plan, gather.runtime)
        for _, _, _, gather_q, _, combine in self.dcp_slices:
            if not gather_q.single:
                yield (gather_q.plan, gather_q.runtime)
            if not combine.roce:
                yield (combine.plan, combine.runtime)
            elif not combine.gather.single:
                yield (combine.gather.plan, combine.gather.runtime)

    def functional(self, *, session: PreparationSession) -> PreparedSparseMQA:
        if not self._functional_mode:
            self.close()
            self._functional_mode = True
            self.proj_qkv.functional(session=session)
            if self.indexer is not None:
                self.indexer.functional(session=session)
            if self.attention is not None:
                self.attention.functional(session=session)
            for _, _, _, gather_q, attn, combine in self.dcp_slices:
                gather_q.functional(session=session)
                attn.functional(session=session)
                combine.functional(session=session)
            self.proj_out.functional(session=session)
            if self.all_reduce is not None:
                self.all_reduce.functional(session=session)
            self.scratch = None
        return self

    def _write_kv(self, qkv: torch.Tensor, slots: torch.Tensor) -> None:
        k_view = qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if self.cache.fp8_kv_cache:
            assert self.cache.key_scales is not None and self.cache.value_scales is not None
            write_fp8_block128_kv(
                k_view,
                v_view,
                self.cache.key_cache,
                self.cache.value_cache,
                self.cache.key_scales,
                self.cache.value_scales,
                slots,
            )
        else:
            total_slots = int(self.cache.key_cache.shape[0] * PAGE_TOKENS)
            launch_triton(
                _write_bf16_kv_kernel,
                self._bf16_kv_compiled,
                (k_view, v_view, self.cache.key_cache, self.cache.value_cache, slots, total_slots),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            )

    def _run_dcp_recon(self, meta: SparseMQAMetadata) -> None:
        assert self.dcp_recon is not None
        assert self.cache.key_scales is not None and self.cache.value_scales is not None and self.cache.index_k_cache is not None
        start_sp = meta.recon_start_sp
        end_sp = meta.recon_end_sp
        if start_sp is None or end_sp is None:
            dev = meta.positions.device
            has_live = (meta.positions >= 0).any()
            max_pos = meta.positions.clamp_min(0).to(torch.int64).amax()
            end_sp = torch.where(
                has_live,
                (torch.div(max_pos, self.dcp_recon.page_tokens, rounding_mode="trunc") + 1).clamp(
                    0, self.dcp_recon.max_superpages
                ),
                torch.zeros((), dtype=torch.int64, device=dev),
            ).to(torch.int32).view(1)
            start_sp = self.dcp_recon._zero_sp
        self.dcp_recon(
            self.cache.key_cache,
            self.cache.value_cache,
            self.cache.key_scales,
            self.cache.value_scales,
            self.cache.index_k_cache,
            meta.page_table,
            start_sp,
            end_sp,
        )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        metadata: SparseMQAMetadata | None = None,
        selected_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        qkv = self.proj_qkv(source, **qkv_kwargs)

        if self._functional_mode:
            self._write_kv(qkv, meta.slots)
            pre_sel = (lambda: self._run_dcp_recon(meta)) if self.dcp_recon is not None else None
            selected = (
                selected_positions
                if selected_positions is not None
                else self.indexer(source, metadata=meta, pre_select_fn=pre_sel)
            )
            if selected_positions is not None and self.dcp_recon is not None:
                self._run_dcp_recon(meta)
            self.last_selected_positions = selected
            query = qkv[:, : self.q_size].contiguous().view(self.tokens, self.local_q_heads, self.head_dim)
            if self.context is None:
                assert self.attention is not None
                attn_pt = self._recon_identity_pt if self.use_dcp_recon else meta.page_table
                attn_out = self.attention(query, attn_pt, meta.request_ids, meta.positions, selected)
            else:
                local_pos = (
                    meta.local_positions
                    if meta.local_positions is not None
                    else meta.cache_lengths.to(torch.int64) - 1
                )
                dcp_q_heads = self.local_q_heads * self.context.shards.world
                parts = []
                for start, end, _slot, gather_q, attn, combine in self.dcp_slices:
                    count = end - start
                    q_gathered = gather_q(query[start:end].view(count, -1)).view(count, dcp_q_heads, self.head_dim)
                    partial_out, partial_lse = attn(
                        q_gathered, meta.page_table, meta.request_ids[start:end], local_pos[start:end], selected[start:end]
                    )
                    parts.append(combine(partial_out, partial_lse))
                attn_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            local = self.proj_out(attn_out.view(self.tokens, self.q_size))
            return local if self.all_reduce is None else self.all_reduce(local)

        local = self.run_local(
            source,
            encoded_bases=encoded_bases,
            metadata=metadata,
            selected_positions=selected_positions,
            _qkv=qkv,
        )
        return self.run_all_reduce(local)

    def run_local(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        metadata: SparseMQAMetadata | None = None,
        selected_positions: torch.Tensor | None = None,
        _qkv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run bound Sparse MQA through local ``proj_out`` without running TP all-reduce."""
        assert not self._functional_mode and self.scratch is not None
        meta = self.metadata if metadata is None else metadata
        if _qkv is None:
            qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
            qkv = self.proj_qkv(source, **qkv_kwargs)
        else:
            qkv = _qkv
        q_strided = qkv[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim)

        if self._dcp_pipelined and selected_positions is None:
            self._write_kv(qkv, meta.slots)
            assert self.indexer is not None and self.indexer.scratch is not None and self.context is not None
            assert self.scratch.query_slice is not None
            assert self.scratch.gathered_query is not None
            assert self.scratch.partial_attn_out is not None
            assert self.scratch.partial_lse is not None
            idx_scratch = self.indexer.scratch
            assert idx_scratch.selected_scores is not None
            assert idx_scratch.packed_scores is not None
            assert idx_scratch.gathered_scores is not None

            self.indexer.run_local_scores(source, metadata=meta)
            selected = idx_scratch.selected_positions
            self.last_selected_positions = selected
            gate = idx_scratch.merge_gate if self.indexer._dcp_use_gate else None
            if gate is not None:
                compute_merge_gate(
                    meta.positions,
                    gate,
                    topk=self.config.dsa.topk,
                    compiled=self.indexer._gate_compiled,
                    options=self.indexer._gate_options,
                )

            n_slices = len(self.dcp_slices)
            anchor_in = meta.positions
            anchor_out = meta.local_positions if meta.local_positions is not None else meta.positions

            def _prep_and_launch_in(i: int) -> None:
                start_i, end_i, slot_i, _gq, _at, _cb = self.dcp_slices[i]
                cnt_i = end_i - start_i
                packed_i = idx_scratch.packed_scores[slot_i, :cnt_i]
                q_loc_i = self.scratch.query_slice[slot_i, :cnt_i]
                pack_scores(
                    selected[start_i:end_i],
                    idx_scratch.selected_scores[start_i:end_i],
                    meta.cache_lengths[start_i:end_i],
                    packed_i,
                    gate=gate,
                    compiled=self.indexer._pack_compiled,
                    options=self.indexer._pack_options,
                )
                q_loc_i.copy_(q_strided[start_i:end_i])
                in_args = [packed_i, q_loc_i] if gate is None else [packed_i, q_loc_i, gate]
                out_args = [
                    idx_scratch.gathered_scores[slot_i, :cnt_i],
                    self.scratch.gathered_query[slot_i, :cnt_i],
                ]
                self._dcp_pipeline_tasks[i][0].launch(anchor_in, in_args, out_args)

            _prep_and_launch_in(0)
            _prep_and_launch_in(1)

            for i in range(n_slices):
                start_i, end_i, slot_i, _gq, attn_i, _cb = self.dcp_slices[i]
                cnt_i = end_i - start_i
                packed_i = idx_scratch.packed_scores[slot_i, :cnt_i]
                q_loc_i = self.scratch.query_slice[slot_i, :cnt_i]
                gathered_s_i = idx_scratch.gathered_scores[slot_i, :cnt_i]
                gathered_q_i = self.scratch.gathered_query[slot_i, :cnt_i]
                in_args = [packed_i, q_loc_i] if gate is None else [packed_i, q_loc_i, gate]
                out_args = [gathered_s_i, gathered_q_i]
                self._dcp_pipeline_tasks[i][0].join(anchor_in, in_args, out_args)

                merge_in_i = (
                    gathered_s_i.reshape(self.context.shards.world, cnt_i, self.config.dsa.topk)
                    if self.indexer._rank_major_candidates
                    else gathered_s_i
                )
                merge_owned_topk(
                    merge_in_i,
                    selected[start_i:end_i],
                    meta.cache_lengths[start_i:end_i],
                    selected[start_i:end_i],
                    self.context.shards,
                    gate=gate,
                    compiled=self.indexer._merge_compiled,
                    options=self.indexer._merge_options,
                )

                if i >= 2:
                    p_start, p_end, p_slot, _, _, _ = self.dcp_slices[i - 2]
                    p_cnt = p_end - p_start
                    self._dcp_pipeline_tasks[i - 2][1].join(
                        anchor_out,
                        [
                            self.scratch.partial_attn_out[p_slot, :p_cnt],
                            self.scratch.partial_lse[p_slot, :p_cnt],
                        ],
                        [self.scratch.attn_out[p_start:p_end]],
                    )

                attn_i()

                self._dcp_pipeline_tasks[i][1].launch(
                    anchor_out,
                    [
                        self.scratch.partial_attn_out[slot_i, :cnt_i],
                        self.scratch.partial_lse[slot_i, :cnt_i],
                    ],
                    [self.scratch.attn_out[start_i:end_i]],
                )

                if i + 2 < n_slices:
                    _prep_and_launch_in(i + 2)

            for j in (n_slices - 2, n_slices - 1):
                p_start, p_end, p_slot, _, _, _ = self.dcp_slices[j]
                p_cnt = p_end - p_start
                self._dcp_pipeline_tasks[j][1].join(
                    anchor_out,
                    [
                        self.scratch.partial_attn_out[p_slot, :p_cnt],
                        self.scratch.partial_lse[p_slot, :p_cnt],
                    ],
                    [self.scratch.attn_out[p_start:p_end]],
                )

            return self.proj_out(self.scratch.attn_out.view(self.tokens, self.q_size))

        if selected_positions is None:
            if self.indexer is None:
                raise ValueError("Sparse MQA layer without indexer requires selected_positions")
            if self._kv_task is not None:
                kv_inputs = (qkv, meta.slots)
                kv_outputs = (self.cache.key_cache, self.scratch.query)
                self._kv_task.launch(qkv, kv_inputs, kv_outputs)
                selected = self.indexer(source, metadata=meta)
                self._kv_task.join(selected, kv_inputs, kv_outputs)
            else:
                self._write_kv(qkv, meta.slots)
                pre_sel = (lambda: self._run_dcp_recon(meta)) if self.dcp_recon is not None else None
                selected = self.indexer(source, metadata=meta, pre_select_fn=pre_sel)
                if self.context is None:
                    self.scratch.query.copy_(q_strided)
        else:
            self._write_kv(qkv, meta.slots)
            if self.dcp_recon is not None:
                self._run_dcp_recon(meta)
            selected = selected_positions
            if selected is not self._decl_selected:
                self._decl_selected.copy_(selected)
            if self.context is None:
                self.scratch.query.copy_(q_strided)
        self.last_selected_positions = selected
        if self.context is None:
            assert self.attention is not None
            self.attention()
        else:
            assert (
                self.scratch.query_slice is not None
                and self.scratch.partial_attn_out is not None
                and self.scratch.partial_lse is not None
            )
            for start, end, slot, gather_q, attn, combine in self.dcp_slices:
                count = end - start
                q_loc = self.scratch.query_slice[slot, :count]
                q_loc.copy_(q_strided[start:end])
                gather_q(q_loc.view(count, -1))
                attn()
                combine(self.scratch.partial_attn_out[slot, :count], self.scratch.partial_lse[slot, :count])
        return self.proj_out(self.scratch.attn_out.view(self.tokens, self.q_size))

    def run_all_reduce(self, local: torch.Tensor) -> torch.Tensor:
        """Run TP all-reduce on local Sparse MQA output (no-op when TP=1)."""
        return local if self.all_reduce is None else self.all_reduce(local)


__all__ = [
    "DCP_COMM_STREAM_PURPOSE",
    "DSAIndexerScratch",
    "MQA_KV_STREAM_PURPOSE",
    "PreparedDSAIndexer",
    "PreparedSparseMQA",
    "SparseMQAMetadata",
    "SparseMQAScratch",
    "launch_layer_norm_mxfp8",
    "layer_norm_mxfp8_kernel",
    "ln_mxfp8_num_warps",
    "prepare_layer_norm_mxfp8",
    "wq_b_weight_supports_fused_mxfp8",
]
