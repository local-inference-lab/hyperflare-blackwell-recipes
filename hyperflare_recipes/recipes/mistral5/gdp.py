# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Gated DeltaProduct (GDP) mixer layers for Mistral 5."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, fields, is_dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdp_decode, gdp_prefill, short_conv
from b12x.sequence.gdp_decode import (
    gdp_decode_commit_out,
    gdp_decode_multi_layer_commit_out,
    gdp_decode_out,
    gdp_verify_out,
)
from b12x.sequence.gdp_prefill import gdp_prefill_out
from b12x.sequence.short_conv import short_conv_out

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    UnquantizedProjection,
    mxfp8_dense_bases,
    prepare_projection,
)
from hyperflare_recipes.components.recurrent import prepare_sequence_binding
from hyperflare_recipes.fixtures.recurrent import (
    BenchmarkStateArena,
    _benchmark_state_key,
)
from .wide_residual import (
    MXFP8Activation,
    _num_warps_for_block,
    allocate_mxfp8_activation,
    should_emit_fused_mxfp8,
)
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from .config import GDPConfig
from .pool import GDPState, Mistral5StatePool
from .weights import GDPWeights

_QK_L2_NORM_EPS = 1e-6


_FUSED_SHORT_CONV_CAPS_FIELDS = frozenset(
    ("fuse_short_conv", "conv_kernel_size", "conv_round_before_silu")
)


def gdp_prefill_supports_fused_short_conv(config: GDPConfig) -> bool:
    """Return True when ``b12x.sequence.gdp_prefill`` exposes fused 4-tap short convolution."""
    if config.conv_kernel_size != 4:
        return False
    caps_cls = getattr(gdp_prefill, "Caps", None)
    if caps_cls is None or not callable(getattr(gdp_prefill, "gdp_prefill_fused_conv_out", None)):
        return False
    if is_dataclass(caps_cls):
        caps_params = {f.name for f in fields(caps_cls)}
    else:
        caps_params = set(inspect.signature(caps_cls).parameters)
    return _FUSED_SHORT_CONV_CAPS_FIELDS <= caps_params


def gdp_uses_fused_short_conv(config: GDPConfig, mode: str) -> bool:
    """Return True when ``PreparedGDP`` fuses 4-tap short convolution for ``mode``."""
    return mode in ("prefill", "mixed") and gdp_prefill_supports_fused_short_conv(config)


@dataclass(frozen=True)
class GDPRecords:
    """Per-layer speculative verification correction records for one GDP layer."""

    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor

    @classmethod
    def allocate(
        cls,
        rows: int,
        heads: int,
        max_width: int,
        device: torch.device | str,
        *,
        num_householder: int = 3,
        key_head_dim: int = 128,
        value_head_dim: int = 64,
    ) -> GDPRecords:
        if any(type(v) is not int or v <= 0 for v in (rows, heads, max_width, num_householder)):
            raise ValueError("GDPRecords dimensions must be positive integers")
        return cls(
            delta_cache=torch.zeros(
                (rows, heads, max_width, num_householder, value_head_dim),
                dtype=torch.float32,
                device=device,
            ),
            k_cache=torch.zeros(
                (rows, heads, max_width, num_householder, key_head_dim),
                dtype=torch.float32,
                device=device,
            ),
            decay_cache=torch.zeros((rows, heads, max_width), dtype=torch.float32, device=device),
        )


@dataclass(frozen=True)
class GDPMultiLayerRecords:
    """Stacked speculative verification records across all GDP layers for fused multi-layer commit."""

    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor

    @classmethod
    def allocate(
        cls,
        layers: int,
        rows: int,
        heads: int,
        max_width: int,
        device: torch.device | str,
        *,
        num_householder: int = 3,
        key_head_dim: int = 128,
        value_head_dim: int = 64,
    ) -> GDPMultiLayerRecords:
        if any(type(v) is not int or v <= 0 for v in (layers, rows, heads, max_width, num_householder)):
            raise ValueError("GDPMultiLayerRecords dimensions must be positive integers")
        return cls(
            delta_cache=torch.zeros(
                (layers, rows, heads, max_width, num_householder, value_head_dim),
                dtype=torch.float32,
                device=device,
            ),
            k_cache=torch.zeros(
                (layers, rows, heads, max_width, num_householder, key_head_dim),
                dtype=torch.float32,
                device=device,
            ),
            decay_cache=torch.zeros(
                (layers, rows, heads, max_width),
                dtype=torch.float32,
                device=device,
            ),
        )

    def layer(self, index: int) -> GDPRecords:
        """Return zero-copy single-layer record views for GDP layer ``index``."""
        return GDPRecords(
            delta_cache=self.delta_cache[index],
            k_cache=self.k_cache[index],
            decay_cache=self.decay_cache[index],
        )

    def view(self, rows: int, max_width: int) -> GDPMultiLayerRecords:
        """Return contiguous offset-zero views for ``(rows, max_width)`` sharing this backing storage."""
        if any(type(v) is not int or v <= 0 for v in (rows, max_width)):
            raise ValueError("GDPMultiLayerRecords.view dimensions must be positive integers")
        layers = int(self.delta_cache.shape[0])
        heads = int(self.delta_cache.shape[2])
        num_h = int(self.delta_cache.shape[4])
        v_dim = int(self.delta_cache.shape[5])
        k_dim = int(self.k_cache.shape[5])
        need_rw = rows * max_width
        cap_rw = int(self.delta_cache.shape[1]) * int(self.delta_cache.shape[3])
        if need_rw > cap_rw:
            raise ValueError(
                f"GDPMultiLayerRecords.view ({rows}x{max_width}={need_rw}) exceeds capacity ({cap_rw})"
            )
        if (
            not self.delta_cache.is_contiguous()
            or not self.k_cache.is_contiguous()
            or not self.decay_cache.is_contiguous()
        ):
            raise ValueError("GDPMultiLayerRecords.view requires contiguous backing tensors")
        return GDPMultiLayerRecords(
            delta_cache=self.delta_cache.view(-1)[: layers * need_rw * heads * num_h * v_dim].view(
                layers, rows, heads, max_width, num_h, v_dim
            ),
            k_cache=self.k_cache.view(-1)[: layers * need_rw * heads * num_h * k_dim].view(
                layers, rows, heads, max_width, num_h, k_dim
            ),
            decay_cache=self.decay_cache.view(-1)[: layers * need_rw * heads].view(
                layers, rows, heads, max_width
            ),
        )


@dataclass(frozen=True)
class GDPMetadata:
    """Fixed-address device metadata for GDP short convolution and recurrence."""

    query_start_loc: torch.Tensor
    state_slot_ids: torch.Tensor
    state_is_fresh: torch.Tensor
    num_accepted_tokens: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor
    checkpoint_state_indices: torch.Tensor | None = None
    checkpoint_offsets: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        max_seqs: int,
        device: torch.device | str,
        *,
        checkpoint_export: bool = False,
    ) -> GDPMetadata:
        """Allocate zeroed fixed-address metadata buffers suitable for preparation and capture."""
        if type(max_seqs) is not int or max_seqs <= 0:
            raise ValueError("max_seqs must be a positive integer")
        return cls(
            query_start_loc=torch.zeros((max_seqs + 1,), dtype=torch.int32, device=device),
            state_slot_ids=torch.full((max_seqs,), -1, dtype=torch.int64, device=device),
            state_is_fresh=torch.zeros((max_seqs,), dtype=torch.bool, device=device),
            num_accepted_tokens=torch.ones((max_seqs,), dtype=torch.int32, device=device),
            initial_state_indices=torch.zeros((max_seqs,), dtype=torch.int64, device=device),
            final_state_indices=torch.zeros((max_seqs,), dtype=torch.int64, device=device),
            num_seqs=torch.zeros((1,), dtype=torch.int32, device=device),
            num_tokens=torch.zeros((1,), dtype=torch.int32, device=device),
            checkpoint_state_indices=(
                torch.zeros((max_seqs,), dtype=torch.int64, device=device) if checkpoint_export else None
            ),
            checkpoint_offsets=(
                torch.zeros((max_seqs,), dtype=torch.int32, device=device) if checkpoint_export else None
            ),
        )

    def clear(self) -> None:
        """Reset live counts and sequence descriptors to inactive values."""
        self.query_start_loc.zero_()
        self.state_slot_ids.fill_(-1)
        self.state_is_fresh.zero_()
        self.num_accepted_tokens.fill_(1)
        self.initial_state_indices.zero_()
        self.final_state_indices.zero_()
        self.num_seqs.zero_()
        self.num_tokens.zero_()
        if self.checkpoint_state_indices is not None:
            self.checkpoint_state_indices.zero_()
        if self.checkpoint_offsets is not None:
            self.checkpoint_offsets.zero_()


@dataclass(frozen=True)
class GDPScratch:
    """Caller-owned graph scratch reusable across serialized GDP layers."""

    projected_qkv_gate: torch.Tensor
    projected_qkv: torch.Tensor
    gate: torch.Tensor
    decay_beta: torch.Tensor
    convolved_qkv: torch.Tensor | None
    recurrence: torch.Tensor
    gated: torch.Tensor | None
    output: torch.Tensor
    reduced_output: torch.Tensor
    gated_mx: MXFP8Activation | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        gdp: GDPConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        buffers=None,
        output: torch.Tensor | None = None,
        include_convolved_qkv: bool = True,
        include_mxfp8_gated: bool = False,
        include_bf16_gated: bool = True,
    ) -> GDPScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GDPScratch token capacity must be a positive integer")
        if world_size <= 0 or gdp.n_v_heads % world_size:
            raise ValueError(f"GDP heads {gdp.n_v_heads} must be divisible by world_size={world_size}")
        local_heads = gdp.n_v_heads // world_size
        conv_dim = gdp.conv_dim // world_size
        output_dim = gdp.output_dim // world_size
        decay_beta_dim = local_heads * (1 + gdp.num_householder)

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        projected_qkv_gate = make((tokens, conv_dim + output_dim), torch.bfloat16)
        decay_beta = make((tokens, decay_beta_dim), torch.float32)
        convolved_qkv = make((tokens, conv_dim), torch.bfloat16) if include_convolved_qkv else None
        recurrence = make((tokens, local_heads, gdp.v_head_dim), torch.bfloat16)
        if not include_bf16_gated and not include_mxfp8_gated:
            raise ValueError("GDPScratch requires at least one of include_bf16_gated or include_mxfp8_gated")
        gated = make((tokens, output_dim), torch.bfloat16) if include_bf16_gated else None
        local_out = make((tokens, hidden), torch.bfloat16) if output is None else output
        reduced_out = local_out if world_size == 1 else make((tokens, hidden), torch.bfloat16)
        gated_mx = (
            allocate_mxfp8_activation(
                tokens,
                output_dim,
                device,
                allocator=make,
            )
            if include_mxfp8_gated
            else None
        )
        return cls(
            projected_qkv_gate=projected_qkv_gate,
            projected_qkv=projected_qkv_gate[:, :conv_dim],
            gate=projected_qkv_gate[:, conv_dim:],
            decay_beta=decay_beta,
            convolved_qkv=convolved_qkv,
            recurrence=recurrence,
            gated=gated,
            output=local_out,
            reduced_output=reduced_out,
            gated_mx=gated_mx,
        )

    def rows(self, tokens: int) -> GDPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.projected_qkv_gate.shape[0]:
            raise ValueError("GDPScratch rows exceed allocated capacity")
        sliced = {
            f.name: (None if getattr(self, f.name) is None else getattr(self, f.name)[:tokens])
            for f in fields(self)
            if f.name != "gated_mx"
        }
        sliced["gated_mx"] = None if self.gated_mx is None else self.gated_mx.rows(tokens)
        return GDPScratch(**sliced)


@triton.jit
def _gather_mixed_gdp_inputs_kernel(
    src_qkv_ptr,
    src_decay_ptr,
    prompt_indices_ptr,
    prompt_valid_ptr,
    decode_indices_ptr,
    decode_valid_ptr,
    dst_prompt_qkv_ptr,
    dst_prompt_decay_ptr,
    dst_decode_qkv_ptr,
    dst_decode_decay_ptr,
    src_qkv_row_stride: tl.constexpr,
    src_decay_row_stride: tl.constexpr,
    dst_prompt_qkv_stride: tl.constexpr,
    dst_prompt_decay_stride: tl.constexpr,
    dst_decode_qkv_stride: tl.constexpr,
    dst_decode_decay_stride: tl.constexpr,
    SRC_ROWS: tl.constexpr,
    PROMPT_ROWS: tl.constexpr,
    CONV_DIM: tl.constexpr,
    DECAY_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather packed GDP QKV and decay/beta projections into contiguous prompt and decode partitions."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    is_prompt = row < PROMPT_ROWS
    local_row = tl.where(is_prompt, row, row - PROMPT_ROWS)
    if is_prompt:
        src_idx = tl.load(prompt_indices_ptr + local_row).to(tl.int64)
        valid = tl.load(prompt_valid_ptr + local_row).to(tl.int1)
    else:
        src_idx = tl.load(decode_indices_ptr + local_row).to(tl.int64)
        valid = tl.load(decode_valid_ptr + local_row).to(tl.int1)
    in_bounds = valid & (src_idx >= 0) & (src_idx < SRC_ROWS)
    safe_src = tl.where(in_bounds, src_idx, 0)

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    qkv_val = tl.load(
        src_qkv_ptr + safe_src * src_qkv_row_stride + c,
        mask=c_mask & in_bounds,
        other=0.0,
    )
    if is_prompt:
        tl.store(dst_prompt_qkv_ptr + local_row * dst_prompt_qkv_stride + c, qkv_val, mask=c_mask)
    else:
        tl.store(dst_decode_qkv_ptr + local_row * dst_decode_qkv_stride + c, qkv_val, mask=c_mask)

    if tile == 0:
        d = tl.arange(0, BLOCK_D)
        d_mask = d < DECAY_DIM
        decay_val = tl.load(
            src_decay_ptr + safe_src * src_decay_row_stride + d,
            mask=d_mask & in_bounds,
            other=0.0,
        )
        if is_prompt:
            tl.store(
                dst_prompt_decay_ptr + local_row * dst_prompt_decay_stride + d,
                decay_val,
                mask=d_mask,
            )
        else:
            tl.store(
                dst_decode_decay_ptr + local_row * dst_decode_decay_stride + d,
                decay_val,
                mask=d_mask,
            )


@triton.jit
def _combine_mixed_gdp_recurrence_kernel(
    prompt_rec_ptr,
    decode_rec_ptr,
    is_prompt_ptr,
    prompt_source_ptr,
    decode_source_ptr,
    dst_rec_ptr,
    prompt_row_stride: tl.constexpr,
    decode_row_stride: tl.constexpr,
    dst_row_stride: tl.constexpr,
    PROMPT_ROWS: tl.constexpr,
    DECODE_ROWS: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Combine partitioned prompt and decode GDP recurrence outputs into packed token order."""
    row = tl.program_id(0).to(tl.int64)
    is_p = tl.load(is_prompt_ptr + row).to(tl.int1)
    cols = tl.arange(0, BLOCK)
    mask = cols < OUT_DIM
    if is_p:
        src = tl.load(prompt_source_ptr + row).to(tl.int64)
        ok = (src >= 0) & (src < PROMPT_ROWS)
        safe = tl.where(ok, src, 0)
        val = tl.load(prompt_rec_ptr + safe * prompt_row_stride + cols, mask=mask & ok, other=0.0)
    else:
        src = tl.load(decode_source_ptr + row).to(tl.int64)
        ok = (src >= 0) & (src < DECODE_ROWS)
        safe = tl.where(ok, src, 0)
        val = tl.load(decode_rec_ptr + safe * decode_row_stride + cols, mask=mask & ok, other=0.0)
    tl.store(dst_rec_ptr + row * dst_row_stride + cols, val, mask=mask)


@dataclass(frozen=True)
class MixedGDPPacking:
    """Fixed-address token-role gather/combine index maps shared across all GDP layers in a MIXED graph."""

    prompt_indices: torch.Tensor
    prompt_valid: torch.Tensor
    decode_indices: torch.Tensor
    decode_valid: torch.Tensor
    is_prompt: torch.Tensor
    prompt_source: torch.Tensor
    decode_source: torch.Tensor

    @classmethod
    def allocate(
        cls,
        prompt_tokens: int,
        decode_tokens: int,
        tokens: int,
        device: torch.device | str,
    ) -> MixedGDPPacking:
        if any(type(v) is not int or v <= 0 for v in (prompt_tokens, decode_tokens, tokens)):
            raise ValueError("MixedGDPPacking token capacities must be positive integers")
        return cls(
            prompt_indices=torch.zeros((prompt_tokens,), dtype=torch.int64, device=device),
            prompt_valid=torch.zeros((prompt_tokens,), dtype=torch.bool, device=device),
            decode_indices=torch.zeros((decode_tokens,), dtype=torch.int64, device=device),
            decode_valid=torch.zeros((decode_tokens,), dtype=torch.bool, device=device),
            is_prompt=torch.zeros((tokens,), dtype=torch.bool, device=device),
            prompt_source=torch.zeros((tokens,), dtype=torch.int64, device=device),
            decode_source=torch.zeros((tokens,), dtype=torch.int64, device=device),
        )

    def clear(self) -> None:
        self.prompt_indices.zero_()
        self.prompt_valid.zero_()
        self.decode_indices.zero_()
        self.decode_valid.zero_()
        self.is_prompt.zero_()
        self.prompt_source.zero_()
        self.decode_source.zero_()


@dataclass(frozen=True)
class MixedGDPScratch:
    """Shared partition scratch reused across serialized GDP layers and MIXED graph buckets.

    When unfused short convolution runs for the prompt partition, its output aliases
    ``GDPScratch.convolved_qkv[:prompt_tokens]``; when fused ``gdp_prefill`` is active,
    ``prompt_qkv`` is consumed directly without an intermediate convolved buffer.
    """

    prompt_qkv: torch.Tensor
    prompt_decay_beta: torch.Tensor
    prompt_recurrence: torch.Tensor
    decode_qkv: torch.Tensor
    decode_decay_beta: torch.Tensor
    decode_convolved: torch.Tensor
    decode_recurrence: torch.Tensor

    @classmethod
    def allocate(
        cls,
        prompt_tokens: int,
        decode_tokens: int,
        gdp: GDPConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
    ) -> MixedGDPScratch:
        if any(type(v) is not int or v <= 0 for v in (prompt_tokens, decode_tokens)):
            raise ValueError("MixedGDPScratch token capacities must be positive integers")
        if world_size <= 0 or gdp.n_v_heads % world_size:
            raise ValueError(f"GDP heads {gdp.n_v_heads} must be divisible by world_size={world_size}")
        local_heads = gdp.n_v_heads // world_size
        conv_dim = gdp.conv_dim // world_size
        decay_beta_dim = local_heads * (1 + gdp.num_householder)
        return cls(
            prompt_qkv=torch.zeros((prompt_tokens, conv_dim), dtype=torch.bfloat16, device=device),
            prompt_decay_beta=torch.zeros((prompt_tokens, decay_beta_dim), dtype=torch.float32, device=device),
            prompt_recurrence=torch.zeros((prompt_tokens, local_heads, gdp.v_head_dim), dtype=torch.bfloat16, device=device),
            decode_qkv=torch.zeros((decode_tokens, conv_dim), dtype=torch.bfloat16, device=device),
            decode_decay_beta=torch.zeros((decode_tokens, decay_beta_dim), dtype=torch.float32, device=device),
            decode_convolved=torch.zeros((decode_tokens, conv_dim), dtype=torch.bfloat16, device=device),
            decode_recurrence=torch.zeros((decode_tokens, local_heads, gdp.v_head_dim), dtype=torch.bfloat16, device=device),
        )

    def slice(self, prompt_tokens: int, decode_tokens: int) -> MixedGDPScratch:
        if type(prompt_tokens) is not int or not 0 < prompt_tokens <= self.prompt_qkv.shape[0]:
            raise ValueError("MixedGDPScratch prompt_tokens exceed allocated capacity")
        if type(decode_tokens) is not int or not 0 < decode_tokens <= self.decode_qkv.shape[0]:
            raise ValueError("MixedGDPScratch decode_tokens exceed allocated capacity")
        return MixedGDPScratch(
            prompt_qkv=self.prompt_qkv[:prompt_tokens],
            prompt_decay_beta=self.prompt_decay_beta[:prompt_tokens],
            prompt_recurrence=self.prompt_recurrence[:prompt_tokens],
            decode_qkv=self.decode_qkv[:decode_tokens],
            decode_decay_beta=self.decode_decay_beta[:decode_tokens],
            decode_convolved=self.decode_convolved[:decode_tokens],
            decode_recurrence=self.decode_recurrence[:decode_tokens],
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.prompt_qkv,
            self.prompt_decay_beta,
            self.prompt_recurrence,
            self.decode_qkv,
            self.decode_decay_beta,
            self.decode_convolved,
            self.decode_recurrence,
        )


@dataclass(frozen=True)
class MixedGDPPartitions:
    """Role-partitioned metadata, scratch, and gather/combine maps for ``PreparedGDP(mode='mixed')``."""

    prompt_metadata: GDPMetadata
    decode_metadata: GDPMetadata
    decode_mode: str
    scratch: MixedGDPScratch
    packing: MixedGDPPacking

    def __post_init__(self) -> None:
        if self.decode_mode not in ("decode", "verify"):
            raise ValueError(
                f"MixedGDPPartitions decode_mode must be 'decode' or 'verify', got {self.decode_mode!r}"
            )


def _gdp_benchmark_call(
    prepared,
    *,
    args: dict[str, torch.Tensor | None],
    session: PreparationSession,
    name: str,
    mode: str,
    max_width: int,
    workspace: ScratchArena | torch.Tensor | None,
    run_options: dict[str, object],
) -> PreparedCall:
    """Build finite synthetic inputs for autotuning ``gdp_prefill`` or ``gdp_decode``."""
    device = args["q"].device
    q_shape = tuple(args["q"].shape)
    tokens, heads, key_dim = q_shape
    h_count = int(args["k"].shape[2])
    value_dim = int(args["v"].shape[3])
    state_template = args["recurrent_state"]
    state_slots = int(state_template.shape[0])
    if state_slots < 2:
        raise ValueError(
            f"GDP benchmark recurrent_state requires at least 2 slots (null and live), got {state_slots}"
        )
    state_key = _benchmark_state_key(state_template)

    def build_inputs():
        arena = benchmark_resource(
            session,
            state_key,
            lambda: BenchmarkStateArena(state_template),
        )
        bench_state = arena.view(state_template)
        q = torch.randn(q_shape, dtype=torch.bfloat16, device=device) * 0.2
        k = torch.randn((tokens, heads, h_count, key_dim), dtype=torch.bfloat16, device=device) * 0.2
        v = torch.randn((tokens, heads, h_count, value_dim), dtype=torch.bfloat16, device=device) * 0.2
        a = torch.randn((tokens, heads), dtype=args["a"].dtype, device=device) * 0.2
        b = torch.randn((tokens, heads, h_count), dtype=args["b"].dtype, device=device) * 0.2
        out = torch.empty((tokens, heads, value_dim), dtype=torch.bfloat16, device=device)
        loc_key = "cu_seqlens" if mode == "prefill" else "query_start_loc"
        seq_cap = int(args[loc_key].numel()) - 1
        live_seqs = min(seq_cap, tokens, state_slots - 1)
        live_tokens = tokens if mode == "prefill" else min(tokens, live_seqs * max_width)
        quotient, remainder = divmod(live_tokens, live_seqs)
        lengths = [quotient + (1 if idx < remainder else 0) for idx in range(live_seqs)]
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
        cu.extend([cu[-1]] * (seq_cap - live_seqs))
        loc = torch.tensor(cu, dtype=torch.int32, device=device)
        num_seqs = torch.tensor([live_seqs], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([live_tokens], dtype=torch.int32, device=device)
        live_slots = live_seqs + 1

        bench_args: dict[str, torch.Tensor | None] = {
            "q": q,
            "k": k,
            "v": v,
            "a": a,
            "b": b,
            "A_log": args["A_log"],
            "dt_bias": args["dt_bias"],
            "recurrent_state": bench_state,
            loc_key: loc,
            "num_seqs": num_seqs,
            "num_tokens": num_tokens,
            "output": out,
        }
        if mode == "prefill":
            idx_dtype = args["initial_state_indices"].dtype
            slots = [idx + 1 if idx < live_seqs else 0 for idx in range(seq_cap)]
            bench_args["initial_state_indices"] = torch.zeros((seq_cap,), dtype=idx_dtype, device=device)
            bench_args["final_state_indices"] = torch.tensor(slots, dtype=idx_dtype, device=device)
            if args.get("checkpoint_state_indices") is not None:
                bench_args["checkpoint_state_indices"] = torch.zeros((seq_cap,), dtype=idx_dtype, device=device)
                bench_args["checkpoint_offsets"] = torch.zeros((seq_cap,), dtype=torch.int32, device=device)
            if args.get("conv_state") is not None:
                conv_template = args["conv_state"]
                rec_row_bytes = heads * value_dim * key_dim * state_template.element_size()
                conv_off = ((rec_row_bytes + 255) // 256) * 256
                conv_row_bytes = (
                    (int(conv_template.shape[1]) - 1) * int(conv_template.stride(1))
                    + int(conv_template.shape[2])
                ) * conv_template.element_size()
                slot_row_bytes = int(state_template.stride(0)) * state_template.element_size()
                if (
                    int(conv_template.shape[0]) == state_slots
                    and int(conv_template.stride(0)) * conv_template.element_size() == slot_row_bytes
                    and int(conv_template.stride(2)) == 1
                    and int(conv_template.stride(1)) >= int(conv_template.shape[2])
                    and conv_off + conv_row_bytes <= slot_row_bytes
                ):
                    bench_conv_state = arena.storage.view(conv_template.dtype).as_strided(
                        conv_template.shape,
                        conv_template.stride(),
                        conv_off // conv_template.element_size(),
                    )
                else:
                    bench_conv_state = torch.zeros(conv_template.shape, dtype=conv_template.dtype, device=device)
                bench_args["conv_weight"] = args["conv_weight"]
                if args.get("conv_bias") is not None:
                    bench_args["conv_bias"] = args["conv_bias"]
                bench_args["conv_state"] = bench_conv_state
                conv_idx_dtype = args["conv_state_indices"].dtype
                conv_slots = [idx + 1 if idx < live_seqs else -1 for idx in range(seq_cap)]
                bench_args["conv_state_indices"] = torch.tensor(conv_slots, dtype=conv_idx_dtype, device=device)
                bench_args["conv_state_is_fresh"] = torch.zeros((seq_cap,), dtype=torch.bool, device=device)
        else:
            idx_dtype = args["state_indices"].dtype
            slots = [idx + 1 if idx < live_seqs else 0 for idx in range(seq_cap)]
            slot_tensor = torch.tensor(slots, dtype=idx_dtype, device=device)
            bench_args["state_indices"] = slot_tensor
            if args.get("final_state_indices") is not None:
                bench_args["final_state_indices"] = slot_tensor
            for cache_key in ("delta_cache", "k_cache", "decay_cache"):
                if args.get(cache_key) is not None:
                    bench_args[cache_key] = args[cache_key]
        return bench_args, arena, live_slots

    bench_args, arena, live_slots = benchmark_resource(session, ("mistral5_gdp_inputs", name), build_inputs)
    bench_state = bench_args["recurrent_state"]
    assert bench_state is not None
    scratch = planned_scratch(prepared.layout.scratch_specs(), workspace)
    binding = prepared.bind(scratch=scratch, **bench_args)

    def _reset_state() -> None:
        # Zero only the live slot prefix; reserved virtual continuation rows beyond the backed prefix may be unmapped.
        bench_state[:live_slots].zero_()
        bench_conv = bench_args.get("conv_state")
        if bench_conv is not None:
            bench_conv[:live_slots].zero_()
        bench_args["output"].zero_()

    return PreparedCall(
        run=lambda: prepared.run(binding, **run_options),
        output=bench_args["output"],
        produce=_reset_state,
        reset=_reset_state,
        restore=_reset_state,
        owners=(bench_args, arena, scratch, binding, *(() if workspace is None else (workspace,))),
    )


def _prepare_gdp_binding(
    plan,
    args: dict[str, torch.Tensor | None],
    *,
    session: PreparationSession,
    name: str,
    public_bind,
    mode: str,
    max_width: int,
    workspace: ScratchArena | torch.Tensor | None,
    run_options: dict[str, object],
    set_binding,
):
    def prepare_call(prepared):
        scratch = planned_scratch(prepared.layout.scratch_specs(), workspace)
        binding = prepared.bind(scratch=scratch, **args)
        return PreparedCall(
            run=lambda: prepared.run(binding, **run_options),
            owners=prime_owners(workspace, scratch, binding),
        )

    def benchmark_call(prepared):
        return _gdp_benchmark_call(
            prepared,
            args=args,
            session=session,
            name=name,
            mode=mode,
            max_width=max_width,
            workspace=workspace,
            run_options=run_options,
        )

    declare(session, (plan.request(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call),))

    def finalize():
        scratch = planned_scratch(plan.scratch_specs(), workspace)
        set_binding(public_bind(plan, scratch=scratch, **args))

    register_finalizer(session, finalize, workspace=workspace)


def run_gdp_multi_layer_commit(
    plan,
    *,
    pool: Mistral5StatePool,
    records: GDPMultiLayerRecords,
    source_state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor,
    state_base_addrs: torch.Tensor | None = None,
    state_slot_strides: torch.Tensor | None = None,
    final_state_indices: torch.Tensor | None = None,
    boundary_state_indices: torch.Tensor | None = None,
    boundary_lens: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
) -> None:
    """Commit accepted speculative GDP steps across all GDP layers in one CUDA kernel launch."""
    device = records.delta_cache.device
    if state_base_addrs is None or state_slot_strides is None:
        state_base_addrs, state_slot_strides = pool.gdp_recurrent_address_tables(device=device)
    if scratch is None:
        scratch = torch.empty((1,), dtype=torch.uint8, device=device)
    gdp_decode_multi_layer_commit_out(
        scratch,
        state_base_addrs,
        state_slot_strides,
        records.delta_cache,
        records.k_cache,
        records.decay_cache,
        source_state_indices,
        accepted_lens,
        num_seqs,
        final_state_indices,
        boundary_state_indices,
        boundary_lens,
        plan.handle,
    )


class PreparedGDP:
    """Prepared Mistral 5 Gated DeltaProduct mixer supporting prefill, decode, verify, and mixed modes.

    Fuses ``wq/wk/wv/wo_gate`` into one BF16 GEMM, runs causal 4-tap depthwise
    short convolution (SiLU without pre-activation rounding) on concatenated Q/K/V
    either fused inside ``b12x.sequence.gdp_prefill`` (for prefill and mixed prompt
    lanes when supported) or via ``b12x.sequence.short_conv`` (for decode, verify,
    and unfused prefill fallback), keeps ``decay`` and ``beta`` projections in FP32
    for ``b12x.sequence.gdp_prefill`` and ``b12x.sequence.gdp_decode``, applies
    ``PreparedGatedRMSNorm`` (``group_size=64, activation="silu",
    norm_before_gate=False``), and projects through ``wo`` with optional TP all-reduce.
    """

    def __init__(
        self,
        weights: GDPWeights,
        config: GDPConfig,
        source: torch.Tensor,
        scratch: GDPScratch,
        state: GDPState,
        metadata: GDPMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        norm_eps: float = 1e-5,
        max_width: int = 1,
        checkpoint_export: bool = False,
        records: GDPRecords | None = None,
        mixed_partitions: MixedGDPPartitions | None = None,
        workspace: ScratchArena | torch.Tensor | None = None,
        encoded=None,
        activation_mode: str = "auto",
        runtime=None,
        coordinator=None,
        skip_proj_out: bool = False,
    ) -> None:
        if mode not in ("prefill", "decode", "verify", "mixed"):
            raise ValueError(
                f"PreparedGDP mode must be 'prefill', 'decode', 'verify', or 'mixed', got {mode!r}"
            )
        if (mode == "mixed") != (mixed_partitions is not None):
            raise ValueError("PreparedGDP mode='mixed' requires mixed_partitions and vice versa")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedGDP source must be contiguous BF16 [tokens, dim]")
        if not source.is_cuda:
            raise ValueError("PreparedGDP requires CUDA tensors")
        if metadata.num_tokens.item() != 0 or metadata.num_seqs.item() != 0:
            raise ValueError("PreparedGDP preparation requires zero live token and sequence counts")
        if mixed_partitions is not None:
            for label, part_meta in (
                ("prompt", mixed_partitions.prompt_metadata),
                ("decode", mixed_partitions.decode_metadata),
            ):
                if part_meta.num_tokens.item() != 0 or part_meta.num_seqs.item() != 0:
                    raise ValueError(
                        f"PreparedGDP mixed {label} preparation requires zero live token and sequence counts"
                    )

        self.weights = weights
        self.config = config
        self.mode = mode
        self.mixed_partitions = mixed_partitions
        self._mixed_decode_mode: str | None = None if mixed_partitions is None else mixed_partitions.decode_mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.sequences = int(metadata.query_start_loc.numel()) - 1
        self.local_heads = weights.local_heads
        self.num_householder = config.num_householder
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_dim = weights.q_dim
        self.k_dim = weights.k_dim
        self.v_dim = weights.v_dim
        self.conv_dim = weights.q_dim + weights.k_dim + weights.v_dim
        self.output_dim = weights.output_dim
        self.scale = float(config.qk_head_dim ** -0.5)
        self.l2_eps = _QK_L2_NORM_EPS
        self.decay_lower_bound = config.decay_lower_bound
        self.max_width = int(max_width)
        self.checkpoint_export = bool(checkpoint_export)
        self.state = state
        self.metadata = metadata
        self.scratch = scratch
        self.records = records
        self._binding_workspace = workspace

        speculative_tokens = int(state.conv_state.shape[2]) - (config.conv_kernel_size - 1)
        if speculative_tokens < 0:
            raise ValueError(
                f"conv_state width {state.conv_state.shape[2]} is smaller than kernel_size - 1"
            )
        effective_decode_mode = self._mixed_decode_mode if mode == "mixed" else mode
        if effective_decode_mode == "verify":
            if records is None:
                raise ValueError("PreparedGDP verify mode requires GDPRecords")
            if self.max_width < 1 or speculative_tokens < self.max_width - 1:
                raise ValueError(
                    f"PreparedGDP verify max_width={self.max_width} exceeds conv_state speculative capacity "
                    f"{speculative_tokens}"
                )
        elif effective_decode_mode == "decode":
            if records is not None:
                raise ValueError("GDPRecords are only valid for verify mode")
            if self.max_width != 1:
                raise ValueError("PreparedGDP decode mode requires max_width=1")
        else:
            if records is not None:
                raise ValueError("GDPRecords are only valid for verify mode")
            if self.checkpoint_export and (
                metadata.checkpoint_state_indices is None or metadata.checkpoint_offsets is None
            ):
                raise ValueError(
                    "checkpoint_export=True requires checkpoint_state_indices and checkpoint_offsets in GDPMetadata"
                )
        self.speculative_tokens = speculative_tokens

        for tensor in (weights.conv1d, weights.A_log, weights.dt_bias, weights.o_norm):
            record_numeric_tensor(tensor)

        self.proj_qkv_gate = prepare_projection(
            source,
            weights.wqkv_gate,
            scratch.projected_qkv_gate,
            session=session,
            name=f"{name}.wqkv_gate",
            workspace=workspace,
            encoded=encoded,
            activation_mode=activation_mode,
        )
        self.proj_decay_beta = UnquantizedProjection(
            source,
            weights.w_decay_beta,
            scratch.decay_beta,
            session=session,
            name=f"{name}.w_decay_beta",
        )

        run_options = {
            "scale": self.scale,
            "eps": self.l2_eps,
            "decay_lower_bound": self.decay_lower_bound,
        }
        self.conv_plan = None
        self.conv_binding = None
        self.recurrent_binding = None
        self.prompt_conv_plan = None
        self.prompt_conv_binding = None
        self.prompt_recurrent_binding = None
        self.decode_conv_binding = None
        self.decode_recurrent_binding = None
        self._mixed_gather_compiled = None
        self._mixed_combine_compiled = None
        self._fuse_short_conv = gdp_uses_fused_short_conv(config, mode)
        if not self._fuse_short_conv and scratch.convolved_qkv is None:
            raise ValueError("PreparedGDP requires scratch.convolved_qkv when fused short_conv is inactive")
        fused_caps_kwargs = (
            {
                "fuse_short_conv": True,
                "conv_kernel_size": config.conv_kernel_size,
                "conv_round_before_silu": False,
            }
            if self._fuse_short_conv
            else {}
        )

        def _fused_conv_args(meta: GDPMetadata) -> dict[str, torch.Tensor | None]:
            if not self._fuse_short_conv:
                return {}
            return {
                "conv_weight": weights.conv1d,
                "conv_state": state.conv_state,
                "conv_state_indices": meta.state_slot_ids,
                "conv_state_is_fresh": meta.state_is_fresh,
            }

        if mode == "mixed":
            assert mixed_partitions is not None
            part_scratch = mixed_partitions.scratch
            packing = mixed_partitions.packing
            prompt_meta = mixed_partitions.prompt_metadata
            decode_meta = mixed_partitions.decode_metadata
            prompt_tokens = int(part_scratch.prompt_qkv.shape[0])
            decode_tokens = int(part_scratch.decode_qkv.shape[0])
            prompt_seqs = int(prompt_meta.query_start_loc.numel()) - 1
            decode_seqs = int(decode_meta.query_start_loc.numel()) - 1
            if prompt_tokens > self.tokens:
                raise ValueError(
                    f"PreparedGDP mixed prompt_tokens={prompt_tokens} exceeds total tokens={self.tokens}"
                )
            if decode_tokens > self.tokens:
                raise ValueError(
                    f"PreparedGDP mixed decode_tokens={decode_tokens} exceeds total tokens={self.tokens}"
                )
            if (
                int(packing.prompt_indices.numel()) != prompt_tokens
                or int(packing.decode_indices.numel()) != decode_tokens
                or int(packing.is_prompt.numel()) != self.tokens
            ):
                raise ValueError("MixedGDPPacking sizes do not match scratch and decoder token capacities")

            decay_dim = int(scratch.decay_beta.shape[1])
            gather_block_c = 512
            gather_block_d = max(16, triton.next_power_of_2(decay_dim))
            self._mixed_gather_grid = (prompt_tokens + decode_tokens, triton.cdiv(self.conv_dim, gather_block_c), 1)
            self._mixed_gather_options = dict(
                src_qkv_row_stride=int(scratch.projected_qkv.stride(0)),
                src_decay_row_stride=int(scratch.decay_beta.stride(0)),
                dst_prompt_qkv_stride=int(part_scratch.prompt_qkv.stride(0)),
                dst_prompt_decay_stride=int(part_scratch.prompt_decay_beta.stride(0)),
                dst_decode_qkv_stride=int(part_scratch.decode_qkv.stride(0)),
                dst_decode_decay_stride=int(part_scratch.decode_decay_beta.stride(0)),
                SRC_ROWS=self.tokens,
                PROMPT_ROWS=prompt_tokens,
                CONV_DIM=self.conv_dim,
                DECAY_DIM=decay_dim,
                BLOCK_C=gather_block_c,
                BLOCK_D=gather_block_d,
                num_warps=4,
            )
            self._mixed_gather_args = (
                scratch.projected_qkv,
                scratch.decay_beta,
                packing.prompt_indices,
                packing.prompt_valid,
                packing.decode_indices,
                packing.decode_valid,
                part_scratch.prompt_qkv,
                part_scratch.prompt_decay_beta,
                part_scratch.decode_qkv,
                part_scratch.decode_decay_beta,
            )
            self._mixed_gather_compiled = prepare_triton(
                _gather_mixed_gdp_inputs_kernel,
                self._mixed_gather_args,
                self._mixed_gather_grid,
                **self._mixed_gather_options,
            ).compiled

            combine_block = triton.next_power_of_2(self.output_dim)
            prompt_rec_flat = part_scratch.prompt_recurrence.view(prompt_tokens, self.output_dim)
            decode_rec_flat = part_scratch.decode_recurrence.view(decode_tokens, self.output_dim)
            dst_rec_flat = scratch.recurrence.view(self.tokens, self.output_dim)
            self._mixed_combine_grid = (self.tokens, 1, 1)
            self._mixed_combine_options = dict(
                prompt_row_stride=int(prompt_rec_flat.stride(0)),
                decode_row_stride=int(decode_rec_flat.stride(0)),
                dst_row_stride=int(dst_rec_flat.stride(0)),
                PROMPT_ROWS=prompt_tokens,
                DECODE_ROWS=decode_tokens,
                OUT_DIM=self.output_dim,
                BLOCK=combine_block,
                num_warps=_num_warps_for_block(combine_block),
            )
            self._mixed_combine_args = (
                prompt_rec_flat,
                decode_rec_flat,
                packing.is_prompt,
                packing.prompt_source,
                packing.decode_source,
                dst_rec_flat,
            )
            self._mixed_combine_compiled = prepare_triton(
                _combine_mixed_gdp_recurrence_kernel,
                self._mixed_combine_args,
                self._mixed_combine_grid,
                **self._mixed_combine_options,
            ).compiled

            # Prompt partition: fused or separate short_conv + gdp_prefill (commits prompt state in-place).
            if self._fuse_short_conv:
                pq_view, pk_view, pv_view = self._split_qkv(part_scratch.prompt_qkv)
            else:
                assert scratch.convolved_qkv is not None
                prompt_convolved = scratch.convolved_qkv[:prompt_tokens]
                p_conv_args = {
                    "x": part_scratch.prompt_qkv,
                    "conv_weight": weights.conv1d,
                    "query_start_loc": prompt_meta.query_start_loc,
                    "state_slot_ids": prompt_meta.state_slot_ids,
                    "state_is_fresh": prompt_meta.state_is_fresh,
                    "num_accepted_tokens": prompt_meta.num_accepted_tokens,
                    "num_seqs": prompt_meta.num_seqs,
                    "num_tokens": prompt_meta.num_tokens,
                    "conv_state": state.conv_state,
                    "out": prompt_convolved,
                }
                p_conv_caps = short_conv.Caps(
                    device=self.device,
                    mode="prefill",
                    channels=self.conv_dim,
                    kernel_size=config.conv_kernel_size,
                    max_tokens=prompt_tokens,
                    max_seqs=prompt_seqs,
                    max_state_slots=int(state.conv_state.shape[0]),
                    max_speculative_tokens=self.speculative_tokens,
                    round_before_silu=False,
                )
                self.prompt_conv_plan = short_conv.plan(
                    p_conv_caps,
                    invocation=short_conv.invocation_from_tensors(**p_conv_args),
                )
                prepare_sequence_binding(
                    self.prompt_conv_plan,
                    p_conv_args,
                    session=session,
                    name=f"{name}.prompt.short_conv",
                    public_bind=short_conv.bind,
                    bind_plan=True,
                    workspace=workspace,
                    mode="prefill",
                    set_binding=lambda binding: setattr(self, "prompt_conv_binding", binding),
                )
                pq_view, pk_view, pv_view = self._split_qkv(prompt_convolved)
            pa_view, pb_view = self._split_decay_beta(part_scratch.prompt_decay_beta)
            p_rec_caps = gdp_prefill.Caps(
                device=self.device,
                max_tokens=prompt_tokens,
                max_seqs=prompt_seqs,
                max_state_slots=int(state.recurrent_state.shape[0]),
                heads=self.local_heads,
                num_householder=self.num_householder,
                key_head_dim=self.qk_head_dim,
                value_head_dim=self.v_head_dim,
                qk_l2norm=True,
                fused_gate=True,
                checkpoint_export=False,
                null_state_index=0,
                **fused_caps_kwargs,
            )
            p_rec_args: dict[str, torch.Tensor | None] = {
                "q": pq_view,
                "k": pk_view,
                "v": pv_view,
                "a": pa_view,
                "b": pb_view,
                "A_log": weights.A_log,
                "dt_bias": weights.dt_bias,
                "recurrent_state": state.recurrent_state,
                "cu_seqlens": prompt_meta.query_start_loc,
                "initial_state_indices": prompt_meta.initial_state_indices,
                "final_state_indices": prompt_meta.final_state_indices,
                "num_seqs": prompt_meta.num_seqs,
                "num_tokens": prompt_meta.num_tokens,
                "output": part_scratch.prompt_recurrence,
                **_fused_conv_args(prompt_meta),
            }
            self.prompt_recurrent_plan = gdp_prefill.plan(
                p_rec_caps,
                invocation=gdp_prefill.invocation_from_tensors(**p_rec_args),
            )
            _prepare_gdp_binding(
                self.prompt_recurrent_plan,
                p_rec_args,
                session=session,
                name=f"{name}.prompt.gdp_prefill",
                public_bind=gdp_prefill.bind,
                mode="prefill",
                max_width=1,
                workspace=workspace,
                run_options=run_options,
                set_binding=lambda binding: setattr(self, "prompt_recurrent_binding", binding),
            )

            # Decode/verify partition: decode short_conv + gdp_decode (or speculative verify).
            d_conv_args = {
                "x": part_scratch.decode_qkv,
                "conv_weight": weights.conv1d,
                "query_start_loc": decode_meta.query_start_loc,
                "state_slot_ids": decode_meta.state_slot_ids,
                "state_is_fresh": decode_meta.state_is_fresh,
                "num_accepted_tokens": decode_meta.num_accepted_tokens,
                "num_seqs": decode_meta.num_seqs,
                "num_tokens": decode_meta.num_tokens,
                "conv_state": state.conv_state,
                "out": part_scratch.decode_convolved,
            }
            d_conv_caps = short_conv.Caps(
                device=self.device,
                mode="decode",
                channels=self.conv_dim,
                kernel_size=config.conv_kernel_size,
                max_tokens=decode_tokens,
                max_seqs=decode_seqs,
                max_state_slots=int(state.conv_state.shape[0]),
                max_speculative_tokens=self.speculative_tokens,
                round_before_silu=False,
            )
            self.decode_conv_plan = short_conv.plan(
                d_conv_caps,
                invocation=short_conv.invocation_from_tensors(**d_conv_args),
            )
            prepare_sequence_binding(
                self.decode_conv_plan,
                d_conv_args,
                session=session,
                name=f"{name}.decode.short_conv",
                public_bind=short_conv.bind,
                bind_plan=True,
                workspace=workspace,
                mode="decode",
                set_binding=lambda binding: setattr(self, "decode_conv_binding", binding),
            )

            dq_view, dk_view, dv_view = self._split_qkv(part_scratch.decode_convolved)
            da_view, db_view = self._split_decay_beta(part_scratch.decode_decay_beta)
            recover = mixed_partitions.decode_mode == "verify"
            d_rec_caps = gdp_decode.Caps(
                device=self.device,
                max_tokens=decode_tokens,
                max_seqs=decode_seqs,
                max_state_slots=int(state.recurrent_state.shape[0]),
                heads=self.local_heads,
                num_householder=self.num_householder,
                key_head_dim=self.qk_head_dim,
                value_head_dim=self.v_head_dim,
                max_width=self.max_width,
                qk_l2norm=True,
                fused_gate=True,
                null_state_index=0,
                recover_speculative_state=recover,
            )
            d_rec_args: dict[str, torch.Tensor | None] = {
                "q": dq_view,
                "k": dk_view,
                "v": dv_view,
                "a": da_view,
                "b": db_view,
                "A_log": weights.A_log,
                "dt_bias": weights.dt_bias,
                "recurrent_state": state.recurrent_state,
                "query_start_loc": decode_meta.query_start_loc,
                "state_indices": decode_meta.initial_state_indices,
                "num_seqs": decode_meta.num_seqs,
                "num_tokens": decode_meta.num_tokens,
                "output": part_scratch.decode_recurrence,
            }
            if recover:
                assert records is not None
                d_rec_args["delta_cache"] = records.delta_cache
                d_rec_args["k_cache"] = records.k_cache
                d_rec_args["decay_cache"] = records.decay_cache
            else:
                d_rec_args["final_state_indices"] = decode_meta.final_state_indices
            self.decode_recurrent_plan = gdp_decode.plan(
                d_rec_caps,
                invocation=gdp_decode.invocation_from_tensors(**d_rec_args),
            )
            self.conv_plan = self.decode_conv_plan
            self.recurrent_plan = self.decode_recurrent_plan
            _prepare_gdp_binding(
                self.decode_recurrent_plan,
                d_rec_args,
                session=session,
                name=f"{name}.decode.gdp_{mixed_partitions.decode_mode}",
                public_bind=gdp_decode.bind,
                mode=mixed_partitions.decode_mode,
                max_width=self.max_width,
                workspace=workspace,
                run_options=run_options,
                set_binding=lambda binding: setattr(self, "decode_recurrent_binding", binding),
            )
        else:
            if self._fuse_short_conv:
                q_view, k_view, v_view = self._split_qkv(scratch.projected_qkv)
            else:
                assert scratch.convolved_qkv is not None
                conv_mode = "prefill" if mode == "prefill" else "decode"
                conv_args = {
                    "x": scratch.projected_qkv,
                    "conv_weight": weights.conv1d,
                    "query_start_loc": metadata.query_start_loc,
                    "state_slot_ids": metadata.state_slot_ids,
                    "state_is_fresh": metadata.state_is_fresh,
                    "num_accepted_tokens": metadata.num_accepted_tokens,
                    "num_seqs": metadata.num_seqs,
                    "num_tokens": metadata.num_tokens,
                    "conv_state": state.conv_state,
                    "out": scratch.convolved_qkv,
                }
                conv_caps = short_conv.Caps(
                    device=self.device,
                    mode=conv_mode,
                    channels=self.conv_dim,
                    kernel_size=config.conv_kernel_size,
                    max_tokens=self.tokens,
                    max_seqs=self.sequences,
                    max_state_slots=int(state.conv_state.shape[0]),
                    max_speculative_tokens=self.speculative_tokens,
                    round_before_silu=False,
                )
                self.conv_plan = short_conv.plan(
                    conv_caps,
                    invocation=short_conv.invocation_from_tensors(**conv_args),
                )
                prepare_sequence_binding(
                    self.conv_plan,
                    conv_args,
                    session=session,
                    name=f"{name}.short_conv",
                    public_bind=short_conv.bind,
                    bind_plan=True,
                    workspace=workspace,
                    mode=conv_mode,
                    set_binding=lambda binding: setattr(self, "conv_binding", binding),
                )
                q_view, k_view, v_view = self._split_qkv(scratch.convolved_qkv)
            a_view, b_view = self._split_decay_beta(scratch.decay_beta)
            if mode == "prefill":
                prefill_caps = gdp_prefill.Caps(
                    device=self.device,
                    max_tokens=self.tokens,
                    max_seqs=self.sequences,
                    max_state_slots=int(state.recurrent_state.shape[0]),
                    heads=self.local_heads,
                    num_householder=self.num_householder,
                    key_head_dim=self.qk_head_dim,
                    value_head_dim=self.v_head_dim,
                    qk_l2norm=True,
                    fused_gate=True,
                    checkpoint_export=self.checkpoint_export,
                    null_state_index=0,
                    **fused_caps_kwargs,
                )
                prefill_args: dict[str, torch.Tensor | None] = {
                    "q": q_view,
                    "k": k_view,
                    "v": v_view,
                    "a": a_view,
                    "b": b_view,
                    "A_log": weights.A_log,
                    "dt_bias": weights.dt_bias,
                    "recurrent_state": state.recurrent_state,
                    "cu_seqlens": metadata.query_start_loc,
                    "initial_state_indices": metadata.initial_state_indices,
                    "final_state_indices": metadata.final_state_indices,
                    "num_seqs": metadata.num_seqs,
                    "num_tokens": metadata.num_tokens,
                    "output": scratch.recurrence,
                    **_fused_conv_args(metadata),
                }
                if self.checkpoint_export:
                    prefill_args["checkpoint_state_indices"] = metadata.checkpoint_state_indices
                    prefill_args["checkpoint_offsets"] = metadata.checkpoint_offsets
                self.recurrent_plan = gdp_prefill.plan(
                    prefill_caps,
                    invocation=gdp_prefill.invocation_from_tensors(**prefill_args),
                )
                _prepare_gdp_binding(
                    self.recurrent_plan,
                    prefill_args,
                    session=session,
                    name=f"{name}.gdp_prefill",
                    public_bind=gdp_prefill.bind,
                    mode="prefill",
                    max_width=1,
                    workspace=workspace,
                    run_options=run_options,
                    set_binding=lambda binding: setattr(self, "recurrent_binding", binding),
                )
            else:
                recover = mode == "verify"
                decode_caps = gdp_decode.Caps(
                    device=self.device,
                    max_tokens=self.tokens,
                    max_seqs=self.sequences,
                    max_state_slots=int(state.recurrent_state.shape[0]),
                    heads=self.local_heads,
                    num_householder=self.num_householder,
                    key_head_dim=self.qk_head_dim,
                    value_head_dim=self.v_head_dim,
                    max_width=self.max_width,
                    qk_l2norm=True,
                    fused_gate=True,
                    null_state_index=0,
                    recover_speculative_state=recover,
                )
                decode_args: dict[str, torch.Tensor | None] = {
                    "q": q_view,
                    "k": k_view,
                    "v": v_view,
                    "a": a_view,
                    "b": b_view,
                    "A_log": weights.A_log,
                    "dt_bias": weights.dt_bias,
                    "recurrent_state": state.recurrent_state,
                    "query_start_loc": metadata.query_start_loc,
                    "state_indices": metadata.initial_state_indices,
                    "num_seqs": metadata.num_seqs,
                    "num_tokens": metadata.num_tokens,
                    "output": scratch.recurrence,
                }
                if recover:
                    assert records is not None
                    decode_args["delta_cache"] = records.delta_cache
                    decode_args["k_cache"] = records.k_cache
                    decode_args["decay_cache"] = records.decay_cache
                else:
                    decode_args["final_state_indices"] = metadata.final_state_indices
                self.recurrent_plan = gdp_decode.plan(
                    decode_caps,
                    invocation=gdp_decode.invocation_from_tensors(**decode_args),
                )
                _prepare_gdp_binding(
                    self.recurrent_plan,
                    decode_args,
                    session=session,
                    name=f"{name}.gdp_{mode}",
                    public_bind=gdp_decode.bind,
                    mode=mode,
                    max_width=self.max_width,
                    workspace=workspace,
                    run_options=run_options,
                    set_binding=lambda binding: setattr(self, "recurrent_binding", binding),
                )

        self.o_norm_weight = weights.o_norm.view(self.local_heads, self.v_head_dim)
        wo_is_quantized = not isinstance(weights.wo, torch.Tensor)
        use_gated_mx = (
            wo_is_quantized
            and scratch.gated_mx is not None
            and workspace is not None
            and should_emit_fused_mxfp8(
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        )
        gated_mx_rows = scratch.gated_mx.as_mxfp8_rows() if use_gated_mx else None
        self._use_gated_mx = gated_mx_rows is not None
        if gated_mx_rows is None and scratch.gated is None:
            raise ValueError("PreparedGDP requires BF16 scratch.gated when fused MXFP8 output_norm is inactive")
        self.output_norm = PreparedGatedRMSNorm(
            scratch.recurrence,
            scratch.gate.view(self.tokens, self.local_heads, self.v_head_dim),
            self.o_norm_weight,
            None if gated_mx_rows is not None else scratch.gated.view(self.tokens, self.local_heads, self.v_head_dim),
            metadata.num_tokens,
            eps=norm_eps,
            round_normalized=False,
            activation="silu",
            norm_before_gate=False,
            encoded=gated_mx_rows,
        )
        self._skip_proj_out = bool(skip_proj_out)
        if self._skip_proj_out:
            self.proj_out: UnquantizedProjection | QuantizedProjection | None = None
            self.all_reduce = None
        elif gated_mx_rows is not None:
            self.proj_out = QuantizedProjection(
                scratch.recurrence.view(self.tokens, self.output_dim),
                weights.wo,
                scratch.output,
                session=session,
                name=f"{name}.wo",
                workspace=workspace,
                encoded=gated_mx_rows,
                activation_mode="quantized",
                rhs_prefetch_ready=True,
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
        else:
            assert scratch.gated is not None
            self.proj_out = prepare_projection(
                scratch.gated,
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
        self._functional_requested = False
        self._functional_ready = False
        self._conv_scratch_layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...] = ()
        self._recurrent_scratch_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._commit_scratch = torch.empty((1,), dtype=torch.uint8, device=self.device)

    def _split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = int(qkv.shape[0])
        q = qkv[:, : self.q_dim].view(tokens, self.local_heads, self.qk_head_dim)
        k = qkv[:, self.q_dim : self.q_dim + self.k_dim].view(
            tokens, self.local_heads, self.num_householder, self.qk_head_dim
        )
        v = qkv[:, self.q_dim + self.k_dim :].view(
            tokens, self.local_heads, self.num_householder, self.v_head_dim
        )
        return q, k, v

    def _split_decay_beta(self, decay_beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = int(decay_beta.shape[0])
        a = decay_beta[:, : self.local_heads]
        b = decay_beta[:, self.local_heads :].view(tokens, self.local_heads, self.num_householder)
        return a, b

    def functional(self, *, session: PreparationSession, dynamic_metadata: bool = False) -> PreparedGDP:
        """Keep selected plans and persistent state while allocating intermediates per invocation."""
        if self.mode == "mixed":
            raise NotImplementedError("PreparedGDP mode='mixed' uses bound execution")
        if self._functional_requested:
            return self
        self._functional_requested = True
        self._dynamic_metadata = dynamic_metadata
        self.proj_qkv_gate.functional(session=session)
        self.proj_decay_beta.functional(session=session)
        self.output_norm.functional(session=session, dynamic_live=dynamic_metadata)
        self.proj_out.functional(session=session)
        if self.all_reduce is not None:
            self.all_reduce.functional(session=session)
        register_finalizer(session, self._finalize_functional, workspace=self._binding_workspace)
        return self

    def _finalize_functional(self) -> None:
        if self.conv_binding is not None:
            self._conv_scratch_layouts = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.conv_binding.gathered_state, self.conv_binding.request_ids)
            )
        if self.recurrent_binding is not None:
            s = self.recurrent_binding.scratch
            self._recurrent_scratch_layout = (tuple(s.shape), tuple(s.stride()), s.dtype)
        self.conv_binding = None
        self.recurrent_binding = None
        self.scratch = None
        self._binding_workspace = None
        if getattr(self, "_dynamic_metadata", False):
            self.metadata = None
        self._functional_ready = True

    def commit(
        self,
        *,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        records: GDPRecords | None = None,
        final_state_indices: torch.Tensor | None = None,
        boundary_state_indices: torch.Tensor | None = None,
        boundary_lens: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted speculative verification steps into this layer's recurrent state."""
        if self.mode != "verify" and not (self.mode == "mixed" and self._mixed_decode_mode == "verify"):
            raise RuntimeError("PreparedGDP.commit requires verify mode")
        rec = self.records if records is None else records
        if rec is None:
            raise ValueError("PreparedGDP.commit requires GDPRecords")
        gdp_decode_commit_out(
            self._commit_scratch,
            self.state.recurrent_state,
            rec.delta_cache,
            rec.k_cache,
            rec.decay_cache,
            source_state_indices,
            accepted_lens,
            num_seqs,
            final_state_indices,
            boundary_state_indices,
            boundary_lens,
            self.recurrent_plan.handle,
        )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        metadata: GDPMetadata | None = None,
        records: GDPRecords | None = None,
    ) -> torch.Tensor:
        qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        if self._functional_requested:
            if not self._functional_ready:
                raise RuntimeError("functional PreparedGDP requires completed session finalization")
            meta = self.metadata if metadata is None else metadata
            if meta is None:
                raise ValueError("functional PreparedGDP requires GDPMetadata")
            rec = self.records if records is None else records
            qkv_gate = self.proj_qkv_gate(source, **qkv_kwargs)
            decay_beta = self.proj_decay_beta(source)
            projected_qkv = qkv_gate[:, : self.conv_dim]
            gate = qkv_gate[:, self.conv_dim :].view(self.tokens, self.local_heads, self.v_head_dim)

            if self.mode == "prefill" and self._fuse_short_conv:
                q_view, k_view, v_view = self._split_qkv(projected_qkv)
            else:
                convolved = torch.empty((self.tokens, self.conv_dim), dtype=torch.bfloat16, device=source.device)
                gathered, request_ids = (
                    torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                    for shape, stride, dtype in self._conv_scratch_layouts
                )
                assert self.conv_plan is not None
                short_conv_out(
                    projected_qkv,
                    self.weights.conv1d,
                    meta.query_start_loc,
                    meta.state_slot_ids,
                    meta.state_is_fresh,
                    meta.num_accepted_tokens,
                    meta.state_is_fresh,
                    meta.num_seqs,
                    meta.num_tokens,
                    self.state.conv_state,
                    convolved,
                    gathered,
                    request_ids,
                    None,
                    self.conv_plan.handle,
                )
                q_view, k_view, v_view = self._split_qkv(convolved)
            a_view, b_view = self._split_decay_beta(decay_beta)
            recurrence = torch.empty(
                (self.tokens, self.local_heads, self.v_head_dim), dtype=torch.bfloat16, device=source.device
            )
            assert self._recurrent_scratch_layout is not None
            s_shape, s_stride, s_dtype = self._recurrent_scratch_layout
            rec_scratch = torch.empty_strided(s_shape, s_stride, dtype=s_dtype, device=source.device)
            if self.mode == "prefill":
                prefill_common = (
                    rec_scratch,
                    q_view,
                    k_view,
                    v_view,
                    a_view,
                    b_view,
                    self.weights.A_log,
                    self.weights.dt_bias,
                    self.state.recurrent_state,
                    meta.query_start_loc,
                    meta.initial_state_indices,
                    meta.final_state_indices,
                    meta.checkpoint_state_indices if self.checkpoint_export else None,
                    meta.checkpoint_offsets if self.checkpoint_export else None,
                    meta.num_seqs,
                    meta.num_tokens,
                    recurrence,
                )
                prefill_tail = (
                    self.recurrent_plan.handle,
                    self.scale,
                    self.l2_eps,
                    self.decay_lower_bound,
                    None,
                    None,
                )
                if self._fuse_short_conv:
                    gdp_prefill.gdp_prefill_fused_conv_out(
                        *prefill_common,
                        self.weights.conv1d,
                        None,
                        self.state.conv_state,
                        meta.state_slot_ids,
                        meta.state_is_fresh,
                        *prefill_tail,
                    )
                else:
                    gdp_prefill_out(*prefill_common, *prefill_tail)
            elif self.mode == "decode":
                gdp_decode_out(
                    rec_scratch,
                    q_view,
                    k_view,
                    v_view,
                    a_view,
                    b_view,
                    self.weights.A_log,
                    self.weights.dt_bias,
                    self.state.recurrent_state,
                    meta.query_start_loc,
                    meta.initial_state_indices,
                    meta.final_state_indices,
                    meta.num_seqs,
                    meta.num_tokens,
                    recurrence,
                    self.recurrent_plan.handle,
                    self.scale,
                    self.l2_eps,
                    self.decay_lower_bound,
                )
            else:
                if rec is None:
                    raise ValueError("PreparedGDP mode='verify' requires GDPRecords")
                gdp_verify_out(
                    rec_scratch,
                    q_view,
                    k_view,
                    v_view,
                    a_view,
                    b_view,
                    self.weights.A_log,
                    self.weights.dt_bias,
                    self.state.recurrent_state,
                    meta.query_start_loc,
                    meta.initial_state_indices,
                    meta.num_seqs,
                    meta.num_tokens,
                    recurrence,
                    rec.delta_cache,
                    rec.k_cache,
                    rec.decay_cache,
                    self.recurrent_plan.handle,
                    self.scale,
                    self.l2_eps,
                    self.decay_lower_bound,
                )
            if self.output_norm.encoded:
                assert isinstance(self.proj_out, QuantizedProjection)
                gated_bases = mxfp8_dense_bases(self.proj_out.encoded_layout, recurrence.device)
                self.output_norm(recurrence, gate, encoded_bases=gated_bases, live=meta.num_tokens)
                local = self.proj_out(
                    recurrence.reshape(self.tokens, self.output_dim),
                    encoded_bases=gated_bases,
                    prequantized=True,
                )
            else:
                gated = self.output_norm(recurrence, gate, live=meta.num_tokens).view(self.tokens, self.output_dim)
                local = self.proj_out(gated)
            return local if self.all_reduce is None else self.all_reduce(local)

        if metadata is not None or records is not None:
            raise ValueError("Runtime metadata or records overrides require functional PreparedGDP")
        if self.mode == "mixed":
            if (
                (not self._fuse_short_conv and self.prompt_conv_binding is None)
                or self.prompt_recurrent_binding is None
                or self.decode_conv_binding is None
                or self.decode_recurrent_binding is None
            ):
                raise RuntimeError("PreparedGDP requires completed session finalization before execution")
            assert self._mixed_gather_compiled is not None and self._mixed_combine_compiled is not None
            self.proj_qkv_gate(source, **qkv_kwargs)
            self.proj_decay_beta(source)
            launch_triton(
                _gather_mixed_gdp_inputs_kernel,
                self._mixed_gather_compiled,
                self._mixed_gather_args,
                self._mixed_gather_grid,
                **self._mixed_gather_options,
            )
            if self.prompt_conv_binding is not None:
                short_conv.run(self.prompt_conv_binding)
            gdp_prefill.run(
                self.prompt_recurrent_binding,
                scale=self.scale,
                eps=self.l2_eps,
                decay_lower_bound=self.decay_lower_bound,
            )
            short_conv.run(self.decode_conv_binding)
            gdp_decode.run(
                self.decode_recurrent_binding,
                scale=self.scale,
                eps=self.l2_eps,
                decay_lower_bound=self.decay_lower_bound,
            )
            launch_triton(
                _combine_mixed_gdp_recurrence_kernel,
                self._mixed_combine_compiled,
                self._mixed_combine_args,
                self._mixed_combine_grid,
                **self._mixed_combine_options,
            )
            self.output_norm()
            proj_in = (
                self.scratch.recurrence.view(self.tokens, self.output_dim)
                if self._use_gated_mx
                else self.scratch.gated
            )
            assert proj_in is not None
            local = self.proj_out(proj_in)
            return local if self.all_reduce is None else self.all_reduce(local)

        local = self.run_local(source, encoded_bases=encoded_bases)
        return self.run_all_reduce(local)

    def run_local(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
    ) -> torch.Tensor:
        """Run bound GDP through local ``proj_out`` without running TP all-reduce."""
        if self._functional_requested or self.mode == "mixed":
            raise RuntimeError("PreparedGDP.run_local supports bound non-mixed modes only")
        if (
            (not self._fuse_short_conv and self.conv_binding is None)
            or self.recurrent_binding is None
            or self.scratch is None
        ):
            raise RuntimeError("PreparedGDP requires completed session finalization before execution")
        qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        self.proj_qkv_gate(source, **qkv_kwargs)
        self.proj_decay_beta(source)
        if self.conv_binding is not None:
            short_conv.run(self.conv_binding)
        if self.mode == "prefill":
            gdp_prefill.run(
                self.recurrent_binding,
                scale=self.scale,
                eps=self.l2_eps,
                decay_lower_bound=self.decay_lower_bound,
            )
        else:
            gdp_decode.run(
                self.recurrent_binding,
                scale=self.scale,
                eps=self.l2_eps,
                decay_lower_bound=self.decay_lower_bound,
            )
        self.output_norm()
        proj_in = (
            self.scratch.recurrence.view(self.tokens, self.output_dim)
            if self._use_gated_mx
            else self.scratch.gated
        )
        assert proj_in is not None
        assert self.proj_out is not None
        return self.proj_out(proj_in)

    def run_all_reduce(self, local: torch.Tensor) -> torch.Tensor:
        """Run TP all-reduce on local GDP output (no-op when TP=1)."""
        return local if self.all_reduce is None else self.all_reduce(local)

    def run_gated(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run GDP through output_norm and return ``(gated_values, gated_scale_rows_or_None)``.

        Preserves ``decode`` and ``verify`` (including ``commit``) behavior identically while
        handing off directly to ``PreparedMistral5GdpWoAr`` (wo + Tile-AR + WideRes).
        """
        if self._functional_requested or self.mode not in ("decode", "verify"):
            raise RuntimeError("PreparedGDP.run_gated supports bound decode/verify modes only")
        if self.conv_binding is None or self.recurrent_binding is None or self.scratch is None:
            raise RuntimeError("PreparedGDP requires completed session finalization before execution")
        qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        self.proj_qkv_gate(source, **qkv_kwargs)
        self.proj_decay_beta(source)
        short_conv.run(self.conv_binding)
        gdp_decode.run(
            self.recurrent_binding,
            scale=self.scale,
            eps=self.l2_eps,
            decay_lower_bound=self.decay_lower_bound,
        )
        self.output_norm()
        if self._use_gated_mx:
            assert self.scratch.gated_mx is not None
            return self.scratch.gated_mx.values, self.scratch.gated_mx.scale_rows
        assert self.scratch.gated is not None
        return self.scratch.gated, None


__all__ = [
    "GDPMetadata",
    "GDPMultiLayerRecords",
    "GDPRecords",
    "GDPScratch",
    "MixedGDPPacking",
    "MixedGDPPartitions",
    "MixedGDPScratch",
    "PreparedGDP",
    "gdp_prefill_supports_fused_short_conv",
    "run_gdp_multi_layer_commit",
]
