# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Whole-head attention shards with FP8 histories, relative bias and causal convolutions.

Prefill stages the complete query chunk after its preceding sliding window.
Verification stages candidate window entries without changing committed rings
or convolution histories. Accepted counts commit those histories afterward.
Full-attention candidates write private request pages. Attention uses BF16
queries and relative-bias operands, FP8 K/V and FP32 row sinks. The gated
BF16 result projects to FP32 partial sums for cross-rank reduction before the
replicated BF16 output convolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution, validate_commit_counts
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.inkling2_relative_decode_ops import (
    PreparedRelativeDecodeAttention,
    supports_relative_decode,
)
from hyperflare_recipes.components.inkling2_relative_prefill_ops import (
    PREFILL_BLOCK_ALIGN,
    PreparedRelativePrefillAttention,
    supports_relative_prefill,
)
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.native_operator import is_sm120
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.weights import quantize_bf16_linear_as
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.triton import launch_triton, prepare_triton

from .arithmetic import log_scaling
from .pool import KV_DTYPE, PAGE_TOKENS
from ignition.preparation.rebuild_manifest import weight_container

RELATIVE_RANK = 16
_SM120_MAX_PREFILL_BIAS_BYTES = 512 << 20


def _ring_4d(rings, ring_len, kv_heads, dim):
    """4D `[rows, ring, kv_heads, dim]` FP8 view of a local layer's ring storage."""
    if rings is None or rings.stride(1) != 1:
        raise ValueError("ring view requires contiguous per-row ring bytes")
    return rings.view(KV_DTYPE).as_strided(
        (rings.shape[0], ring_len, kv_heads, dim),
        (rings.stride(0), kv_heads * dim, dim, 1),
    )


@dataclass(frozen=True)
class Columns:
    """Column ranges of one rank's fused attention projections, by stream."""

    streams: tuple[tuple[tuple[str, int], ...], ...]

    @classmethod
    def of(cls, local, heads, kv_heads, dim, width, separate_inputs=False):
        query = (("query", heads * dim), ("gate", heads * dim))
        relative = (("relative", heads * RELATIVE_RANK), ("sink", heads))
        if local and separate_inputs:
            return cls(((*query, *relative), (("key", kv_heads * dim),), (("value", kv_heads * dim),)))
        if local:
            return cls(((*query, ("key", kv_heads * dim), ("value", kv_heads * dim), *relative),))
        return cls(((*query, *relative), (("key", kv_heads * dim), ("key_lags", kv_heads * width)),
                    (("value", kv_heads * dim), ("value_lags", kv_heads * width))))

    def widths(self):
        """Fused output widths, padded to 8 columns so that every BF16 row starts 16-byte aligned."""
        return tuple(-(-sum(width for _, width in stream) // 8) * 8 for stream in self.streams)

    def split(self, outputs):
        parts = {}
        for stream, output in zip(self.streams, outputs, strict=True):
            offset = 0
            for name, width in stream:
                parts[name] = output[:, offset:offset + width]
                offset += width
        return parts


@weight_container(('projections', 'query_clip_scale', 'relative_clip_scale', 'relative_projection', 'relative_rows', 'key_convolution', 'value_convolution', 'output'))
@dataclass(frozen=True)
class AttentionWeights:
    """One rank's attention tensors of one layer in serving layouts.

    `projections` hold one fused BF16 weight per input stream with the rows of
    `Columns`. Local layers carry static `[channels, 1, W]` K/V convolution taps;
    global layers carry `[W, channels]` static lag taps. `relative_projection` is
    the checkpoint's `[16, extent]` relative-logit projection and
    `relative_rows` its contiguous `[extent, 16]` transpose.
    """

    projections: tuple[object, ...]
    query_clip_scale: torch.Tensor
    relative_clip_scale: torch.Tensor
    relative_projection: torch.Tensor
    relative_rows: torch.Tensor
    key_convolution: torch.Tensor
    value_convolution: torch.Tensor
    output: object


def fuse_projections(placed, columns: Columns, *, local, projection_codec=None):
    """Concatenate a rank's projection rows in `Columns` order; padding rows are zero.

    `projection_codec` converts each fused stream to that block-scaled storage
    instead of keeping it in checkpoint precision.
    """
    from ignition.preparation.persistent import persistent_zeros

    names = {"query": "query", "gate": "output_gate", "key": "key", "value": "value", "relative": "relative_query",
             "sink": "sink", "key_lags": "key_convolution_dynamic", "value_lags": "value_convolution_dynamic"}
    fused = []
    allocate = torch.zeros if projection_codec is not None else persistent_zeros
    for stream, width in zip(columns.streams, columns.widths(), strict=True):
        hidden = placed["query"].shape[1]
        weight = allocate((width, hidden), dtype=torch.bfloat16, device=placed["query"].device)
        offset = 0
        for name, rows in stream:
            source = placed[names[name]]
            if source.shape != (rows, hidden):
                raise ValueError(f"{names[name]} has {tuple(source.shape)} rows, the fused projection requires {rows}")
            weight[offset:offset + rows].copy_(source)
            offset += rows
        fused.append(weight if projection_codec is None
                     else quantize_bf16_linear_as(weight, codec=projection_codec))
    return tuple(fused)


def attention_weights(placed, *, local, heads, kv_heads, dim, width, separate_inputs=False, projection_codec=None):
    """Serving attention tensors from one rank's placed checkpoint roles (`weights.checkpoint_layout`)."""
    from ignition.preparation.persistent import persistent_copy

    columns = Columns.of(local, heads, kv_heads, dim, width, separate_inputs)
    projection = placed["relative_projection"]
    if local:
        key, value = placed["key_convolution"], placed["value_convolution"]
    else:
        key, value = placed["key_convolution_static"], placed["value_convolution_static"]
    output = (placed["output"] if projection_codec is None
              else quantize_bf16_linear_as(placed["output"], codec=projection_codec))
    return AttentionWeights(fuse_projections(placed, columns, local=local, projection_codec=projection_codec),
        placed["query_clip_scale"], placed["relative_clip_scale"], projection,
        persistent_copy(projection.t().contiguous()), key, value, output)


@dataclass(frozen=True)
class LayerCache:
    """A layer's rank-local storage: K/V (paged or ring pages) and K/V convolution histories.

    Local layers also expose each continuation row's K and V rings as bytes
    (`key_rings`, `value_rings`, `[rows, ring bytes]`), which prefill reads and
    rewrites one request row at a time.
    """

    key: torch.Tensor
    value: torch.Tensor
    key_history: torch.Tensor
    value_history: torch.Tensor
    ring_row_pages: int = 0
    key_rings: torch.Tensor | None = None
    value_rings: torch.Tensor | None = None
    key_scales: torch.Tensor | None = None
    value_scales: torch.Tensor | None = None

    @classmethod
    def of(cls, pool, layer):
        if pool.text.local(layer):
            return cls(pool.ring_pages(layer, "key"), pool.ring_pages(layer, "value"),
                       pool.history(layer, "key_convolution"), pool.history(layer, "value_convolution"),
                       pool.ring_row_pages, pool.ring_rows(layer, "key"), pool.ring_rows(layer, "value"))
        return cls(pool.cache(layer, "key"), pool.cache(layer, "value"), pool.history(layer, "key_convolution"),
                   pool.history(layer, "value_convolution"),
                   key_scales=pool.cache_scales(layer, "key"), value_scales=pool.cache_scales(layer, "value"))


@dataclass(frozen=True)
class VerifyLayerBatch:
    """Per-layer staging slab references and slot indices for batched verify forward."""

    kv_raw: torch.Tensor
    conv_slot: int
    local_k_fp8: torch.Tensor | None = None
    local_v_fp8: torch.Tensor | None = None
    local_idx: int = -1
    hidden_raw: torch.Tensor | None = None


@dataclass(frozen=True)
class VerifyBatchSlabs:
    """Allocated verify-forward staging slabs consumed by PreparedDecoder.commit."""

    kv_raw: torch.Tensor
    hidden_raw: torch.Tensor
    local_k_fp8: torch.Tensor | None
    local_v_fp8: torch.Tensor | None

    def for_layer(self, index: int, local_idx: int) -> VerifyLayerBatch:
        return VerifyLayerBatch(
            kv_raw=self.kv_raw,
            conv_slot=2 * index,
            local_k_fp8=self.local_k_fp8,
            local_v_fp8=self.local_v_fp8,
            local_idx=local_idx,
            hidden_raw=self.hidden_raw,
        )


def ring_slots(positions, rows, ring, row_pages):
    """Flat cache slots of positions in their requests' rings."""
    slot = positions.clamp_min(0).remainder(ring)
    page = rows * row_pages + slot // PAGE_TOKENS
    return torch.where(positions >= 0, page * PAGE_TOKENS + slot % PAGE_TOKENS, -1)


def rotated_ring(metadata, ring, window, row_pages):
    """Page tables and lengths that list each decoding request's window in position order.

    Returns int32 `[requests, ring pages]` pages, starting with the page that holds
    position `max(p - window + 1, 0)` of the request's current position `p`, and
    each request's key count from that page's first position through `p`.
    """
    m = metadata
    count = ring // PAGE_TOKENS
    current = (m.starts + m.lengths - 1).clamp_min(0)
    first = (current - window + 1).clamp_min(0) // PAGE_TOKENS
    columns = torch.arange(count, device=current.device)
    pages = m.state_rows[:, None] * row_pages + (first[:, None] + columns).remainder(count)
    lengths = torch.where(m.lengths > 0, current + 1 - first * PAGE_TOKENS, 0)
    return pages.int(), lengths.int()


def rotated_verify_ring(metadata, ring, window, row_pages):
    """Page tables and lengths for local speculative verification with private tail pages.

    Committed pages before `starts // PAGE_TOKENS` are read directly from the rotated ring;
    the page containing `starts` and any following candidate page come from private tail pages.
    """
    m = metadata
    count = ring // PAGE_TOKENS
    first = (m.starts - window + 1).clamp_min(0) // PAGE_TOKENS
    columns = torch.arange(count + 1, device=m.starts.device)
    pages = m.state_rows[:, None] * row_pages + (first[:, None] + columns).remainder(count)
    lengths = torch.where(m.lengths > 0, m.starts + m.lengths - first * PAGE_TOKENS, 0)
    return pages.int(), lengths.int()


class PreparedRingWindow:
    """Prepared Triton staging and accepted-prefix retention for local sliding-window K/V rings."""

    @staticmethod
    def staged_page_count(window, max_query_tokens):
        return -(-(window - 1 + max_query_tokens) // PAGE_TOKENS)

    def __init__(self, key_rings, value_rings, key, value, metadata, *, ring, window, tokens,
                 counts, mode="prefill", staged_key=None, staged_value=None, staged_lengths=None,
                 capacity=None, right_aligned=False):
        if mode not in ("prefill", "verify"):
            raise ValueError(f"unsupported ring window mode: {mode}")
        self.key_rings, self.value_rings = key_rings, value_rings
        self.ring, self.window = ring, window
        self.kv_heads, self.dim = key.shape[1], key.shape[2]
        self._requests = metadata.lengths.numel()
        self._tokens = tokens
        if key.shape != (tokens, self.kv_heads, self.dim) or value.shape != (tokens, self.kv_heads, self.dim):
            raise ValueError("ring window key and value examples must match (tokens, kv_heads, dim)")
        if counts.numel() != self._requests:
            raise ValueError("ring window retain counts must match the prepared request capacity")
        row_elems = self.kv_heads * self.dim
        block_e = triton.next_power_of_2(row_elems)
        row_stride = key_rings.stride(0)
        if value_rings.stride(0) != row_stride or key_rings.stride(1) != 1 or value_rings.stride(1) != 1:
            raise ValueError("ring staging requires matching row strides and contiguous ring elements")
        retain_w = min(metadata.max_query_tokens, ring)
        self._retain_opts = dict(
            RING_LEN=ring, RING_ROW_STRIDE=row_stride, ROW_ELEMS=row_elems, MAX_TOKENS=tokens,
            BLOCK_E=block_e, num_warps=4,
        )
        self._retain_grid = (self._requests, retain_w, 1)
        self._retain_compiled = prepare_triton(
            _retain_kv_kernel,
            (key_rings.view(KV_DTYPE), value_rings.view(KV_DTYPE), key, value,
             metadata.state_rows, metadata.starts, counts, metadata.query_start_loc),
            self._retain_grid, **self._retain_opts,
        ).compiled
        self.staged_pages = 0
        self._stage_prepared = False
        self._stage_compiled = self._stage_opts = self._stage_grid = self._stage_shape = None
        if mode == "prefill":
            if staged_key is None or staged_value is None or staged_lengths is None:
                raise ValueError("prefill ring staging requires example staged_key, staged_value, and staged_lengths")
            if capacity is None:
                self.staged_pages = self.staged_page_count(window, metadata.max_query_tokens)
                cap = self.staged_pages * PAGE_TOKENS
                self._stage_shape = (self._requests * self.staged_pages, PAGE_TOKENS, self.kv_heads, self.dim)
            else:
                if (capacity <= 0
                        or staged_key.shape != (self._requests, capacity, self.kv_heads, self.dim)
                        or staged_value.shape != staged_key.shape):
                    raise ValueError(
                        "custom-capacity ring staging requires staged_key and staged_value matching "
                        "(requests, capacity, kv_heads, dim)"
                    )
                cap = capacity
                self._stage_shape = tuple(staged_key.shape)
            self._stage_opts = dict(
                RING_LEN=ring, RING_ROW_STRIDE=row_stride, WINDOW=window, CAPACITY=cap,
                ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=block_e,
                RIGHT_ALIGNED=right_aligned, num_warps=4,
            )
            self._stage_grid = (self._requests, cap, 1)
            self._stage_compiled = prepare_triton(
                _stage_kv_kernel,
                (key_rings.view(KV_DTYPE), value_rings.view(KV_DTYPE), key, value,
                 metadata.state_rows, metadata.starts, metadata.lengths, metadata.query_start_loc,
                 staged_key, staged_value, staged_lengths),
                self._stage_grid, **self._stage_opts,
            ).compiled
            self._stage_prepared = True

    def _validate_inputs(self, key, value, m):
        if m.lengths.numel() != self._requests:
            raise ValueError("ring window metadata request count differs from the prepared grid")
        expected = (self._tokens, self.kv_heads, self.dim)
        if key.shape != expected or value.shape != expected:
            raise ValueError("ring window key and value shapes differ from the prepared capacity")

    def stage(self, key, value, m):
        if not self._stage_prepared:
            raise RuntimeError("ring staging is only prepared in prefill mode")
        self._validate_inputs(key, value, m)
        staged_key = torch.empty(self._stage_shape, dtype=KV_DTYPE, device=key.device)
        staged_value = torch.empty(self._stage_shape, dtype=KV_DTYPE, device=key.device)
        lengths = torch.empty((self._requests,), dtype=torch.int32, device=key.device)
        launch_triton(
            _stage_kv_kernel, self._stage_compiled,
            (self.key_rings.view(KV_DTYPE), self.value_rings.view(KV_DTYPE), key, value,
             m.state_rows, m.starts, m.lengths, m.query_start_loc, staged_key, staged_value, lengths),
            self._stage_grid, **self._stage_opts,
        )
        return staged_key, staged_value, lengths

    def retain(self, key, value, counts, m):
        self._validate_inputs(key, value, m)
        if counts.numel() != self._requests:
            raise ValueError("ring window retain counts differ from the prepared request capacity")
        launch_triton(
            _retain_kv_kernel, self._retain_compiled,
            (self.key_rings.view(KV_DTYPE), self.value_rings.view(KV_DTYPE), key, value,
             m.state_rows, m.starts, counts, m.query_start_loc),
            self._retain_grid, **self._retain_opts,
        )


class PreparedAttention(torch.nn.Module):
    """A rank's attention for prefill, decode or speculative verification."""

    use_sm120_decode = False
    use_sm120_prefill = False

    def __init__(self, layer, weights: AttentionWeights, text, cache: LayerCache, metadata, *, mode, tokens,
                 session, workspace, name, examples=None, tuning_page_count=None, output_dtype=torch.float32):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Inkling attention mode: {mode}")
        self.layer, self.mode, self.text, self.cache = layer, mode, text, cache
        self.local = text.local(layer)
        self.heads, self.kv_heads, self.dim = weights.query_clip_scale.shape[0], cache.key.shape[2], text.head_dim
        self.window, self.ring = text.window, text.window + PAGE_TOKENS
        self.columns = Columns.of(self.local, self.heads, self.kv_heads, self.dim, text.convolution_width,
                                  separate_inputs=len(weights.projections) == 3)
        self.weights = weights
        self.key_convolution = PreparedCausalConvolution(weights.key_convolution, cache.key_history,
            dynamic_heads=0 if self.local else self.kv_heads)
        self.value_convolution = PreparedCausalConvolution(weights.value_convolution, cache.value_history,
            dynamic_heads=0 if self.local else self.kv_heads)
        device = weights.query_clip_scale.device
        examples = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            from ignition.preparation.examples import declaration_tensor
            return declaration_tensor(examples, role, shape, dtype, device)

        source = example("inkling.attention.source", (tokens, text.hidden))
        self.projections = tuple(
            prepare_projection(
                source, weight, example(f"inkling.attention.projection{index}", (tokens, width)),
                session=session, name=f"{name}.projection{index}", workspace=workspace,
                activation_mode="a16" if not isinstance(weight, torch.Tensor) else "auto",
            ).functional(session=session)
            for index, (weight, width) in enumerate(zip(weights.projections, self.columns.widths(), strict=True))
        )
        attended = example("inkling.attention.attended", (tokens, self.heads * self.dim))
        partial_dtype = output_dtype if isinstance(weights.output, torch.Tensor) else torch.bfloat16
        self.output_projection = prepare_projection(
            attended, weights.output,
            example("inkling.attention.partial", (tokens, text.hidden), partial_dtype),
            session=session, name=f"{name}.output", workspace=workspace,
            activation_mode="a16" if not isinstance(weights.output, torch.Tensor) else "auto",
        ).functional(session=session)
        query = example("inkling.attention.query", (tokens, self.heads, self.dim))
        output = example("inkling.attention.output", (tokens, self.heads, self.dim))
        sink = example("inkling.attention.sink", (tokens, self.heads), torch.float32)
        key = example("inkling.attention.key", (tokens, self.kv_heads, self.dim))
        value = example("inkling.attention.value", (tokens, self.kv_heads, self.dim))
        gain_key = ("inkling.attention.value_norm_gain", self.dim, device)
        gain = examples.get(gain_key)
        if gain is None:
            gain = examples[gain_key] = persistent_empty((self.dim,), torch.bfloat16, device).fill_(1)
        self.value_norm = PreparedRMSNorm(value.view(-1, self.dim), gain,
            example("inkling.attention.normalized_value", (tokens * self.kv_heads, self.dim)),
            eps=text.eps, session=session, name=f"{name}.value_norm").functional()
        projection = example("inkling.attention.projection0", (tokens, self.columns.widths()[0]))
        channels = self.heads * self.dim
        tau_ex = example("inkling.attention.clip_tau", (tokens,), torch.float32)
        rel_out_ex = example("inkling.attention.relative_factor", (tokens, self.heads, RELATIVE_RANK))
        self._prepare_l2_clip(tokens, projection, query, key, rel_out_ex, tau_ex, metadata.positions)
        self.writer = None
        self._ring_window = None
        self._stage_tail_compiled = self._stage_tail_opts = self._stage_tail_grid = None
        self.tail_pages = 0
        tail_arguments = {}
        tail_functional = {}
        scale_arguments = {}
        if self.local and (cache.key_scales is not None or cache.value_scales is not None):
            raise ValueError("Inkling 2 local sliding-window layers require FP8 KV caches")
        self.sm120 = is_sm120(device)
        self.use_sm120_decode = False
        self.use_sm120_prefill = False
        self.relative_projection = None
        if self.sm120 and cache.key_scales is None and cache.value_scales is None:
            requests = metadata.lengths.numel()
            extent = weights.relative_projection.shape[1]
            gate_ex = projection[:, channels:2 * channels].view(tokens, self.heads, self.dim)
            sink_ex = None
            sink_offset = 0
            for col_name, col_width in self.columns.streams[0]:
                if col_name == "sink":
                    sink_ex = projection[:, sink_offset:sink_offset + col_width]
                    break
                sink_offset += col_width
            if mode in ("decode", "verify"):
                decode_max_q = metadata.max_query_tokens
                decode_key_cache = _ring_4d(cache.key_rings, self.ring, self.kv_heads, self.dim) if self.local else cache.key
                decode_val_cache = _ring_4d(cache.value_rings, self.ring, self.kv_heads, self.dim) if self.local else cache.value
                if (
                    1 <= decode_max_q <= 16
                    and tokens >= requests
                    and supports_relative_decode(
                        query=query,
                        key_cache=decode_key_cache,
                        value_cache=decode_val_cache,
                        is_window=self.local,
                        commit_ring=(self.local and mode == "decode"),
                        window=self.window,
                        rel_extent=extent,
                        max_q_per_req=decode_max_q,
                        new_key=key,
                        new_value=value,
                        gate=gate_ex,
                        sink=sink_ex,
                        gated=output,
                    )
                ):
                    rel_ex = example("inkling.attention.relative_bias", (tokens, self.heads, extent))
                    rel_src = example("inkling.attention.relative_source", (tokens * self.heads, RELATIVE_RANK))
                    self.relative_projection = UnquantizedProjection(
                        rel_src, weights.relative_rows, rel_ex.view(tokens * self.heads, extent),
                        session=session, name=f"{name}.relative",
                    ).functional(session=session)
                    self.use_sm120_decode = True
                    self.gate = None
                    if self.local and mode == "verify":
                        counts_ex = example("inkling.attention.retain_counts", (requests,), torch.int32)
                        self._ring_window = PreparedRingWindow(
                            cache.key_rings, cache.value_rings, key, value, metadata,
                            ring=self.ring, window=self.window, tokens=tokens, mode="verify",
                            counts=counts_ex,
                        )
                    self.attention = PreparedRelativeDecodeAttention(
                        query=query,
                        new_key=key,
                        new_value=value,
                        key_cache=decode_key_cache,
                        value_cache=decode_val_cache,
                        metadata=metadata,
                        relative_logits=rel_ex,
                        gate=gate_ex,
                        sink=sink_ex,
                        gated=output,
                        is_window=self.local,
                        commit_ring=(self.local and mode == "decode"),
                        window=self.window,
                        softmax_scale=self.dim ** -0.5,
                        max_q_per_req=decode_max_q,
                        session=session,
                        workspace=workspace,
                        name=f"{name}.attention",
                        examples=examples,
                    ).functional(session=session)
                    return
            elif mode == "prefill" and tokens * self.heads * extent * 2 <= _SM120_MAX_PREFILL_BIAS_BYTES:
                staged_cap = (
                    -(-(self.window + max(metadata.max_query_tokens, tokens)) // PREFILL_BLOCK_ALIGN)
                    * PREFILL_BLOCK_ALIGN
                    if self.local
                    else 0
                )
                prefill_window = self.window if self.local else -1
                if supports_relative_prefill(
                    query=query,
                    key_cache=None if self.local else cache.key,
                    value_cache=None if self.local else cache.value,
                    gate=gate_ex,
                    sink=sink_ex,
                    gated=output,
                    window=prefill_window,
                    rel_extent=extent,
                    num_kv_heads=self.kv_heads if self.local else None,
                    staged_cap=staged_cap if self.local else None,
                ):
                    rel_ex = example("inkling.attention.relative_bias", (tokens, self.heads, extent))
                    if self.local:
                        prefill_key_cache = example(
                            "inkling.attention.sm120_staged_key",
                            (requests, staged_cap, self.kv_heads, self.dim),
                            KV_DTYPE,
                        )
                        prefill_val_cache = example(
                            "inkling.attention.sm120_staged_value",
                            (requests, staged_cap, self.kv_heads, self.dim),
                            KV_DTYPE,
                        )
                    else:
                        prefill_key_cache, prefill_val_cache = cache.key, cache.value
                    self.use_sm120_prefill = True
                    self.gate = None
                    rel_src = example("inkling.attention.relative_source", (tokens * self.heads, RELATIVE_RANK))
                    self.relative_projection = UnquantizedProjection(
                        rel_src, weights.relative_rows, rel_ex.view(tokens * self.heads, extent),
                        session=session, name=f"{name}.relative",
                    ).functional(session=session)
                    lengths = example("inkling.attention.lengths", (requests,), torch.int32)
                    if self.local:
                        counts_ex = example("inkling.attention.retain_counts", (requests,), torch.int32)
                        self._ring_window = PreparedRingWindow(
                            cache.key_rings, cache.value_rings, key, value, metadata,
                            ring=self.ring, window=self.window, tokens=tokens, mode="prefill",
                            counts=counts_ex, staged_key=prefill_key_cache, staged_value=prefill_val_cache,
                            staged_lengths=lengths, capacity=staged_cap, right_aligned=True,
                        )
                    else:
                        slots = example("inkling.attention.slots", (tokens,), torch.int64)
                        self.writer = PreparedPagedKVWriter(
                            key, value, cache.key, cache.value, slots,
                            session=session, name=f"{name}.cache_write",
                        ).functional()
                    self.attention = PreparedRelativePrefillAttention(
                        query=query,
                        key_cache=prefill_key_cache,
                        value_cache=prefill_val_cache,
                        lengths=lengths,
                        relative_logits=rel_ex,
                        gate=gate_ex,
                        sink=sink_ex,
                        gated=output,
                        window=prefill_window,
                        softmax_scale=self.dim ** -0.5,
                        session=session,
                        workspace=workspace,
                        name=f"{name}.attention",
                        examples=examples,
                    ).functional(
                        session=session,
                        k_cache=None if self.local else cache.key,
                        v_cache=None if self.local else cache.value,
                    )
                    return
        self.gate = PreparedHeadGate(attended.view(tokens, channels, 1), projection[:, channels:2 * channels],
            session=session, name=f"{name}.gate").functional(session=session)
        slots = example("inkling.attention.slots", (tokens,), torch.int64)
        requests = metadata.lengths.numel()
        if self.local and mode in ("prefill", "verify"):
            counts_ex = example("inkling.attention.retain_counts", (requests,), torch.int32)
            if mode == "prefill":
                self.staged_pages = PreparedRingWindow.staged_page_count(self.window, metadata.max_query_tokens)
                count = requests * self.staged_pages
                cache_key = example("inkling.attention.staged_key", (count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
                cache_value = example("inkling.attention.staged_value", (count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
                pages = torch.arange(count, dtype=torch.int32, device=device).view(requests, self.staged_pages)
                self.staged_table = pages
                out_len = example("inkling.attention.staged_lengths", (requests,), torch.int32)
                self._ring_window = PreparedRingWindow(
                    cache.key_rings, cache.value_rings, key, value, metadata,
                    ring=self.ring, window=self.window, tokens=tokens, mode=mode,
                    counts=counts_ex, staged_key=cache_key, staged_value=cache_value, staged_lengths=out_len,
                )
            else:
                self._ring_window = PreparedRingWindow(
                    cache.key_rings, cache.value_rings, key, value, metadata,
                    ring=self.ring, window=self.window, tokens=tokens, mode=mode,
                    counts=counts_ex,
                )
                row_elems = self.kv_heads * self.dim
                block_e = triton.next_power_of_2(row_elems)
                row_stride = cache.key_rings.stride(0)
                cache_key, cache_value = cache.key, cache.value
                pages = example("inkling.attention.verify_ring_table", (requests, self.ring // PAGE_TOKENS + 1), torch.int32)
                self.tail_pages = -(-(PAGE_TOKENS - 1 + metadata.max_query_tokens) // PAGE_TOKENS)
                tail_count = requests * self.tail_pages
                tail_cap = self.tail_pages * PAGE_TOKENS
                tail_key = example("inkling.attention.tail_key", (tail_count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
                tail_value = example("inkling.attention.tail_value", (tail_count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
                tail_arguments = dict(tail_key=tail_key, tail_value=tail_value)
                tail_functional = dict(tail_key=None, tail_value=None)
                self._stage_tail_opts = dict(
                    RING_LEN=self.ring, RING_ROW_STRIDE=row_stride, PAGE_LEN=PAGE_TOKENS, CAPACITY=tail_cap,
                    ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=block_e, num_warps=4,
                )
                self._stage_tail_grid = (requests, tail_cap, 1)
                self._stage_tail_compiled = prepare_triton(
                    _stage_tail_kv_kernel,
                    (cache.key_rings.view(KV_DTYPE), cache.value_rings.view(KV_DTYPE), key, value,
                     metadata.state_rows, metadata.starts, metadata.lengths, metadata.query_start_loc,
                     tail_key, tail_value),
                    self._stage_tail_grid, **self._stage_tail_opts,
                ).compiled
        else:
            cache_key, cache_value = cache.key, cache.value
            pages = (example("inkling.attention.ring_table", (requests, self.ring // PAGE_TOKENS), torch.int32)
                     if self.local else metadata.page_table)
            if cache.key_scales is not None or cache.value_scales is not None:
                scale_arguments = dict(k_scales=cache.key_scales, v_scales=cache.value_scales)
            self.writer = PreparedPagedKVWriter(key, value, cache_key, cache_value, slots,
                session=session, name=f"{name}.cache_write", **scale_arguments).functional()
        lengths = example("inkling.attention.lengths", (requests,), torch.int32)
        if mode == "prefill":
            bias_arguments = dict(relative_bias_factors=example("inkling.attention.relative_factor",
                (tokens, self.heads, RELATIVE_RANK)), relative_bias_projection=weights.relative_rows)
        else:
            bias_arguments = dict(relative_bias=example("inkling.attention.relative_bias",
                (tokens, self.heads, weights.relative_projection.shape[1])))
        self.attention = PreparedPagedAttention(query, cache_key, cache_value, pages, lengths,
            metadata.query_start_loc, output, sink=sink, mode="extend" if mode == "prefill" else mode,
            width=metadata.max_query_tokens, window=self.window - 1 if self.local else -1,
            tuning_page_count=min(tuning_page_count or cache_key.shape[0], cache_key.shape[0]),
            session=session, workspace=workspace, name=f"{name}.attention", **bias_arguments, **tail_arguments,
            **scale_arguments)
        self.attention = self.attention.functional(session=session,
            k_cache=None if self.local and mode == "prefill" else cache.key,
            v_cache=None if self.local and mode == "prefill" else cache.value,
            cache_seqlens=None, page_table=None, cu_seqlens_q=None, sink=None,
            **({"relative_bias_factors": None, "relative_bias_projection": None} if mode == "prefill"
               else {"relative_bias": None}),
            **tail_functional)

    def project(self, streams, metadata, *, verify_batch=None):
        """Fused projections, convolved and clipped K/V and queries, sinks and gates of `streams`."""
        t, m = self.text, metadata
        inputs = streams if len(streams) == len(self.projections) else streams * len(self.projections)
        parts = self.columns.split([projection(source) for projection, source in zip(self.projections, inputs,
                                                                                    strict=True)])
        tokens = m.positions.shape[0]
        heads, kv_heads, dim = self.heads, self.kv_heads, self.dim
        key_raw, value_raw = parts["key"], parts["value"]
        dynamic_shape = (tokens, kv_heads, t.convolution_width)
        k_dyn = None if self.local else parts["key_lags"].reshape(dynamic_shape)
        v_dyn = None if self.local else parts["value_lags"].reshape(dynamic_shape)
        if verify_batch is not None:
            if self.mode != "verify":
                raise ValueError(f"verify_batch is only valid when mode == 'verify', got {self.mode!r}")
            key = self.key_convolution.forward_save_raw(
                key_raw, m, verify_batch.kv_raw, verify_batch.conv_slot, dynamic=k_dyn
            )
            value = self.value_convolution.forward_save_raw(
                value_raw, m, verify_batch.kv_raw, verify_batch.conv_slot + 1, dynamic=v_dyn
            )
            key_previous = value_previous = None
        elif self.mode == "decode" and tokens == m.state_rows.numel():
            key = self.key_convolution.forward_and_commit(key_raw, m, dynamic=k_dyn)
            value = self.value_convolution.forward_and_commit(value_raw, m, dynamic=v_dyn)
            key_previous = value_previous = None
        else:
            key, key_previous = self.key_convolution(key_raw, m, dynamic=k_dyn)
            value, value_previous = self.value_convolution(value_raw, m, dynamic=v_dyn)
            if self.mode != "verify":
                self.key_convolution.commit(key_previous, key_raw, m)
                self.value_convolution.commit(value_previous, value_raw, m)
        tau = None if self.local else log_scaling(m.positions, t.log_scaling_floor, t.log_scaling_alpha)
        tau_arg = m.positions if tau is None else tau
        query = self._clip_query(parts["query"], tau_arg, tokens)
        if verify_batch is not None and self.local and verify_batch.local_k_fp8 is not None:
            key, value = _clip_k_norm_v_save_fp8_call(
                key.reshape(tokens, kv_heads, dim), value.reshape(tokens, kv_heads, dim),
                verify_batch.local_k_fp8, verify_batch.local_v_fp8, verify_batch.local_idx,
                float(t.qk_clip), float(t.eps),
            )
        else:
            key = self._clip_key(key, m.positions, tokens)
            value = self.value_norm(value.view(-1, dim)).view(tokens, kv_heads, dim)
        relative = self._clip_relative(parts["relative"], tau_arg, tokens)
        sink = (
            parts["sink"]
            if (self.use_sm120_decode or self.use_sm120_prefill)
            else parts["sink"].to(dtype=torch.float32, memory_format=torch.contiguous_format)
        )
        return dict(query=query, key=key, value=value, relative=relative, sink=sink,
                    gate=parts["gate"].reshape(tokens, heads, dim), key_raw=key_raw, value_raw=value_raw,
                    key_previous=key_previous, value_previous=value_previous)

    def attend(self, streams, metadata, *, verify_batch=None):
        """The gated attention `[tokens, heads * dim]` and its partial output projection."""
        m = metadata
        values = self.project(streams, m, verify_batch=verify_batch)
        if self.mode == "prefill":
            attended = self._prefill(values, m)
        elif self.mode == "verify":
            attended = self._verify(values, m)
        else:
            attended = self._decode(values, m)
        if self.gate is not None:
            attended = self.gate(attended.view(attended.shape[0], -1, 1),
                values["gate"].reshape(attended.shape[0], -1)).flatten(1)
        else:
            attended = attended.flatten(1)
        return attended, self.output_projection(attended), values

    def forward(self, streams, metadata):
        return self.attend(streams, metadata)[1]

    def _prepare_l2_clip(self, tokens, projection, query, key, rel_out, tau_ex, positions):
        channels = self.heads * self.dim
        self._q_clip_opts = dict(
            HEADS=self.heads, DIM=self.dim, BLOCK_D=triton.next_power_of_2(self.dim),
            ROW_STRIDE=projection.stride(0), THRESHOLD=float(self.text.qk_clip), EPS=1e-6,
            HAS_SCALE=True, HAS_TAU=not self.local, num_warps=4,
        )
        self._k_clip_opts = dict(
            HEADS=self.kv_heads, DIM=self.dim, BLOCK_D=triton.next_power_of_2(self.dim),
            ROW_STRIDE=self.kv_heads * self.dim, THRESHOLD=float(self.text.qk_clip), EPS=1e-6,
            HAS_SCALE=False, HAS_TAU=False, num_warps=4,
        )
        self._r_clip_opts = dict(
            HEADS=self.heads, DIM=RELATIVE_RANK, BLOCK_D=triton.next_power_of_2(RELATIVE_RANK),
            ROW_STRIDE=projection.stride(0), THRESHOLD=float(self.text.relative_clip), EPS=1e-6,
            HAS_SCALE=True, HAS_TAU=not self.local, num_warps=1,
        )
        q_tau_ex = positions if self.local else tau_ex
        self._q_clip_compiled = prepare_triton(
            _l2_clip_kernel,
            (projection[:, :channels], self.weights.query_clip_scale, q_tau_ex, query),
            (tokens, self.heads, 1), **self._q_clip_opts,
        ).compiled
        self._k_clip_compiled = prepare_triton(
            _l2_clip_kernel,
            (key.view(tokens, -1), self.weights.query_clip_scale, positions, key),
            (tokens, self.kv_heads, 1), **self._k_clip_opts,
        ).compiled
        self._r_clip_compiled = prepare_triton(
            _l2_clip_kernel,
            (projection[:, :self.heads * RELATIVE_RANK], self.weights.relative_clip_scale, q_tau_ex, rel_out),
            (tokens, self.heads, 1), **self._r_clip_opts,
        ).compiled

    def _clip_query(self, src, tau_arg, tokens):
        query = torch.empty((tokens, self.heads, self.dim), dtype=torch.bfloat16, device=src.device)
        launch_triton(
            _l2_clip_kernel, self._q_clip_compiled,
            (src, self.weights.query_clip_scale, tau_arg, query),
            (tokens, self.heads, 1), **self._q_clip_opts,
        )
        return query

    def _clip_key(self, src, positions, tokens):
        key_clipped = torch.empty((tokens, self.kv_heads, self.dim), dtype=torch.bfloat16, device=src.device)
        launch_triton(
            _l2_clip_kernel, self._k_clip_compiled,
            (src, self.weights.query_clip_scale, positions, key_clipped),
            (tokens, self.kv_heads, 1), **self._k_clip_opts,
        )
        return key_clipped

    def _clip_relative(self, src, tau_arg, tokens):
        relative = torch.empty((tokens, self.heads, RELATIVE_RANK), dtype=torch.bfloat16, device=src.device)
        launch_triton(
            _l2_clip_kernel, self._r_clip_compiled,
            (src, self.weights.relative_clip_scale, tau_arg, relative),
            (tokens, self.heads, 1), **self._r_clip_opts,
        )
        return relative

    def _stage_kv(self, key, value, m):
        return self._ring_window.stage(key, value, m)

    def _retain_kv(self, key, value, counts, m):
        self._ring_window.retain(key, value, counts, m)

    def _relative_bias(self, relative):
        tokens = relative.shape[0]
        if self.relative_projection is not None:
            return self.relative_projection(relative.flatten(0, 1)).view(tokens, self.heads, -1)
        return (relative.reshape(tokens * self.heads, RELATIVE_RANK) @ self.weights.relative_projection).view(
            tokens, self.heads, -1
        )

    def _prefill(self, v, m):
        key, value = v["key"], v["value"]
        if self.use_sm120_prefill:
            bias = self._relative_bias(v["relative"])
            if self.local:
                staged_key, staged_value, staged = self._stage_kv(key, value, m)
                self._retain_kv(key, value, m.lengths, m)
                return self.attention(
                    v["query"], key_cache=staged_key, value_cache=staged_value,
                    lengths=staged, cu_seqlens_q=m.query_start_loc,
                    relative_logits=bias, gate=v["gate"], sink=v["sink"],
                )
            self.writer(key, value, _page_slots(m))
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            return self.attention(
                v["query"], page_table=m.page_table, lengths=lengths,
                cu_seqlens_q=m.query_start_loc, relative_logits=bias,
                gate=v["gate"], sink=v["sink"],
            )
        if self.local:
            staged_key, staged_value, staged = self._stage_kv(key, value, m)
            self._retain_kv(key, value, m.lengths, m)
            return self.attention(v["query"], sink=v["sink"], relative_bias_factors=v["relative"],
                                  relative_bias_projection=self.weights.relative_rows,
                                  k_cache=staged_key, v_cache=staged_value, cache_seqlens=staged,
                                  page_table=self.staged_table, cu_seqlens_q=m.query_start_loc)
        self.writer(key, value, _page_slots(m))
        lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
        return self.attention(v["query"], sink=v["sink"], relative_bias_factors=v["relative"],
                                  relative_bias_projection=self.weights.relative_rows,
                              cache_seqlens=lengths, page_table=m.page_table, cu_seqlens_q=m.query_start_loc)

    def _decode(self, v, m):
        if self.use_sm120_decode:
            bias = self._relative_bias(v["relative"])
            return self.attention(
                v["query"], new_key=v["key"], new_value=v["value"],
                page_table=None if self.local else m.page_table,
                state_rows=m.state_rows if self.local else None,
                starts=m.starts, cu_seqlens_q=m.query_start_loc,
                relative_logits=bias, gate=v["gate"], sink=v["sink"],
            )
        if self.local:
            slots = ring_slots(m.positions, m.state_rows[m.requests], self.ring, self.cache.ring_row_pages)
            pages, lengths = rotated_ring(m, self.ring, self.window, self.cache.ring_row_pages)
        else:
            slots = _page_slots(m)
            pages = m.page_table
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
        self.writer(v["key"], v["value"], slots)
        bias = self._relative_bias(v["relative"])
        attended = self.attention(v["query"], sink=v["sink"], relative_bias=bias,
                                  cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc)
        return attended

    def _stage_tail_kv(self, key, value, m):
        requests = m.lengths.numel()
        count = requests * self.tail_pages
        tail_key = torch.empty((count, PAGE_TOKENS, self.kv_heads, self.dim), dtype=KV_DTYPE, device=key.device)
        tail_value = torch.empty((count, PAGE_TOKENS, self.kv_heads, self.dim), dtype=KV_DTYPE, device=key.device)
        launch_triton(
            _stage_tail_kv_kernel, self._stage_tail_compiled,
            (self.cache.key_rings.view(KV_DTYPE), self.cache.value_rings.view(KV_DTYPE), key, value,
             m.state_rows, m.starts, m.lengths, m.query_start_loc, tail_key, tail_value),
            self._stage_tail_grid, **self._stage_tail_opts,
        )
        return tail_key, tail_value

    def _verify(self, v, m):
        if self.use_sm120_decode:
            bias = self._relative_bias(v["relative"])
            return self.attention(
                v["query"], new_key=v["key"], new_value=v["value"],
                page_table=None if self.local else m.page_table,
                state_rows=m.state_rows if self.local else None,
                starts=m.starts, cu_seqlens_q=m.query_start_loc,
                relative_logits=bias, gate=v["gate"], sink=v["sink"],
            )
        if self.local:
            tail_key, tail_value = self._stage_tail_kv(v["key"], v["value"], m)
            pages, lengths = rotated_verify_ring(m, self.ring, self.window, self.cache.ring_row_pages)
            kwargs = dict(tail_key=tail_key, tail_value=tail_value)
        else:
            self.writer(v["key"], v["value"], _page_slots(m))
            lengths, pages = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int(), m.page_table
            kwargs = {}
        bias = self._relative_bias(v["relative"])
        return self.attention(v["query"], sink=v["sink"], relative_bias=bias,
            cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc, **kwargs)

    def commit(self, values, counts, metadata):
        self.key_convolution.commit(values["key_previous"], values["key_raw"], metadata, counts=counts)
        self.value_convolution.commit(values["value_previous"], values["value_raw"], metadata, counts=counts)
        if self.local:
            self._retain_kv(values["key"], values["value"], counts.int(), metadata)


@triton.jit
def _to_fp8_e4m3(x):
    return tl.minimum(tl.maximum(x.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)


@triton.jit
def _l2_clip_kernel(
    Src, Scale, Tau, Dst,
    HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    ROW_STRIDE: tl.constexpr, THRESHOLD: tl.constexpr, EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr,
):
    """Fused strided L2-clip matching `arithmetic.l2_clip` without intermediate contiguous copies."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    src_off = t * ROW_STRIDE + h * DIM + cols
    x = tl.load(Src + src_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(Scale + h * DIM + cols, mask=mask, other=0.0).to(tl.float32)
        x = x * s
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    factor = tl.minimum(THRESHOLD / (norm + EPS), 1.0)
    y = (x * factor).to(tl.bfloat16)
    if HAS_TAU:
        tau = tl.load(Tau + t).to(tl.float32)
        y = (y.to(tl.float32) * tau).to(tl.bfloat16)
    dst_off = (t * HEADS + h) * DIM + cols
    tl.store(Dst + dst_off, y, mask=mask)


@triton.jit
def _stage_kv_kernel(
    KeyRings, ValRings, KeyVals, ValVals,
    StateRows, Starts, Lengths, QueryStartLoc,
    OutKey, OutVal, OutLengths,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, WINDOW: tl.constexpr, CAPACITY: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    RIGHT_ALIGNED: tl.constexpr = False,
):
    """Fused K/V sliding-window staging: copies raw FP8 ring bytes directly without BF16 round-trip."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    if RIGHT_ALIGNED:
        if j == 0:
            hist = tl.minimum(start, WINDOW)
            out_len = tl.where(length > 0, hist + length, 0).to(tl.int32)
            tl.store(OutLengths + b, out_len)
        pos = start - WINDOW + j
    else:
        first = tl.maximum(start - WINDOW + 1, 0)
        if j == 0:
            out_len = tl.where(length > 0, start - first + length, 0).to(tl.int32)
            tl.store(OutLengths + b, out_len)
        pos = first + j

    out_offset = (b * CAPACITY + j) * ROW_ELEMS
    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS

    out_of_range = (length <= 0) | (pos >= start + length)
    if RIGHT_ALIGNED:
        out_of_range = out_of_range | (pos < 0)

    if out_of_range:
        z = tl.zeros((BLOCK_E,), dtype=tl.float8e4nv)
        tl.store(OutKey + out_offset + cols, z, mask=mask)
        tl.store(OutVal + out_offset + cols, z, mask=mask)
    elif pos < start:
        srow = tl.load(StateRows + b).to(tl.int64)
        slot = pos % RING_LEN
        ring_offset = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
        k = tl.load(KeyRings + ring_offset + cols, mask=mask)
        v = tl.load(ValRings + ring_offset + cols, mask=mask)
        tl.store(OutKey + out_offset + cols, k, mask=mask)
        tl.store(OutVal + out_offset + cols, v, mask=mask)
    else:
        qstart = tl.load(QueryStartLoc + b).to(tl.int64)
        idx = tl.minimum(tl.maximum(qstart + pos - start, 0), MAX_TOKENS - 1)
        val_offset = idx * ROW_ELEMS
        k_fp8 = _to_fp8_e4m3(tl.load(KeyVals + val_offset + cols, mask=mask, other=0.0))
        v_fp8 = _to_fp8_e4m3(tl.load(ValVals + val_offset + cols, mask=mask, other=0.0))
        tl.store(OutKey + out_offset + cols, k_fp8, mask=mask)
        tl.store(OutVal + out_offset + cols, v_fp8, mask=mask)


@triton.jit
def _stage_tail_kv_kernel(
    KeyRings, ValRings, KeyVals, ValVals,
    StateRows, Starts, Lengths, QueryStartLoc,
    OutKey, OutVal,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, PAGE_LEN: tl.constexpr, CAPACITY: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Stage only the committed partial page and candidate K/V into private verify tail pages."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    prefix = start % PAGE_LEN
    out_offset = (b * CAPACITY + j) * ROW_ELEMS
    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS

    if length <= 0 or j >= prefix + length:
        z = tl.zeros((BLOCK_E,), dtype=tl.float8e4nv)
        tl.store(OutKey + out_offset + cols, z, mask=mask)
        tl.store(OutVal + out_offset + cols, z, mask=mask)
    elif j < prefix:
        srow = tl.load(StateRows + b).to(tl.int64)
        pos = start - prefix + j
        slot = pos % RING_LEN
        ring_offset = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
        k = tl.load(KeyRings + ring_offset + cols, mask=mask)
        v = tl.load(ValRings + ring_offset + cols, mask=mask)
        tl.store(OutKey + out_offset + cols, k, mask=mask)
        tl.store(OutVal + out_offset + cols, v, mask=mask)
    else:
        qstart = tl.load(QueryStartLoc + b).to(tl.int64)
        idx = tl.minimum(tl.maximum(qstart + j - prefix, 0), MAX_TOKENS - 1)
        val_offset = idx * ROW_ELEMS
        k_fp8 = _to_fp8_e4m3(tl.load(KeyVals + val_offset + cols, mask=mask, other=0.0))
        v_fp8 = _to_fp8_e4m3(tl.load(ValVals + val_offset + cols, mask=mask, other=0.0))
        tl.store(OutKey + out_offset + cols, k_fp8, mask=mask)
        tl.store(OutVal + out_offset + cols, v_fp8, mask=mask)


@triton.jit
def _retain_kv_kernel(
    KeyRings, ValRings, KeyVals, ValVals,
    StateRows, Starts, Counts, QueryStartLoc,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fused K/V sliding-window ring commit: writes only the newly accepted tail tokens in place."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    count = tl.load(Counts + b).to(tl.int64)
    offset = tl.maximum(count - RING_LEN, 0)
    k_idx = offset + j
    if k_idx >= count:
        return
    start = tl.load(Starts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    pos = start + k_idx
    slot = pos % RING_LEN
    tok_idx = tl.minimum(tl.maximum(qstart + k_idx, 0), MAX_TOKENS - 1)

    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS
    k_fp8 = _to_fp8_e4m3(tl.load(KeyVals + tok_idx * ROW_ELEMS + cols, mask=mask, other=0.0))
    v_fp8 = _to_fp8_e4m3(tl.load(ValVals + tok_idx * ROW_ELEMS + cols, mask=mask, other=0.0))
    ring_offset = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
    tl.store(KeyRings + ring_offset + cols, k_fp8, mask=mask)
    tl.store(ValRings + ring_offset + cols, v_fp8, mask=mask)


def _page_slots(m):
    page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
    return torch.where((m.positions >= 0) & (page >= 0), page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)


@triton.jit
def _clip_k_norm_v_save_fp8(
    KIn, VIn, KOut, VOut, KSlab, VSlab, local_idx,
    TOTAL_ROWS: tl.constexpr, DIM: tl.constexpr, CLIP_THRESH: tl.constexpr, EPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused K L2-clip, unit-gain V RMSNorm, and FP8 ring staging into KSlab/VSlab[local_idx]."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    off = row * DIM + cols
    slab_off = tl.cast(local_idx, tl.int64) * (TOTAL_ROWS * DIM) + off

    k = tl.load(KIn + off, mask=mask, other=0.0).to(tl.float32)
    k_norm = tl.sqrt(tl.sum(k * k, axis=0))
    k_scale = tl.minimum(CLIP_THRESH / (k_norm + 1e-6), 1.0)
    k_bf = (k * k_scale).to(tl.bfloat16)
    tl.store(KOut + off, k_bf, mask=mask)
    tl.store(KSlab + slab_off, _to_fp8_e4m3(k_bf), mask=mask)

    v = tl.load(VIn + off, mask=mask, other=0.0).to(tl.float32)
    v_inv = tl.rsqrt(tl.sum(v * v, axis=0) / DIM + EPS)
    v_bf = (v * v_inv).to(tl.bfloat16)
    tl.store(VOut + off, v_bf, mask=mask)
    tl.store(VSlab + slab_off, _to_fp8_e4m3(v_bf), mask=mask)


def _clip_k_norm_v_save_fp8_call(k_in, v_in, k_slab, v_slab, local_idx, clip_thresh, eps):
    k_in = k_in.contiguous()
    v_in = v_in.contiguous()
    if k_in.ndim != 3 or k_in.shape != v_in.shape or k_in.dtype != torch.bfloat16 or v_in.dtype != torch.bfloat16:
        raise ValueError("fused K-clip/V-norm requires matching 3D BF16 key and value tensors")
    tokens, kv_heads, dim = k_in.shape
    row_elems = kv_heads * dim
    if (k_slab.ndim != 3 or v_slab.shape != k_slab.shape or k_slab.shape[1:] != (tokens, row_elems)
            or k_slab.dtype != KV_DTYPE or v_slab.dtype != KV_DTYPE
            or k_slab.device != k_in.device or v_slab.device != k_in.device
            or not k_slab.is_contiguous() or not v_slab.is_contiguous()):
        raise ValueError("local FP8 slabs must be contiguous KV_DTYPE [n_local, tokens, kv_heads * dim]")
    if not isinstance(local_idx, int) or isinstance(local_idx, bool) or not (0 <= local_idx < k_slab.shape[0]):
        raise ValueError(f"local_idx must be an int in [0, {k_slab.shape[0]}), got {local_idx!r}")
    total_rows = tokens * kv_heads
    k_out = torch.empty_like(k_in)
    v_out = torch.empty_like(v_in)
    block_d = triton.next_power_of_2(dim)
    warps = 2 if block_d <= 128 else 4
    torch.library.wrap_triton(_clip_k_norm_v_save_fp8)[(total_rows,)](
        k_in, v_in, k_out, v_out, k_slab, v_slab, local_idx,
        total_rows, dim, clip_thresh, eps, block_d, num_warps=warps, enable_fp_fusion=False,
    )
    return k_out, v_out


@triton.jit
def _batched_retain_kv_fp8_kernel(
    KeySlabFP8, ValSlabFP8, BackingFP8, KeyOffsets, ValOffsets,
    StateRows, Starts, Counts, QueryStartLoc,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Batched commit of all local sliding-window FP8 K/V rings in one launch."""
    layer = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(2).to(tl.int64)
    count = tl.load(Counts + b).to(tl.int64)
    offset = tl.maximum(count - RING_LEN, 0)
    k_idx = offset + j
    if k_idx >= count:
        return
    srow = tl.load(StateRows + b).to(tl.int64)
    if srow < 0:
        return
    start = tl.load(Starts + b).to(tl.int64)
    pos = start + k_idx
    if pos < 0:
        return
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    slot = pos % RING_LEN
    tok_idx = tl.minimum(tl.maximum(qstart + k_idx, 0), MAX_TOKENS - 1)

    k_off = tl.load(KeyOffsets + layer)
    v_off = tl.load(ValOffsets + layer)
    base = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
    slab_base = (layer * MAX_TOKENS + tok_idx) * ROW_ELEMS
    for c0 in tl.static_range(0, ROW_ELEMS, BLOCK_E):
        cols = c0 + tl.arange(0, BLOCK_E)
        mask = cols < ROW_ELEMS
        k_fp8 = tl.load(KeySlabFP8 + slab_base + cols, mask=mask)
        v_fp8 = tl.load(ValSlabFP8 + slab_base + cols, mask=mask)
        tl.store(BackingFP8 + base + k_off + cols, k_fp8, mask=mask)
        tl.store(BackingFP8 + base + v_off + cols, v_fp8, mask=mask)


def batched_retain_kv_fp8(
    key_slab_fp8, val_slab_fp8, backing_fp8, key_offsets, val_offsets,
    counts, metadata, *, ring_len, ring_row_stride, retain_w,
):
    if (key_slab_fp8.ndim != 3 or val_slab_fp8.shape != key_slab_fp8.shape
            or key_slab_fp8.dtype != KV_DTYPE or val_slab_fp8.dtype != KV_DTYPE
            or not key_slab_fp8.is_contiguous() or not val_slab_fp8.is_contiguous()):
        raise ValueError("batched_retain_kv_fp8 requires matching contiguous KV_DTYPE [n_local, tokens, row_elems] slabs")
    n_local, max_tokens, row_elems = key_slab_fp8.shape
    if (backing_fp8.ndim != 2 or backing_fp8.dtype != KV_DTYPE or not backing_fp8.is_contiguous()
            or backing_fp8.stride(0) != ring_row_stride or backing_fp8.device != key_slab_fp8.device):
        raise ValueError("batched_retain_kv_fp8 requires contiguous 2D KV_DTYPE backing matching ring_row_stride")
    if (key_offsets.shape != (n_local,) or val_offsets.shape != (n_local,)
            or key_offsets.dtype != torch.int64 or val_offsets.dtype != torch.int64
            or not key_offsets.is_contiguous() or not val_offsets.is_contiguous()):
        raise ValueError("batched_retain_kv_fp8 offsets must be contiguous int64 [n_local]")
    validate_commit_counts(counts, metadata, key_slab_fp8.device, "batched_retain_kv_fp8 counts must match request rows")
    block_e = min(1024, triton.next_power_of_2(row_elems))
    torch.library.wrap_triton(_batched_retain_kv_fp8_kernel)[(n_local, counts.numel(), retain_w)](
        key_slab_fp8, val_slab_fp8, backing_fp8, key_offsets, val_offsets,
        metadata.state_rows, metadata.starts, counts, metadata.query_start_loc,
        RING_LEN=ring_len, RING_ROW_STRIDE=ring_row_stride, ROW_ELEMS=row_elems,
        MAX_TOKENS=max_tokens, BLOCK_E=block_e, num_warps=4,
    )
